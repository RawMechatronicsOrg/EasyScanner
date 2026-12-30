#include "http.h"
#include "ota.h"
#include "outputs.h"

#include <inttypes.h>
#include <errno.h>
#include <stdlib.h>

#include "esp_app_desc.h"
#include "esp_check.h"
#include "esp_http_server.h"
#include "esp_ota_ops.h"
#include "esp_random.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "lwip/sockets.h"

#define QUERY_MAX    480 /* four outputs, a cycle each */
#define LASER        3 /* the output with a driver to keep awake */
#define HOLD_MS      2000
#define HOLD_MAX_MS  10000
/* what an update has to be, unless ?project= says other */
#define OUR_PROJECT  "easyscanner_strobe"

static uint32_t s_boot;  /* names this run of the clock */
static int64_t  s_owner; /* who asked for the train that runs */

static esp_err_t json(httpd_req_t *r, const char *body)
{
    httpd_resp_set_type(r, "application/json");
    return httpd_resp_sendstr(r, body);
}

static esp_err_t refuse_as(httpd_req_t *r, const char *status, const char *what, const char *why)
{
    char body[160];
    snprintf(body, sizeof body, "{\"error\":\"%s: %s\"}", what, why);
    httpd_resp_set_status(r, status);
    return json(r, body);
}

static esp_err_t refuse(httpd_req_t *r, const char *what, const char *why)
{
    return refuse_as(r, "400 Bad Request", what, why);
}

/* The clock reference of docs/HOSTED.md, so a phone can take this board for one. */
static esp_err_t get_clock(httpd_req_t *r)
{
    int64_t t2 = esp_timer_get_time();
    char body[96];
    snprintf(body, sizeof body, "{\"t2_us\":%" PRId64 ",\"t3_us\":%" PRId64 ",\"boot\":%" PRIu32 "}", t2, esp_timer_get_time(), s_boot);
    return json(r, body);
}

static esp_err_t send_state(httpd_req_t *r)
{
    outputs_state_t s = outputs_state();
    char body[1280];
    int n = snprintf(body, sizeof body,
                     "{\"device\":\"easyscanner-strobe\",\"version\":1,\"boot\":%" PRIu32 ",\"now_us\":%" PRId64
                     ",\"running\":%s,\"t0_us\":%" PRId64 ",\"period_ns\":%" PRIu32 ",\"until_us\":%" PRId64
                     ",\"late_max_us\":%" PRIu32 ",\"keep\":true,\"keep_us\":%" PRIu32 ",\"cycle\":%d,\"outputs\":{",
                     s_boot, esp_timer_get_time(), s.running ? "true" : "false", s.train.t0_us, s.train.period_ns,
                     s.train.until_us, s.late_max_us, s.train.ch[LASER].keep_us, STROBE_STEPS);
    for (int i = 0; i < STROBE_CHANNELS; i++) {
        const strobe_channel_t *c = &s.train.ch[i];
        const strobe_limit_t *l = &OUTPUT_LIMITS[i];
        n += snprintf(body + n, sizeof body - n, "%s\"%s\":{\"steady\":%s,\"width_us\":%" PRIu32 ",\"cycle_us\":[", i ? "," : "",
                      OUTPUT_NAMES[i], c->steady ? "true" : "false", strobe_longest(c));
        for (int k = 0; k < c->steps; k++) n += snprintf(body + n, sizeof body - n, "%s%" PRIu32, k ? "," : "", c->width_us[k]);
        n += snprintf(body + n, sizeof body - n,
                      "],\"delay_us\":%" PRIu32 ",\"every\":%u,\"phase\":%u,\"pulses\":%" PRIu32 ",\"max_width_us\":%" PRIu32 "}",
                      c->delay_us, c->every, c->phase, s.pulses[i], l->max_width_us);
    }
    snprintf(body + n, sizeof body - n, "}}");
    return json(r, body);
}

static bool number(const char *q, const char *key, int64_t lo, int64_t hi, int64_t *v, bool *given)
{
    char s[24];
    esp_err_t e = httpd_query_key_value(q, key, s, sizeof s);
    *given = e != ESP_ERR_NOT_FOUND;
    if (!*given) return true;
    if (e != ESP_OK) return false;
    char *end;
    errno = 0;
    *v = strtoll(s, &end, 10);
    return errno == 0 && end != s && *end == '\0' && *v >= lo && *v <= hi;
}

static esp_err_t post_strobe(httpd_req_t *r)
{
    int64_t now = esp_timer_get_time();
    char q[QUERY_MAX];
    if (httpd_req_get_url_query_str(r, q, sizeof q) != ESP_OK) return refuse(r, "query", "missing or too long");
    int64_t t0 = now, period = 0, hold = HOLD_MS, owner = 0, keep = 0;
    bool given;
    if (!number(q, "t0_us", now - 3600000000LL, now + 3600000000LL, &t0, &given)) {
        return refuse(r, "t0_us", "a moment within an hour of now");
    }
    if (!number(q, "period_ns", 1, UINT32_MAX, &period, &given) || !given) return refuse(r, "period_ns", "one frame, in ns");
    if (!number(q, "hold_ms", 1, HOLD_MAX_MS, &hold, &given)) return refuse(r, "hold_ms", "1 to 10000");
    if (!number(q, "owner", 0, UINT32_MAX, &owner, &given)) return refuse(r, "owner", "a whole number");
    if (!number(q, "keep", 0, STROBE_KEEP_MAX_US, &keep, &given)) return refuse(r, "keep", "0 to 2000 us");
    if (owner != s_owner && outputs_state().running) {
        /* two programs in turn would each take the other's flashes for its own */
        return refuse_as(r, "409 Conflict", "owner", "another program drives this board");
    }
    strobe_train_t t = { .t0_us = t0, .period_ns = (uint32_t)period, .from_us = now, .until_us = now + hold * 1000 };
    for (int i = 0; i < STROBE_CHANNELS; i++) {
        char v[96];
        esp_err_t e = httpd_query_key_value(q, OUTPUT_NAMES[i], v, sizeof v);
        if (e == ESP_ERR_NOT_FOUND) continue;
        if (e != ESP_OK || !strobe_parse_channel(v, &t.ch[i])) {
            return refuse(r, OUTPUT_NAMES[i], "width[|width...][,delay[,every[,phase]]] or steady");
        }
    }
    if (keep > 0 && strobe_longest(&t.ch[LASER]) == 0) return refuse(r, "keep", "for a laser that is pulsed");
    t.ch[LASER].keep_us = (uint32_t)keep;
    const char *why = strobe_refuse(&t, OUTPUT_LIMITS);
    if (why) return refuse(r, "strobe", why);
    s_owner = owner;
    outputs_run(&t);
    return send_state(r);
}

static esp_err_t post_stop(httpd_req_t *r)
{
    outputs_stop();
    return send_state(r);
}

/* A stroboscope by hand: index.html. */
extern const char index_html_start[] asm("_binary_index_html_start");
extern const char index_html_end[]   asm("_binary_index_html_end");

static esp_err_t get_page(httpd_req_t *r)
{
    httpd_resp_set_type(r, "text/html; charset=utf-8");
    return httpd_resp_send(r, index_html_start, index_html_end - index_html_start - 1); /* less the NUL */
}

/* What runs, and whether an update stuck. */
static esp_err_t get_ota(httpd_req_t *r)
{
    const esp_app_desc_t *app = esp_app_get_description();
    char body[224];
    snprintf(body, sizeof body, "{\"project\":\"%s\",\"built\":\"%s %s\",\"slot\":\"%s\",\"image\":\"%s\"}",
             app->project_name, app->date, app->time, esp_ota_get_running_partition()->label, ota_image_state());
    return json(r, body);
}

/* ?project= names another firmware meant for this board, such as the one it had before. */
static esp_err_t post_ota(httpd_req_t *r)
{
    char q[QUERY_MAX], project[32] = OUR_PROJECT;
    if (httpd_req_get_url_query_str(r, q, sizeof q) == ESP_OK) {
        esp_err_t e = httpd_query_key_value(q, "project", project, sizeof project);
        if (e != ESP_OK && e != ESP_ERR_NOT_FOUND) return refuse(r, "project", "the name of a firmware");
    }
    const char *why = ota_receive(r, project);
    if (why) {
        refuse(r, "update", why);
        return ESP_FAIL; /* closes the connection: the rest of the body is not read */
    }
    json(r, "{\"ok\":\"updated, restarting\"}");
    vTaskDelay(pdMS_TO_TICKS(500)); /* the answer gets out */
    esp_restart();
}

/*
 * The server sends an answer's head and its body apart. Held back until the
 * head is acknowledged, the body would come 40 ms and more late, and the
 * clock exchange would take that for the way back.
 */
static esp_err_t no_delay(httpd_handle_t server, int fd)
{
    (void)server;
    int on = 1;
    return setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof on) == 0 ? ESP_OK : ESP_FAIL;
}

void http_start(void)
{
    s_boot = esp_random() >> 1;
    httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
    cfg.stack_size = 8192;
    cfg.lru_purge_enable = true;
    cfg.open_fn = no_delay;
    httpd_handle_t server;
    ESP_ERROR_CHECK(httpd_start(&server, &cfg));
    const httpd_uri_t routes[] = {
        { .uri = "/", .method = HTTP_GET, .handler = get_page },
        { .uri = "/clock", .method = HTTP_GET, .handler = get_clock },
        { .uri = "/strobe", .method = HTTP_GET, .handler = send_state },
        { .uri = "/strobe", .method = HTTP_POST, .handler = post_strobe },
        { .uri = "/stop", .method = HTTP_POST, .handler = post_stop },
        { .uri = "/ota", .method = HTTP_GET, .handler = get_ota },
        { .uri = "/ota", .method = HTTP_POST, .handler = post_ota },
    };
    for (size_t i = 0; i < sizeof routes / sizeof routes[0]; i++) ESP_ERROR_CHECK(httpd_register_uri_handler(server, &routes[i]));
}

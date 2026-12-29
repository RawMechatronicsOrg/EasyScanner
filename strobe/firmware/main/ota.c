#include "ota.h"
#include "outputs.h"
#include "wifi.h"

#include <stdlib.h>
#include <string.h>

#include "esp_app_desc.h"
#include "esp_image_format.h"
#include "esp_log.h"
#include "esp_ota_ops.h"

static const char *TAG = "strobe_ota";

#define CONFIRM_WITHIN_MS 120000
#define CHUNK             4096
#define TIMEOUTS_MAX      5
/* What has to be there before an image says whose it is. */
#define HEAD_BYTES (sizeof(esp_image_header_t) + sizeof(esp_image_segment_header_t) + sizeof(esp_app_desc_t))

static bool is_of(const char *head, const char *project)
{
    esp_app_desc_t d;
    memcpy(&d, head + HEAD_BYTES - sizeof d, sizeof d);
    return d.magic_word == ESP_APP_DESC_MAGIC_WORD && strncmp(d.project_name, project, sizeof d.project_name) == 0;
}

/* Fills buf up to `want` bytes. */
static bool receive(httpd_req_t *r, char *buf, size_t want)
{
    int timeouts = 0;
    for (size_t have = 0; have < want;) {
        int n = httpd_req_recv(r, buf + have, want - have);
        if (n == HTTPD_SOCK_ERR_TIMEOUT && ++timeouts < TIMEOUTS_MAX) continue;
        if (n <= 0) return false;
        timeouts = 0;
        have += (size_t)n;
    }
    return true;
}

static const char *write_image(httpd_req_t *r, const char *project, const esp_partition_t *slot, char *buf)
{
    esp_ota_handle_t ota = 0;
    bool begun = false;
    for (size_t left = r->content_len; left > 0;) {
        size_t n = left < CHUNK ? left : CHUNK;
        const char *why = NULL;
        if (!receive(r, buf, n)) why = "the image did not arrive whole";
        else if (!begun && !is_of(buf, project)) why = "not an image of that project";
        else if (!begun && esp_ota_begin(slot, OTA_WITH_SEQUENTIAL_WRITES, &ota) != ESP_OK) why = "the slot cannot be written";
        else {
            begun = true;
            if (esp_ota_write(ota, buf, n) != ESP_OK) why = "writing failed";
        }
        if (why) {
            if (begun) esp_ota_abort(ota);
            return why;
        }
        left -= n;
    }
    if (esp_ota_end(ota) != ESP_OK) return "the image is damaged";
    return esp_ota_set_boot_partition(slot) == ESP_OK ? NULL : "the image cannot be made the one to start";
}

const char *ota_receive(httpd_req_t *r, const char *project)
{
    const esp_partition_t *slot = esp_ota_get_next_update_partition(NULL);
    if (!slot) return "no second slot, flash once over USB";
    if (r->content_len < HEAD_BYTES || r->content_len > slot->size) return "too short or too long for an image";
    char *buf = malloc(CHUNK);
    if (!buf) return "out of memory";
    /* requests are served one at a time: no new train starts before this one is done */
    outputs_stop();
    ESP_LOGW(TAG, "%u bytes of %s into %s", (unsigned)r->content_len, project, slot->label);
    const char *why = write_image(r, project, slot, buf);
    free(buf);
    if (why) ESP_LOGE(TAG, "%s", why);
    return why;
}

const char *ota_image_state(void)
{
    esp_ota_img_states_t st;
    if (esp_ota_get_state_partition(esp_ota_get_running_partition(), &st) != ESP_OK) return "unknown";
    switch (st) {
    case ESP_OTA_IMG_NEW:            return "new";
    case ESP_OTA_IMG_PENDING_VERIFY: return "pending";
    case ESP_OTA_IMG_VALID:          return "valid";
    case ESP_OTA_IMG_INVALID:        return "invalid";
    case ESP_OTA_IMG_ABORTED:        return "aborted";
    default:                         return "undefined"; /* came over USB */
    }
}

void ota_confirm(void)
{
    esp_ota_img_states_t st;
    if (esp_ota_get_state_partition(esp_ota_get_running_partition(), &st) != ESP_OK || st != ESP_OTA_IMG_PENDING_VERIFY) return;
    if (wifi_wait(CONFIRM_WITHIN_MS)) {
        /* a failure restarts the board, and an image not confirmed goes back */
        ESP_ERROR_CHECK(esp_ota_mark_app_valid_cancel_rollback());
        ESP_LOGI(TAG, "the new image is on the network and stays");
        return;
    }
    ESP_LOGE(TAG, "not on the network, back to the image before");
    outputs_stop();
    esp_err_t e = esp_ota_mark_app_invalid_rollback_and_reboot();
    ESP_LOGE(TAG, "no image to go back to: %s", esp_err_to_name(e));
}

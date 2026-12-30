/* Run by run.sh. */
#include "fake.h"
#include "outputs.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failed;
#define CHECK(x) do { if (!(x)) { printf("%s:%d: %s (at %lld)\n", __FILE__, __LINE__, #x, (long long)now); failed++; } } while (0)

/* the bench wiring: LEDs on 25, 26, 27, the laser on 33 */
static const int64_t FRAME = 33321;

/* ── the clock, the timer and the pins ── */
static int64_t now = 1000000, alarm_at = -1, rose[40], fell[40], longest[40];
static int level[40], rises[40];
static gptimer_event_callbacks_t cbs;

int64_t esp_timer_get_time(void) { return now; }
int gpio_config(const gpio_config_t *c) { (void)c; return 0; }
int gptimer_new_timer(const gptimer_config_t *c, gptimer_handle_t *t) { (void)c; *t = NULL; return 0; }
int gptimer_register_event_callbacks(gptimer_handle_t t, const gptimer_event_callbacks_t *c, void *a) { (void)t; (void)a; cbs = *c; return 0; }
int gptimer_enable(gptimer_handle_t t) { (void)t; return 0; }
int gptimer_start(gptimer_handle_t t) { (void)t; return 0; }
int gptimer_get_raw_count(gptimer_handle_t t, uint64_t *v) { (void)t; *v = (uint64_t)now - 400000; return 0; }
int gptimer_set_alarm_action(gptimer_handle_t t, const gptimer_alarm_config_t *a) { (void)t; alarm_at = a ? (int64_t)a->alarm_count + 400000 : -1; return 0; }
int gpio_set_level(int pin, uint32_t v)
{
    if (v && !level[pin]) { rose[pin] = now; rises[pin]++; }
    if (!v && level[pin]) { fell[pin] = now; if (now - rose[pin] > longest[pin]) longest[pin] = now - rose[pin]; }
    level[pin] = (int)v;
    return 0;
}

static bool reported;
void __real_esp_panic_handler(void *info) { (void)info; reported = true; }
void fake_reg_write(int reg, uint32_t v)
{
    for (int b = 0; b < 32; b++) if (v & (1u << b)) gpio_set_level(reg * 32 + b, 0);
}

/* Time goes on to `to`, each interrupt up to `latency` us late. */
static void until(int64_t to, int latency)
{
    while (alarm_at >= 0 && alarm_at <= to) {
        int64_t at = alarm_at + (latency ? rand() % (latency + 1) : 0);
        if (at > now) now = at;
        alarm_at = -1;
        cbs.on_alarm(NULL, NULL, NULL);
    }
    if (to > now) now = to;
}

static void forget(void)
{
    memset(rises, 0, sizeof rises);
    memset(longest, 0, sizeof longest);
}

static strobe_train_t train(int64_t t0, int64_t hold)
{
    strobe_train_t t = { .t0_us = t0, .period_ns = 33321484, .from_us = now, .until_us = now + hold };
    t.ch[0] = (strobe_channel_t){ .steps = 1, .width_us = { 2000 }, .every = 1 };
    t.ch[3] = (strobe_channel_t){ .steps = 1, .width_us = { 1500 }, .delay_us = 250, .every = 2 };
    return t;
}

int main(void)
{
    outputs_off_at_boot();
    outputs_start();

    /* 100 frames, then dark by itself */
    strobe_train_t t = train(now + 1000, 100 * FRAME);
    outputs_run(&t);
    until(now + 200 * FRAME, 0);
    CHECK(rises[25] == 100 && rises[33] == 50 && rises[26] == 0);
    CHECK(longest[25] == 2000 && longest[33] == 1500);
    CHECK(!outputs_state().running && !level[25] && !level[33] && alarm_at < 0);

    /* asked for again every 20 frames or so, as a host does, with late interrupts: no pulse lost or doubled */
    forget();
    int64_t t0 = now + 1000, begun = now;
    while (now < begun + 1000 * FRAME) {
        t = train(t0, 60 * FRAME);
        outputs_run(&t);
        until(now + 20 * FRAME + rand() % FRAME, 40);
    }
    int64_t frames = (now - t0) / FRAME + 1;
    CHECK(llabs(rises[25] - frames) <= 1 && llabs(2 * rises[33] - frames) <= 2);
    CHECK(longest[25] <= 2050 && outputs_state().late_max_us <= 45);

    /* the same with a laser kept awake halfway, asked for again at any moment, right after that pulse too: no flash is lost by it */
    outputs_stop();
    until(now + 100000, 0);
    forget();
    t0 = now + 1000, begun = now;
    while (now < begun + 1000 * FRAME) {
        t = train(t0, 60 * FRAME);
        t.ch[3] = (strobe_channel_t){ .steps = 1, .width_us = { 1500 }, .delay_us = 250, .every = 1, .keep_us = 500 };
        outputs_run(&t);
        until(now + 20 * FRAME + rand() % FRAME, 40);
    }
    frames = (now - t0) / FRAME + 1;
    CHECK(llabs(rises[25] - frames) <= 1 && llabs(rises[33] - 2 * frames) <= 4);

    /* a cycle asked for again at any moment, each time a little earlier or later as the clocks' fits have it, its lengths changed now and
     * then: every frame has its flash, and that is as long as asked but where the train was asked for just then, or the one before was */
    outputs_stop();
    until(now + 100000, 0);
    forget();
    t0 = now + 1000, begun = now;
    int64_t wander = 0, cut = 0, flashes = 0;
    uint32_t base = 300;
    int lost = 0;
    for (int64_t k = 0; now < begun + 3000 * FRAME; k++) {
        wander = rand() % 161 - 80;
        if (k % 4 == 0) base = 200 + (uint32_t)rand() % 300;
        t = train(t0 + wander, 60 * FRAME);
        t.ch[0] = (strobe_channel_t){ .steps = 2, .width_us = { base, 4 * base }, .delay_us = 5000 - 2 * base, .every = 1 };
        t.ch[3] = (strobe_channel_t){ .steps = 1, .width_us = { 2500 }, .delay_us = 3750, .every = 1 };
        outputs_run(&t);
        /* from the middle between two flashes to the next, one of each; those the train was asked for in are counted, not looked at */
        int64_t f = (now - t0 - 5000 + FRAME / 2) * 1000 / 33321484 + 1;
        until(t0 + f * 33321484 / 1000 + 5000 + FRAME / 2, 20);
        for (int i = 0; i < 6; i++) {
            int64_t was = rises[25], was_d = rises[33];
            f++;
            until(t0 + f * 33321484 / 1000 + 5000 + FRAME / 2, 20);
            flashes++;
            lost += rises[25] != was + 1 || rises[33] != was_d + 1;
            cut += llabs(fell[25] - rose[25] - (f % 2 ? 4 : 1) * (int64_t)base) > 22;
        }
        /* every other time just as the laser's pulse is due */
        until(k % 2 ? now + rand() % FRAME : t0 + (f + 1) * 33321484 / 1000 + 3650 + rand() % 200, 20);
    }
    int64_t due = (now - t0 - 5000) / FRAME + 1;
    printf("a cycle asked for anew every 7 frames or so, at any moment: %d flashes in %lld frames, the laser %d\n", rises[25], (long long)due, rises[33]);
    CHECK(flashes > 1500 && lost == 0 && cut == 0);
    /* a flash shorter than the trains lie apart may still be over before it was asked for */
    CHECK(llabs(rises[33] - due) <= 1 && llabs(rises[25] - due) <= 3);

    /* its phase moved about at random moments: never two flashes within half a frame, none longer than asked */
    int64_t last = fell[25], gap = INT64_MAX;
    int seen = rises[25];
    for (int i = 0; i < 3000; i++) {
        if (i % 7 == 0) {
            t = train(now - rand() % 100000, 60 * FRAME);
            outputs_run(&t);
        }
        int64_t end = now + rand() % 9000;
        while (now < end) {
            until(now + 100 < end ? now + 100 : end, 20);
            if (rises[25] != seen) {
                CHECK(rises[25] == seen + 1);
                if (rose[25] - last < gap) gap = rose[25] - last;
                seen = rises[25];
            }
            if (!level[25]) last = fell[25];
        }
    }
    CHECK(gap >= FRAME / 2 - 5 && longest[25] <= 2050);

    /* a laser that is to stay on does so while the train is renewed, and goes out at stop */
    outputs_stop();
    CHECK(!level[25] && !level[33]);
    until(now + 50000, 0);
    forget();
    t = train(now, 60 * FRAME);
    t.ch[3] = (strobe_channel_t){ .steady = true };
    for (int i = 0; i < 10; i++) {
        t.until_us = now + 60 * FRAME;
        outputs_run(&t);
        until(now + 700000, 20);
        CHECK(level[33]);
    }
    CHECK(rises[33] == 1 && rises[25] > 150);
    outputs_stop();
    CHECK(!level[33] && !level[25] && alarm_at < 0 && !outputs_state().running);

    /* the host gone: dark when its hold is over */
    outputs_run(&(strobe_train_t){ .t0_us = now, .period_ns = 33321484, .until_us = now + 90000, .ch = { [3] = { .steady = true } } });
    until(now + 200000, 0);
    CHECK(!level[33] && alarm_at < 0);

    /* the laser held on while an LED flashes, asked for again in the middle of that flash and for a millisecond or two only, over
     * before the flash is; or for a little longer, over before the new train may begin: it goes out when its time is over */
    for (int64_t hold = 1000; hold <= 40000; hold += 3000) {
        outputs_stop();
        until(now + 100000, 0);
        t = (strobe_train_t){ .t0_us = now + 1000, .period_ns = 33321484, .from_us = now, .until_us = now + 2000000 };
        t.ch[0] = (strobe_channel_t){ .steps = 1, .width_us = { 2500 }, .every = 1 };
        t.ch[3] = (strobe_channel_t){ .steady = true };
        outputs_run(&t);
        until(now + 1100, 0);
        CHECK(level[25] && level[33]);
        t.from_us = now;
        t.until_us = now + hold;
        outputs_run(&t);
        until(t.until_us > now + 2400 ? t.until_us - 5 : now + 2380, 0);
        CHECK(level[33]);
        until(now + 200, 0);
        CHECK(!level[33] && !level[25] && alarm_at < 0 && !outputs_state().running);
        until(now + 200000, 0);
        CHECK(!level[33]);
    }

    /* asked for again in the middle of a pulse, for one that is due right after it: the LED rests for that pulse first, ten times as
     * long as it was on */
    for (int64_t after = 100; after < 2500; after += 200) {
        outputs_stop();
        until(now + 100000, 0);
        strobe_train_t r = { .t0_us = now + 1000, .period_ns = 5000000, .from_us = now, .until_us = now + 2000000 };
        r.ch[0] = (strobe_channel_t){ .steps = 1, .width_us = { 2500 }, .every = 10 };
        CHECK(strobe_refuse(&r, OUTPUT_LIMITS) == NULL);
        outputs_run(&r);
        until(now + 1000 + after, 0);
        CHECK(level[25]);
        int64_t before = rose[25];
        int n = rises[25];
        r.t0_us += 5000;
        r.from_us = now;
        outputs_run(&r);
        while (rises[25] == n && now < before + 400000) until(now + 50, 0);
        CHECK(rises[25] == n + 1 && rose[25] - before >= 25000 - 250);
    }

    /* trains asked for one after another, each within the limits, light an LED no more of the time than one does */
    until(now + 100000, 0);
    int64_t on = 0, from = now, lit = 0;
    for (int i = 0; i < 4000; i++) {
        strobe_train_t r = { .t0_us = now, .period_ns = 5000000, .from_us = now, .until_us = now + 2000000 };
        r.ch[0] = (strobe_channel_t){ .steps = 1, .width_us = { 2500 }, .delay_us = (uint32_t)(rand() % 5000), .every = 10 };
        /* and cycles with all of their light at the beginning */
        if (i % 2) r.ch[0] = (strobe_channel_t){ .steps = 8, .width_us = { 2500, 1500 }, .delay_us = (uint32_t)(rand() % 2500), .every = 1 };
        CHECK(strobe_refuse(&r, OUTPUT_LIMITS) == NULL);
        outputs_run(&r);
        int64_t end = now + 1000 + rand() % 12000;
        while (now < end) {
            int64_t t = now;
            lit = level[25];
            until(now + 50, 0);
            on += lit ? now - t : 0;
        }
    }
    CHECK(on > 0 && on * 1000 <= (now - from) * 108);
    printf("asked for anew all the time, an LED is on for %.1f %%\n", 100.0 * (double)on / (double)(now - from));

    /* a crash in the middle of a pulse */
    outputs_stop();
    until(now + 100000, 0);
    outputs_run(&(strobe_train_t){ .t0_us = now, .period_ns = 33321484, .until_us = now + 900000, .ch = { [0] = { .steps = 1, .width_us = { 2000 }, .every = 1 }, [3] = { .steady = true } } });
    for (int i = 0; i < 1000 && !level[25]; i++) until(now + 100, 0);
    CHECK(level[25] && level[33]);
    __wrap_esp_panic_handler(NULL);
    CHECK(!level[25] && !level[33] && reported);

    puts(failed ? "FAILED" : "ok");
    return failed != 0;
}

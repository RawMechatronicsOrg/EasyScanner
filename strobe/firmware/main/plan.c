#include "plan.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>

#define MIN_PERIOD_NS 5000000u    /* 200 frames a second */
#define MAX_PERIOD_NS 1000000000u

static int64_t floor_div(int64_t a, int64_t b)
{
    int64_t q = a / b;
    return (a % b != 0 && (a < 0) != (b < 0)) ? q - 1 : q;
}

/* When channel c's pulse of frame n begins, `late_us` after the frame's moment. */
static int64_t start_of(const strobe_train_t *t, int64_t late_us, int64_t n)
{
    return t->t0_us + floor_div(n * t->period_ns, 1000) + late_us;
}

/* The last frame channel c fires on whose pulse has begun by t_us. */
static int64_t frame_at(const strobe_train_t *t, const strobe_channel_t *c, int64_t late_us, int64_t t_us)
{
    int64_t x = t_us - t->t0_us - late_us;
    /* the largest n with floor(n * period / 1000) <= x */
    int64_t n = floor_div((x + 1) * 1000 - 1, t->period_ns);
    int64_t past = n - c->phase;
    return n - (past - floor_div(past, c->every) * c->every);
}

static bool used(const strobe_channel_t *c)
{
    return c->steady || c->width_us > 0;
}

/* Whether one of the pulses `width_us` long, `late_us` after the frames c fires on, none begun before from_us, is on at t_us, and
 * when that next changes. */
static bool pulse_at(const strobe_train_t *t, const strobe_channel_t *c, int64_t late_us, uint32_t width_us, int64_t from_us, int64_t t_us, int64_t *change)
{
    *change = STROBE_NEVER;
    int64_t n = frame_at(t, c, late_us, t_us);
    int64_t start = start_of(t, late_us, n);
    if (start >= from_us && t_us < start + width_us) {
        int64_t end = start + width_us;
        *change = end < t->until_us ? end : t->until_us;
        return true;
    }
    int64_t next = start_of(t, late_us, n + c->every);
    if (next < from_us) {
        /* the first one from from_us on */
        next = start_of(t, late_us, frame_at(t, c, late_us, from_us - 1) + c->every);
    }
    if (next < t->until_us) *change = next;
    return false;
}

/* From the frame's moment to the pulse that keeps c's driver awake: the middles of the two are half a frame apart. */
static int64_t keep_delay(const strobe_train_t *t, const strobe_channel_t *c)
{
    return c->delay_us + ((int64_t)c->width_us - c->keep_us) / 2 + t->period_ns / 2000;
}

/* Whether channel c is on at t_us, and when that next changes. */
static bool channel_at(const strobe_train_t *t, const strobe_channel_t *c, int64_t t_us, int64_t *change)
{
    *change = STROBE_NEVER;
    if (!used(c) || t_us >= t->until_us) return false;
    if (c->steady) {
        bool on = t_us >= t->from_us;
        *change = on ? t->until_us : t->from_us;
        return on;
    }
    bool on = pulse_at(t, c, c->delay_us, c->width_us, t->from_us, t_us, change);
    if (on || c->keep_us == 0) return on;
    /* the two never meet (strobe_refuse): the nearer change is the channel's */
    int64_t kept;
    on = pulse_at(t, c, keep_delay(t, c), c->keep_us, t->keep_from_us, t_us, &kept);
    if (on || kept < *change) *change = kept;
    return on;
}

uint8_t strobe_level(const strobe_train_t *t, int64_t t_us)
{
    uint8_t on = 0;
    int64_t change;
    for (int i = 0; i < STROBE_CHANNELS; i++) {
        if (channel_at(t, &t->ch[i], t_us, &change)) on |= (uint8_t)(1u << i);
    }
    return on;
}

uint8_t strobe_keeping(const strobe_train_t *t, int64_t t_us)
{
    uint8_t on = 0;
    int64_t change;
    for (int i = 0; i < STROBE_CHANNELS; i++) {
        const strobe_channel_t *c = &t->ch[i];
        if (c->steady || c->width_us == 0 || c->keep_us == 0 || t_us >= t->until_us) continue;
        if (pulse_at(t, c, keep_delay(t, c), c->keep_us, t->keep_from_us, t_us, &change)) on |= (uint8_t)(1u << i);
    }
    return on;
}

int64_t strobe_next_edge(const strobe_train_t *t, int64_t t_us)
{
    int64_t first = STROBE_NEVER;
    for (int i = 0; i < STROBE_CHANNELS; i++) {
        int64_t change;
        channel_at(t, &t->ch[i], t_us, &change);
        if (change < first) first = change;
    }
    return first;
}

uint8_t strobe_steady(const strobe_train_t *t)
{
    uint8_t m = 0;
    for (int i = 0; i < STROBE_CHANNELS; i++) {
        if (t->ch[i].steady) m |= (uint8_t)(1u << i);
    }
    return m;
}

const char *strobe_refuse(const strobe_train_t *t, const strobe_limit_t limits[STROBE_CHANNELS])
{
    if (t->period_ns < MIN_PERIOD_NS || t->period_ns > MAX_PERIOD_NS) return "period_ns: 5000000 to 1000000000";
    bool any = false;
    for (int i = 0; i < STROBE_CHANNELS; i++) {
        const strobe_channel_t *c = &t->ch[i];
        if (!used(c)) continue;
        any = true;
        if (c->steady) {
            if (!limits[i].steady_ok) return "this output may not stay on";
            continue;
        }
        if (c->every == 0 || c->phase >= c->every) return "every: 1 or more, phase: below every";
        if (c->width_us > limits[i].max_width_us) return "the pulse is longer than this output takes";
        uint64_t round_ns = (uint64_t)t->period_ns * c->every;
        if (c->keep_us > 0) {
            /* an LED has no driver to keep awake, and its light would be in the picture */
            if (!limits[i].steady_ok) return "keep: for the laser only";
            /* else the driver would sleep through the frames without a pulse all the same */
            if (c->every != 1) return "keep: for a laser lit in every frame";
            if (c->keep_us > STROBE_KEEP_MAX_US) return "keep: 2000 at most";
            if ((uint64_t)(c->width_us + c->keep_us + 1000u) * 1000u > round_ns / 2) return "keep: no room between the pulses";
        }
        if ((uint64_t)c->width_us * 1000u * 1000u > round_ns * limits[i].max_duty_permille) {
            return "on for more of the time than this output takes";
        }
    }
    return any ? NULL : "no output asked for";
}

bool strobe_parse_channel(const char *s, strobe_channel_t *out)
{
    strobe_channel_t c = { .every = 1 };
    if (strcmp(s, "steady") == 0) {
        c.steady = true;
        *out = c;
        return true;
    }
    unsigned long v[4] = { 0, 0, 1, 0 };
    const unsigned long max[4] = { 1000000, 1000000, 1000, 999 };
    int n = 0;
    for (;;) {
        if (n == 4 || *s < '0' || *s > '9') return false;
        char *end;
        errno = 0;
        v[n] = strtoul(s, &end, 10);
        if (errno != 0 || v[n] > max[n]) return false;
        n++;
        if (*end == '\0') break;
        if (*end != ',') return false;
        s = end + 1;
    }
    c.width_us = (uint32_t)v[0];
    c.delay_us = (uint32_t)v[1];
    c.every = (uint16_t)v[2];
    c.phase = (uint16_t)v[3];
    if (c.every == 0 || c.phase >= c.every) return false;
    *out = c;
    return true;
}

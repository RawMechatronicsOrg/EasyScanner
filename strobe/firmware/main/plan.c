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

/* The moment of frame n, and `late_us` more. */
static int64_t start_of(const strobe_train_t *t, int64_t late_us, int64_t n)
{
    return t->t0_us + floor_div(n * t->period_ns, 1000) + late_us;
}

/* The last frame channel c fires on whose moment, and `late_us` more, has come by t_us. */
static int64_t frame_at(const strobe_train_t *t, const strobe_channel_t *c, int64_t late_us, int64_t t_us)
{
    int64_t x = t_us - t->t0_us - late_us;
    /* the largest n with floor(n * period / 1000) <= x */
    int64_t n = floor_div((x + 1) * 1000 - 1, t->period_ns);
    int64_t past = n - c->phase;
    return n - (past - floor_div(past, c->every) * c->every);
}

static uint32_t longest_of(const uint32_t *width_us, int steps)
{
    uint32_t most = 0;
    for (int i = 0; i < steps; i++) {
        if (width_us[i] > most) most = width_us[i];
    }
    return most;
}

uint32_t strobe_longest(const strobe_channel_t *c)
{
    return c->steady ? 0 : longest_of(c->width_us, c->steps);
}

static bool used(const strobe_channel_t *c)
{
    return c->steady || strobe_longest(c) > 0;
}

/* Whether one of the pulses is on at t_us, and when that next changes: they are `width_us` long in turn, the longest begins `late_us`
 * after the frames c fires on, the middles of the others are where its is, and none begins before from_us. */
static bool pulse_at(const strobe_train_t *t, const strobe_channel_t *c, int64_t late_us, const uint32_t *width_us, int steps, int64_t from_us, int64_t t_us, int64_t *change)
{
    *change = STROBE_NEVER;
    uint32_t longest = longest_of(width_us, steps);
    /* the pulse before this frame's has ended: none is longer than the time to the next (strobe_refuse) */
    int64_t n = frame_at(t, c, late_us, t_us > from_us ? t_us : from_us);
    int64_t turn = floor_div(n - c->phase, c->every);
    int step = (int)(turn - floor_div(turn, steps) * steps);
    /* this frame's may be over or have none, and so may all but one of a round */
    for (int i = 0; i <= steps; i++, n += c->every, step = step + 1 < steps ? step + 1 : 0) {
        uint32_t width = width_us[step];
        if (width == 0) continue;
        int64_t start = start_of(t, late_us, n) + (longest - width) / 2;
        if (start < from_us || start + width <= t_us) continue;
        if (start <= t_us) {
            *change = start + width < t->until_us ? start + width : t->until_us;
            return true;
        }
        if (start < t->until_us) *change = start;
        return false;
    }
    return false;
}

/* From the frame's moment to the pulse that keeps c's driver awake: the middles of the two are half a frame apart. */
static int64_t keep_delay(const strobe_train_t *t, const strobe_channel_t *c)
{
    return c->delay_us + ((int64_t)c->width_us[0] - c->keep_us) / 2 + t->period_ns / 2000;
}

/* Whether channel c is on at t_us, and when that next changes. */
static bool channel_at(const strobe_train_t *t, const strobe_channel_t *c, int64_t t_us, int64_t *change)
{
    *change = STROBE_NEVER;
    if (!used(c) || t_us >= t->until_us) return false;
    if (c->steady) {
        bool on = t_us >= t->from_us;
        /* it may be over before it begins */
        *change = on || t->until_us < t->from_us ? t->until_us : t->from_us;
        return on;
    }
    bool on = pulse_at(t, c, c->delay_us, c->width_us, c->steps, t->from_us, t_us, change);
    if (on || c->keep_us == 0) return on;
    /* the two never meet (strobe_refuse): the nearer change is the channel's */
    int64_t kept;
    on = pulse_at(t, c, keep_delay(t, c), &c->keep_us, 1, t->keep_from_us, t_us, &kept);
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
        if (c->steady || !used(c) || c->keep_us == 0 || t_us >= t->until_us) continue;
        if (pulse_at(t, c, keep_delay(t, c), &c->keep_us, 1, t->keep_from_us, t_us, &change)) on |= (uint8_t)(1u << i);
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
        if (c->steps > STROBE_STEPS) return "a cycle of 8 widths at most";
        uint32_t longest = strobe_longest(c);
        if (longest > limits[i].max_width_us) return "the pulse is longer than this output takes";
        uint64_t round_ns = (uint64_t)t->period_ns * c->every, sum_us = 0;
        for (int k = 0; k < c->steps; k++) sum_us += c->width_us[k];
        if (c->steps > 1 && (uint64_t)longest * 1000u > round_ns) return "a cycle's pulse is longer than the time to the next";
        if (c->keep_us > 0) {
            /* an LED has no driver to keep awake, and its light would be in the picture */
            if (!limits[i].steady_ok) return "keep: for the laser only";
            /* else the driver would sleep through the frames without a pulse all the same */
            if (c->every != 1 || c->steps != 1) return "keep: for a laser lit alike in every frame";
            if (c->keep_us > STROBE_KEEP_MAX_US) return "keep: 2000 at most";
            if ((uint64_t)(longest + c->keep_us + 1000u) * 1000u > round_ns / 2) return "keep: no room between the pulses";
        }
        if (sum_us * 1000u * 1000u > round_ns * c->steps * limits[i].max_duty_permille) {
            return "on for more of the time than this output takes";
        }
    }
    return any ? NULL : "no output asked for";
}

/* A whole number up to `max`, with nothing before it; *s is then behind it. */
static bool whole(const char **s, unsigned long max, unsigned long *v)
{
    if (**s < '0' || **s > '9') return false;
    char *end;
    errno = 0;
    *v = strtoul(*s, &end, 10);
    *s = end;
    return errno == 0 && *v <= max;
}

bool strobe_parse_channel(const char *s, strobe_channel_t *out)
{
    strobe_channel_t c = { .every = 1 };
    if (strcmp(s, "steady") == 0) {
        c.steady = true;
        *out = c;
        return true;
    }
    unsigned long width;
    do {
        if (c.steps > 0) s++;
        if (c.steps == STROBE_STEPS || !whole(&s, 1000000, &width)) return false;
        c.width_us[c.steps++] = (uint32_t)width;
    } while (*s == '|');
    unsigned long v[3] = { 0, 1, 0 };
    const unsigned long max[3] = { 1000000, 1000, 999 };
    for (int n = 0; *s != '\0'; n++) {
        if (n == 3 || *s++ != ',' || !whole(&s, max[n], &v[n])) return false;
    }
    c.delay_us = (uint32_t)v[0];
    c.every = (uint16_t)v[1];
    c.phase = (uint16_t)v[2];
    if (c.every == 0 || c.phase >= c.every) return false;
    *out = c;
    return true;
}

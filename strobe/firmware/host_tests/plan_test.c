/* Run by run.sh. */
#include "plan.h"

#include <stdio.h>
#include <stdlib.h>

static int failed;
#define CHECK(x) do { if (!(x)) { printf("%s:%d: %s\n", __FILE__, __LINE__, #x); failed++; } } while (0)

static const strobe_limit_t LIMITS[STROBE_CHANNELS] = {
    { 2500, 100, false }, { 2500, 100, false }, { 2500, 100, false }, { 10000, 1000, true },
};

/* The A23's frame, LEDs on every frame, the laser on the even ones. */
static strobe_train_t a23(void)
{
    strobe_train_t t = { .t0_us = 1000000, .period_ns = 33321484, .from_us = 0, .until_us = STROBE_NEVER };
    t.ch[0] = (strobe_channel_t){ .steps = 1, .width_us = { 2000 }, .every = 1 };
    t.ch[3] = (strobe_channel_t){ .steps = 1, .width_us = { 1500 }, .delay_us = 250, .every = 2 };
    return t;
}

/* Walked edge by edge, as the interrupt does, the train is the one asked for. */
static void walk(void)
{
    strobe_train_t t = a23();
    t.from_us = t.t0_us;
    t.until_us = t.t0_us + 60 * 1000000LL;
    int64_t at = 0, rise[STROBE_CHANNELS] = { 0 }, n[STROBE_CHANNELS] = { 0 };
    uint8_t was = 0;
    while ((at = strobe_next_edge(&t, at)) != STROBE_NEVER) {
        uint8_t is = strobe_level(&t, at);
        CHECK(is != was);
        for (int i = 0; i < STROBE_CHANNELS; i++) {
            uint8_t b = (uint8_t)(1u << i);
            if ((is & b) && !(was & b)) {
                int64_t frame = n[i] * t.ch[i].every;
                CHECK(at == t.t0_us + frame * t.period_ns / 1000 + t.ch[i].delay_us);
                rise[i] = at;
                n[i]++;
            } else if (!(is & b) && (was & b)) {
                CHECK(at - rise[i] == t.ch[i].width_us[0] || at == t.until_us);
            }
        }
        was = is;
    }
    CHECK(was == 0);
    /* 60 s of 33.321484 ms frames: 1800.6 */
    CHECK(n[0] == 1801 && n[3] == 901);
}

/* A short and a long flash in turn, and light from three sides one after the other with one from the front between: the lengths come
 * in the order asked for, a 0 stays dark, and the middle of every flash is the same time after its frame. */
static void cycle(void)
{
    strobe_train_t t = { .t0_us = 1000000, .period_ns = 33321484, .from_us = 1000000, .until_us = 1000000 + 60 * 1000000LL };
    static const uint32_t asked[STROBE_CHANNELS][6] = { { 300, 1200, 300, 1200, 300, 1200 }, { 0, 800, 0, 0, 0, 0 }, { 0, 0, 0, 401, 0, 0 }, { 2500, 2500, 2500, 2500, 2500, 2500 } };
    CHECK(strobe_parse_channel("300|1200,650", &t.ch[0]) && strobe_parse_channel("0|800|0|0|0|0,850", &t.ch[1]));
    CHECK(strobe_parse_channel("0|401|0,1050,2,1", &t.ch[2]) && strobe_parse_channel("2500", &t.ch[3]));
    CHECK(strobe_refuse(&t, LIMITS) == NULL);
    int64_t at = 0, rise[STROBE_CHANNELS] = { 0 };
    int n[STROBE_CHANNELS] = { 0 };
    uint8_t was = 0;
    while ((at = strobe_next_edge(&t, at)) != STROBE_NEVER) {
        uint8_t is = strobe_level(&t, at);
        for (int i = 0; i < STROBE_CHANNELS; i++) {
            if (is & ~was & (1u << i)) rise[i] = at;
            if (!(was & ~is & (1u << i)) || at == t.until_us) continue;
            int64_t middle2 = rise[i] + at, frame = (middle2 / 2 - 1250 - t.t0_us + 16000) * 1000 / t.period_ns; /* the middle, twice */
            CHECK(at - rise[i] == asked[i][frame % 6]);
            CHECK(llabs(middle2 - 2 * (t.t0_us + frame * t.period_ns / 1000 + 1250)) <= 1);
            n[i]++;
        }
        was = is;
    }
    CHECK(n[0] == 1801 && n[1] == 300 && n[2] == 300 && n[3] == 1801);
}

/* A laser flashed 15 times a second: a second pulse halfway, that is told from the first. */
static void keep_awake(void)
{
    strobe_train_t t = { .t0_us = 1000000, .period_ns = 66666667, .from_us = 1000000, .keep_from_us = 1000000, .until_us = 1000000 + 10 * 1000000LL };
    t.ch[0] = (strobe_channel_t){ .steps = 1, .width_us = { 300 }, .delay_us = 1100, .every = 1 };
    t.ch[3] = (strobe_channel_t){ .steps = 1, .width_us = { 2500 }, .every = 1, .keep_us = 500 };
    CHECK(strobe_refuse(&t, LIMITS) == NULL);
    int64_t at = 0, fell = 0, dark = 0;
    int lit = 0, kept = 0;
    uint8_t was = 0;
    while ((at = strobe_next_edge(&t, at)) != STROBE_NEVER) {
        uint8_t is = strobe_level(&t, at);
        if ((is & 8) && !(was & 8)) {
            if (fell && at - fell > dark) dark = at - fell;
            if (strobe_keeping(&t, at)) {
                CHECK(strobe_keeping(&t, at) == 8 && !(is & 1));
                kept++;
            } else {
                lit++;
            }
        }
        if (!(is & 8) && (was & 8)) fell = at;
        was = is;
    }
    CHECK(lit == 150 && kept == 150);
    CHECK(dark == (66667 - 2500 - 500 + 1) / 2);
    t.ch[0].keep_us = 100;
    CHECK(strobe_refuse(&t, LIMITS) != NULL);
    t.ch[0].keep_us = 0;
    t.ch[3].keep_us = STROBE_KEEP_MAX_US + 1;
    CHECK(strobe_refuse(&t, LIMITS) != NULL);
    t.ch[3].keep_us = 500;
    t.ch[3].every = 2;
    CHECK(strobe_refuse(&t, LIMITS) != NULL);
    t.ch[3].every = 1;
    t.period_ns = 7000000;
    CHECK(strobe_refuse(&t, LIMITS) != NULL);
}

/* Whether channel c is on at `at`, one frame after the other. */
static bool plainly(const strobe_train_t *t, const strobe_channel_t *c, int64_t at)
{
    if (at >= t->until_us) return false;
    if (c->steady) return at >= t->from_us;
    for (int64_t k = -400; k < 400; k++) { /* the k-th frame it fires on */
        int64_t n = k * c->every + c->phase;
        int64_t width = c->width_us[((k % c->steps) + c->steps) % c->steps];
        int64_t ns = n * t->period_ns, start = t->t0_us + (ns - ((ns % 1000) + 1000) % 1000) / 1000 + c->delay_us + (strobe_longest(c) - width) / 2;
        if (start >= t->from_us && at >= start && at < start + width) return true;
    }
    return false;
}

/* level() and next_edge() agree at every microsecond, whatever the train and wherever t0 lies. */
static void every_microsecond(void)
{
    srand(7);
    for (int k = 0; k < 300; k++) {
        strobe_train_t t = { .t0_us = rand() % 400000 - 200000, .period_ns = 5000000u + (uint32_t)rand() % 9000000u };
        t.from_us = rand() % 30000;
        t.keep_from_us = rand() % 30000;
        t.until_us = 30000 + rand() % 60000;
        for (int i = 0; i < STROBE_CHANNELS; i++) {
            uint16_t every = (uint16_t)(1 + rand() % 3);
            t.ch[i] = (strobe_channel_t){ .steps = (uint8_t)(i < 3 && k % 2 ? 1 + rand() % STROBE_STEPS : 1), .delay_us = (uint32_t)rand() % 9000,
                                          .every = every, .phase = (uint16_t)(rand() % every) };
            for (int j = 0; j < t.ch[i].steps; j++) t.ch[i].width_us[j] = j > 0 && rand() % 3 == 0 ? 0 : (uint32_t)rand() % 4000;
        }
        t.ch[2].steady = k % 5 == 0;
        if (k % 3 == 0) {
            t.ch[3].width_us[0] %= 1000;
            t.ch[3].every = 1;
            t.ch[3].phase = 0;
            t.ch[3].keep_us = 1 + (uint32_t)rand() % 500;
            if (t.ch[3].width_us[0] == 0) t.ch[3].keep_us = 0;
        }
        int64_t next = strobe_next_edge(&t, -1);
        uint8_t was = strobe_level(&t, -1);
        for (int64_t at = 0; at < 100000; at++) {
            uint8_t is = strobe_level(&t, at);
            CHECK((is != was) ? at == next : true);
            if (at % 37 == 0 || is != was) {
                for (int i = 0; i < 3; i++) CHECK(((is >> i) & 1) == plainly(&t, &t.ch[i], at));
            }
            if (at == next) next = strobe_next_edge(&t, at);
            CHECK(next > at);
            CHECK(is == 0 || (at >= (strobe_keeping(&t, at) == is ? t.keep_from_us : t.from_us) && at < t.until_us));
            was = is;
            if (failed > 10) return;
        }
        CHECK(was == 0 && next == STROBE_NEVER);
    }
}

/* A retuned train that starts half a frame after the last pulse flashes no frame twice. */
static void retune(void)
{
    strobe_train_t a = a23(), b = a;
    int64_t off = a.t0_us + 2000;
    b.t0_us += 1700; /* the pulse now falls later in the same frame */
    b.from_us = off + a.period_ns / 2000;
    CHECK(strobe_next_edge(&b, off) == b.t0_us + 33321);
    CHECK(strobe_level(&b, b.t0_us + 10) == 0);
}

/* A steady output of a train that would begin only after it is over: it changes at the end, not at that beginning. */
static void over_before_it_begins(void)
{
    strobe_train_t t = { .t0_us = 0, .period_ns = 33321484, .from_us = 9000, .until_us = 4000 };
    t.ch[3] = (strobe_channel_t){ .steady = true };
    CHECK(strobe_level(&t, 3000) == 0 && strobe_next_edge(&t, 3000) == 4000);
    CHECK(strobe_level(&t, 4000) == 0 && strobe_next_edge(&t, 4000) == STROBE_NEVER);
    t.from_us = 2000;
    CHECK(strobe_next_edge(&t, 1000) == 2000 && strobe_next_edge(&t, 2000) == 4000);
}

static void refusals(void)
{
    strobe_train_t t = a23();
    CHECK(strobe_refuse(&t, LIMITS) == NULL);
    t.ch[0].width_us[0] = 2501;
    CHECK(strobe_refuse(&t, LIMITS) != NULL);
    t = a23();
    t.period_ns = 19999999; /* 2 ms of it is over a tenth */
    CHECK(strobe_refuse(&t, LIMITS) != NULL);
    t.period_ns = 20000000;
    CHECK(strobe_refuse(&t, LIMITS) == NULL);
    /* a cycle: each of its pulses, and all of them together, over the time it takes */
    t = a23();
    CHECK(strobe_parse_channel("300|1500|0", &t.ch[0]) && strobe_refuse(&t, LIMITS) == NULL);
    CHECK(strobe_parse_channel("300|2501|0", &t.ch[0]) && strobe_refuse(&t, LIMITS) != NULL);
    CHECK(strobe_parse_channel("2500|1500", &t.ch[0]));
    t.period_ns = 20000000;
    CHECK(strobe_refuse(&t, LIMITS) == NULL);
    t.period_ns = 19999999;
    CHECK(strobe_refuse(&t, LIMITS) != NULL);
    t = a23();
    CHECK(strobe_parse_channel("40000|10", &t.ch[3]) && strobe_refuse(&t, LIMITS) != NULL);
    CHECK(strobe_parse_channel("2500|2000", &t.ch[3]) && strobe_refuse(&t, LIMITS) == NULL);
    t.ch[3].keep_us = 500;
    CHECK(strobe_refuse(&t, LIMITS) != NULL);
    t = a23();
    CHECK(strobe_parse_channel("0|0", &t.ch[0]) && strobe_parse_channel("0", &t.ch[3]) && strobe_refuse(&t, LIMITS) != NULL);
    t = a23();
    t.ch[1].steady = true;
    CHECK(strobe_refuse(&t, LIMITS) != NULL);
    t = a23();
    t.ch[3] = (strobe_channel_t){ .steady = true };
    CHECK(strobe_refuse(&t, LIMITS) == NULL && strobe_steady(&t) == 8);
    t = a23();
    t.period_ns = 0;
    CHECK(strobe_refuse(&t, LIMITS) != NULL);
    t = a23();
    t.ch[0].width_us[0] = t.ch[3].width_us[0] = 0;
    CHECK(strobe_refuse(&t, LIMITS) != NULL);
}

static void parsing(void)
{
    strobe_channel_t c;
    CHECK(strobe_parse_channel("2000", &c) && c.width_us[0] == 2000 && c.delay_us == 0 && c.every == 1 && c.phase == 0 && !c.steady);
    CHECK(strobe_parse_channel("1500,250,2,1", &c) && c.width_us[0] == 1500 && c.delay_us == 250 && c.every == 2 && c.phase == 1);
    CHECK(strobe_parse_channel("steady", &c) && c.steady);
    CHECK(strobe_parse_channel("300|1500", &c) && c.steps == 2 && c.width_us[0] == 300 && c.width_us[1] == 1500 && c.delay_us == 0 && c.every == 1);
    CHECK(strobe_parse_channel("1|2|3|4|5|6|7|0,250,2,1", &c) && c.steps == 8 && c.width_us[6] == 7 && c.width_us[7] == 0 && c.delay_us == 250 && c.phase == 1);
    CHECK(strobe_longest(&c) == 7);
    const char *bad[] = { "", "-1", "+5", " 5", "5,", "5,,2", "5,1,0", "5,1,2,2", "5,1,2,1,0", "5x", "99999999999999999999", "1000001",
                          "|5", "5|", "5||5", "5|,2", "5,1|2", "5|-1", "1|2|3|4|5|6|7|8|9", "5|1000001", "steady|5" };
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) CHECK(!strobe_parse_channel(bad[i], &c));
}

int main(void)
{
    walk();
    cycle();
    keep_awake();
    every_microsecond();
    retune();
    over_before_it_begins();
    refusals();
    parsing();
    puts(failed ? "FAILED" : "ok");
    return failed != 0;
}

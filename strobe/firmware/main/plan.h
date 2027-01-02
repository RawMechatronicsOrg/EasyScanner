/*
 * When each output is on: a train of pulses locked to a camera's frames.
 *
 * Plain C with no ESP-IDF in it, so that it is tested on the build machine
 * (host_tests/). Nothing here keeps state: what is on at a moment, and when
 * that next changes, follow from the train and the time alone. A late
 * interrupt therefore costs one late edge and never shifts the ones after it.
 *
 * Times are microseconds of esp_timer, the clock GET /clock answers in.
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define STROBE_CHANNELS 4
#define STROBE_NEVER    INT64_MAX
#define STROBE_KEEP_MAX_US 2000
#define STROBE_STEPS    8

typedef struct {
    bool     steady;    /* on for as long as the train runs */
    uint8_t  steps;     /* how many of width_us count */
    uint32_t width_us[STROBE_STEPS]; /* each frame it fires on takes the next one, and after the last the first again. 0: dark in that frame; all 0: the channel is not used */
    uint32_t delay_us;  /* from the frame's moment to the longest of its pulses; the middle of every shorter one is where that one's is */
    uint16_t every;     /* fires on the frames n with n % every == phase */
    uint16_t phase;
    uint32_t keep_us;   /* so long on once more half a frame after its pulse, to keep a laser's driver awake; 0: not. Only with every == 1 */
} strobe_channel_t;

typedef struct {
    int64_t  t0_us;     /* the moment of frame 0 */
    uint32_t period_ns; /* one frame; in ns, as 1 us a frame is 1 ms in 33 s */
    int64_t  from_us;   /* no pulse begins before this, … */
    int64_t  keep_from_us; /* … and none that only keeps a driver awake before this */
    int64_t  until_us;  /* everything is off from here on */
    strobe_channel_t ch[STROBE_CHANNELS];
} strobe_train_t;

/* What an output may be asked for: what its load survives. */
typedef struct {
    uint32_t max_width_us;
    uint16_t max_duty_permille;
    bool     steady_ok;
} strobe_limit_t;

/* The outputs on at t_us, bit i for channel i. */
uint8_t strobe_level(const strobe_train_t *t, int64_t t_us);

/* Of those, the ones on only to keep a driver awake: no light comes of it. */
uint8_t strobe_keeping(const strobe_train_t *t, int64_t t_us);

/* The first moment after t_us at which an output changes; STROBE_NEVER when none does. */
int64_t strobe_next_edge(const strobe_train_t *t, int64_t t_us);

/* The longest of a channel's pulses; 0 for one that is steady or not used. */
uint32_t strobe_longest(const strobe_channel_t *c);

/* The outputs of the channels that are steady, bit i for channel i. */
uint8_t strobe_steady(const strobe_train_t *t);

/* NULL when the train keeps within the limits, else why it does not. */
const char *strobe_refuse(const strobe_train_t *t, const strobe_limit_t limits[STROBE_CHANNELS]);

/* "steady", or "width[|width]…[,delay[,every[,phase]]]" (us, us, frames, frames), STROBE_STEPS widths at most. False when it is neither. */
bool strobe_parse_channel(const char *s, strobe_channel_t *out);

/*
 * The four outputs: three LEDs and the laser, switched by a hardware timer's
 * interrupt as the train in plan.h says.
 */
#pragma once

#include "plan.h"

typedef struct {
    strobe_train_t train;
    bool     running;
    uint32_t pulses[STROBE_CHANNELS]; /* since boot */
    uint32_t late_max_us;             /* the latest an edge has been, since boot */
} outputs_state_t;

extern const char *const OUTPUT_NAMES[STROBE_CHANNELS]; /* "a" .. "d" */
extern const strobe_limit_t OUTPUT_LIMITS[STROBE_CHANNELS];

/* Everything off, before anything else runs. */
void outputs_off_at_boot(void);

/* The timer and its interrupt, on the core this is called from. */
void outputs_start(void);

/*
 * Runs a train (checked with strobe_refuse) in place of the one running. A
 * pulse under way is finished first, and the new train's pulses begin half a
 * frame after it at the earliest, so no frame is lit twice. One due up to a
 * millisecond ago is on for what is left of it.
 */
void outputs_run(const strobe_train_t *train);

/* Everything off, now. */
void outputs_stop(void);

outputs_state_t outputs_state(void);

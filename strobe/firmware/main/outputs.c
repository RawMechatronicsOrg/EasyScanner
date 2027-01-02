#include "outputs.h"

#include "driver/gpio.h"
#include "driver/gptimer.h"
#include "esp_attr.h"
#include "esp_check.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "sdkconfig.h"
#include "soc/gpio_reg.h"
#include "soc/soc.h"

#if CONFIG_STROBE_BOARD_ORBITER_SIMPLE
#define PINS { 12, 2, 5, 17 }
#else
#define PINS { 25, 26, 27, 33 } /* none is a strapping pin: quiet at reset */
#endif

/* An alarm this near may be past by the time it is set. */
#define SOONEST_US 5
/* Edges this close to now are switched now. */
#define SLACK_US   2
/* A new train's first pulse may have been due this long ago. */
#define BACK_US    1000
/* An interrupt may lengthen a pulse by this without the rest after it costing the next one. */
#define LATE_US    200

const char *const OUTPUT_NAMES[STROBE_CHANNELS] = { "a", "b", "c", "d" };

#define LED_LIMIT { CONFIG_STROBE_LED_MAX_US, CONFIG_STROBE_LED_MAX_DUTY_PERMILLE, false }
/* read in the interrupt */
const DRAM_ATTR strobe_limit_t OUTPUT_LIMITS[STROBE_CHANNELS] = {
    LED_LIMIT, LED_LIMIT, LED_LIMIT,
    { 1000000, 1000, true }, /* the laser module is made to stay on */
};

static const DRAM_ATTR int s_pins[STROBE_CHANNELS] = PINS;
static portMUX_TYPE        s_lk = portMUX_INITIALIZER_UNLOCKED;
static gptimer_handle_t    s_timer;
static outputs_state_t     s;         /* under s_lk, as all below */
static strobe_train_t      s_pending;
static bool                s_has_pending;
static uint8_t             s_on;      /* what the pins are at */
static int64_t             s_due;     /* the edge the alarm is set for */
static int64_t             s_dark;    /* when the last pulse that gives light ended */
static uint8_t             s_keeping; /* the pins that are on only to keep a driver awake */
static int64_t             s_rose[STROBE_CHANNELS];
static int64_t             s_rested[STROBE_CHANNELS]; /* when a new train may light it again */

void outputs_off_at_boot(void)
{
    uint64_t mask = 0;
    for (int i = 0; i < STROBE_CHANNELS; i++) {
        gpio_set_level(s_pins[i], 0);
        mask |= 1ULL << s_pins[i];
    }
#if CONFIG_STROBE_BOARD_ORBITER_SIMPLE
    /* The carrier's steppers off (ENABLE is active low) and its camera remote open. */
    gpio_set_level(27, 1);
    gpio_set_level(32, 0);
    gpio_set_level(33, 0);
    mask |= 1ULL << 27 | 1ULL << 32 | 1ULL << 33;
#endif
    const gpio_config_t io = { .pin_bit_mask = mask, .mode = GPIO_MODE_OUTPUT };
    ESP_ERROR_CHECK(gpio_config(&io));
}

/*
 * A crash restarts the ESP32 without resetting its pins: what was on would
 * stay on through the crash's report, the bootloader and the start, up to a
 * second. The linker puts this in front of the handler (CMakeLists.txt).
 */
void __real_esp_panic_handler(void *info);
IRAM_ATTR void __wrap_esp_panic_handler(void *info)
{
    for (int i = 0; i < STROBE_CHANNELS; i++) {
        int p = s_pins[i];
        if (p < 32) REG_WRITE(GPIO_OUT_W1TC_REG, 1u << p);
        else REG_WRITE(GPIO_OUT1_W1TC_REG, 1u << (p - 32));
    }
    __real_esp_panic_handler(info);
}

static IRAM_ATTR void pins(uint8_t on, int64_t now)
{
    uint8_t changed = on ^ s_on;
    for (int i = 0; i < STROBE_CHANNELS; i++) {
        if (!(changed & (1u << i))) continue;
        gpio_set_level(s_pins[i], (on >> i) & 1);
        if (on & (1u << i)) {
            s.pulses[i]++;
            s_rose[i] = now;
        } else {
            /* within one train strobe_refuse sees to the share of the time; from one to the next, this: a pulse that came before the
             * rest after the one before it was over adds to that */
            int64_t from = s_rested[i] > s_rose[i] ? s_rested[i] : s_rose[i];
            s_rested[i] = from + (now - s_rose[i]) * 1000 / OUTPUT_LIMITS[i].max_duty_permille - LATE_US;
        }
    }
    s_on = on;
}

static IRAM_ATTR void begin(const strobe_train_t *t, int64_t now)
{
    int64_t earliest = s_dark + t->period_ns / 2000;
    for (int i = 0; i < STROBE_CHANNELS; i++) {
        if (OUTPUT_LIMITS[i].max_duty_permille < 1000 && s_rested[i] > earliest) earliest = s_rested[i];
    }
    s.train = *t;
    if (s.train.from_us < now) s.train.from_us = now;
    /* asked for again just before that pulse was due, the laser's driver still gets it, or it would sleep through the next flash */
    s.train.keep_from_us = s.train.from_us;
    /* the new train may have the pulse due just now a little earlier than the old one, and then before now: it is on for what is
     * left of it, not lost */
    s.train.from_us -= BACK_US;
    if (s.train.from_us < earliest) s.train.from_us = earliest;
    s.running = true;
    s_has_pending = false;
}

/* Puts the pins where they belong now and sets the alarm for the next edge. */
static IRAM_ATTR void step(void)
{
    int64_t now = esp_timer_get_time();
    uint8_t steady = s.running ? strobe_steady(&s.train) : 0;
    uint8_t was = s_on, on = s.running ? strobe_level(&s.train, now + SLACK_US) : 0;
    /* a pulse without light costs the flash after it nothing: a new train need not wait half a frame from it */
    if ((was & ~steady & ~s_keeping) && !(on & ~steady)) s_dark = now;
    /* what ends now is off before a new train begins, which has to know how long that output rests */
    pins(was & on, now);
    if (s_has_pending && !(on & ~steady)) {
        begin(&s_pending, now);
        /* a steady output stays on from one train to the next, unless that one is over already: no edge would switch it off */
        uint8_t kept = now + SLACK_US < s.train.until_us ? on & strobe_steady(&s.train) : 0;
        on = strobe_level(&s.train, now + SLACK_US) | kept;
    }
    pins(on, now);
    s_keeping = s.running ? strobe_keeping(&s.train, now + SLACK_US) : 0;
    int64_t next = s.running ? strobe_next_edge(&s.train, now + SLACK_US) : STROBE_NEVER;
    if (next == STROBE_NEVER) {
        pins(0, now); /* nothing would switch it off later */
        s.running = false;
        s_due = STROBE_NEVER;
        gptimer_set_alarm_action(s_timer, NULL);
        return;
    }
    s_due = next;
    uint64_t count;
    gptimer_get_raw_count(s_timer, &count);
    int64_t in = next - esp_timer_get_time();
    const gptimer_alarm_config_t alarm = { .alarm_count = count + (uint64_t)(in > SOONEST_US ? in : SOONEST_US) };
    gptimer_set_alarm_action(s_timer, &alarm);
}

static IRAM_ATTR bool on_alarm(gptimer_handle_t timer, const gptimer_alarm_event_data_t *e, void *arg)
{
    (void)timer;
    (void)e;
    (void)arg;
    portENTER_CRITICAL_ISR(&s_lk);
    if (s_due != STROBE_NEVER) {
        int64_t late = esp_timer_get_time() - s_due;
        if (late > (int64_t)s.late_max_us) s.late_max_us = (uint32_t)late;
        step();
    }
    portEXIT_CRITICAL_ISR(&s_lk);
    return false;
}

void outputs_start(void)
{
    s_due = STROBE_NEVER;
    const gptimer_config_t cfg = {
        .clk_src = GPTIMER_CLK_SRC_DEFAULT,
        .direction = GPTIMER_COUNT_UP,
        .resolution_hz = 1000000,
        .intr_priority = 3,
    };
    ESP_ERROR_CHECK(gptimer_new_timer(&cfg, &s_timer));
    const gptimer_event_callbacks_t cbs = { .on_alarm = on_alarm };
    ESP_ERROR_CHECK(gptimer_register_event_callbacks(s_timer, &cbs, NULL));
    ESP_ERROR_CHECK(gptimer_enable(s_timer));
    ESP_ERROR_CHECK(gptimer_start(s_timer));
}

void outputs_run(const strobe_train_t *train)
{
    portENTER_CRITICAL(&s_lk);
    s_pending = *train;
    s_has_pending = true;
    step();
    portEXIT_CRITICAL(&s_lk);
}

void outputs_stop(void)
{
    portENTER_CRITICAL(&s_lk);
    s.running = false;
    s_has_pending = false;
    if (s_on) s_dark = esp_timer_get_time();
    step();
    portEXIT_CRITICAL(&s_lk);
}

outputs_state_t outputs_state(void)
{
    portENTER_CRITICAL(&s_lk);
    outputs_state_t now = s;
    portEXIT_CRITICAL(&s_lk);
    return now;
}

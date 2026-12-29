/* What outputs.c uses of ESP-IDF, on a clock the test turns. */
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define IRAM_ATTR
#define DRAM_ATTR
#define ESP_ERROR_CHECK(x) ((void)(x))
#define CONFIG_STROBE_LED_MAX_US 2500
#define CONFIG_STROBE_LED_MAX_DUTY_PERMILLE 100

typedef int portMUX_TYPE;
#define portMUX_INITIALIZER_UNLOCKED 0
#define portENTER_CRITICAL(l) ((void)(l))
#define portEXIT_CRITICAL(l) ((void)(l))
#define portENTER_CRITICAL_ISR(l) ((void)(l))
#define portEXIT_CRITICAL_ISR(l) ((void)(l))

int64_t esp_timer_get_time(void);

#define GPIO_OUT_W1TC_REG 0
#define GPIO_OUT1_W1TC_REG 1
void fake_reg_write(int reg, uint32_t v);
#define REG_WRITE(r, v) fake_reg_write(r, v)
void __wrap_esp_panic_handler(void *info);

enum { GPIO_MODE_OUTPUT };
typedef struct { uint64_t pin_bit_mask; int mode; } gpio_config_t;
int gpio_config(const gpio_config_t *c);
int gpio_set_level(int pin, uint32_t level);

enum { GPTIMER_CLK_SRC_DEFAULT, GPTIMER_COUNT_UP };
typedef struct gptimer *gptimer_handle_t;
typedef struct { int clk_src, direction; uint32_t resolution_hz; int intr_priority; } gptimer_config_t;
typedef struct { uint64_t alarm_count; } gptimer_alarm_config_t;
typedef struct { uint64_t count_value; } gptimer_alarm_event_data_t;
typedef struct { bool (*on_alarm)(gptimer_handle_t, const gptimer_alarm_event_data_t *, void *); } gptimer_event_callbacks_t;
int gptimer_new_timer(const gptimer_config_t *c, gptimer_handle_t *t);
int gptimer_register_event_callbacks(gptimer_handle_t t, const gptimer_event_callbacks_t *c, void *arg);
int gptimer_enable(gptimer_handle_t t);
int gptimer_start(gptimer_handle_t t);
int gptimer_get_raw_count(gptimer_handle_t t, uint64_t *v);
int gptimer_set_alarm_action(gptimer_handle_t t, const gptimer_alarm_config_t *a);

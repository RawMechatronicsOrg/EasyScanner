#pragma once

#include <stdbool.h>
#include <stdint.h>

/* Joins the network of menuconfig and keeps rejoining it. */
void wifi_start(void);

/* Waits until the board has had an address, at most this long. */
bool wifi_wait(uint32_t ms);

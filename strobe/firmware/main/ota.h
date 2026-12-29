#pragma once

#include "esp_http_server.h"

/*
 * Writes the request's body, an app image of `project`, into the other slot
 * and makes it the one to start next. All outputs go off first. Returns NULL,
 * or why the board stays with the image it runs.
 */
const char *ota_receive(httpd_req_t *r, const char *project);

/* The running image: "valid", "pending" (goes back at the next reset), ... */
const char *ota_image_state(void);

/*
 * Keeps an image that came over Wi-Fi once it is on the network, where the
 * next one can reach it. Goes back to the one before if that takes too long.
 * Call with the HTTP server up; blocks until it is settled.
 */
void ota_confirm(void);

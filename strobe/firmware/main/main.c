/*
 * EasyScanner's strobe: LEDs and a line laser flashed in step with a phone's
 * camera. See ../../README.md for the circuit and the HTTP routes.
 */
#include "http.h"
#include "ota.h"
#include "outputs.h"
#include "wifi.h"

#include "esp_check.h"
#include "esp_netif.h"
#include "nvs_flash.h"

void app_main(void)
{
    outputs_off_at_boot();
    outputs_start();
    esp_err_t e = nvs_flash_init();
    if (e == ESP_ERR_NVS_NO_FREE_PAGES || e == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        /* nothing of ours is in there, only the radio's calibration */
        ESP_ERROR_CHECK(nvs_flash_erase());
        e = nvs_flash_init();
    }
    ESP_ERROR_CHECK(e);
    ESP_ERROR_CHECK(esp_netif_init());
    wifi_start();
    http_start();
    ota_confirm();
}

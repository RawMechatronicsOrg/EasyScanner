idf_component_register(
    SRCS "main.c" "outputs.c" "plan.c" "http.c" "ota.c" "wifi.c"
    INCLUDE_DIRS "."
    LDFRAGMENTS "linker.lf"
    EMBED_TXTFILES "index.html"
    PRIV_REQUIRES app_update bootloader_support esp_app_format esp_driver_gpio esp_driver_gptimer esp_http_server esp_netif esp_timer esp_wifi lwip nvs_flash
)

# outputs.c: the outputs go off before a crash is reported
target_link_libraries(${COMPONENT_LIB} INTERFACE "-Wl,--wrap=esp_panic_handler")

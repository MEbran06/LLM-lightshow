idf_component_register(
    SRCS "main.c"
    INCLUDE_DIRS "."
    REQUIRES esp-dsp esp_driver_i2s esp_driver_sdspi sdmmc fatfs
    PRIV_REQUIRES esp_ringbuf esp_driver_uart
)
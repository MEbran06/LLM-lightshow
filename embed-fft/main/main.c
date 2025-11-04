#include <stdio.h>
#include <string.h>
#include <math.h>
#include "esp_system.h"
#include "esp_log.h"
#include "driver/i2s_std.h"
#include "driver/sdspi_host.h"
#include "driver/spi_common.h"
#include "esp_vfs_fat.h"
#include "ff.h"
#include <inttypes.h>
#include "sdmmc_cmd.h"
#include "esp_dsp.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "freertos/ringbuf.h"
#include "driver/uart.h"


static const char *TAG = "AUDIO_PLAYER";
static const gpio_num_t led_pin = GPIO_NUM_4;

// WAV format constants
#define SAMPLE_RATE 44100
#define BITS_PER_SAMPLE 16
#define CHANNELS        2

// SPI Pins defined previously
#define PIN_NUM_MISO  13
#define PIN_NUM_MOSI  11
#define PIN_NUM_CLK   12
#define PIN_NUM_CS    10

// I2S Pins defined previously
#define I2S_BCK_PIN   8
#define I2S_WS_PIN    7
#define I2S_DATA_PIN  9

// TX UART port and pin
#define UART_PORT UART_NUM_1
#define UART_TX_PIN 43

// WAV header struct (44 bytes)
typedef struct {
    char riff[4];
    uint32_t chunk_size;
    char wave[4];
    char fmt[4];
    uint32_t subchunk1_size;
    uint16_t audio_format;
    uint16_t num_channels;
    uint32_t sample_rate;
    uint32_t byte_rate;
    uint16_t block_align;
    uint16_t bits_per_sample;
    char data_header[4];
    uint32_t data_size;
} wav_header_t;

#define N_SAMPLES 2048
#define N_FFT_BINS N_SAMPLES/2
#define HOP N_SAMPLES/2
#define N_BINS 8
// how many copies we buffer in ringbuffers (in bytes)
#define RB_FRAMES 16

static RingbufHandle_t rb_play = NULL;
static RingbufHandle_t rb_fft  = NULL;

static wav_header_t wav_hdr;

// Time-domain working buffers (float)
static float x1[N_SAMPLES] __attribute__((aligned(16)));   // left/mono
static float x2[N_SAMPLES] __attribute__((aligned(16)));   // right or copy of mono

// Hann window, complex work buffer
static float wind[N_SAMPLES] __attribute__((aligned(16)));
static float y_cf[N_SAMPLES * 2] __attribute__((aligned(16)));   // interleaved complex

// After split aliases
static float *y1_cf = &y_cf[0];
static float *y2_cf = &y_cf[N_SAMPLES];

// Magnitude (linear 0..1 here)
static float mag1[N_SAMPLES/2];
static float mag2[N_SAMPLES/2];

// Combines the L and R amplitudes from the stereo sound
static float mono[N_FFT_BINS];
// Condenses the N_FFT_BINS number of freq bins into 8 
static float bins8[8];

// -------------------- Utilities --------------------
static inline bool fread_exact(void *dst, size_t n, FILE *f) {
    return fread(dst, 1, n, f) == n;
}
static inline uint32_t rd_u32le(FILE *f) {
    uint8_t b[4]; if (!fread_exact(b,4,f)) return 0;
    return (uint32_t)b[0] | ((uint32_t)b[1]<<8) | ((uint32_t)b[2]<<16) | ((uint32_t)b[3]<<24);
}
static inline uint16_t rd_u16le(FILE *f) {
    uint8_t b[2]; if (!fread_exact(b,2,f)) return 0;
    return (uint16_t)b[0] | ((uint16_t)b[1]<<8);
}

static void slide_and_append(float *dst, int N, int H, const float *src_new, int count) {
    if (H > N) return;
    memmove(dst, dst + H, sizeof(float) * (N - H));
    memcpy(dst + (N - H), src_new, sizeof(float) * count);
    if (count < H) {
        memset(dst + (N - H) + count, 0, sizeof(float) * (H - count));
    }
}

// frequency band edges computed using np.geomspace(20,16000,8).round(0)
static const uint16_t band_edges_log[9] = {20, 46, 106, 245, 566, 1305, 3008, 6938, 16000};
void condense_mono_bins_log(void) {
    int sr = wav_hdr.sample_rate;
    for(size_t b = 0; b < N_BINS; b++) {
        int start = (int)(band_edges_log[b] * N_SAMPLES / (2.0f * sr));
        int end = (int)(band_edges_log[b+1] * N_SAMPLES / (2.0f * sr));
        if(end <= start) end = start+1;

        float sum = 0.0f;
        for(size_t i = start; i < end; i++) 
            sum += mono[i];
        bins8[b] = sum / (end - start); 
    }
}

static void process_fft_frame(void) {
    for (int i = 0; i < N_SAMPLES; i++) {
        float w = wind[i];
        y_cf[2*i + 0] = x1[i] * w;  // real = left
        y_cf[2*i + 1] = x2[i] * w;  // imag = right
    }

    dsps_fft2r_fc32(y_cf, N_SAMPLES);
    dsps_bit_rev_fc32(y_cf, N_SAMPLES);
    dsps_cplx2reC_fc32(y_cf, N_SAMPLES); // y1_cf & y2_cf now interleaved complex spectra

    // Convert to linear magnitudes and normalize 0..1 (per frame)
    float max_v = 1e-12f;
    for (int k = 0; k < N_FFT_BINS; k++) {
        float r1 = y1_cf[2*k+0], i1 = y1_cf[2*k+1];
        float r2 = y2_cf[2*k+0], i2 = y2_cf[2*k+1];
        float a1 = hypotf(r1, i1);
        float a2 = hypotf(r2, i2);
        mag1[k] = a1;
        mag2[k] = a2;
        if (a1 > max_v) max_v = a1;
        if (a2 > max_v) max_v = a2;
    }
    float inv = 1.0f / max_v;
    for (int k = 0; k < N_FFT_BINS; k++) {
        mono[k] = (mag1[k] + mag2[k])/2 * inv;
    }
    condense_mono_bins_log();
}

static void init_uart_tx(void) {
    const uart_config_t uart_config = {
        .baud_rate = 115200,
        .data_bits = UART_DATA_8_BITS,
        .parity    = UART_PARITY_DISABLE,
        .stop_bits = UART_STOP_BITS_1,
        .flow_ctrl = UART_HW_FLOWCTRL_DISABLE,
    };
    uart_driver_install(UART_PORT, 1024, 0, 0, NULL, 0);
    uart_param_config(UART_PORT, &uart_config);
    uart_set_pin(UART_PORT, UART_TX_PIN, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE);
}

static i2s_chan_handle_t tx_chan;

static void init_i2s(void) {
    i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_AUTO, I2S_ROLE_MASTER);
    ESP_ERROR_CHECK(i2s_new_channel(&chan_cfg, &tx_chan, NULL));

    i2s_std_config_t std_cfg = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(wav_hdr.sample_rate),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(
                        I2S_DATA_BIT_WIDTH_16BIT,
                        I2S_SLOT_MODE_STEREO),
        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED,
            .bclk = I2S_BCK_PIN,
            .ws = I2S_WS_PIN,
            .dout = I2S_DATA_PIN,
            .din = I2S_GPIO_UNUSED
        }
    };

    ESP_ERROR_CHECK(i2s_channel_init_std_mode(tx_chan, &std_cfg));
    ESP_ERROR_CHECK(i2s_channel_enable(tx_chan));
}

static void init_sdcard(void) {
    ESP_LOGI(TAG, "Initializing SD card (SPI mode)");

    // Install ISR service if not installed yet
    esp_err_t ret = gpio_install_isr_service(0);
    if (ret != ESP_OK && ret != ESP_ERR_INVALID_STATE) {
        ESP_LOGE(TAG, "GPIO ISR install failed: %s", esp_err_to_name(ret));
    }

    sdmmc_host_t host = SDSPI_HOST_DEFAULT();
    host.slot = SPI2_HOST;

    spi_bus_config_t bus_cfg = {
        .mosi_io_num = PIN_NUM_MOSI,
        .miso_io_num = PIN_NUM_MISO,
        .sclk_io_num = PIN_NUM_CLK,
        .quadwp_io_num = -1,
        .quadhd_io_num = -1,
        .max_transfer_sz = 4000
    };

    ESP_LOGI(TAG, "Initializing SPI bus");
    ESP_ERROR_CHECK(spi_bus_initialize(SPI2_HOST, &bus_cfg, SDSPI_DEFAULT_DMA));

    sdspi_device_config_t slot_cfg = {
        .host_id = SPI2_HOST,
        .gpio_cs = PIN_NUM_CS,
        .gpio_cd = SDSPI_SLOT_NO_CD,
        .gpio_wp = SDSPI_SLOT_NO_WP,
    };

    esp_vfs_fat_sdmmc_mount_config_t mount_cfg = {
        .format_if_mount_failed = false,
        .max_files = 4,
    };

    sdmmc_card_t *card;
    ESP_LOGI(TAG, "Mounting filesystem");
    ESP_ERROR_CHECK(esp_vfs_fat_sdspi_mount("/sdcard", &host, &slot_cfg, &mount_cfg, &card));

    ESP_LOGI(TAG, "SD card mounted successfully");
    sdmmc_card_print_info(stdout, card);
}

static float tmpL[HOP] __attribute__((aligned(16)));  // If you prefer direct-tail fill, you can delete these.
static float tmpR[HOP] __attribute__((aligned(16)));

void print_raw_frames() {
    printf("Raw frequency bins: %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f",
    bins8[0], bins8[1], bins8[2], bins8[3], bins8[4], bins8[5], bins8[6], bins8[7]);
    printf("\n");
}

void print_bar_frames() {
    for(size_t b = 0; b < N_BINS; b++) {
        int len = (int)(bins8[b]*10);
        for(int i = 0; i<12; i++) {
            printf("%c", (len >= 0) ? '=' : ' ');
            len--;
        }
        printf("\n");
    }
    printf("\n");
}

void print_text_frames() {
    for(size_t b = 0; b < N_BINS; b++) {
        printf("%s ", (bins8[b] > 0.05) ? "HIGH" : "LOW");
    }
    printf("\n");
}

void print_uart_frames(void) {
    char buf[128];
    int len = 0;

    // Start frame
    len += snprintf(&buf[len], sizeof(buf) - len, "<FRAME> ");

    // Write all bins as HIGH/LOW
    for (size_t b = 0; b < N_BINS; b++) {
        len += snprintf(&buf[len], sizeof(buf) - len, "%s ",
                        (bins8[b] > 0.05f) ? "HIGH" : "LOW");
        if (len >= sizeof(buf)) break;  // prevent overflow
    }

    // End frame with <SEP> + newline
    len += snprintf(&buf[len], sizeof(buf) - len, "<SEP>\n");
    if (len >= sizeof(buf)) len = sizeof(buf) - 1;

    buf[len] = '\0'; // ensure null-terminated in memory

    // Write to UART
    uart_write_bytes(UART_PORT, buf, len);
}



// Reader task: reads HOP frames from file and sends to two ringbuffers.
static void wav_reader_task(void *pvParameters) {
    FILE *f = (FILE *)pvParameters;
    if (!f) {
        ESP_LOGE(TAG, "wav_reader_task: file is NULL");
        vTaskDelete(NULL);
    }

    const uint32_t bytes_per_frame = wav_hdr.num_channels * (wav_hdr.bits_per_sample / 8);
    const size_t chunk_bytes = HOP * bytes_per_frame;

    // allocate DMA-capable buffer for read
    uint8_t *pcm_buf = heap_caps_malloc(chunk_bytes, MALLOC_CAP_DMA);
    if (!pcm_buf) {
        ESP_LOGE(TAG, "wav_reader_task: failed to alloc pcm_buf");
        vTaskDelete(NULL);
    }

    size_t bytes_read;
    unsigned int frame_count = 0;

    while ((bytes_read = fread(pcm_buf, 1, chunk_bytes, f)) > 0) {
        frame_count++;

        // send to playback ringbuffer (copy). block if rb full
        if (xRingbufferSend(rb_play, pcm_buf, bytes_read, pdMS_TO_TICKS(50)) != pdTRUE) {
            // playback ring buffer full; prefer dropping older data than blocking forever
            ESP_LOGW(TAG, "rb_play full; dropping frame %u", frame_count);
        }

        // send to fft ringbuffer
        if (xRingbufferSend(rb_fft, pcm_buf, bytes_read, pdMS_TO_TICKS(50)) != pdTRUE) {
            ESP_LOGW(TAG, "rb_fft full; dropping frame %u", frame_count);
        }

        // small yield to let consumer run (tight loop otherwise)
        taskYIELD();
    }

    heap_caps_free(pcm_buf);
    ESP_LOGI(TAG, "wav_reader_task: EOF, frames=%u", frame_count);

    // notify consumer tasks - send zero-length item or simply delete tasks later.
    vTaskDelete(NULL);
}

// Decoder task: reads raw PCM chunks from rb_play and writes them to I2S
static void decoder_task(void *pvParameters) {
    size_t item_size;
    uint8_t *item;
    esp_err_t ret;
    size_t bytes_written;

    while (1) {
        item = (uint8_t *)xRingbufferReceive(rb_play, &item_size, portMAX_DELAY);
        if (!item) continue;

        // Write to I2S channel - tx_chan is your i2s_chan_handle_t
        // Note: i2s_channel_write expects pointer to buffer and size
        ret = i2s_channel_write(tx_chan, item, item_size, &bytes_written, portMAX_DELAY);
        if (ret != ESP_OK) {
            ESP_LOGW(TAG, "i2s write err=%s wrote=%u/%u", esp_err_to_name(ret), (unsigned)bytes_written, (unsigned)item_size);
        }

        // return item to ringbuffer
        vRingbufferReturnItem(rb_play, (void *)item);
    }
}

// FFT task: reads raw PCM chunks from rb_fft, converts to float, slides into x1/x2 and processes.
static void fft_task(void *pvParameters) {
    size_t item_size;
    uint8_t *item;
    const uint32_t bytes_per_frame = wav_hdr.num_channels * (wav_hdr.bits_per_sample/8);

    // temporary buffer for conversion (HOP samples)
    // tmpL/tmpR already exist in your file
    while (1) {
        item = (uint8_t *)xRingbufferReceive(rb_fft, &item_size, portMAX_DELAY);
        if (!item) continue;

        // item_size should be <= chunk_bytes (HOP * bytes_per_frame)
        const int samples_read = item_size / bytes_per_frame;
        // convert 16-bit PCM to float in tmpL/tmpR
        const int16_t *p16 = (const int16_t *)item;
        for (int i = 0; i < HOP; i++) {
            if (i < samples_read) {
                int16_t l = p16[i * wav_hdr.num_channels + 0];
                int16_t r = (wav_hdr.num_channels == 2) ? p16[i * wav_hdr.num_channels + 1] : l;
                tmpL[i] = (float)l / 32768.0f;
                tmpR[i] = (float)r / 32768.0f;
            } else {
                tmpL[i] = 0.0f;
                tmpR[i] = 0.0f;
            }
        }

        // slide into fft window and process
        slide_and_append(x1, N_SAMPLES, HOP, tmpL, HOP);
        slide_and_append(x2, N_SAMPLES, HOP, tmpR, HOP);

        process_fft_frame();

        // do what you do with bins8 (print, send over UART, wifi, etc)
        // Example: print a small status
        print_uart_frames();

        // return item
        vRingbufferReturnItem(rb_fft, (void *)item);
    }
}


void app_main(void) {
    //vTaskDelay(pdMS_TO_TICKS(3000));
    //ESP_LOGI(TAG, "Starting SD card bring-up test");
    init_uart_tx();
    ESP_LOGI(TAG, "UART TX initialized");
    init_sdcard();

    FILE *wav_f = fopen("/sdcard/001.wav", "rb");
    if (!wav_f) {
        ESP_LOGE(TAG, "File not found");
        return;
    }
    fread(&wav_hdr, sizeof(wav_hdr), 1, wav_f);

    init_i2s();

    gpio_reset_pin(led_pin);
    gpio_set_direction(led_pin, GPIO_MODE_OUTPUT);
    gpio_set_level(led_pin, 1);

    // compute chunk_bytes (same as tasks expect)
    const uint32_t bytes_per_frame = wav_hdr.num_channels * (wav_hdr.bits_per_sample / 8);
    const size_t chunk_bytes = HOP * bytes_per_frame;

    // Create ringbuffers large enough for several frames:
    rb_play = xRingbufferCreate(chunk_bytes * RB_FRAMES, RINGBUF_TYPE_BYTEBUF);
    rb_fft  = xRingbufferCreate(chunk_bytes * RB_FRAMES, RINGBUF_TYPE_BYTEBUF);
    if (!rb_play || !rb_fft) {
        ESP_LOGE(TAG, "Failed to create ringbuffers");
        if (rb_play) vRingbufferDelete(rb_play);
        if (rb_fft)  vRingbufferDelete(rb_fft);
        fclose(wav_f);
        return;
    }

    // initialize FFT library here (once)
    if (dsps_fft2r_init_fc32(NULL, CONFIG_DSP_MAX_FFT_SIZE) != ESP_OK) {
        ESP_LOGE(TAG, "FFT init failed");
        // proceed? you may choose to abort
    }
    dsps_wind_hann_f32(wind, N_SAMPLES);

    // Create tasks
    // Reader: core 0, medium priority
    xTaskCreatePinnedToCore(wav_reader_task, "wav_reader", 4096, wav_f, 1, NULL, 0);
    // Decoder: core 1, higher priority to avoid underrun
    xTaskCreatePinnedToCore(decoder_task, "decoder", 4096, NULL, 1, NULL, 1);

    // FFT: core 0, lower priority
    xTaskCreatePinnedToCore(fft_task, "fft", 8192, NULL, 1, NULL, 1);

    // Do not call play_wav_file() any more
}

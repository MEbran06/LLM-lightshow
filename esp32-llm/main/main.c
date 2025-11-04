#include <stdio.h>
#include <inttypes.h>
#include "esp_spiffs.h"
#include "sdkconfig.h"
#include "esp_err.h"
#include "esp_log.h"
#include <time.h>
#include "llm.h"
#include <driver/i2c.h>
#include <string.h>
#include "llama.h"
#include "driver/gpio.h"
#include <dirent.h>
#include <sys/stat.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "driver/uart.h"
#include "freertos/queue.h"

#define UART_PORT UART_NUM_1
#define UART_RX_PIN 44

#define SER_PIN     GPIO_NUM_13   // Data
#define SRCLK_PIN   GPIO_NUM_12   // Shift clock
#define RCLK_PIN    GPIO_NUM_11   // Latch clock

static const char *TAG = "MAIN";
static const gpio_num_t led_pin = GPIO_NUM_4;

#define UART_BUF_SIZE 512
static char uart_accum[UART_BUF_SIZE];
static int uart_accum_len = 0;

static void init_uart_rx(void) {
    const uart_config_t uart_config = {
        .baud_rate = 115200,
        .data_bits = UART_DATA_8_BITS,
        .parity    = UART_PARITY_DISABLE,
        .stop_bits = UART_STOP_BITS_1,
        .flow_ctrl = UART_HW_FLOWCTRL_DISABLE,
    };
    uart_driver_install(UART_PORT, 2048, 0, 0, NULL, 0);
    uart_param_config(UART_PORT, &uart_config);
    uart_set_pin(UART_PORT, UART_PIN_NO_CHANGE, UART_RX_PIN, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE);
}

QueueHandle_t prompt_queue = NULL;

void uart_receive_task(void *arg) {
    uint8_t data[128];

    while (1) {
        int len = uart_read_bytes(UART_PORT, data, sizeof(data), pdMS_TO_TICKS(50));
        if (len <= 0) continue;

        // Accumulate bytes safely
        if (uart_accum_len + len >= UART_BUF_SIZE) uart_accum_len = 0;
        memcpy(uart_accum + uart_accum_len, data, len);
        uart_accum_len += len;
        uart_accum[uart_accum_len] = '\0'; // always terminate

        // Parse all complete <FRAME> ... <SEP> frames
        while (1) {
            char *frame_start = strstr(uart_accum, "<FRAME>");
            char *frame_sep   = strstr(uart_accum, "<SEP>");
            if (!frame_start || !frame_sep || frame_sep < frame_start) break;

            int frame_len = (frame_sep + strlen("<SEP>")) - frame_start;
            if (frame_len >= 127) frame_len = 126;

            char prompt[128];
            memcpy(prompt, frame_start, frame_len);
            prompt[frame_len] = '\0';

            // Remove newline if present
            char *nl = strchr(prompt, '\n');
            if (nl) *nl = '\0';

            // Add a trailing space so model sees training-style prompt
            // after stripping '\n'
            int lp = strlen(prompt);
            if (lp < (int)sizeof(prompt) - 2) { prompt[lp] = ' '; prompt[lp+1] = '\0'; }


            ESP_LOGI("UART", "Received prompt: %s", prompt);

            // Shift leftover data down
            int consumed = (int)((frame_sep + strlen("<SEP>")) - uart_accum);
            int remaining = uart_accum_len - consumed;
            memmove(uart_accum, uart_accum + consumed, remaining);
            uart_accum_len = remaining;
            uart_accum[uart_accum_len] = '\0';

            // Send full buffer by value — queue must store full 128 bytes
            if (xQueueOverwrite(prompt_queue, &prompt) != pdPASS) {
                ESP_LOGW("UART", "Queue overwrite failed");
            }
        }
    }
}

/**
 * @brief intializes SPIFFS storage
 * 
 */
int init_storage(void)
{

    ESP_LOGI(TAG, "Initializing SPIFFS");

    esp_vfs_spiffs_conf_t conf = {
        .base_path = "/data",
        .partition_label = NULL,
        .max_files = 5,
        .format_if_mount_failed = false};

    esp_err_t ret = esp_vfs_spiffs_register(&conf);

    if (ret != ESP_OK)
    {
        if (ret == ESP_FAIL)
        {
            ESP_LOGI(TAG, "Failed to mount or format filesystem");
        }
        else if (ret == ESP_ERR_NOT_FOUND)
        {
            ESP_LOGI(TAG, "Failed to find SPIFFS partition");
        }
        else
        {
            ESP_LOGI(TAG, "Failed to initialize SPIFFS (%s)", esp_err_to_name(ret));
        }
        return 1;
    }

    size_t total = 0, used = 0;
    ret = esp_spiffs_info(NULL, &total, &used);
    if (ret != ESP_OK)
    {
        ESP_LOGI(TAG, "Failed to get SPIFFS partition information (%s)", esp_err_to_name(ret));
        return 1;
    }
    else
    {
        ESP_LOGI(TAG, "Partition size: total: %d, used: %d", total, used);
        printf("SPIFFS mounted at: %s\n", conf.base_path);
        return 0;
    }

    return 0;
}

/**
 * @brief Callbacks once generation is done
 * 
 * @param tk_s The number of tokens per second generated
 */
void generate_complete_cb(float tk_s)
{
    char buffer[50];
    sprintf(buffer, "%.2f tok/s", tk_s);
}

static void shift_out(uint8_t data)
{
    // set Latch to low (lets us write the bits)
    gpio_set_level(RCLK_PIN, 0);

    for (int i = 7; i >= 0; i--) {
        // pass a bit (MSB first)
        int bit = (data >> i) & 1;
        // pass set the LED to whatever that bit is
        gpio_set_level(SER_PIN, bit);

        // move the bits inside internal shift register
        gpio_set_level(SRCLK_PIN, 0);
        gpio_set_level(SRCLK_PIN, 1);
    }

    // update the output pins (actually turn them on)
    gpio_set_level(RCLK_PIN, 1);
    gpio_set_level(RCLK_PIN, 0);
}

void inference_task(void *arg) {
    Transformer transformer;
    Tokenizer tokenizer;
    Sampler sampler;

    ESP_LOGI(TAG, "Loading model.");
    build_transformer(&transformer, "/data/model.bin");
    build_tokenizer(&tokenizer, "/data/tokenizer.bin", transformer.config.vocab_size);

    // Greedy decoding (deterministic, no randomness)
    build_sampler(&sampler, transformer.config.vocab_size, 0.0f, 1.0f, (unsigned)time(NULL));

    while (true) {
        char prompt[128];
        if (!xQueueReceive(prompt_queue, prompt, portMAX_DELAY)) continue;

        ESP_LOGI(TAG, "Received: %s", prompt);

        // Generate continuation — model already trained to emit <EOT> at end
        char **gen_seq = generate(&transformer, &tokenizer, &sampler,
                                  prompt, 36, &generate_complete_cb);
        if (!gen_seq) continue;

        uint8_t bits = 0;
        int bit_count = 0;

        for (int i = 0; gen_seq[i] && bit_count < 8; i++) {
            const char *tok = gen_seq[i];

            // Stop on <EOT>
            if (strcmp(tok, "<EOT>") == 0) break;

            // Read only binary tokens
            if (strcmp(tok, "0") == 0 || strcmp(tok, "1") == 0) {
                bits = (bits << 1) | (tok[0] == '1');
                bit_count++;
            }
        }

        // Update LEDs
        shift_out(bits);

        // Clean up
        for (int j = 0; gen_seq[j]; j++) free(gen_seq[j]);
        free(gen_seq);
    }
}



void app_main(void)
{
    
    //init_display();
    //write_display("Loading Model");
    gpio_reset_pin(led_pin);
    gpio_reset_pin(SER_PIN);
    gpio_reset_pin(SRCLK_PIN);
    gpio_reset_pin(RCLK_PIN);
    gpio_set_direction(SER_PIN, GPIO_MODE_OUTPUT);
    gpio_set_direction(SRCLK_PIN, GPIO_MODE_OUTPUT);
    gpio_set_direction(RCLK_PIN, GPIO_MODE_OUTPUT);
    gpio_set_direction(led_pin, GPIO_MODE_OUTPUT);

    init_uart_rx();
    if (init_storage() == 1)
    {
        printf("INITIALIZING SPIFF FAILED!!!\n");
        gpio_set_level(led_pin, 1);
    }

    
    // Create a queue for passing FFT strings from UART task to inference task
    prompt_queue = xQueueCreate(1, sizeof(char[128]));

    xTaskCreate(uart_receive_task, "uart_rx", 4096, NULL, 5, NULL);
    xTaskCreate(inference_task, "inference", 32768, NULL, 10, NULL);

}

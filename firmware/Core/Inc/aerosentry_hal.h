#ifndef AEROSENTRY_HAL_H
#define AEROSENTRY_HAL_H

#include "main.h"
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AS_FAULT_RADAR_TIMEOUT  (1U << 0)
#define AS_FAULT_LIDAR_OFFLINE  (1U << 1)
#define AS_FAULT_LORA_OFFLINE   (1U << 2)
#define AS_FAULT_PI_CMD_CRC     (1U << 3)

typedef struct {
    int16_t x_mm;
    int16_t y_mm;
    int16_t speed_cms;
    bool valid;
} AeroSentry_RadarTarget_t;

typedef struct {
    UART_HandleTypeDef *huart_radar;
    UART_HandleTypeDef *huart_pi;
    I2C_HandleTypeDef  *hi2c_lidar;
    SPI_HandleTypeDef  *hspi_lora;
    TIM_HandleTypeDef  *htim_servo;

    uint32_t seq;
    uint32_t last_telem_ms;
    uint32_t last_blink_ms;
    uint32_t last_radar_rx_ms;
    uint32_t last_pi_cmd_ms;

    bool radar_pwr_on;
    bool laser_en;
    bool lora_friendly_active;
    int16_t lidar_mm;
    uint8_t fault_flags;

    AeroSentry_RadarTarget_t targets[3];

    uint8_t radar_dma_buf[64];
    uint8_t pi_rx_byte;
    char pi_line_buf[96];
    uint8_t pi_line_idx;
} AeroSentry_Node_t;

void AeroSentry_Init(AeroSentry_Node_t *node,
                     UART_HandleTypeDef *huart_radar,
                     UART_HandleTypeDef *huart_pi,
                     I2C_HandleTypeDef *hi2c_lidar,
                     SPI_HandleTypeDef *hspi_lora,
                     TIM_HandleTypeDef *htim_servo);

void AeroSentry_Tick(AeroSentry_Node_t *node);
void AeroSentry_OnPiUartRxByte(AeroSentry_Node_t *node, UART_HandleTypeDef *huart);
uint8_t AeroSentry_Crc8Maxim(const uint8_t *data, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* AEROSENTRY_HAL_H */

/* File: Core/Inc/aerosentry_hal.h
 * AeroSentry College EL — STM32F407G-DISC1 Modular HAL Driver Header
 * Peripherals (from locked CubeMX pinout):
 *   USART2: HLK-LD2450 (256000 bps, Circular RX DMA)
 *   USART3: Raspberry Pi 4 Telemetry/Command Link (115200 bps, CRC-8 framed)
 *   I2C3  : VL53L1X LiDAR (400 kHz, PA8/PC9, XSHUT=PE9)
 *   SPI2  : SX1278 LoRa IFF RX (PB12..PB15, RST=PD0, DIO0=PD1)
 *   TIM4  : 2x SG90 Pan/Tilt Hardware PWM (PB7=CH2, PB8=CH3, 1 us tick, 50 Hz)
 *   GPIO  : PE7=LASER_EN (BC547), PE8=RADAR_PWR_EN (BC547+IRF9540N), PD12=LED
 */

#ifndef AEROSENTRY_HAL_H
#define AEROSENTRY_HAL_H

#include "main.h"
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

/* --- Safety & Timing Constants --- */
#define AS_RADAR_DMA_BUF_SIZE     128u
#define AS_PI_RX_LINE_MAX         96u
#define AS_CMD_WATCHDOG_MS        1500u   /* Auto-disable laser if Pi link drops */
#define AS_RADAR_BOOT_GUARD_MS    220u    /* HLK-LD2450 cold-boot settling guard */
#define AS_TELEMETRY_PERIOD_MS    100u    /* 10 Hz STM32 -> Pi 4 frame rate */
#define AS_SERVO_RAMP_PERIOD_MS   20u     /* 50 Hz smooth SG90 ramp */
#define AS_SERVO_MAX_STEP_DEG     3       /* Max 3 deg / 20 ms to limit stall spikes */
#define AS_IFF_HOLD_MS            3000u   /* Friendly LoRa token validity window */

/* --- Hardware Fault Bitmask --- */
#define AS_FAULT_NONE             0x00u
#define AS_FAULT_RADAR_TIMEOUT    (1u << 0)
#define AS_FAULT_LIDAR_OFFLINE    (1u << 1)
#define AS_FAULT_LORA_OFFLINE     (1u << 2)
#define AS_FAULT_PI_CMD_TIMEOUT   (1u << 3)
#define AS_FAULT_CMD_CRC_ERR      (1u << 4)

typedef struct {
    int16_t x_mm;
    int16_t y_mm;
    int16_t v_cms;
    uint16_t res_mm;
    bool valid;
} AS_RadarTarget_t;

typedef struct {
    UART_HandleTypeDef *huart_radar;   /* USART2 */
    UART_HandleTypeDef *huart_pi;      /* USART3 */
    I2C_HandleTypeDef  *hi2c_lidar;    /* I2C3   */
    SPI_HandleTypeDef  *hspi_lora;     /* SPI2   */
    TIM_HandleTypeDef  *htim_servo;    /* TIM4   */

    /* Radar circular DMA state */
    uint8_t  radar_dma_buf[AS_RADAR_DMA_BUF_SIZE];
    uint16_t radar_read_pos;
    uint8_t  radar_frame_buf[30];
    uint8_t  radar_frame_idx;
    AS_RadarTarget_t targets[3];
    uint32_t last_radar_rx_ms;

    /* Pi 4 UART3 RX interrupt state */
    uint8_t  pi_rx_byte;
    char     pi_line_buf[AS_PI_RX_LINE_MAX];
    uint16_t pi_line_idx;
    volatile bool pi_line_ready;
    char     pi_line_copy[AS_PI_RX_LINE_MAX];
    uint32_t last_pi_cmd_ms;

    /* Actuator & EMCON state */
    int16_t  pan_target_deg;
    int16_t  tilt_target_deg;
    int16_t  pan_curr_deg;
    int16_t  tilt_curr_deg;
    bool     radar_pwr_on;
    uint32_t radar_pwr_on_ms;
    bool     laser_enabled;

    /* Auxiliary sensor state */
    bool     lidar_online;
    int32_t  lidar_range_mm;           /* -1 when unavailable/out-of-range */
    bool     lora_online;
    uint32_t last_iff_valid_ms;

    /* Scheduler & telemetry counters */
    uint32_t seq_num;
    uint32_t last_tx_ms;
    uint32_t last_servo_ms;
    uint32_t last_led_ms;
    uint8_t  fault_flags;
} AeroSentry_Node_t;

/* Core Lifecycle */
void AeroSentry_Init(
    AeroSentry_Node_t *node,
    UART_HandleTypeDef *huart_radar,
    UART_HandleTypeDef *huart_pi,
    I2C_HandleTypeDef  *hi2c_lidar,
    SPI_HandleTypeDef  *hspi_lora,
    TIM_HandleTypeDef  *htim_servo
);

void AeroSentry_Tick(AeroSentry_Node_t *node);

/* Call from HAL_UART_RxCpltCallback() in main.c */
void AeroSentry_OnPiUartRxByte(AeroSentry_Node_t *node, UART_HandleTypeDef *huart);

/* Utility & Protocol Helpers */
uint8_t AeroSentry_CRC8(const uint8_t *data, size_t len);
void AeroSentry_SetRadarPower(AeroSentry_Node_t *node, bool enable);
void AeroSentry_SetLaser(AeroSentry_Node_t *node, bool enable);

#endif /* AEROSENTRY_HAL_H */

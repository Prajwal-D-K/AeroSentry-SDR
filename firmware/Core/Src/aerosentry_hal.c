#include "aerosentry_hal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint16_t deg_to_servo_pulse_us(int32_t deg, int32_t min_deg, int32_t max_deg)
{
    if (deg < min_deg) deg = min_deg;
    if (deg > max_deg) deg = max_deg;
    return (uint16_t)(1000 + ((deg - min_deg) * 1000) / (max_deg - min_deg));
}

uint8_t AeroSentry_Crc8Maxim(const uint8_t *data, size_t len)
{
    uint8_t crc = 0x00U;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (uint8_t b = 0; b < 8U; ++b) {
            crc = (crc & 0x01U) ? (uint8_t)((crc >> 1) ^ 0x8CU) : (uint8_t)(crc >> 1);
        }
    }
    return crc;
}

static void apply_actuators(AeroSentry_Node_t *node, int32_t pan_deg, int32_t tilt_deg, bool radar_on, bool laser_on)
{
    node->radar_pwr_on = radar_on;
    node->laser_en = laser_on;

    HAL_GPIO_WritePin(RADAR_PWR_EN_GPIO_Port, RADAR_PWR_EN_Pin, radar_on ? GPIO_PIN_SET : GPIO_PIN_RESET);
    HAL_GPIO_WritePin(LASER_EN_GPIO_Port, LASER_EN_Pin, laser_on ? GPIO_PIN_SET : GPIO_PIN_RESET);

    if (node->htim_servo != NULL) {
        __HAL_TIM_SET_COMPARE(node->htim_servo, TIM_CHANNEL_2, deg_to_servo_pulse_us(pan_deg, -60, 60));
        __HAL_TIM_SET_COMPARE(node->htim_servo, TIM_CHANNEL_3, deg_to_servo_pulse_us(tilt_deg, 0, 45));
    }
}

static void parse_pi_cmd_line(AeroSentry_Node_t *node, const char *line)
{
    if (strncmp(line, ",", 5) != 0) return;
    const char *star = strrchr(line, '*');
    if (star == NULL || strlen(star) < 3) return;

    const char *payload = line + 1;
    size_t payload_len = (size_t)(star - payload);
    uint8_t rx_crc = (uint8_t)strtoul(star + 1, NULL, 16);
    uint8_t calc_crc = AeroSentry_Crc8Maxim((const uint8_t *)payload, payload_len);

    if (rx_crc != calc_crc) {
        node->fault_flags |= AS_FAULT_PI_CMD_CRC;
        return;
    }

    int pan = 0, tilt = 15, radar_pwr = 0, laser_en = 0;
    if (sscanf(payload, "CMD,%d,%d,%d,%d", &pan, &tilt, &radar_pwr, &laser_en) == 4) {
        node->fault_flags &= (uint8_t)(~AS_FAULT_PI_CMD_CRC);
        node->last_pi_cmd_ms = HAL_GetTick();
        apply_actuators(node, pan, tilt, radar_pwr != 0, laser_en != 0);
    }
}

static void parse_ld2450_frame(AeroSentry_Node_t *node)
{
    const uint8_t *b = node->radar_dma_buf;
    for (size_t i = 0; i + 29 < sizeof(node->radar_dma_buf); ++i) {
        if (b[i] == 0xAAU && b[i + 1] == 0xFFU && b[i + 2] == 0x03U && b[i + 3] == 0x00U &&
            b[i + 28] == 0x55U && b[i + 29] == 0xCCU) {
            node->last_radar_rx_ms = HAL_GetTick();
            for (int t = 0; t < 3; ++t) {
                size_t off = i + 4U + (size_t)(t * 8);
                uint16_t raw_x = (uint16_t)(b[off] | (b[off + 1] << 8));
                uint16_t raw_y = (uint16_t)(b[off + 2] | (b[off + 3] << 8));
                uint16_t raw_v = (uint16_t)(b[off + 4] | (b[off + 5] << 8));

                int16_t x_mm = (raw_x & 0x8000U) ? (int16_t)(raw_x & 0x7FFFU) : -(int16_t)(raw_x & 0x7FFFU);
                int16_t y_mm = (raw_y & 0x8000U) ? (int16_t)(raw_y & 0x7FFFU) : -(int16_t)(raw_y & 0x7FFFU);
                int16_t v_cms = (raw_v & 0x8000U) ? (int16_t)(raw_v & 0x7FFFU) : -(int16_t)(raw_v & 0x7FFFU);

                node->targets[t].valid = (raw_x != 0U || raw_y != 0U);
                node->targets[t].x_mm = node->targets[t].valid ? x_mm : 0;
                node->targets[t].y_mm = node->targets[t].valid ? y_mm : 0;
                node->targets[t].speed_cms = node->targets[t].valid ? v_cms : 0;
            }
            break;
        }
    }
}

static void send_pi_telemetry(AeroSentry_Node_t *node, uint32_t now_ms)
{
    if (node->huart_pi == NULL) return;

    char payload[160];
    int n = snprintf(payload, sizeof(payload),
                     "AS,%lu,%lu,%d,%d,%d,%u,%d,%d,%d,%d,%d,%d,%d,%d,%d",
                     (unsigned long)node->seq++,
                     (unsigned long)now_ms,
                     node->radar_pwr_on ? 1 : 0,
                     node->lora_friendly_active ? 1 : 0,
                     (int)node->lidar_mm,
                     (unsigned int)node->fault_flags,
                     (int)node->targets[0].x_mm, (int)node->targets[0].y_mm, (int)node->targets[0].speed_cms,
                     (int)node->targets[1].x_mm, (int)node->targets[1].y_mm, (int)node->targets[1].speed_cms,
                     (int)node->targets[2].x_mm, (int)node->targets[2].y_mm, (int)node->targets[2].speed_cms);
    if (n <= 0 || n >= (int)sizeof(payload)) return;

    uint8_t crc = AeroSentry_Crc8Maxim((const uint8_t *)payload, (size_t)n);
    char frame[176];
    int total = snprintf(frame, sizeof(frame), "$%s*%02X\r\n", payload, crc);
    if (total > 0 && total < (int)sizeof(frame)) {
        HAL_UART_Transmit(node->huart_pi, (uint8_t *)frame, (uint16_t)total, 20);
    }
}

void AeroSentry_Init(AeroSentry_Node_t *node,
                     UART_HandleTypeDef *huart_radar,
                     UART_HandleTypeDef *huart_pi,
                     I2C_HandleTypeDef *hi2c_lidar,
                     SPI_HandleTypeDef *hspi_lora,
                     TIM_HandleTypeDef *htim_servo)
{
    memset(node, 0, sizeof(*node));
    node->huart_radar = huart_radar;
    node->huart_pi = huart_pi;
    node->hi2c_lidar = hi2c_lidar;
    node->hspi_lora = hspi_lora;
    node->htim_servo = htim_servo;
    node->lidar_mm = -1;

    apply_actuators(node, 0, 15, false, false);

    if (node->htim_servo != NULL) {
        HAL_TIM_PWM_Start(node->htim_servo, TIM_CHANNEL_2);
        HAL_TIM_PWM_Start(node->htim_servo, TIM_CHANNEL_3);
    }

    if (node->hi2c_lidar != NULL) {
        HAL_GPIO_WritePin(LIDAR_XSHUT_GPIO_Port, LIDAR_XSHUT_Pin, GPIO_PIN_SET);
        HAL_Delay(5);
        if (HAL_I2C_IsDeviceReady(node->hi2c_lidar, 0x29U << 1, 2, 10) != HAL_OK) {
            node->fault_flags |= AS_FAULT_LIDAR_OFFLINE;
        }
    }

    if (node->hspi_lora != NULL) {
        HAL_GPIO_WritePin(LORA_RST_GPIO_Port, LORA_RST_Pin, GPIO_PIN_RESET);
        HAL_Delay(2);
        HAL_GPIO_WritePin(LORA_RST_GPIO_Port, LORA_RST_Pin, GPIO_PIN_SET);
        HAL_Delay(5);

        uint8_t tx[2] = {0x42U & 0x7FU, 0x00U};
        uint8_t rx[2] = {0};
        HAL_GPIO_WritePin(LORA_NSS_GPIO_Port, LORA_NSS_Pin, GPIO_PIN_RESET);
        HAL_SPI_TransmitReceive(node->hspi_lora, tx, rx, 2, 10);
        HAL_GPIO_WritePin(LORA_NSS_GPIO_Port, LORA_NSS_Pin, GPIO_PIN_SET);
        if (rx[1] != 0x12U) {
            node->fault_flags |= AS_FAULT_LORA_OFFLINE;
        }
    }

    if (node->huart_radar != NULL) {
        HAL_UART_Receive_DMA(node->huart_radar, node->radar_dma_buf, sizeof(node->radar_dma_buf));
    }

    if (node->huart_pi != NULL) {
        HAL_UART_Receive_IT(node->huart_pi, &node->pi_rx_byte, 1);
    }
}

void AeroSentry_OnPiUartRxByte(AeroSentry_Node_t *node, UART_HandleTypeDef *huart)
{
    if (node == NULL || node->huart_pi == NULL || huart->Instance != node->huart_pi->Instance) {
        return;
    }
    char ch = (char)node->pi_rx_byte;
    if (ch == '\r' || ch == '\n') {
        if (node->pi_line_idx > 0U) {
            node->pi_line_buf[node->pi_line_idx] = '\0';
            parse_pi_cmd_line(node, node->pi_line_buf);
            node->pi_line_idx = 0U;
        }
    } else if (node->pi_line_idx < (sizeof(node->pi_line_buf) - 1U)) {
        node->pi_line_buf[node->pi_line_idx++] = ch;
    } else {
        node->pi_line_idx = 0U;
    }
    HAL_UART_Receive_IT(node->huart_pi, &node->pi_rx_byte, 1);
}

void AeroSentry_Tick(AeroSentry_Node_t *node)
{
    uint32_t now = HAL_GetTick();

    if ((now - node->last_blink_ms) >= 500U) {
        node->last_blink_ms = now;
        HAL_GPIO_TogglePin(LED_HEARTBEAT_GPIO_Port, LED_HEARTBEAT_Pin);
    }

    if (node->laser_en && (now - node->last_pi_cmd_ms) > 1500U) {
        apply_actuators(node, 0, 15, node->radar_pwr_on, false);
    }

    if (node->radar_pwr_on) {
        parse_ld2450_frame(node);
        if ((now - node->last_radar_rx_ms) > 500U) {
            node->fault_flags |= AS_FAULT_RADAR_TIMEOUT;
        } else {
            node->fault_flags &= (uint8_t)(~AS_FAULT_RADAR_TIMEOUT);
        }
    }

    if ((now - node->last_telem_ms) >= 100U) {
        node->last_telem_ms = now;
        send_pi_telemetry(node, now);
    }
}

/* File: Core/Src/aerosentry_hal.c
 * AeroSentry College EL â€” Complete STM32F407G-DISC1 HAL Implementation
 */

#include "aerosentry_hal.h"
#include <string.h>
#include <stdio.h>
#include <stdlib.h>

/* --- Pin Fallbacks (match CubeMX User Labels) --- */
#ifndef LASER_EN_GPIO_Port
#define LASER_EN_GPIO_Port      GPIOE
#define LASER_EN_Pin            GPIO_PIN_7
#endif
#ifndef RADAR_PWR_EN_GPIO_Port
#define RADAR_PWR_EN_GPIO_Port  GPIOE
#define RADAR_PWR_EN_Pin        GPIO_PIN_8
#endif
#ifndef LIDAR_XSHUT_GPIO_Port
#define LIDAR_XSHUT_GPIO_Port   GPIOE
#define LIDAR_XSHUT_Pin         GPIO_PIN_9
#endif
#ifndef LORA_NSS_GPIO_Port
#define LORA_NSS_GPIO_Port      GPIOB
#define LORA_NSS_Pin            GPIO_PIN_12
#endif
#ifndef LORA_RST_GPIO_Port
#define LORA_RST_GPIO_Port      GPIOD
#define LORA_RST_Pin            GPIO_PIN_0
#endif
#ifndef LED_HEARTBEAT_GPIO_Port
#define LED_HEARTBEAT_GPIO_Port GPIOD
#define LED_HEARTBEAT_Pin       GPIO_PIN_12
#endif

/* --- SX1278 LoRa Registers (433.92 MHz RX Continuous) --- */
#define SX1278_REG_FIFO                 0x00u
#define SX1278_REG_OP_MODE              0x01u
#define SX1278_REG_FRF_MSB              0x06u
#define SX1278_REG_FRF_MID              0x07u
#define SX1278_REG_FRF_LSB              0x08u
#define SX1278_REG_FIFO_ADDR_PTR        0x0Du
#define SX1278_REG_FIFO_RX_BASE_ADDR    0x0Fu
#define SX1278_REG_FIFO_RX_CURRENT_ADDR 0x10u
#define SX1278_REG_IRQ_FLAGS            0x12u
#define SX1278_REG_RX_NB_BYTES          0x13u
#define SX1278_REG_MODEM_CONFIG_1       0x1Du
#define SX1278_REG_MODEM_CONFIG_2       0x1Eu
#define SX1278_REG_VERSION              0x42u

#define SX1278_MODE_LONG_RANGE          0x80u
#define SX1278_MODE_SLEEP               0x00u
#define SX1278_MODE_STDBY               0x01u
#define SX1278_MODE_RX_CONTINUOUS       0x05u

#define VL53L1X_I2C_ADDR_8BIT           (0x29u << 1)
#define VL53L1X_REG_MODEL_ID            0x010Fu

static const char *IFF_EXPECTED_TOKEN = "AS_IFF_OK";

/* ============================================================================
 * 1. CRC-8 (Poly 0x07) â€” Bit-Exact Match with Python src/dsp_and_ekf.py
 * ========================================================================== */
uint8_t AeroSentry_CRC8(const uint8_t *data, size_t len) {
    uint8_t crc = 0x00u;
    for (size_t i = 0; i < len; i++) {
        crc ^= data[i];
        for (uint8_t b = 0; b < 8u; b++) {
            if (crc & 0x80u) {
                crc = (uint8_t)((crc << 1) ^ 0x07u);
            } else {
                crc = (uint8_t)(crc << 1);
            }
        }
    }
    return crc;
}

/* ============================================================================
 * 2. Safe Actuator & EMCON Helpers
 * ========================================================================== */
static uint16_t deg_to_sg90_ccr(int16_t deg, int16_t min_deg, int16_t max_deg) {
    if (deg < min_deg) deg = min_deg;
    if (deg > max_deg) deg = max_deg;
    /* Map [-90, +90] -> [1000, 2000] us (1500 us = 0 deg center) */
    int32_t us = 1500 + ((int32_t)deg * 500) / 90;
    if (us < 900)  us = 900;
    if (us > 2100) us = 2100;
    return (uint16_t)us;
}

void AeroSentry_SetLaser(AeroSentry_Node_t *node, bool enable) {
    node->laser_enabled = enable;
    HAL_GPIO_WritePin(LASER_EN_GPIO_Port, LASER_EN_Pin, enable ? GPIO_PIN_SET : GPIO_PIN_RESET);
}

void AeroSentry_SetRadarPower(AeroSentry_Node_t *node, bool enable) {
    if (enable && !node->radar_pwr_on) {
        node->radar_pwr_on_ms = HAL_GetTick();
    }
    node->radar_pwr_on = enable;
    HAL_GPIO_WritePin(RADAR_PWR_EN_GPIO_Port, RADAR_PWR_EN_Pin, enable ? GPIO_PIN_SET : GPIO_PIN_RESET);
    if (!enable) {
        memset(node->targets, 0, sizeof(node->targets));
    }
}

static void step_servos_smooth(AeroSentry_Node_t *node) {
    int16_t d_pan = node->pan_target_deg - node->pan_curr_deg;
    if (d_pan > AS_SERVO_MAX_STEP_DEG)       d_pan = AS_SERVO_MAX_STEP_DEG;
    else if (d_pan < -AS_SERVO_MAX_STEP_DEG) d_pan = -AS_SERVO_MAX_STEP_DEG;
    node->pan_curr_deg += d_pan;

    int16_t d_tilt = node->tilt_target_deg - node->tilt_curr_deg;
    if (d_tilt > AS_SERVO_MAX_STEP_DEG)       d_tilt = AS_SERVO_MAX_STEP_DEG;
    else if (d_tilt < -AS_SERVO_MAX_STEP_DEG) d_tilt = -AS_SERVO_MAX_STEP_DEG;
    node->tilt_curr_deg += d_tilt;

    __HAL_TIM_SET_COMPARE(node->htim_servo, TIM_CHANNEL_2, deg_to_sg90_ccr(node->pan_curr_deg, -60, 60));
    __HAL_TIM_SET_COMPARE(node->htim_servo, TIM_CHANNEL_3, deg_to_sg90_ccr(node->tilt_curr_deg, 0, 45));
}

/* ============================================================================
 * 3. HLK-LD2450 3-Target Circular DMA Binary Frame Parser
 * ========================================================================== */
static int16_t decode_ld2450_signmag(uint8_t lo, uint8_t hi) {
    uint16_t raw = (uint16_t)lo | ((uint16_t)hi << 8);
    if (raw == 0u) return 0;
    int16_t mag = (int16_t)(raw & 0x7FFFu);
    return (raw & 0x8000u) ? mag : (int16_t)(-mag);
}

static void parse_ld2450_30b_frame(AeroSentry_Node_t *node, const uint8_t f[30]) {
    if (f[0] != 0xAAu || f[1] != 0xFFu || f[2] != 0x03u || f[3] != 0x00u) return;
    if (f[28] != 0x55u || f[29] != 0xCCu) return;

    for (uint8_t i = 0; i < 3u; i++) {
        uint8_t off = (uint8_t)(4u + i * 8u);
        int16_t x = decode_ld2450_signmag(f[off + 0u], f[off + 1u]);
        int16_t y = decode_ld2450_signmag(f[off + 2u], f[off + 3u]);
        int16_t v = decode_ld2450_signmag(f[off + 4u], f[off + 5u]);
        uint16_t r = (uint16_t)f[off + 6u] | ((uint16_t)f[off + 7u] << 8);

        node->targets[i].x_mm   = x;
        node->targets[i].y_mm   = y;
        node->targets[i].v_cms  = v;
        node->targets[i].res_mm = r;
        node->targets[i].valid  = (x != 0 || y != 0);
    }
    node->last_radar_rx_ms = HAL_GetTick();
    node->fault_flags &= (uint8_t)(~AS_FAULT_RADAR_TIMEOUT);
}

static void poll_radar_dma_ring(AeroSentry_Node_t *node) {
    if (node->huart_radar == NULL || node->huart_radar->hdmarx == NULL) return;

    uint16_t write_pos = (uint16_t)(AS_RADAR_DMA_BUF_SIZE - __HAL_DMA_GET_COUNTER(node->huart_radar->hdmarx));
    if (write_pos >= AS_RADAR_DMA_BUF_SIZE) write_pos = 0u;

    while (node->radar_read_pos != write_pos) {
        uint8_t b = node->radar_dma_buf[node->radar_read_pos];
        node->radar_read_pos = (uint16_t)((node->radar_read_pos + 1u) % AS_RADAR_DMA_BUF_SIZE);

        /* Sliding header sync on 0xAA 0xFF 0x03 0x00 */
        if (node->radar_frame_idx == 0u) {
            if (b == 0xAAu) node->radar_frame_buf[node->radar_frame_idx++] = b;
        } else if (node->radar_frame_idx == 1u) {
            if (b == 0xFFu) node->radar_frame_buf[node->radar_frame_idx++] = b;
            else node->radar_frame_idx = (b == 0xAAu) ? 1u : 0u;
        } else if (node->radar_frame_idx == 2u) {
            if (b == 0x03u) node->radar_frame_buf[node->radar_frame_idx++] = b;
            else node->radar_frame_idx = 0u;
        } else if (node->radar_frame_idx == 3u) {
            if (b == 0x00u) node->radar_frame_buf[node->radar_frame_idx++] = b;
            else node->radar_frame_idx = 0u;
        } else {
            node->radar_frame_buf[node->radar_frame_idx++] = b;
            if (node->radar_frame_idx == 30u) {
                parse_ld2450_30b_frame(node, node->radar_frame_buf);
                node->radar_frame_idx = 0u;
            }
        }
    }
}

/* ============================================================================
 * 4. SX1278 SPI2 LoRa Receiver (433.92 MHz, SF7, BW 125 kHz, IFF Token Check)
 * ========================================================================== */
static uint8_t sx1278_read_reg(AeroSentry_Node_t *node, uint8_t addr) {
    uint8_t tx[2] = { (uint8_t)(addr & 0x7Fu), 0x00u };
    uint8_t rx[2] = { 0u, 0u };
    HAL_GPIO_WritePin(LORA_NSS_GPIO_Port, LORA_NSS_Pin, GPIO_PIN_RESET);
    HAL_SPI_TransmitReceive(node->hspi_lora, tx, rx, 2u, 20u);
    HAL_GPIO_WritePin(LORA_NSS_GPIO_Port, LORA_NSS_Pin, GPIO_PIN_SET);
    return rx[1];
}

static void sx1278_write_reg(AeroSentry_Node_t *node, uint8_t addr, uint8_t val) {
    uint8_t tx[2] = { (uint8_t)(addr | 0x80u), val };
    HAL_GPIO_WritePin(LORA_NSS_GPIO_Port, LORA_NSS_Pin, GPIO_PIN_RESET);
    HAL_SPI_Transmit(node->hspi_lora, tx, 2u, 20u);
    HAL_GPIO_WritePin(LORA_NSS_GPIO_Port, LORA_NSS_Pin, GPIO_PIN_SET);
}

static void sx1278_init_rx(AeroSentry_Node_t *node) {
    if (node->hspi_lora == NULL) {
        node->lora_online = false;
        node->fault_flags |= AS_FAULT_LORA_OFFLINE;
        return;
    }
    HAL_GPIO_WritePin(LORA_NSS_GPIO_Port, LORA_NSS_Pin, GPIO_PIN_SET);
    HAL_GPIO_WritePin(LORA_RST_GPIO_Port, LORA_RST_Pin, GPIO_PIN_RESET);
    HAL_Delay(5);
    HAL_GPIO_WritePin(LORA_RST_GPIO_Port, LORA_RST_Pin, GPIO_PIN_SET);
    HAL_Delay(10);

    uint8_t ver = sx1278_read_reg(node, SX1278_REG_VERSION);
    if (ver != 0x12u) {
        node->lora_online = false;
        node->fault_flags |= AS_FAULT_LORA_OFFLINE;
        return;
    }

    /* Enter LoRa Sleep -> Configure 433.92 MHz -> Standby -> RX Continuous */
    sx1278_write_reg(node, SX1278_REG_OP_MODE, SX1278_MODE_LONG_RANGE | SX1278_MODE_SLEEP);
    HAL_Delay(2);
    sx1278_write_reg(node, SX1278_REG_FRF_MSB, 0x6Cu);
    sx1278_write_reg(node, SX1278_REG_FRF_MID, 0x7Au);
    sx1278_write_reg(node, SX1278_REG_FRF_LSB, 0xE1u);
    sx1278_write_reg(node, SX1278_REG_FIFO_RX_BASE_ADDR, 0x00u);
    sx1278_write_reg(node, SX1278_REG_MODEM_CONFIG_1, 0x72u); /* BW 125 kHz, CR 4/5, Explicit */
    sx1278_write_reg(node, SX1278_REG_MODEM_CONFIG_2, 0x74u); /* SF7, RX CRC ON */
    sx1278_write_reg(node, SX1278_REG_IRQ_FLAGS, 0xFFu);
    sx1278_write_reg(node, SX1278_REG_OP_MODE, SX1278_MODE_LONG_RANGE | SX1278_MODE_RX_CONTINUOUS);

    node->lora_online = true;
    node->fault_flags &= (uint8_t)(~AS_FAULT_LORA_OFFLINE);
}

static void poll_sx1278_iff(AeroSentry_Node_t *node) {
    if (!node->lora_online) return;
    uint8_t irq = sx1278_read_reg(node, SX1278_REG_IRQ_FLAGS);
    if ((irq & 0x40u) == 0u) return; /* RxDone not set */

    bool crc_ok = ((irq & 0x20u) == 0u);
    sx1278_write_reg(node, SX1278_REG_IRQ_FLAGS, 0xFFu);
    if (!crc_ok) return;

    uint8_t nbytes = sx1278_read_reg(node, SX1278_REG_RX_NB_BYTES);
    uint8_t curr_addr = sx1278_read_reg(node, SX1278_REG_FIFO_RX_CURRENT_ADDR);
    sx1278_write_reg(node, SX1278_REG_FIFO_ADDR_PTR, curr_addr);

    if (nbytes > 31u) nbytes = 31u;
    char pkt[32];
    for (uint8_t i = 0; i < nbytes; i++) {
        pkt[i] = (char)sx1278_read_reg(node, SX1278_REG_FIFO);
    }
    pkt[nbytes] = '\0';

    if (strstr(pkt, IFF_EXPECTED_TOKEN) != NULL) {
        node->last_iff_valid_ms = HAL_GetTick();
    }
}

/* ============================================================================
 * 5. VL53L1X I2C3 Continuous Ranging Driver (ST Default 91-Byte Config)
 * ========================================================================== */
static const uint8_t VL53L1X_DEFAULT_CFG[91] = {
    0x00, 0x00, 0x00, 0x01, 0x02, 0x00, 0x02, 0x08, 0x00, 0x08, 0x10, 0x01,
    0x01, 0x00, 0x00, 0x00, 0x00, 0xFF, 0x00, 0x0F, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x20, 0x0B, 0x00, 0x00, 0x02, 0x0A, 0x21, 0x00, 0x00, 0x05, 0x00,
    0x00, 0x00, 0x00, 0xC8, 0x00, 0x00, 0x38, 0xFF, 0x01, 0x00, 0x08, 0x00,
    0x00, 0x01, 0xCC, 0x0F, 0x01, 0xF1, 0x0D, 0x01, 0x68, 0x00, 0x80, 0x08,
    0xB8, 0x00, 0x00, 0x00, 0x00, 0x0F, 0x89, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x01, 0x0F, 0x0D, 0x0E, 0x0E, 0x00, 0x00, 0x02, 0xC7, 0xFF,
    0x9B, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00
};

static void vl53l1x_probe(AeroSentry_Node_t *node) {
    node->lidar_range_mm = -1;
    if (node->hi2c_lidar == NULL) {
        node->lidar_online = false;
        node->fault_flags |= AS_FAULT_LIDAR_OFFLINE;
        return;
    }
    HAL_GPIO_WritePin(LIDAR_XSHUT_GPIO_Port, LIDAR_XSHUT_Pin, GPIO_PIN_RESET);
    HAL_Delay(2);
    HAL_GPIO_WritePin(LIDAR_XSHUT_GPIO_Port, LIDAR_XSHUT_Pin, GPIO_PIN_SET);
    HAL_Delay(5);

    uint8_t model_id = 0u;
    if (HAL_I2C_Mem_Read(node->hi2c_lidar, VL53L1X_I2C_ADDR_8BIT, VL53L1X_REG_MODEL_ID,
                         I2C_MEMADD_SIZE_16BIT, &model_id, 1u, 20u) != HAL_OK || model_id != 0xEAu) {
        node->lidar_online = false;
        node->fault_flags |= AS_FAULT_LIDAR_OFFLINE;
        return;
    }

    /* Wait up to 50 ms for VL53L1X firmware boot (reg 0x00E5 bit 0) */
    uint8_t boot_state = 0u;
    for (uint8_t tries = 0u; tries < 25u; tries++) {
        if (HAL_I2C_Mem_Read(node->hi2c_lidar, VL53L1X_I2C_ADDR_8BIT, 0x00E5u,
                             I2C_MEMADD_SIZE_16BIT, &boot_state, 1u, 10u) == HAL_OK && (boot_state & 0x01u)) {
            break;
        }
        HAL_Delay(2);
    }

    /* Load default configuration registers 0x002D..0x0087 and start continuous ranging */
    if (HAL_I2C_Mem_Write(node->hi2c_lidar, VL53L1X_I2C_ADDR_8BIT, 0x002Du,
                          I2C_MEMADD_SIZE_16BIT, (uint8_t *)VL53L1X_DEFAULT_CFG, 91u, 50u) == HAL_OK) {
        uint8_t clr = 0x01u;
        uint8_t start = 0x40u;
        HAL_I2C_Mem_Write(node->hi2c_lidar, VL53L1X_I2C_ADDR_8BIT, 0x0086u, I2C_MEMADD_SIZE_16BIT, &clr, 1u, 10u);
        HAL_I2C_Mem_Write(node->hi2c_lidar, VL53L1X_I2C_ADDR_8BIT, 0x0087u, I2C_MEMADD_SIZE_16BIT, &start, 1u, 10u);
        node->lidar_online = true;
        node->fault_flags &= (uint8_t)(~AS_FAULT_LIDAR_OFFLINE);
    } else {
        node->lidar_online = false;
        node->fault_flags |= AS_FAULT_LIDAR_OFFLINE;
    }
}

static void poll_vl53l1x_range(AeroSentry_Node_t *node) {
    if (!node->lidar_online || node->hi2c_lidar == NULL) return;

    uint8_t hv_status = 0u;
    if (HAL_I2C_Mem_Read(node->hi2c_lidar, VL53L1X_I2C_ADDR_8BIT, 0x0030u,
                         I2C_MEMADD_SIZE_16BIT, &hv_status, 1u, 5u) != HAL_OK) {
        return;
    }
    /* Active-low data ready when GPIO__TIO_HV_STATUS bit 0 == 0 */
    if ((hv_status & 0x01u) != 0u) return;

    uint8_t range_status = 0u;
    uint8_t dist_buf[2] = { 0u, 0u };
    HAL_I2C_Mem_Read(node->hi2c_lidar, VL53L1X_I2C_ADDR_8BIT, 0x0089u,
                     I2C_MEMADD_SIZE_16BIT, &range_status, 1u, 5u);
    if (HAL_I2C_Mem_Read(node->hi2c_lidar, VL53L1X_I2C_ADDR_8BIT, 0x0096u,
                         I2C_MEMADD_SIZE_16BIT, dist_buf, 2u, 5u) == HAL_OK) {
        uint8_t st = (uint8_t)(range_status & 0x1Fu);
        if (st == 9u || st == 6u) {
            node->lidar_range_mm = (int32_t)(((uint16_t)dist_buf[0] << 8) | (uint16_t)dist_buf[1]);
        } else {
            node->lidar_range_mm = -1;
        }
    }

    uint8_t clr = 0x01u;
    HAL_I2C_Mem_Write(node->hi2c_lidar, VL53L1X_I2C_ADDR_8BIT, 0x0086u, I2C_MEMADD_SIZE_16BIT, &clr, 1u, 5u);
}

/* ============================================================================
 * 6. Pi 4 <-> STM32 CRC-8 Command Parser & Telemetry Transmitter
 *    Command format: $CMD,<pan_deg>,<tilt_deg>,<radar_pwr>,<laser_en>*<HH>\n
 * ========================================================================== */
void AeroSentry_OnPiUartRxByte(AeroSentry_Node_t *node, UART_HandleTypeDef *huart) {
    if (huart != node->huart_pi) return;

    char c = (char)node->pi_rx_byte;
    if (c == '\n') {
        if (node->pi_line_idx > 0u && !node->pi_line_ready) {
            node->pi_line_buf[node->pi_line_idx] = '\0';
            strncpy(node->pi_line_copy, node->pi_line_buf, AS_PI_RX_LINE_MAX);
            node->pi_line_copy[AS_PI_RX_LINE_MAX - 1u] = '\0';
            node->pi_line_ready = true;
        }
        node->pi_line_idx = 0u;
    } else if (c != '\r') {
        if (node->pi_line_idx < (AS_PI_RX_LINE_MAX - 1u)) {
            node->pi_line_buf[node->pi_line_idx++] = c;
        } else {
            node->pi_line_idx = 0u; /* Overflow guard */
        }
    }
    HAL_UART_Receive_IT(node->huart_pi, &node->pi_rx_byte, 1u);
}

static void process_pi_command(AeroSentry_Node_t *node) {
    if (!node->pi_line_ready) return;
    char line[AS_PI_RX_LINE_MAX];
    strncpy(line, node->pi_line_copy, AS_PI_RX_LINE_MAX);
    line[AS_PI_RX_LINE_MAX - 1u] = '\0';
    node->pi_line_ready = false;

    if (strncmp(line, "$CMD,", 5) != 0) return;
    char *star = strrchr(line, '*');
    if (star == NULL || strlen(star) < 3u) return;

    *star = '\0';
    const char *payload = line + 1; /* Skip '$' */
    unsigned int rx_crc = (unsigned int)strtoul(star + 1, NULL, 16);
    uint8_t calc_crc = AeroSentry_CRC8((const uint8_t *)payload, strlen(payload));
    if ((uint8_t)rx_crc != calc_crc) {
        node->fault_flags |= AS_FAULT_CMD_CRC_ERR;
        return;
    }

    int pan = 0, tilt = 15, pwr = 0, laser = 0;
    if (sscanf(payload, "CMD,%d,%d,%d,%d", &pan, &tilt, &pwr, &laser) == 4) {
        if (pan < -60) pan = -60;
        if (pan > 60)  pan = 60;
        if (tilt < 0)  tilt = 0;
        if (tilt > 45) tilt = 45;

        node->pan_target_deg  = (int16_t)pan;
        node->tilt_target_deg = (int16_t)tilt;
        AeroSentry_SetRadarPower(node, pwr != 0);
        AeroSentry_SetLaser(node, laser != 0);

        node->last_pi_cmd_ms = HAL_GetTick();
        node->fault_flags &= (uint8_t)(~(AS_FAULT_PI_CMD_TIMEOUT | AS_FAULT_CMD_CRC_ERR));
    }
}

static void send_telemetry_to_pi(AeroSentry_Node_t *node, uint32_t now_ms) {
    if (node->huart_pi == NULL) return;

    bool iff_active = (node->last_iff_valid_ms != 0u) && ((now_ms - node->last_iff_valid_ms) <= AS_IFF_HOLD_MS);
    char payload[160];
    int n = snprintf(
        payload, sizeof(payload),
        "AS,%lu,%lu,%u,%u,%ld,%u,%d,%d,%d,%d,%d,%d,%d,%d,%d",
        (unsigned long)node->seq_num++,
        (unsigned long)now_ms,
        node->radar_pwr_on ? 1u : 0u,
        iff_active ? 1u : 0u,
        (long)node->lidar_range_mm,
        (unsigned int)node->fault_flags,
        (int)node->targets[0].x_mm, (int)node->targets[0].y_mm, (int)node->targets[0].v_cms,
        (int)node->targets[1].x_mm, (int)node->targets[1].y_mm, (int)node->targets[1].v_cms,
        (int)node->targets[2].x_mm, (int)node->targets[2].y_mm, (int)node->targets[2].v_cms
    );
    if (n <= 0 || (size_t)n >= sizeof(payload)) return;

    uint8_t crc = AeroSentry_CRC8((const uint8_t *)payload, (size_t)n);
    char frame[176];
    int m = snprintf(frame, sizeof(frame), "$%s*%02X\n", payload, (unsigned int)crc);
    if (m > 0) {
        HAL_UART_Transmit(node->huart_pi, (uint8_t *)frame, (uint16_t)m, 25u);
    }
}

/* ============================================================================
 * 7. Public Lifecycle API
 * ========================================================================== */
void AeroSentry_Init(
    AeroSentry_Node_t *node,
    UART_HandleTypeDef *huart_radar,
    UART_HandleTypeDef *huart_pi,
    I2C_HandleTypeDef  *hi2c_lidar,
    SPI_HandleTypeDef  *hspi_lora,
    TIM_HandleTypeDef  *htim_servo
) {
    memset(node, 0, sizeof(*node));
    node->huart_radar     = huart_radar;
    node->huart_pi        = huart_pi;
    node->hi2c_lidar      = hi2c_lidar;
    node->hspi_lora       = hspi_lora;
    node->htim_servo      = htim_servo;
    node->pan_target_deg  = 0;
    node->tilt_target_deg = 15;
    node->pan_curr_deg    = 0;
    node->tilt_curr_deg   = 15;
    node->lidar_range_mm  = -1;

    /* Safe power-on defaults: laser OFF, radar gated OFF */
    AeroSentry_SetLaser(node, false);
    AeroSentry_SetRadarPower(node, false);

    /* Start 50 Hz hardware PWM centered at (0 deg, 15 deg) */
    if (node->htim_servo != NULL) {
        HAL_TIM_PWM_Start(node->htim_servo, TIM_CHANNEL_2);
        HAL_TIM_PWM_Start(node->htim_servo, TIM_CHANNEL_3);
        __HAL_TIM_SET_COMPARE(node->htim_servo, TIM_CHANNEL_2, deg_to_sg90_ccr(0, -60, 60));
        __HAL_TIM_SET_COMPARE(node->htim_servo, TIM_CHANNEL_3, deg_to_sg90_ccr(15, 0, 45));
    }

    /* Start circular DMA reception from HLK-LD2450 on USART2 */
    if (node->huart_radar != NULL) {
        HAL_UART_Receive_DMA(node->huart_radar, node->radar_dma_buf, AS_RADAR_DMA_BUF_SIZE);
    }

    /* Start 1-byte IT reception from Raspberry Pi 4 on USART3 */
    if (node->huart_pi != NULL) {
        HAL_UART_Receive_IT(node->huart_pi, &node->pi_rx_byte, 1u);
    }

    vl53l1x_probe(node);
    sx1278_init_rx(node);
}

void AeroSentry_Tick(AeroSentry_Node_t *node) {
    uint32_t now_ms = HAL_GetTick();

    poll_radar_dma_ring(node);
    poll_sx1278_iff(node);
    poll_vl53l1x_range(node);
    process_pi_command(node);

    /* Radar staleness check (only when powered ON past 220 ms cold-boot guard) */
    if (node->radar_pwr_on && (now_ms - node->radar_pwr_on_ms) > (AS_RADAR_BOOT_GUARD_MS + 500u)) {
        if ((now_ms - node->last_radar_rx_ms) > 500u) {
            node->fault_flags |= AS_FAULT_RADAR_TIMEOUT;
            memset(node->targets, 0, sizeof(node->targets));
        }
    }

    /* Safety Watchdog: force laser OFF if Pi 4 link goes silent > 1500 ms */
    if (node->last_pi_cmd_ms != 0u && (now_ms - node->last_pi_cmd_ms) > AS_CMD_WATCHDOG_MS) {
        node->fault_flags |= AS_FAULT_PI_CMD_TIMEOUT;
        if (node->laser_enabled) {
            AeroSentry_SetLaser(node, false);
        }
    }

    /* Smooth 50 Hz servo ramp */
    if ((now_ms - node->last_servo_ms) >= AS_SERVO_RAMP_PERIOD_MS) {
        node->last_servo_ms = now_ms;
        step_servos_smooth(node);
    }

    /* 10 Hz CRC-8 telemetry transmission to Raspberry Pi 4 */
    if ((now_ms - node->last_tx_ms) >= AS_TELEMETRY_PERIOD_MS) {
        node->last_tx_ms = now_ms;
        send_telemetry_to_pi(node, now_ms);
    }

    /* 2 Hz green LED heartbeat on PD12 */
    if ((now_ms - node->last_led_ms) >= 500u) {
        node->last_led_ms = now_ms;
        HAL_GPIO_TogglePin(LED_HEARTBEAT_GPIO_Port, LED_HEARTBEAT_Pin);
    }
}


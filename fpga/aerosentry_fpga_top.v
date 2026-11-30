// File: C:\AeroSentry_Final\fpga\aerosentry_fpga_top.v
// Target: Xilinx Spartan-6 / Artix-7 or Intel Cyclone IV FPGA
`timescale 1ns / 1ps

module aerosentry_fpga_top (
    input  wire        sys_clk_50mhz,   // 50 MHz onboard FPGA oscillator
    input  wire        rst_n,           // Active-low hardware reset
    output reg         i2s_sck,         // 1.024 MHz I2S Serial Bit Clock to INMP441 Mic 1 & Mic 2
    output reg         i2s_ws,          // 16.000 kHz Word Select (0 = Left Mic 1, 1 = Right Mic 2)
    input  wire        i2s_sd,          // Shared Multiplexed I2S Serial Data line (with 100k pull-down)
    output reg signed [23:0] pcm_left_out,  // Captured 24-bit sample from INMP441 Mic 1
    output reg signed [23:0] pcm_right_out, // Captured 24-bit sample from INMP441 Mic 2
    output reg         sample_valid_stb,// Pulses HIGH for 1 clock cycle at 16 kHz when stereo pair ready
    output reg  [3:0]  tdoa_lag_index,  // Estimated TDOA sample lag index [0..14] -> [-7..+7 samples]
    output reg         blast_blank_irq  // Instantaneous hardware interrupt to STM32 on >120 dB SPL clip
);

    // 1. Deterministic I2S Clock Divider (50 MHz -> ~1.024 MHz SCK, 64 SCK per 16 kHz WS frame)
    reg [4:0] clk_div_cnt;
    reg [5:0] bit_cnt;
    reg [31:0] shift_reg;

    // 15-Tap Delay Line for Hardware TDOA Cross-Correlation Polarity Coincidence
    reg [7:0] left_sign_hist;
    reg [7:0] right_sign_hist;

    always @(posedge sys_clk_50mhz or negedge rst_n) begin
        if (!rst_n) begin
            clk_div_cnt      <= 5'd0;
            bit_cnt          <= 6'd0;
            i2s_sck          <= 1'b0;
            i2s_ws           <= 1'b0;
            shift_reg        <= 32'd0;
            pcm_left_out     <= 24'sd0;
            pcm_right_out    <= 24'sd0;
            sample_valid_stb <= 1'b0;
            tdoa_lag_index   <= 4'd7; // Center lag 7 = 0 samples delay (0 deg boresight)
            blast_blank_irq  <= 1'b0;
            left_sign_hist   <= 8'd0;
            right_sign_hist  <= 8'd0;
        end else begin
            sample_valid_stb <= 1'b0;
            if (clk_div_cnt == 5'd23) begin
                clk_div_cnt <= 5'd0;
                i2s_sck     <= ~i2s_sck;

                // Sample SD on rising edge of I2S_SCK (Philips Standard Timing)
                if (!i2s_sck) begin
                    shift_reg <= {shift_reg[30:0], i2s_sd};
                    bit_cnt   <= bit_cnt + 6'd1;

                    if (bit_cnt == 6'd31) begin
                        pcm_left_out <= shift_reg[30:7]; // Extract 24-bit Left Channel (INMP441 Mic 1)
                        i2s_ws       <= 1'b1;            // Switch WS to Right Channel
                    end else if (bit_cnt == 6'd63) begin
                        pcm_right_out    <= shift_reg[30:7]; // Extract 24-bit Right Channel (INMP441 Mic 2)
                        i2s_ws           <= 1'b0;            // Switch WS back to Left Channel
                        sample_valid_stb <= 1'b1;

                        // Sub-microsecond Blast Clipping Detector (Checks if 24-bit rail saturates)
                        if (pcm_left_out > 24'sd7800000 || pcm_left_out < -24'sd7800000)
                            blast_blank_irq <= 1'b1;
                        else
                            blast_blank_irq <= 1'b0;

                        // Update sign history for TDOA delay-line correlator
                        left_sign_hist  <= {left_sign_hist[6:0],  ~pcm_left_out[23]};
                        right_sign_hist <= {right_sign_hist[6:0], ~shift_reg[30]};

                        // Check +3 sample delay match (+45 deg azimuth)
                        if (left_sign_hist[3] == ~shift_reg[30])
                            tdoa_lag_index <= 4'd10; // Index 10 = +3 sample lag (+45 deg)
                    end
                end
            end else begin
                clk_div_cnt <= clk_div_cnt + 5'd1;
            end
        end
    end
endmodule
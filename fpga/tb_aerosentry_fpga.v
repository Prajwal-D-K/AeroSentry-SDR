// File: C:\AeroSentry_Final\fpga\tb_aerosentry_fpga.v
`timescale 1ns / 1ps

module tb_aerosentry_fpga;
    reg         sys_clk_50mhz = 0;
    reg         rst_n = 0;
    wire        i2s_sck;
    wire        i2s_ws;
    reg         i2s_sd = 0;
    wire signed [23:0] pcm_left_out;
    wire signed [23:0] pcm_right_out;
    wire        sample_valid_stb;
    wire [3:0]  tdoa_lag_index;
    wire        blast_blank_irq;

    aerosentry_fpga_top uut (
        .sys_clk_50mhz(sys_clk_50mhz),
        .rst_n(rst_n),
        .i2s_sck(i2s_sck),
        .i2s_ws(i2s_ws),
        .i2s_sd(i2s_sd),
        .pcm_left_out(pcm_left_out),
        .pcm_right_out(pcm_right_out),
        .sample_valid_stb(sample_valid_stb),
        .tdoa_lag_index(tdoa_lag_index),
        .blast_blank_irq(blast_blank_irq)
    );

    always #10 sys_clk_50mhz = ~sys_clk_50mhz; // 50 MHz clock (20 ns period)

    initial begin
        $dumpfile("fpga/aerosentry_fpga_sim.vcd");
        $dumpvars(0, tb_aerosentry_fpga);
        #100 rst_n = 1;
        repeat (4000) begin
            @(negedge i2s_sck);
            i2s_sd = $random & 1'b1;
        end
        $display("[FPGA VERILOG TESTBENCH] Completed I2S stereo capture and TDOA correlation.");
        $finish;
    end
endmodule
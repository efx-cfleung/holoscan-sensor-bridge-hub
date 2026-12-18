// SPDX-FileCopyrightText: Copyright (c) 2013-2026 Efinix Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Arbitrate host APB transfers with lane 0 PCS signal_ok updates. The boot ROM
// must have completed and cleared signal_ok before enabling this arbiter.
module serdes_apb_arbiter #(
    // At 100 MHz this exceeds the 117.4 us initial CDR recovery maximum.
    parameter integer LOCK_DELAY_CYCLES = 12000
) (
    input  logic        clk,
    input  logic        rstn,
    input  logic        enable,
    input  logic        phy_init_done,
    input  logic        rx_signal_detect,
    output logic        error,

    input  logic        host_psel,
    input  logic        host_penable,
    input  logic        host_pwrite,
    input  logic [23:0] host_paddr,
    input  logic [31:0] host_pwdata,
    output logic        host_pready,
    output logic [31:0] host_prdata,
    output logic        host_pslverr,

    output logic        psel,
    output logic        penable,
    output logic        pwrite,
    output logic [23:0] paddr,
    output logic [31:0] pwdata,
    input  logic        pready,
    input  logic [31:0] prdata,
    input  logic        pslverr
);

localparam logic [23:0] PCS_LANE0_CONTROL = 24'hC00000;
localparam integer COUNT_W = (LOCK_DELAY_CYCLES < 2) ? 1 : $clog2(LOCK_DELAY_CYCLES + 1);
localparam logic [COUNT_W-1:0] LOCK_DELAY = COUNT_W'(LOCK_DELAY_CYCLES);
typedef enum logic [2:0] {
    IDLE, HOST_SETUP, HOST_ACCESS, READ_SETUP, READ_ACCESS, WRITE_DECIDE,
    WRITE_SETUP, WRITE_ACCESS
} state_t;
state_t state;

(* async_reg = "true" *) logic phy_meta, phy_sync;
(* async_reg = "true" *) logic detect_meta, detect_sync;
logic [COUNT_W-1:0] lock_count;
logic signal_applied, target_signal;
logic [31:0] control_value;
wire lock_ready = phy_sync && detect_sync && (lock_count == LOCK_DELAY);

always_ff @(posedge clk or negedge rstn) begin
    if (!rstn) begin
        phy_meta <= 1'b0;
        phy_sync <= 1'b0;
        detect_meta <= 1'b0;
        detect_sync <= 1'b0;
        lock_count <= '0;
    end else begin
        phy_meta <= phy_init_done;
        phy_sync <= phy_meta;
        detect_meta <= rx_signal_detect;
        detect_sync <= detect_meta;
        if (!enable || !phy_sync || !detect_sync)
            lock_count <= '0;
        else if (lock_count < LOCK_DELAY)
            lock_count <= lock_count + 1'b1;
    end
end

always_comb begin
    psel = 1'b0;
    penable = 1'b0;
    pwrite = 1'b0;
    paddr = PCS_LANE0_CONTROL;
    pwdata = control_value;
    host_pready = 1'b0;
    host_prdata = prdata;
    host_pslverr = 1'b0;
    case (state)
        HOST_SETUP, HOST_ACCESS: begin
            psel = host_psel;
            penable = (state == HOST_ACCESS) && host_penable;
            pwrite = host_pwrite;
            paddr = host_paddr;
            pwdata = host_pwdata;
            host_pready = (state == HOST_ACCESS) && pready;
            host_pslverr = (state == HOST_ACCESS) && pready && pslverr;
        end
        READ_SETUP, READ_ACCESS: begin
            psel = 1'b1;
            penable = (state == READ_ACCESS);
        end
        WRITE_SETUP, WRITE_ACCESS: begin
            psel = 1'b1;
            penable = (state == WRITE_ACCESS);
            pwrite = 1'b1;
        end
        default: begin end
    endcase
end

always_ff @(posedge clk or negedge rstn) begin
    if (!rstn) begin
        state <= IDLE;
        signal_applied <= 1'b0;
        target_signal <= 1'b0;
        control_value <= '0;
        error <= 1'b0;
    end else if (!enable) begin
        state <= IDLE;
        signal_applied <= 1'b0;
        target_signal <= 1'b0;
        error <= 1'b0;
    end else begin
        case (state)
            IDLE: begin
                if (!error && lock_ready != signal_applied) begin
                    state <= READ_SETUP;
                end else if (host_psel) begin
                    state <= HOST_SETUP;
                end
            end
            HOST_SETUP: state <= HOST_ACCESS;
            HOST_ACCESS: begin
                if (host_psel && host_penable && pready) begin
                    if (!pslverr && host_pwrite && host_paddr == PCS_LANE0_CONTROL)
                        signal_applied <= host_pwdata[0];
                    state <= IDLE;
                end
            end
            READ_SETUP: state <= READ_ACCESS;
            READ_ACCESS: begin
                if (pready) begin
                    if (pslverr) begin
                        error <= 1'b1;
                        state <= IDLE;
                    end else begin
                        control_value <= prdata;
                        state <= WRITE_DECIDE;
                    end
                end
            end
            WRITE_DECIDE: begin
                // Allow synchronized signal changes on read completion to settle.
                target_signal <= lock_ready;
                control_value[0] <= lock_ready;
                state <= WRITE_SETUP;
            end
            WRITE_SETUP: state <= WRITE_ACCESS;
            WRITE_ACCESS: begin
                if (pready) begin
                    if (pslverr)
                        error <= 1'b1;
                    else
                        signal_applied <= target_signal;
                    state <= IDLE;
                end
            end
            default: state <= IDLE;
        endcase
    end
end

endmodule

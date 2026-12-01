`timescale 1 ns / 1 ps

module snn_128x10_axi_lite # (
    parameter integer C_S_AXI_DATA_WIDTH = 32,
    parameter integer C_S_AXI_ADDR_WIDTH = 6
)(
    input wire  S_AXI_ACLK,
    input wire  S_AXI_ARESETN,
    input wire [31:0] slv_reg0, // Control: [0]=start_step, [1]=reset_net, [2]=write_weight
    input wire [31:0] slv_reg1, // Input Spikes [31:0]
    input wire [31:0] slv_reg2, // Input Spikes [63:32]
    input wire [31:0] slv_reg3, // Input Spikes [95:64]
    input wire [31:0] slv_reg4, // Input Spikes [127:96]
    input wire [31:0] slv_reg5, // Weight Write: [23:16]=in_idx(0~127), [15:8]=out_idx(0~9), [7:0]=weight_val
    output reg [31:0] slv_reg6, // Status: [0]=done, [15:8]=total_cycles (실제 소요 ACCUM 사이클)
    output reg [31:0] slv_reg7  // Output: [9:0]=output_spikes (10개 클래스 발화 결과)
);

    // 1. 하드웨어 파라미터 및 메모리 선언
    localparam signed [15:0] THRESHOLD = 16'd64; // 1.0을 64(2^6)로 스케일링한 임계값

    // RRAM Crossbar Array 가중치 메모리 (128 x 10, 8-bit Signed)
    reg signed [7:0] weight_mem [0:127][0:9];

    // 10개 출력 뉴런의 막전위 (Membrane Potential)
    reg signed [15:0] v_mem [0:9];

    // 128-bit 입력 스파이크 통합
    wire [127:0] spike_in = {slv_reg4, slv_reg3, slv_reg2, slv_reg1};

    // 상태 머신 (FSM) 정의
    localparam IDLE  = 2'd0,
               DECAY = 2'd1,
               ACCUM = 2'd2,
               FIRE  = 2'd3;

    reg [1:0] state;
    reg [6:0] idx;          // 0 ~ 127 현재 연산 대상 스파이크 인덱스 (선행 로드됨)
    reg [7:0] cycle_count;  // 실제 소요 ACCUM 클럭 측정기
    integer i;

    // [추가] True Zero-Skipping용 잔여 스파이크 비트맵 및 16x8 계층형 Priority Encoder
    reg [127:0] rem_spikes;
    reg [15:0]  grp_valid;
    reg [47:0]  grp_idx;    // 16개 그룹 x 3-bit (packed)
    reg [3:0]   sel_grp;
    reg [6:0]   next_idx;
    reg         has_spike;
    integer     g, b;

    always @(*) begin
        for (g = 0; g < 16; g = g + 1) begin
            grp_valid[g]      = |rem_spikes[g*8 +: 8];
            grp_idx[g*3 +: 3] = 3'd0;
            for (b = 7; b >= 0; b = b - 1) begin
                if (rem_spikes[g*8 + b]) grp_idx[g*3 +: 3] = b[2:0];
            end
        end

        has_spike = |grp_valid;
        sel_grp   = 4'd0;
        for (g = 15; g >= 0; g = g - 1) begin
            if (grp_valid[g]) sel_grp = g[3:0];
        end

        next_idx = {sel_grp, grp_idx[sel_grp*3 +: 3]};
    end

    // 2. 가중치 쓰기 로직 (Python에서 계산된 HfO2 물리 가중치 업로드)
    always @(posedge S_AXI_ACLK) begin
        if (slv_reg0[2]) begin
            weight_mem[slv_reg5[23:16]][slv_reg5[15:8]] <= slv_reg5[7:0];
        end
    end

    // 3. SNN 연산 코어 (LIF + True Zero-Skipping FSM)
    always @(posedge S_AXI_ACLK) begin
        if (!S_AXI_ARESETN || slv_reg0[1]) begin
            state <= IDLE;
            slv_reg6 <= 0;
            slv_reg7 <= 0;
            idx <= 0;
            cycle_count <= 0;
            rem_spikes <= 128'd0;
            for (i = 0; i < 10; i = i + 1) v_mem[i] <= 0;
        end else begin
            case (state)
                IDLE: begin
                    if (slv_reg0[0]) begin // 1 Time-step 연산 시작
                        state <= DECAY;
                        rem_spikes <= spike_in; // [수정] 128-bit 입력 스파이크 래치
                        cycle_count <= 0;
                        slv_reg6[0] <= 0;
                    end
                end

                // LIFNode(tau=2.0) 감쇠 + 첫 번째 '1' 스파이크 인덱스 선행 탐색
                DECAY: begin
                    for (i = 0; i < 10; i = i + 1) begin
                        v_mem[i] <= v_mem[i] >>> 1;
                    end
                    if (has_spike) begin
                        idx <= next_idx;
                        rem_spikes <= rem_spikes & (rem_spikes - 128'd1); // 최하위 '1' 제거
                        state <= ACCUM;
                    end else begin
                        state <= FIRE; // 활성 스파이크가 0개면 ACCUM 즉시 스킵
                    end
                end

                // [수정] True Zero-Skipping 누적 연산 (0 스파이크 사이클 완전 생략)
                ACCUM: begin
                    // 1) 선행 로드된 idx로 10개 출력 뉴런 동시 누적
                    for (i = 0; i < 10; i = i + 1) begin
                        v_mem[i] <= v_mem[i] + weight_mem[idx][i];
                    end
                    cycle_count <= cycle_count + 1;

                    // 2) 다음 '1' 스파이크 병렬 탐색 (없으면 즉시 FIRE 전환)
                    if (has_spike) begin
                        idx <= next_idx;
                        rem_spikes <= rem_spikes & (rem_spikes - 128'd1);
                    end else begin
                        state <= FIRE;
                    end
                end

                // 발화(Fire) 및 Hard Reset
                FIRE: begin
                    for (i = 0; i < 10; i = i + 1) begin
                        if (v_mem[i] >= THRESHOLD) begin
                            slv_reg7[i] <= 1'b1;
                            v_mem[i] <= 0;
                        end else begin
                            slv_reg7[i] <= 1'b0;
                        end
                    end
                    slv_reg6[0] <= 1'b1;
                    slv_reg6[15:8] <= cycle_count;
                    state <= IDLE;
                end
            endcase
        end
    end
endmodule
`timescale 1 ns / 1 ps

module tb_snn();
    reg clk;
    reg rst_n;
    reg [31:0] slv_reg0, slv_reg1, slv_reg2, slv_reg3, slv_reg4, slv_reg5;
    wire [31:0] slv_reg6, slv_reg7;

    // SNN 128x10 하드웨어 코어 연결
    snn_128x10_axi_lite uut (
        .S_AXI_ACLK(clk),
        .S_AXI_ARESETN(rst_n),
        .slv_reg0(slv_reg0), .slv_reg1(slv_reg1), .slv_reg2(slv_reg2),
        .slv_reg3(slv_reg3), .slv_reg4(slv_reg4), .slv_reg5(slv_reg5),
        .slv_reg6(slv_reg6), .slv_reg7(slv_reg7)
    );

    // 100MHz 클럭 (10ns 주기)
    always #5 clk = ~clk;

    // Python에서 추출한 .mem 파일을 담을 테스트벤치 버퍼
    reg [7:0]  w_buf [0:1279];
    reg [31:0] s_buf [0:15];
    integer in_idx, out_idx, t, i;
    integer spike_counts [0:9];

    initial begin
        // 1. 추출된 실제 데이터 파일 로드
        $readmemh("weights_128x10.mem", w_buf);
        $readmemh("test_spikes.mem", s_buf);

        clk = 0; rst_n = 0;
        slv_reg0 = 0; slv_reg1 = 0; slv_reg2 = 0;
        slv_reg3 = 0; slv_reg4 = 0; slv_reg5 = 0;
        for (i = 0; i < 10; i = i + 1) spike_counts[i] = 0;

        #20 rst_n = 1; // 리셋 해제

        // 2. AXI-Lite(slv_reg5)를 통해 1,280개 RRAM 가중치 하드웨어 업로드
        for (in_idx = 0; in_idx < 128; in_idx = in_idx + 1) begin
            for (out_idx = 0; out_idx < 10; out_idx = out_idx + 1) begin
                @(posedge clk);
                slv_reg5 <= (in_idx << 16) | (out_idx << 8) | w_buf[in_idx*10 + out_idx];
                slv_reg0 <= 32'h04; // write_weight = 1
                @(posedge clk);
                slv_reg0 <= 32'h00;
            end
        end

        // 3. 네트워크 초기화 (functional.reset_net 대응)
        @(posedge clk); slv_reg0 <= 32'h02;
        @(posedge clk); slv_reg0 <= 32'h00;

        // 4. T=4 타임스텝 동안 실제 MNIST 스파이크 주입 및 추론 실행
        for (t = 0; t < 4; t = t + 1) begin
            @(posedge clk);
            slv_reg1 <= s_buf[t*4 + 0];
            slv_reg2 <= s_buf[t*4 + 1];
            slv_reg3 <= s_buf[t*4 + 2];
            slv_reg4 <= s_buf[t*4 + 3];
            slv_reg0 <= 32'h01; // start_step = 1
            @(posedge clk);
            slv_reg0 <= 32'h00;

            // 하드웨어 연산 완료(slv_reg6[0] == 1) 대기
            wait(slv_reg6[0] == 1'b0);
            wait(slv_reg6[0] == 1'b1);
            @(posedge clk);

            $display("[Time-Step %0d] Active Spikes (Zero-Skip Cycles): %0d / 128 | Output Spikes (9~0): %b", 
                     t, slv_reg6[15:8], slv_reg7[9:0]);

            for (i = 0; i < 10; i = i + 1) begin
                if (slv_reg7[i]) spike_counts[i] = spike_counts[i] + 1;
            end
            #20;
        end

        // 5. 최종 분류 결과 요약 출력
        $display("==========================================");
        for (i = 0; i < 10; i = i + 1) begin
            $display("Class %0d Total Spikes: %0d", i, spike_counts[i]);
        end
        $display("==========================================");
        $finish;
    end
endmodule
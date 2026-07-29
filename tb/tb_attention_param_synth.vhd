library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.textio.all;
use work.attention_pkg_synth.all;
use work.param_golden_pkg.all;
use work.param_config_pkg.all;
entity tb_attention_param_synth is
end entity tb_attention_param_synth;
architecture sim of tb_attention_param_synth is
    constant CLK_PERIOD : time := 10 ns;
    constant TOL        : integer := 40;
    signal clk, rst, start, done : std_logic := '0';
    signal x_in  : matrix_t := (others => (others => (others => '0')));
    signal wq_in, wk_in, wv_in : weight_t := (others => (others => (others => '0')));
    signal attn_out : outmat_t;
    signal sim_finished : boolean := false;
    file metrics_file : text open write_mode is "sim/param_metrics_synth.csv";
begin
    dut : entity work.attention_top_synth
        generic map (
            G_SEQ_LEN     => P_SEQ_LEN,
            G_D_MODEL     => P_D_MODEL,
            G_D_K         => P_D_K,
            G_PARALLEL    => P_PARALLEL,
            G_INV_SQRT_DK => to_signed(INV_SQRT_DK_INT, DATA_WIDTH)
        )
        port map (
            clk => clk, rst => rst, start => start, done => done,
            x_in => x_in, wq_in => wq_in, wk_in => wk_in, wv_in => wv_in,
            attn_out => attn_out
        );
    clk_proc : process
    begin
        while not sim_finished loop
            clk <= '0'; wait for CLK_PERIOD/2;
            clk <= '1'; wait for CLK_PERIOD/2;
        end loop;
        wait;
    end process;
    stim_proc : process
        variable l, lm : line;
        variable errors, diff : integer := 0;
        variable lat_cycles : integer := 0;
        variable lat_ns     : real;
        variable throughput : real;
    begin
        for i in 0 to P_SEQ_LEN - 1 loop
            for j in 0 to P_D_MODEL - 1 loop
                x_in(i)(j)  <= to_signed(X_INIT(i, j), DATA_WIDTH);
            end loop;
        end loop;
        for i in 0 to P_D_MODEL - 1 loop
            for j in 0 to P_D_K - 1 loop
                wq_in(i)(j) <= to_signed(WQ_INIT(i, j), DATA_WIDTH);
                wk_in(i)(j) <= to_signed(WK_INIT(i, j), DATA_WIDTH);
                wv_in(i)(j) <= to_signed(WV_INIT(i, j), DATA_WIDTH);
            end loop;
        end loop;
        rst <= '1'; wait for CLK_PERIOD * 2;
        rst <= '0'; wait for CLK_PERIOD;
        start <= '1';
        wait for CLK_PERIOD;
        start <= '0';
        lat_cycles := 1;
        while done = '0' loop
            wait for CLK_PERIOD;
            lat_cycles := lat_cycles + 1;
        end loop;
        wait for CLK_PERIOD;
        lat_ns     := real(lat_cycles) * real(CLK_PERIOD / 1 ns);
        throughput := 1.0e9 / lat_ns;
        write(l, string'("[param seq_len=")); write(l, P_SEQ_LEN);
        write(l, string'(" d_model=")); write(l, P_D_MODEL);
        write(l, string'(" d_k=")); write(l, P_D_K);
        write(l, string'(" parallel=")); write(l, P_PARALLEL);
        write(l, string'("] latencia = ")); write(l, lat_cycles);
        write(l, string'(" ciclos = ")); write(l, lat_ns);
        write(l, string'(" ns  |  throughput ~= ")); write(l, throughput);
        write(l, string'(" inferencias/s"));
        writeline(output, l);
        write(lm, string'("metric,value,unit")); writeline(metrics_file, lm);
        write(lm, string'("seq_len,")); write(lm, P_SEQ_LEN); write(lm, string'(",dim"));
        writeline(metrics_file, lm);
        write(lm, string'("d_model,")); write(lm, P_D_MODEL); write(lm, string'(",dim"));
        writeline(metrics_file, lm);
        write(lm, string'("d_k,")); write(lm, P_D_K); write(lm, string'(",dim"));
        writeline(metrics_file, lm);
        write(lm, string'("parallel,")); write(lm, P_PARALLEL); write(lm, string'(",count"));
        writeline(metrics_file, lm);
        write(lm, string'("latency_cycles,")); write(lm, lat_cycles); write(lm, string'(",cycles"));
        writeline(metrics_file, lm);
        write(lm, string'("latency_ns,")); write(lm, lat_ns); write(lm, string'(",ns"));
        writeline(metrics_file, lm);
        write(lm, string'("throughput,")); write(lm, throughput); write(lm, string'(",inferencias/s"));
        writeline(metrics_file, lm);
        for i in 0 to P_SEQ_LEN - 1 loop
            for j in 0 to P_D_K - 1 loop
                diff := abs(to_integer(attn_out(i)(j)) - OUTPUT_EXPECTED(i, j));
                if diff > TOL then
                    write(l, string'("FAIL OUT[")); write(l, i); write(l, string'("]["));
                    write(l, j); write(l, string'("] = ")); write(l, to_integer(attn_out(i)(j)));
                    write(l, string'(" esperado = ")); write(l, OUTPUT_EXPECTED(i, j));
                    write(l, string'(" diff = ")); write(l, diff);
                    writeline(output, l);
                    errors := errors + 1;
                end if;
            end loop;
        end loop;
        write(lm, string'("errors,")); write(lm, errors); write(lm, string'(",count"));
        writeline(metrics_file, lm);
        if errors = 0 then
            write(l, string'("PASS: configuracao parametrizada dentro da tolerancia"));
            writeline(output, l);
        else
            write(l, string'("TOTAL DE ERROS: ")); write(l, errors); writeline(output, l);
            assert false report "Teste parametrizado FALHOU" severity error;
        end if;
        sim_finished <= true;
        wait;
    end process;
end architecture sim;

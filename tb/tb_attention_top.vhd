library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.textio.all;
use work.attention_pkg.all;
use work.golden_data_pkg.all;
entity tb_attention_top is
end entity tb_attention_top;
architecture sim of tb_attention_top is
    constant CLK_PERIOD : time := 10 ns;
    constant TOL        : integer := 25;
    signal clk, rst, start, done : std_logic := '0';
    signal x_in  : matrix_t := (others => (others => (others => '0')));
    signal wq_in, wk_in, wv_in : weight_t := (others => (others => (others => '0')));
    signal attn_out : outmat_t;
    signal sim_finished : boolean := false;
    file metrics_file : text open write_mode is "sim/metrics.csv";
begin
    dut : entity work.attention_top
        generic map (
            G_SEQ_LEN => 4, G_D_MODEL => 4, G_D_K => 4, G_PARALLEL => 4,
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
        for i in 0 to 3 loop
            for j in 0 to 3 loop
                x_in(i)(j)  <= to_signed(X_INIT(i, j), DATA_WIDTH);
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
        write(l, string'("[attention_top] latencia = "));
        write(l, lat_cycles);
        write(l, string'(" ciclos = "));
        write(l, lat_ns);
        write(l, string'(" ns @ "));
        write(l, integer(1.0e9 / real(CLK_PERIOD / 1 ns)));
        write(l, string'(" Hz  |  throughput ~= "));
        write(l, throughput);
        write(l, string'(" inferencias/s (sem pipelining entre chamadas)"));
        writeline(output, l);
        write(lm, string'("metric,value,unit")); writeline(metrics_file, lm);
        write(lm, string'("latency_cycles,")); write(lm, lat_cycles); write(lm, string'(",cycles"));
        writeline(metrics_file, lm);
        write(lm, string'("latency_ns,")); write(lm, lat_ns); write(lm, string'(",ns"));
        writeline(metrics_file, lm);
        write(lm, string'("clk_period_ns,")); write(lm, real(CLK_PERIOD / 1 ns)); write(lm, string'(",ns"));
        writeline(metrics_file, lm);
        write(lm, string'("throughput,")); write(lm, throughput); write(lm, string'(",inferencias/s"));
        writeline(metrics_file, lm);
        for i in 0 to 3 loop
            for j in 0 to 3 loop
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
            write(l, string'("PASS: pipeline de atencao completo dentro da tolerancia"));
            writeline(output, l);
        else
            write(l, string'("TOTAL DE ERROS: ")); write(l, errors); writeline(output, l);
            assert false report "Teste end-to-end FALHOU" severity error;
        end if;
        sim_finished <= true;
        wait;
    end process;
end architecture sim;

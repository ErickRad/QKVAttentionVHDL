library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.textio.all;
use work.attention_pkg.all;
use work.golden_data_pkg.all;
entity tb_scale_softmax is
end entity tb_scale_softmax;
architecture sim of tb_scale_softmax is
    constant CLK_PERIOD : time := 10 ns;
    constant TOL        : integer := 15;
    signal clk, rst, start, done : std_logic := '0';
    signal scores_in    : outmat_t := (others => (others => (others => '0')));
    signal weights_out  : outmat_t;
    signal sim_finished : boolean := false;
begin
    dut : entity work.scale_softmax
        generic map (G_SEQ_LEN => 4, G_INV_SQRT_DK => to_signed(INV_SQRT_DK_INT, DATA_WIDTH))
        port map (clk => clk, rst => rst, start => start, done => done,
                   scores_in => scores_in, weights_out => weights_out);
    clk_proc : process
    begin
        while not sim_finished loop
            clk <= '0'; wait for CLK_PERIOD/2;
            clk <= '1'; wait for CLK_PERIOD/2;
        end loop;
        wait;
    end process;
    stim_proc : process
        variable l : line;
        variable errors, diff : integer := 0;
        variable lat : integer;
    begin
        for i in 0 to 3 loop
            for j in 0 to 3 loop
                scores_in(i)(j) <= to_signed(SCORES_EXPECTED(i, j), DATA_WIDTH);
            end loop;
        end loop;
        rst <= '1'; wait for CLK_PERIOD * 2;
        rst <= '0'; wait for CLK_PERIOD;
        start <= '1';
        wait for CLK_PERIOD;
        start <= '0';
        lat := 1;
        while done = '0' loop
            wait for CLK_PERIOD;
            lat := lat + 1;
        end loop;
        wait for CLK_PERIOD;
        write(l, string'("[scale_softmax] latencia = "));
        write(l, lat);
        write(l, string'(" ciclos ("));
        write(l, integer(real(lat) * real(CLK_PERIOD / 1 ns)));
        write(l, string'(" ns @ 100MHz)"));
        writeline(output, l);
        for i in 0 to 3 loop
            for j in 0 to 3 loop
                diff := abs(to_integer(weights_out(i)(j)) - ATTN_WEIGHTS_EXPECTED(i, j));
                if diff > TOL then
                    write(l, string'("FAIL W[")); write(l, i); write(l, string'("]["));
                    write(l, j); write(l, string'("] = ")); write(l, to_integer(weights_out(i)(j)));
                    write(l, string'(" esperado = ")); write(l, ATTN_WEIGHTS_EXPECTED(i, j));
                    write(l, string'(" diff = ")); write(l, diff);
                    writeline(output, l);
                    errors := errors + 1;
                end if;
            end loop;
        end loop;
        if errors = 0 then
            write(l, string'("PASS: softmax aproximado dentro da tolerancia")); writeline(output, l);
        else
            write(l, string'("TOTAL DE ERROS: ")); write(l, errors); writeline(output, l);
            assert false report "Teste de softmax FALHOU" severity error;
        end if;
        sim_finished <= true;
        wait;
    end process;
end architecture sim;

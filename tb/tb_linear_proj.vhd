library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.textio.all;
use work.attention_pkg.all;
entity tb_linear_proj is
end entity tb_linear_proj;
architecture sim of tb_linear_proj is
    constant CLK_PERIOD : time := 10 ns;
    constant TOL        : integer := 2;
    signal clk   : std_logic := '0';
    signal rst   : std_logic := '1';
    signal start : std_logic := '0';
    signal done  : std_logic;
    signal x_in  : matrix_t := (others => (others => (others => '0')));
    signal w_in  : weight_t := (others => (others => (others => '0')));
    signal q_out : outmat_t;
    signal sim_finished : boolean := false;
    type x_init_t is array (0 to 3, 0 to 3) of integer;
    constant X_INIT : x_init_t := (
        (-129,  462,  238,  101),
        (-352, -352, -453,  375),
        ( 103,  213, -491,  481),
        ( 340, -295, -326, -324)
    );
    constant W_INIT : x_init_t := (
        (-100,   13,  -35, -107),
        (  57, -185, -106,  -68),
        ( -23,  146, -154,    7),
        (  47, -232,   55, -169)
    );
    constant Q_EXPECTED : x_init_t := (
        ( 152, -296, -296, -130),
        ( 168, -362,  547,  -19),
        ( 139, -865,  296, -431),
        (-231,  338,  202,  141)
    );
begin
    dut : entity work.linear_proj
        generic map (
            G_SEQ_LEN  => 4,
            G_D_MODEL  => 4,
            G_D_K      => 4,
            G_PARALLEL => 4
        )
        port map (
            clk   => clk,
            rst   => rst,
            start => start,
            done  => done,
            x_in  => x_in,
            w_in  => w_in,
            q_out => q_out
        );
    clk_proc : process
    begin
        while not sim_finished loop
            clk <= '0';
            wait for CLK_PERIOD/2;
            clk <= '1';
            wait for CLK_PERIOD/2;
        end loop;
        wait;
    end process;
    stim_proc : process
        variable l : line;
        variable errors : integer := 0;
        variable diff    : integer;
    begin
        for i in 0 to 3 loop
            for j in 0 to 3 loop
                x_in(i)(j) <= to_signed(X_INIT(i, j), DATA_WIDTH);
                w_in(i)(j) <= to_signed(W_INIT(i, j), DATA_WIDTH);
            end loop;
        end loop;
        rst <= '1';
        wait for CLK_PERIOD * 2;
        rst <= '0';
        wait for CLK_PERIOD;
        start <= '1';
        wait for CLK_PERIOD;
        start <= '0';
        wait until done = '1';
        wait for CLK_PERIOD;
        for i in 0 to 3 loop
            for j in 0 to 3 loop
                diff := abs(to_integer(q_out(i)(j)) - Q_EXPECTED(i, j));
                if diff > TOL then
                    write(l, string'("FAIL Q[") );
                    write(l, i);
                    write(l, string'("]["));
                    write(l, j);
                    write(l, string'("] = "));
                    write(l, to_integer(q_out(i)(j)));
                    write(l, string'(" esperado = "));
                    write(l, Q_EXPECTED(i, j));
                    write(l, string'(" diff = "));
                    write(l, diff);
                    writeline(output, l);
                    errors := errors + 1;
                end if;
            end loop;
        end loop;
        if errors = 0 then
            write(l, string'("PASS: todos os elementos de Q dentro da tolerancia (<= 2 LSB)"));
            writeline(output, l);
        else
            write(l, string'("TOTAL DE ERROS: "));
            write(l, errors);
            writeline(output, l);
            assert false report "Teste FALHOU" severity error;
        end if;
        sim_finished <= true;
        wait;
    end process;
end architecture sim;

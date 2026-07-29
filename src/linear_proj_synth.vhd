library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.attention_pkg_synth.all;
entity linear_proj_synth is
    generic (
        G_SEQ_LEN  : integer := 4;
        G_D_MODEL  : integer := 4;
        G_D_K      : integer := 4;
        G_PARALLEL : integer := 4
    );
    port (
        clk     : in  std_logic;
        rst     : in  std_logic;
        start   : in  std_logic;
        done    : out std_logic;
        x_in    : in  matrix_t;
        w_in    : in  weight_t;
        q_out   : out outmat_t
    );
end entity linear_proj_synth;
architecture rtl of linear_proj_synth is
    type state_t is (IDLE, CLEAR, ACCUM, LATCH, DONE_ST);
    signal state : state_t := IDLE;
    signal row_cnt  : integer range 0 to MAX_SEQ_LEN-1 := 0;
    signal col_base : integer range 0 to MAX_D_K-1      := 0;
    signal k_cnt    : integer range 0 to MAX_D_MODEL     := 0;
    signal clear_acc, mac_enable : std_logic := '0';
    signal a_bus : data_t;
    signal b_bus : data_t_array(0 to MAX_PARALLEL-1);
    signal acc_bus : acc_array(0 to MAX_PARALLEL-1);
    signal q_reg : outmat_t;
begin
    a_bus <= x_in(row_cnt)(k_cnt) when k_cnt < G_D_MODEL else (others => '0');
    gen_mac : for p in 0 to MAX_PARALLEL-1 generate
        signal col_idx : integer range 0 to (MAX_D_K + MAX_PARALLEL) := 0;
        signal lane_en : std_logic := '0';
    begin
        col_idx <= col_base + p;
        lane_en <= mac_enable when (p < G_PARALLEL and col_idx < G_D_K) else '0';
        b_bus(p) <= w_in(k_cnt)(col_idx) when (k_cnt < G_D_MODEL and col_idx < G_D_K)
                    else (others => '0');
        u_mac : entity work.mac_unit_synth
            port map (
                clk       => clk,
                rst       => rst,
                clear_acc => clear_acc,
                enable    => lane_en,
                a_in      => a_bus,
                b_in      => b_bus(p),
                acc_out   => acc_bus(p)
            );
    end generate gen_mac;
    process(clk, rst)
    begin
        if rst = '1' then
            state    <= IDLE;
            row_cnt  <= 0;
            col_base <= 0;
            k_cnt    <= 0;
            clear_acc <= '0';
            mac_enable <= '0';
            done <= '0';
            q_reg <= (others => (others => (others => '0')));
        elsif rising_edge(clk) then
            done <= '0';
            case state is
                when IDLE =>
                    clear_acc  <= '0';
                    mac_enable <= '0';
                    if start = '1' then
                        row_cnt  <= 0;
                        col_base <= 0;
                        k_cnt    <= 0;
                        clear_acc  <= '1';
                        state    <= CLEAR;
                    end if;
                when CLEAR =>
                    clear_acc  <= '0';
                    mac_enable <= '1';
                    k_cnt      <= 0;
                    state      <= ACCUM;
                when ACCUM =>
                    clear_acc  <= '0';
                    mac_enable <= '1';
                    if k_cnt = G_D_MODEL - 1 then
                        state <= LATCH;
                    end if;
                    k_cnt <= k_cnt + 1;
                when LATCH =>
                    clear_acc  <= '1';
                    mac_enable <= '0';
                    for p in 0 to MAX_PARALLEL-1 loop
                        if p < G_PARALLEL and (col_base + p) < G_D_K then
                            q_reg(row_cnt)(col_base + p) <= saturate(acc_bus(p));
                        end if;
                    end loop;
                    if (col_base + G_PARALLEL) >= G_D_K then
                        col_base <= 0;
                        if row_cnt = G_SEQ_LEN - 1 then
                            state <= DONE_ST;
                        else
                            row_cnt <= row_cnt + 1;
                            state   <= CLEAR;
                        end if;
                    else
                        col_base  <= col_base + G_PARALLEL;
                        state     <= CLEAR;
                    end if;
                when DONE_ST =>
                    done  <= '1';
                    state <= IDLE;
            end case;
        end if;
    end process;
    q_out <= q_reg;
end architecture rtl;

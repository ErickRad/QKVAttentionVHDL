library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.attention_pkg_synth.all;
entity scale_softmax_synth is
    generic (
        G_SEQ_LEN    : integer := 4;
        G_INV_SQRT_DK : data_t := to_signed(128, DATA_WIDTH)
    );
    port (
        clk      : in  std_logic;
        rst      : in  std_logic;
        start    : in  std_logic;
        done     : out std_logic;
        scores_in : in  outmat_t;
        weights_out : out outmat_t
    );
end entity scale_softmax_synth;
architecture rtl of scale_softmax_synth is
    type state_t is (IDLE, SCALE_MAX, EXP_ACC, RECIP, NORMALIZE, DONE_ST);
    signal state : state_t := IDLE;
    signal row_cnt : integer range 0 to MAX_SEQ_LEN-1 := 0;
    signal j_cnt   : integer range 0 to MAX_SEQ_LEN   := 0;
    signal sum_acc   : acc_t  := (others => '0');
    signal recip_val : data_t := (others => '0');
    signal exp_buf   : out_row_t := (others => (others => '0'));
    signal scaled_buf : out_row_t := (others => (others => '0'));
    signal max_val   : data_t := (others => '0');
    signal w_reg : outmat_t := (others => (others => (others => '0')));
begin
    process(clk, rst)
        variable scaled   : data_t;
        variable shifted  : data_t;
        variable exp_val  : data_t;
    begin
        if rst = '1' then
            state    <= IDLE;
            row_cnt  <= 0;
            j_cnt    <= 0;
            sum_acc  <= (others => '0');
            max_val  <= (others => '0');
            done     <= '0';
            w_reg    <= (others => (others => (others => '0')));
        elsif rising_edge(clk) then
            done <= '0';
            case state is
                when IDLE =>
                    if start = '1' then
                        row_cnt <= 0;
                        j_cnt   <= 0;
                        sum_acc <= (others => '0');
                        max_val <= to_signed(-(2**(DATA_WIDTH-1)), DATA_WIDTH);
                        state   <= SCALE_MAX;
                    end if;
                when SCALE_MAX =>
                    scaled := saturate(fixed_mult(scores_in(row_cnt)(j_cnt), G_INV_SQRT_DK));
                    scaled_buf(j_cnt) <= scaled;
                    if scaled > max_val then
                        max_val <= scaled;
                    end if;
                    if j_cnt = G_SEQ_LEN - 1 then
                        j_cnt <= 0;
                        state <= EXP_ACC;
                    else
                        j_cnt <= j_cnt + 1;
                    end if;
                when EXP_ACC =>
                    shifted := saturate(resize(resize(scaled_buf(j_cnt), ACC_WIDTH) - resize(max_val, ACC_WIDTH), ACC_WIDTH));
                    exp_val := approx_exp(shifted);
                    exp_buf(j_cnt) <= exp_val;
                    if j_cnt = 0 then
                        sum_acc <= resize(exp_val, ACC_WIDTH);
                    else
                        sum_acc <= sum_acc + resize(exp_val, ACC_WIDTH);
                    end if;
                    if j_cnt = G_SEQ_LEN - 1 then
                        j_cnt <= 0;
                        state <= RECIP;
                    else
                        j_cnt <= j_cnt + 1;
                    end if;
                when RECIP =>
                    recip_val <= approx_recip(sum_acc);
                    j_cnt     <= 0;
                    state     <= NORMALIZE;
                when NORMALIZE =>
                    w_reg(row_cnt)(j_cnt) <= saturate(fixed_mult(exp_buf(j_cnt), recip_val));
                    if j_cnt = G_SEQ_LEN - 1 then
                        if row_cnt = G_SEQ_LEN - 1 then
                            state <= DONE_ST;
                        else
                            row_cnt <= row_cnt + 1;
                            j_cnt   <= 0;
                            sum_acc <= (others => '0');
                            max_val <= to_signed(-(2**(DATA_WIDTH-1)), DATA_WIDTH);
                            state   <= SCALE_MAX;
                        end if;
                    else
                        j_cnt <= j_cnt + 1;
                    end if;
                when DONE_ST =>
                    done  <= '1';
                    state <= IDLE;
            end case;
        end if;
    end process;
    weights_out <= w_reg;
end architecture rtl;

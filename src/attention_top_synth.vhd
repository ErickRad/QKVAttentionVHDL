library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.attention_pkg_synth.all;
entity attention_top_synth is
    generic (
        G_SEQ_LEN     : integer := 4;
        G_D_MODEL     : integer := 4;
        G_D_K         : integer := 4;
        G_PARALLEL    : integer := 4;
        G_INV_SQRT_DK : data_t  := to_signed(128, DATA_WIDTH)
    );
    port (
        clk    : in  std_logic;
        rst    : in  std_logic;
        start  : in  std_logic;
        done   : out std_logic;
        x_in   : in  matrix_t;
        wq_in  : in  weight_t;
        wk_in  : in  weight_t;
        wv_in  : in  weight_t;
        attn_out : out outmat_t
    );
end entity attention_top_synth;
architecture rtl of attention_top_synth is
    type state_t is (ST_IDLE, ST_WAIT_QKV, ST_START_MM, ST_WAIT_MM, ST_START_SM, ST_WAIT_SM,
                      ST_START_OUT, ST_WAIT_OUT, ST_DONE);
    signal state : state_t := ST_IDLE;
    signal start_q, start_k, start_v : std_logic := '0';
    signal done_q, done_k, done_v    : std_logic;
    signal q_mat, k_mat, v_mat       : outmat_t;
    signal start_mm, done_mm : std_logic := '0';
    signal raw_scores        : outmat_t;
    signal kT                : weight_t;
    signal start_sm, done_sm : std_logic := '0';
    signal attn_weights      : outmat_t;
    signal start_out, done_out : std_logic := '0';
    signal final_out           : outmat_t;
begin
    u_proj_q : entity work.linear_proj_synth
        generic map (G_SEQ_LEN => G_SEQ_LEN, G_D_MODEL => G_D_MODEL,
                     G_D_K => G_D_K, G_PARALLEL => G_PARALLEL)
        port map (clk => clk, rst => rst, start => start_q, done => done_q,
                   x_in => x_in, w_in => wq_in, q_out => q_mat);
    u_proj_k : entity work.linear_proj_synth
        generic map (G_SEQ_LEN => G_SEQ_LEN, G_D_MODEL => G_D_MODEL,
                     G_D_K => G_D_K, G_PARALLEL => G_PARALLEL)
        port map (clk => clk, rst => rst, start => start_k, done => done_k,
                   x_in => x_in, w_in => wk_in, q_out => k_mat);
    u_proj_v : entity work.linear_proj_synth
        generic map (G_SEQ_LEN => G_SEQ_LEN, G_D_MODEL => G_D_MODEL,
                     G_D_K => G_D_K, G_PARALLEL => G_PARALLEL)
        port map (clk => clk, rst => rst, start => start_v, done => done_v,
                   x_in => x_in, w_in => wv_in, q_out => v_mat);
    kT <= transpose(k_mat, G_SEQ_LEN, G_D_K);
    u_matmul_qkt : entity work.linear_proj_synth
        generic map (G_SEQ_LEN => G_SEQ_LEN, G_D_MODEL => G_D_K,
                     G_D_K => G_SEQ_LEN, G_PARALLEL => G_PARALLEL)
        port map (clk => clk, rst => rst, start => start_mm, done => done_mm,
                   x_in => to_matrix(q_mat), w_in => kT, q_out => raw_scores);
    u_softmax : entity work.scale_softmax_synth
        generic map (G_SEQ_LEN => G_SEQ_LEN, G_INV_SQRT_DK => G_INV_SQRT_DK)
        port map (clk => clk, rst => rst, start => start_sm, done => done_sm,
                   scores_in => raw_scores, weights_out => attn_weights);
    u_weighted_sum : entity work.linear_proj_synth
        generic map (G_SEQ_LEN => G_SEQ_LEN, G_D_MODEL => G_SEQ_LEN,
                     G_D_K => G_D_K, G_PARALLEL => G_PARALLEL)
        port map (clk => clk, rst => rst, start => start_out, done => done_out,
                   x_in => to_matrix(attn_weights), w_in => to_weight(v_mat),
                   q_out => final_out);
    process(clk, rst)
    begin
        if rst = '1' then
            state <= ST_IDLE;
            start_q <= '0'; start_k <= '0'; start_v <= '0';
            start_mm <= '0'; start_sm <= '0'; start_out <= '0';
            done <= '0';
        elsif rising_edge(clk) then
            start_q <= '0'; start_k <= '0'; start_v <= '0';
            start_mm <= '0'; start_sm <= '0'; start_out <= '0';
            done <= '0';
            case state is
                when ST_IDLE =>
                    if start = '1' then
                        start_q <= '1';
                        start_k <= '1';
                        start_v <= '1';
                        state   <= ST_WAIT_QKV;
                    end if;
                when ST_WAIT_QKV =>
                    if done_q = '1' and done_k = '1' and done_v = '1' then
                        state <= ST_START_MM;
                    end if;
                when ST_START_MM =>
                    start_mm <= '1';
                    state    <= ST_WAIT_MM;
                when ST_WAIT_MM =>
                    if done_mm = '1' then
                        state <= ST_START_SM;
                    end if;
                when ST_START_SM =>
                    start_sm <= '1';
                    state    <= ST_WAIT_SM;
                when ST_WAIT_SM =>
                    if done_sm = '1' then
                        state <= ST_START_OUT;
                    end if;
                when ST_START_OUT =>
                    start_out <= '1';
                    state     <= ST_WAIT_OUT;
                when ST_WAIT_OUT =>
                    if done_out = '1' then
                        state <= ST_DONE;
                    end if;
                when ST_DONE =>
                    done  <= '1';
                    state <= ST_IDLE;
            end case;
        end if;
    end process;
    attn_out <= final_out;
end architecture rtl;

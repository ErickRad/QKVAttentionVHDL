library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use ieee.math_real.all;
use std.textio.all;

use work.attention_pkg.all;
use work.golden_data_pkg_16.all;


entity tb_inference_dump_16 is
end entity tb_inference_dump_16;


architecture sim of tb_inference_dump_16 is

    constant CLK_PERIOD : time := 10 ns;
    constant OUT_DIR    : string := "sim/inference/16x16x16/";

    signal clk   : std_logic := '0';
    signal rst   : std_logic := '1';
    signal start : std_logic := '0';
    signal done  : std_logic;

    signal x_in : matrix_t :=
        (others => (others => (others => '0')));

    signal q_w : weight_t :=
        (others => (others => (others => '0')));

    signal k_w : weight_t :=
        (others => (others => (others => '0')));

    signal v_w : weight_t :=
        (others => (others => (others => '0')));

    signal q_out : outmat_t;
    signal k_out : outmat_t;
    signal v_out : outmat_t;

    signal sim_finished : boolean := false;


    file feature_file :
        text open write_mode is
        OUT_DIR & "feature_map.csv";

    file pe_file :
        text open write_mode is
        OUT_DIR & "positional_encoding.csv";

    file feature_pe_file :
        text open write_mode is
        OUT_DIR & "feature_map_plus_pe.csv";

    file q_file :
        text open write_mode is
        OUT_DIR & "q_linear.csv";

    file k_file :
        text open write_mode is
        OUT_DIR & "k_linear.csv";

    file v_file :
        text open write_mode is
        OUT_DIR & "v_linear.csv";

    file summary_file :
        text open write_mode is
        OUT_DIR & "summary.txt";

    file q_compare_file :
        text open write_mode is
        OUT_DIR & "comparison_q.csv";

    file k_compare_file :
        text open write_mode is
        OUT_DIR & "comparison_k.csv";

    file v_compare_file :
        text open write_mode is
        OUT_DIR & "comparison_v.csv";


    ----------------------------------------------------------------
    -- Positional Encoding
    ----------------------------------------------------------------

    function pe_real(
        position : integer;
        index    : integer;
        d_model  : integer
    ) return real is

        variable angle : real;

    begin

        angle :=
            real(position) /
            (10000.0 ** (real(index) / real(d_model)));

        if (index mod 2) = 0 then
            return sin(angle);
        else
            return cos(angle);
        end if;

    end function;


    function pe_fixed(
        position : integer;
        index    : integer;
        d_model  : integer
    ) return data_t is

    begin

        return to_fixed(
            pe_real(
                position,
                index,
                d_model
            )
        );

    end function;


    ----------------------------------------------------------------
    -- Escreve matrix_t
    ----------------------------------------------------------------

    procedure write_matrix_csv(
        file f : text;
        m       : matrix_t;
        rows    : integer;
        cols    : integer
    ) is

        variable l : line;

    begin

        for i in 0 to rows - 1 loop

            for j in 0 to cols - 1 loop

                if j > 0 then
                    write(l, string'(","));
                end if;

                write(
                    l,
                    to_real(m(i)(j)),
                    right,
                    0,
                    6
                );

            end loop;

            writeline(f, l);

        end loop;

    end procedure;


    ----------------------------------------------------------------
    -- Escreve outmat_t
    ----------------------------------------------------------------

    procedure write_out_csv(
        file f : text;
        m       : outmat_t;
        rows    : integer;
        cols    : integer
    ) is

        variable l : line;

    begin

        for i in 0 to rows - 1 loop

            for j in 0 to cols - 1 loop

                if j > 0 then
                    write(l, string'(","));
                end if;

                write(
                    l,
                    to_real(m(i)(j)),
                    right,
                    0,
                    6
                );

            end loop;

            writeline(f, l);

        end loop;

    end procedure;


    ----------------------------------------------------------------
    -- Imprime matrix_t
    ----------------------------------------------------------------

    procedure print_matrix(
        title : string;
        m     : matrix_t;
        rows  : integer;
        cols  : integer
    ) is

        variable l : line;

    begin

        write(l, string'("["));
        write(l, title);
        write(l, string'("]"));

        writeline(output, l);

        for i in 0 to rows - 1 loop

            l := null;

            write(
                l,
                string'("  ")
            );

            for j in 0 to cols - 1 loop

                if j > 0 then
                    write(
                        l,
                        string'(" ")
                    );
                end if;

                write(
                    l,
                    to_real(m(i)(j)),
                    right,
                    0,
                    6
                );

            end loop;

            writeline(output, l);

        end loop;

    end procedure;


    ----------------------------------------------------------------
    -- Imprime outmat_t
    ----------------------------------------------------------------

    procedure print_out(
        title : string;
        m     : outmat_t;
        rows  : integer;
        cols  : integer
    ) is

        variable l : line;

    begin

        write(l, string'("["));
        write(l, title);
        write(l, string'("]"));

        writeline(output, l);

        for i in 0 to rows - 1 loop

            l := null;

            write(
                l,
                string'("  ")
            );

            for j in 0 to cols - 1 loop

                if j > 0 then
                    write(
                        l,
                        string'(" ")
                    );
                end if;

                write(
                    l,
                    to_real(m(i)(j)),
                    right,
                    0,
                    6
                );

            end loop;

            writeline(output, l);

        end loop;

    end procedure;


    ----------------------------------------------------------------
    -- Comparação Hardware vs Golden
    --
    -- golden_data_pkg_16:
    --   Q_EXPECTED
    --   K_EXPECTED
    --   V_EXPECTED
    --
    -- Os valores do golden são inteiros Q8.8.
    -- O hardware é convertido de Q8.8 para real.
    -- O golden também é convertido de inteiro Q8.8 para real.
    ----------------------------------------------------------------

    procedure write_comparison_csv(
        file f    : text;
        hardware  : outmat_t;
        golden    : x_init_t;
        rows      : integer;
        cols      : integer
    ) is

        variable l : line;

        variable hardware_real : real;
        variable golden_real   : real;
        variable error_value   : real;

    begin

        write(
            l,
            string'("row,col,golden,hardware,error")
        );

        writeline(f, l);


        for i in 0 to rows - 1 loop

            for j in 0 to cols - 1 loop

                hardware_real :=
                    to_real(
                        hardware(i)(j)
                    );

                golden_real :=
                    real(
                        golden(i, j)
                    ) / 256.0;

                error_value :=
                    abs(
                        hardware_real -
                        golden_real
                    );


                write(l, i);

                write(
                    l,
                    string'(",")
                );

                write(l, j);

                write(
                    l,
                    string'(",")
                );

                write(
                    l,
                    golden_real,
                    right,
                    0,
                    6
                );

                write(
                    l,
                    string'(",")
                );

                write(
                    l,
                    hardware_real,
                    right,
                    0,
                    6
                );

                write(
                    l,
                    string'(",")
                );

                write(
                    l,
                    error_value,
                    right,
                    0,
                    6
                );

                writeline(f, l);

            end loop;

        end loop;

    end procedure;


begin


    ----------------------------------------------------------------
    -- Q Projection
    ----------------------------------------------------------------

    q_proj : entity work.linear_proj

        generic map (
            G_SEQ_LEN  => 16,
            G_D_MODEL  => 16,
            G_D_K      => 16,
            G_PARALLEL => 16
        )

        port map (
            clk   => clk,
            rst   => rst,
            start => start,
            done  => open,

            x_in  => x_in,
            w_in  => q_w,

            q_out => q_out
        );


    ----------------------------------------------------------------
    -- K Projection
    ----------------------------------------------------------------

    k_proj : entity work.linear_proj

        generic map (
            G_SEQ_LEN  => 16,
            G_D_MODEL  => 16,
            G_D_K      => 16,
            G_PARALLEL => 16
        )

        port map (
            clk   => clk,
            rst   => rst,
            start => start,
            done  => open,

            x_in  => x_in,
            w_in  => k_w,

            q_out => k_out
        );


    ----------------------------------------------------------------
    -- V Projection
    ----------------------------------------------------------------

    v_proj : entity work.linear_proj

        generic map (
            G_SEQ_LEN  => 16,
            G_D_MODEL  => 16,
            G_D_K      => 16,
            G_PARALLEL => 16
        )

        port map (
            clk   => clk,
            rst   => rst,
            start => start,
            done  => done,

            x_in  => x_in,
            w_in  => v_w,

            q_out => v_out
        );


    ----------------------------------------------------------------
    -- Clock
    ----------------------------------------------------------------

    clk_proc : process
    begin

        while not sim_finished loop

            clk <= '0';

            wait for CLK_PERIOD / 2;

            clk <= '1';

            wait for CLK_PERIOD / 2;

        end loop;

        wait;

    end process;


    ----------------------------------------------------------------
    -- Stimulus
    ----------------------------------------------------------------

    stim_proc : process

        variable l : line;

        variable feature_map_fixed :
            matrix_t :=
                (others =>
                    (others =>
                        (others => '0')));

        variable pe_fixed_mat :
            matrix_t :=
                (others =>
                    (others =>
                        (others => '0')));

        variable feature_plus_pe :
            matrix_t :=
                (others =>
                    (others =>
                        (others => '0')));

        variable errors : integer := 0;

        variable diff : integer;

    begin


        ----------------------------------------------------------------
        -- CARREGA X E PESOS DO GOLDEN
        ----------------------------------------------------------------

        for i in 0 to 15 loop

            for j in 0 to 15 loop

                feature_map_fixed(i)(j) :=
                    to_signed(
                        X_INIT(i, j),
                        DATA_WIDTH
                    );

                x_in(i)(j) <=
                    feature_map_fixed(i)(j);


                q_w(i)(j) <=
                    to_signed(
                        WQ_INIT(i, j),
                        DATA_WIDTH
                    );


                k_w(i)(j) <=
                    to_signed(
                        WK_INIT(i, j),
                        DATA_WIDTH
                    );


                v_w(i)(j) <=
                    to_signed(
                        WV_INIT(i, j),
                        DATA_WIDTH
                    );


                pe_fixed_mat(i)(j) :=
                    pe_fixed(
                        i,
                        j,
                        16
                    );


                feature_plus_pe(i)(j) :=
                    feature_map_fixed(i)(j) +
                    pe_fixed_mat(i)(j);

            end loop;

        end loop;


        ----------------------------------------------------------------
        -- RESET
        ----------------------------------------------------------------

        rst <= '1';

        wait for CLK_PERIOD * 2;

        rst <= '0';

        wait for CLK_PERIOD;


        ----------------------------------------------------------------
        -- START
        ----------------------------------------------------------------

        start <= '1';

        wait for CLK_PERIOD;

        start <= '0';


        ----------------------------------------------------------------
        -- ESPERA FINALIZAR
        ----------------------------------------------------------------

        wait until done = '1';

        wait for CLK_PERIOD;


        ----------------------------------------------------------------
        -- MENSAGEM
        ----------------------------------------------------------------

        write(
            l,
            string'(
                "[tb_inference_dump_16] gerando dumps em "
            )
        );

        write(
            l,
            string'(OUT_DIR)
        );

        writeline(
            output,
            l
        );


        ----------------------------------------------------------------
        -- DUMPS
        ----------------------------------------------------------------

        write(
            l,
            string'(
                "feature_map.csv, positional_encoding.csv, "
                & "feature_map_plus_pe.csv"
            )
        );

        writeline(
            output,
            l
        );


        write(
            l,
            string'(
                "q_linear.csv, k_linear.csv, v_linear.csv"
            )
        );

        writeline(
            output,
            l
        );


        write_matrix_csv(
            feature_file,
            feature_map_fixed,
            16,
            16
        );


        write_matrix_csv(
            pe_file,
            pe_fixed_mat,
            16,
            16
        );


        write_matrix_csv(
            feature_pe_file,
            feature_plus_pe,
            16,
            16
        );


        write_out_csv(
            q_file,
            q_out,
            16,
            16
        );


        write_out_csv(
            k_file,
            k_out,
            16,
            16
        );


        write_out_csv(
            v_file,
            v_out,
            16,
            16
        );


        ----------------------------------------------------------------
        -- COMPARACOES
        ----------------------------------------------------------------

        write_comparison_csv(
            q_compare_file,
            q_out,
            Q_EXPECTED,
            16,
            16
        );


        write_comparison_csv(
            k_compare_file,
            k_out,
            K_EXPECTED,
            16,
            16
        );


        write_comparison_csv(
            v_compare_file,
            v_out,
            V_EXPECTED,
            16,
            16
        );


        ----------------------------------------------------------------
        -- PRINTS
        ----------------------------------------------------------------

        print_matrix(
            "feature_map (X) 16x16",
            feature_map_fixed,
            16,
            16
        );


        print_matrix(
            "positional_encoding 16x16",
            pe_fixed_mat,
            16,
            16
        );


        print_matrix(
            "feature_map_plus_pe 16x16",
            feature_plus_pe,
            16,
            16
        );


        print_out(
            "Q_linear 16x16",
            q_out,
            16,
            16
        );


        print_out(
            "K_linear 16x16",
            k_out,
            16,
            16
        );


        print_out(
            "V_linear 16x16",
            v_out,
            16,
            16
        );


        ----------------------------------------------------------------
        -- VERIFICACAO CONTRA GOLDEN
        ----------------------------------------------------------------

        write(
            l,
            string'(
                "Q/K/V compare against golden: "
            )
        );


        for i in 0 to 15 loop

            for j in 0 to 15 loop


                diff :=
                    abs(
                        to_integer(
                            q_out(i)(j)
                        ) -
                        Q_EXPECTED(i, j)
                    );

                if diff > 2 then

                    errors :=
                        errors + 1;

                end if;


                diff :=
                    abs(
                        to_integer(
                            k_out(i)(j)
                        ) -
                        K_EXPECTED(i, j)
                    );

                if diff > 2 then

                    errors :=
                        errors + 1;

                end if;


                diff :=
                    abs(
                        to_integer(
                            v_out(i)(j)
                        ) -
                        V_EXPECTED(i, j)
                    );

                if diff > 2 then

                    errors :=
                        errors + 1;

                end if;


            end loop;

        end loop;


        write(
            l,
            errors
        );

        write(
            l,
            string'(
                " elements fora da tolerancia"
            )
        );

        writeline(
            output,
            l
        );


        ----------------------------------------------------------------
        -- SUMMARY
        ----------------------------------------------------------------

        write(
            l,
            string'(
                "feature_map="
            )
        );

        write(
            l,
            string'(
                "sim/inference/16x16x16/feature_map.csv"
            )
        );

        writeline(
            summary_file,
            l
        );


        write(
            l,
            string'(
                "positional_encoding="
            )
        );

        write(
            l,
            string'(
                "sim/inference/16x16x16/positional_encoding.csv"
            )
        );

        writeline(
            summary_file,
            l
        );


        write(
            l,
            string'(
                "feature_map_plus_pe="
            )
        );

        write(
            l,
            string'(
                "sim/inference/16x16x16/feature_map_plus_pe.csv"
            )
        );

        writeline(
            summary_file,
            l
        );


        write(
            l,
            string'(
                "q_linear="
            )
        );

        write(
            l,
            string'(
                "sim/inference/16x16x16/q_linear.csv"
            )
        );

        writeline(
            summary_file,
            l
        );


        write(
            l,
            string'(
                "k_linear="
            )
        );

        write(
            l,
            string'(
                "sim/inference/16x16x16/k_linear.csv"
            )
        );

        writeline(
            summary_file,
            l
        );


        write(
            l,
            string'(
                "v_linear="
            )
        );

        write(
            l,
            string'(
                "sim/inference/16x16x16/v_linear.csv"
            )
        );

        writeline(
            summary_file,
            l
        );


        write(
            l,
            string'(
                "comparison_q="
            )
        );

        write(
            l,
            string'(
                "sim/inference/16x16x16/comparison_q.csv"
            )
        );

        writeline(
            summary_file,
            l
        );


        write(
            l,
            string'(
                "comparison_k="
            )
        );

        write(
            l,
            string'(
                "sim/inference/16x16x16/comparison_k.csv"
            )
        );

        writeline(
            summary_file,
            l
        );


        write(
            l,
            string'(
                "comparison_v="
            )
        );

        write(
            l,
            string'(
                "sim/inference/16x16x16/comparison_v.csv"
            )
        );

        writeline(
            summary_file,
            l
        );


        ----------------------------------------------------------------
        -- RESULTADO
        ----------------------------------------------------------------

        if errors = 0 then

            write(
                l,
                string'(
                    "PASS: dumps de inferencia 16x16x16 "
                    & "gerados com sucesso"
                )
            );

            writeline(
                output,
                l
            );

        else

            write(
                l,
                string'(
                    "TOTAL DE ERROS: "
                )
            );

            write(
                l,
                errors
            );

            writeline(
                output,
                l
            );

        end if;

        sim_finished <= true;

        wait;

    end process;


end architecture sim;
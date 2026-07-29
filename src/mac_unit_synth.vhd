library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.attention_pkg_synth.all;
entity mac_unit_synth is
    port (
        clk       : in  std_logic;
        rst       : in  std_logic;
        clear_acc : in  std_logic;
        enable    : in  std_logic;
        a_in      : in  data_t;
        b_in      : in  data_t;
        acc_out   : out acc_t
    );
end entity mac_unit_synth;
architecture rtl of mac_unit_synth is
    signal acc_reg : acc_t := (others => '0');
begin
    process(clk, rst)
    begin
        if rst = '1' then
            acc_reg <= (others => '0');
        elsif rising_edge(clk) then
            if clear_acc = '1' then
                acc_reg <= (others => '0');
            elsif enable = '1' then
                acc_reg <= acc_reg + fixed_mult(a_in, b_in);
            end if;
        end if;
    end process;
    acc_out <= acc_reg;
end architecture rtl;

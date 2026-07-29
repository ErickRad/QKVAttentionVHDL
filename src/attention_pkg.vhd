library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
package attention_pkg is
    constant DATA_WIDTH   : integer := 16;
    constant FRAC_BITS    : integer := 8;
    constant ACC_WIDTH    : integer := 32;
    constant MAX_SEQ_LEN  : integer := 16;
    constant MAX_D_MODEL  : integer := 16;
    constant MAX_D_K      : integer := 16;
    constant MAX_PARALLEL : integer := 16;
    subtype data_t is signed(DATA_WIDTH-1 downto 0);
    subtype acc_t  is signed(ACC_WIDTH-1 downto 0);
    type row_t     is array (0 to MAX_D_MODEL-1) of data_t;
    type matrix_t  is array (0 to MAX_SEQ_LEN-1) of row_t;
    type w_row_t   is array (0 to MAX_D_K-1) of data_t;
    type weight_t  is array (0 to MAX_D_MODEL-1) of w_row_t;
    type out_row_t is array (0 to MAX_D_K-1) of data_t;
    type outmat_t  is array (0 to MAX_SEQ_LEN-1) of out_row_t;
    type data_t_array is array (natural range <>) of data_t;
    type acc_array     is array (natural range <>) of acc_t;
    function fixed_mult(a : data_t; b : data_t) return acc_t;
    function saturate(a : acc_t) return data_t;
    function to_fixed(r : real) return data_t;
    function to_real(d : data_t) return real;
    function to_matrix(m : outmat_t) return matrix_t;
    function to_weight(m : outmat_t) return weight_t;
    function transpose(m : outmat_t; rows : integer; cols : integer) return weight_t;
    function approx_exp(x : data_t) return data_t;
    function approx_recip(d : acc_t) return data_t;
end package attention_pkg;
package body attention_pkg is
    function fixed_mult(a : data_t; b : data_t) return acc_t is
        variable full : signed(2*DATA_WIDTH-1 downto 0);
        variable bias : signed(2*DATA_WIDTH-1 downto 0);
    begin
        full := a * b;
        bias := to_signed(2**(FRAC_BITS-1), full'length);
        if full >= 0 then
            return resize(shift_right(full + bias, FRAC_BITS), ACC_WIDTH);
        else
            return -resize(shift_right(-full + bias, FRAC_BITS), ACC_WIDTH);
        end if;
    end function;
    function saturate(a : acc_t) return data_t is
        constant MAXV : acc_t := to_signed(2**(DATA_WIDTH-1) - 1, ACC_WIDTH);
        constant MINV : acc_t := to_signed(-(2**(DATA_WIDTH-1)), ACC_WIDTH);
    begin
        if a > MAXV then
            return to_signed(2**(DATA_WIDTH-1) - 1, DATA_WIDTH);
        elsif a < MINV then
            return to_signed(-(2**(DATA_WIDTH-1)), DATA_WIDTH);
        else
            return resize(a, DATA_WIDTH);
        end if;
    end function;
    function to_fixed(r : real) return data_t is
    begin
        return to_signed(integer(r * real(2**FRAC_BITS)), DATA_WIDTH);
    end function;
    function to_real(d : data_t) return real is
    begin
        return real(to_integer(d)) / real(2**FRAC_BITS);
    end function;
    function to_matrix(m : outmat_t) return matrix_t is
        variable r : matrix_t;
    begin
        for i in 0 to MAX_SEQ_LEN-1 loop
            for j in 0 to MAX_D_MODEL-1 loop
                r(i)(j) := m(i)(j);
            end loop;
        end loop;
        return r;
    end function;
    function to_weight(m : outmat_t) return weight_t is
        variable r : weight_t;
    begin
        for i in 0 to MAX_D_MODEL-1 loop
            for j in 0 to MAX_D_K-1 loop
                r(i)(j) := m(i)(j);
            end loop;
        end loop;
        return r;
    end function;
    function transpose(m : outmat_t; rows : integer; cols : integer) return weight_t is
        variable r : weight_t := (others => (others => (others => '0')));
    begin
        for s in 0 to MAX_SEQ_LEN-1 loop
            for k in 0 to MAX_D_K-1 loop
                if s < rows and k < cols then
                    r(k)(s) := m(s)(k);
                end if;
            end loop;
        end loop;
        return r;
    end function;
    function approx_exp(x : data_t) return data_t is
        type exp_lut_t is array (0 to 32) of real;
        constant EXP_LUT : exp_lut_t := (
            0.0000001125, 0.0000001855, 0.0000003059, 0.0000005043, 0.0000008316,
            0.0000013710, 0.0000022603, 0.0000037267, 0.0000061442, 0.0000101301,
            0.0000167017, 0.0000275364, 0.0000453999, 0.0000748518, 0.0001234098,
            0.0002034684, 0.0003354626, 0.0005530844, 0.0009118820, 0.0015034392,
            0.0024787522, 0.0040867714, 0.0067379470, 0.0111089965, 0.0183156389,
            0.0301973834, 0.0497870684, 0.0820849986, 0.1353352832, 0.2231301601,
            0.3678794412, 0.6065306597, 1.0000000000
        );
        variable xr, frac, y0, y1 : real;
        variable idx : integer;
    begin
        xr := to_real(x);
        if xr <= -16.0 then
            return to_fixed(0.0);
        elsif xr >= 0.0 then
            return to_fixed(EXP_LUT(32));
        else
            idx  := integer((xr + 16.0) / 0.5 - 0.5);
            if idx < 0 then idx := 0; end if;
            if idx > 31 then idx := 31; end if;
            frac := ((xr + 16.0) / 0.5) - real(idx);
            y0 := EXP_LUT(idx);
            y1 := EXP_LUT(idx + 1);
            return to_fixed(y0 + frac * (y1 - y0));
        end if;
    end function;
    function approx_recip(d : acc_t) return data_t is
        variable mag   : acc_t := d;
        variable shift : integer := 0;
        variable norm_r : real;
        variable y0, y1, y2, dr : real;
    begin
        if d <= 0 then
            return to_signed(2**(DATA_WIDTH-1) - 1, DATA_WIDTH);
        end if;
        for i in ACC_WIDTH-2 downto 0 loop
            if mag(i) = '1' and shift = 0 then
                shift := i;
            end if;
        end loop;
        dr := real(to_integer(d)) / real(2**FRAC_BITS);
        norm_r := dr / (2.0 ** (shift - FRAC_BITS));
        y0 := 1.0 / norm_r;
        y1 := y0 * (2.0 - norm_r * y0);
        y2 := y1 * (2.0 - norm_r * y1);
        return to_fixed(y2 / (2.0 ** (shift - FRAC_BITS)));
    end function;
end package body attention_pkg;
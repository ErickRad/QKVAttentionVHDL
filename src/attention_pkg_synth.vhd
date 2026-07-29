library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
package attention_pkg_synth is
    constant DATA_WIDTH   : integer := 16;
    constant FRAC_BITS    : integer := 8;
    constant ACC_WIDTH    : integer := 32;
    constant MAX_SEQ_LEN  : integer := 16;
    constant MAX_D_MODEL  : integer := 16;
    constant MAX_D_K      : integer := 16;
    constant MAX_PARALLEL : integer := 8;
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
    function to_matrix(m : outmat_t) return matrix_t;
    function to_weight(m : outmat_t) return weight_t;
    function transpose(m : outmat_t; rows : integer; cols : integer) return weight_t;
    function approx_exp(x : data_t) return data_t;
    function approx_recip(d : acc_t) return data_t;
end package attention_pkg_synth;
package body attention_pkg_synth is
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
        type exp_lut_t is array (0 to 32) of integer;
        constant EXP_LUT : exp_lut_t := (
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1,
            2, 3, 5, 8, 13, 21, 35, 57, 94, 155, 256
        );
        constant STEP : integer := 128;
        variable pos, idx, frac : integer;
        variable y0, y1 : integer;
    begin
        if x <= to_signed(-16 * 256, DATA_WIDTH) then
            return to_signed(0, DATA_WIDTH);
        elsif x >= to_signed(0, DATA_WIDTH) then
            return to_signed(EXP_LUT(32), DATA_WIDTH);
        else
            pos  := to_integer(x) + 16 * 256;
            idx  := pos / STEP;
            frac := pos - idx * STEP;
            if idx > 31 then idx := 31; end if;
            y0 := EXP_LUT(idx);
            y1 := EXP_LUT(idx + 1);
            return to_signed(y0 + (frac * (y1 - y0)) / STEP, DATA_WIDTH);
        end if;
    end function;
    function approx_recip(d : acc_t) return data_t is
        type recip_lut_t is array (0 to 31) of integer;
        constant RECIP_LUT : recip_lut_t := (
            252, 245, 237, 231, 224, 218, 213, 207, 202, 197, 193,
            188, 184, 180, 176, 172, 169, 165, 162, 159, 156, 153,
            150, 148, 145, 142, 140, 138, 135, 133, 131, 129
        );
        variable mag    : acc_t := d;
        variable shift  : integer := 0;
        variable frac_part : integer;
        variable idx    : integer;
        variable y      : integer;
        variable exp_shift : integer;
        variable result : integer;
    begin
        if d <= 0 then
            return to_signed(2**(DATA_WIDTH-1) - 1, DATA_WIDTH);
        end if;
        for i in ACC_WIDTH-2 downto 0 loop
            if mag(i) = '1' and shift = 0 then
                shift := i;
            end if;
        end loop;
        if shift = 0 then
            idx := 0;
        else
            frac_part := to_integer(mag) - 2**shift;
            idx := (frac_part * 32) / (2**shift);
            if idx > 31 then idx := 31; end if;
        end if;
        y := RECIP_LUT(idx);
        exp_shift := FRAC_BITS - shift;
        if exp_shift >= 0 then
            result := y * (2**exp_shift);
        else
            result := y / (2**(-exp_shift));
        end if;
        if result > 2**(DATA_WIDTH-1) - 1 then
            result := 2**(DATA_WIDTH-1) - 1;
        end if;
        return to_signed(result, DATA_WIDTH);
    end function;
end package body attention_pkg_synth;

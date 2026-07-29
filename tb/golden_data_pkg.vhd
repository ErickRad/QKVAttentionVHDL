-------------------------------------------------------------------------------
-- golden_data_pkg.vhd
--
-- GERADO AUTOMATICAMENTE por:
-- scripts/gen_attention_golden.py
--
-- Nao editar manualmente.
-- Rode o script novamente para regenerar.
--
-- seed numpy = 42
-- seq_len    = 4
-- d_model    = 4
-- d_k        = 4
-- formato    = Q8.8
-------------------------------------------------------------------------------

package golden_data_pkg is

    type x_init_t is
        array (
            0 to 3,
            0 to 3
        ) of integer;


    constant X_INIT : x_init_t := (
        (  -129,    462,    238,    101),
        (  -352,   -352,   -453,    375),
        (   103,    213,   -491,    481),
        (   340,   -295,   -326,   -324)
    );


    constant WQ_INIT : x_init_t := (
        (  -100,     13,    -35,   -107),
        (    57,   -185,   -106,    -68),
        (   -23,    146,   -154,      7),
        (    47,   -232,     55,   -169)
    );


    constant WK_INIT : x_init_t := (
        (  -223,    230,    238,    158),
        (  -100,   -206,     94,    -31),
        (  -194,     -3,   -238,    210),
        (  -123,     83,    -97,     10)
    );


    constant WV_INIT : x_init_t := (
        (    24,   -161,    240,    141),
        (   225,    202,     50,    216),
        (  -211,   -156,   -233,    -89),
        (   -57,   -117,    168,    -73)
    );


    constant Q_EXPECTED : x_init_t := (
        (   152,   -296,   -296,   -130),
        (   168,   -362,    547,    -19),
        (   139,   -865,    296,   -431),
        (  -231,    338,    202,    141)
    );


    constant K_EXPECTED : x_init_t := (
        (  -297,   -456,   -209,     64),
        (   606,     94,   -178,   -531),
        (   -34,     83,    450,   -345),
        (   222,    441,    634,    -34)
    );


    constant V_EXPECTED : x_init_t := (
        (   176,    255,   -180,    207),
        (   -54,     47,    258,   -440),
        (   494,    182,    902,    270),
        (   113,   -101,    346,    145)
    );


    constant SCORES_EXPECTED : x_init_t := (
        (   560,    724,   -461,  -1092),
        (    -2,    -75,    848,    880),
        (  1031,    702,    803,   -578),
        (  -465,   -855,    306,    864)
    );


    constant ATTN_WEIGHTS_EXPECTED : x_init_t := (
        (   100,    138,     14,      4),
        (    20,     17,    106,    113),
        (   116,     61,     74,      5),
        (    13,      6,     60,    177)
    );


    constant OUTPUT_EXPECTED : x_init_t := (
        (    68,    134,    122,   -140),
        (   264,     54,    528,    162),
        (   212,    177,    248,     70),
        (   201,    -13,    446,    163)
    );


    -- 1/sqrt(d_k) em Q8.8

    constant INV_SQRT_DK_INT : integer :=
        128;

end package golden_data_pkg;

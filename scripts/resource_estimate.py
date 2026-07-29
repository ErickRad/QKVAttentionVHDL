import json

DATA_WIDTH   = 16
ACC_WIDTH    = 32
SEQ_LEN      = 4
D_MODEL      = 4
D_K          = 4
G_PARALLEL   = 4
CLK_FREQ_HZ  = 100e6

FF_PER_MAC        = ACC_WIDTH
LUT_PER_MULT_NODSP = DATA_WIDTH * (DATA_WIDTH - 1)
CTRL_OVERHEAD_LUTS = 150
CTRL_OVERHEAD_FFS  = 40

N_LINEAR_PROJ_INSTANCES = 5
MACS_PER_INSTANCE       = G_PARALLEL
TOTAL_MACS               = N_LINEAR_PROJ_INSTANCES * MACS_PER_INSTANCE

SOFTMAX_MULTS = 2
SOFTMAX_LUT_TABLES = 17 + 1

def estimate(use_dsp: bool):
    if use_dsp:
        mult_luts = 0
        dsp_count = TOTAL_MACS + SOFTMAX_MULTS
    else:
        mult_luts = (TOTAL_MACS + SOFTMAX_MULTS) * LUT_PER_MULT_NODSP
        dsp_count = 0

    ff_count = TOTAL_MACS * FF_PER_MAC \
             + N_LINEAR_PROJ_INSTANCES * CTRL_OVERHEAD_FFS \
             + 2 * CTRL_OVERHEAD_FFS

    lut_count = (mult_luts
              + N_LINEAR_PROJ_INSTANCES * CTRL_OVERHEAD_LUTS
              + SOFTMAX_LUT_TABLES * DATA_WIDTH
              + CTRL_OVERHEAD_LUTS)

    alpha = 0.15
    v = 1.0
    c_eff_pf = (lut_count * 0.02 + ff_count * 0.015)
    c_eff_f  = c_eff_pf * 1e-12
    p_dynamic_w  = alpha * c_eff_f * (v ** 2) * CLK_FREQ_HZ
    p_dynamic_mw = p_dynamic_w * 1e3

    return {
        "luts": int(lut_count),
        "ffs": int(ff_count),
        "dsp_blocks": dsp_count,
        "power_dynamic_mw_estimate": round(p_dynamic_mw, 2),
    }

def main():
    result_dsp    = estimate(use_dsp=True)
    result_no_dsp = estimate(use_dsp=False)

    print("=" * 70)
    print("ESTIMATIVA ANALITICA DE AREA/POTENCIA (nao e resultado de sintese)")
    print("=" * 70)
    print(f"Config: DATA_WIDTH={DATA_WIDTH} ACC_WIDTH={ACC_WIDTH} "
          f"seq_len={SEQ_LEN} d_model={D_MODEL} d_k={D_K} "
          f"G_PARALLEL={G_PARALLEL} clk={CLK_FREQ_HZ/1e6:.0f}MHz")
    print(f"Total de MACs no pipeline: {TOTAL_MACS} "
          f"({N_LINEAR_PROJ_INSTANCES} instancias x {MACS_PER_INSTANCE} MACs paralelos)")
    print()
    print("-- Com blocos DSP dedicados (Xilinx DSP48 / Intel DSP block) --")
    for k, v in result_dsp.items():
        print(f"  {k:30s}: {v}")
    print()
    print("-- Sem DSP (multiplicadores em logica programavel / LUTs) --")
    for k, v in result_no_dsp.items():
        print(f"  {k:30s}: {v}")
    print()

    with open("sim/resource_estimate.json", "w") as f:
        json.dump({"with_dsp": result_dsp, "without_dsp": result_no_dsp}, f, indent=2)

if __name__ == "__main__":
    main()

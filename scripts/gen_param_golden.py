import argparse
import numpy as np

MAX_DIM = 16

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-len", type=int, required=True)
    ap.add_argument("--d-model", type=int, required=True)
    ap.add_argument("--d-k", type=int, required=True)
    ap.add_argument("--parallel", type=int, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-data", default="tb/param_golden_pkg.vhd")
    ap.add_argument("--out-config", default="tb/param_config_pkg.vhd")
    args = ap.parse_args()

    seq_len, d_model, d_k, parallel = args.seq_len, args.d_model, args.d_k, args.parallel
    for name, v in [("seq_len", seq_len), ("d_model", d_model), ("d_k", d_k)]:
        if not (1 <= v <= MAX_DIM):
            raise SystemExit(f"{name}={v} fora do intervalo [1,{MAX_DIM}] (MAX_* do attention_pkg)")
    if not (1 <= parallel <= min(8, d_k)):
        raise SystemExit(f"parallel={parallel} deve estar em [1, min(8, d_k={d_k})]")

    np.random.seed(args.seed)
    FRAC = 8

    def qfix(arr):
        return np.round(arr * (2 ** FRAC)).astype(int)

    X = np.round(np.random.uniform(-2, 2, size=(seq_len, d_model)), 3)
    Wq = np.round(np.random.uniform(-1, 1, size=(d_model, d_k)), 3)
    Wk = np.round(np.random.uniform(-1, 1, size=(d_model, d_k)), 3)
    Wv = np.round(np.random.uniform(-1, 1, size=(d_model, d_k)), 3)

    Q = X @ Wq
    K = X @ Wk
    V = X @ Wv
    scores = Q @ K.T
    scaled = scores / np.sqrt(d_k)
    exp_s = np.exp(scaled)
    attn_w = exp_s / exp_s.sum(axis=1, keepdims=True)
    output = attn_w @ V
    inv_sqrt_dk = 1.0 / np.sqrt(d_k)

    def pad(mat, rows, cols):
        out = np.zeros((rows, cols))
        out[:mat.shape[0], :mat.shape[1]] = mat
        return out

    def vhdl_matrix(name, mat):
        fx = qfix(mat)
        lines = [f"    constant {name} : full_mat_t := ("]
        row_strs = []
        for i in range(MAX_DIM):
            vals = ", ".join(f"{v:6d}" for v in fx[i])
            row_strs.append(f"        ({vals})")
        lines.append(",\n".join(row_strs))
        lines.append("    );")
        return "\n".join(lines)

    X_p = pad(X, MAX_DIM, MAX_DIM)
    Wq_p = pad(Wq, MAX_DIM, MAX_DIM)
    Wk_p = pad(Wk, MAX_DIM, MAX_DIM)
    Wv_p = pad(Wv, MAX_DIM, MAX_DIM)
    out_p = pad(output, MAX_DIM, MAX_DIM)

    data_pkg = f"""package param_golden_pkg is
    type full_mat_t is array (0 to {MAX_DIM - 1}, 0 to {MAX_DIM - 1}) of integer;

{vhdl_matrix("X_INIT", X_p)}

{vhdl_matrix("WQ_INIT", Wq_p)}

{vhdl_matrix("WK_INIT", Wk_p)}

{vhdl_matrix("WV_INIT", Wv_p)}

{vhdl_matrix("OUTPUT_EXPECTED", out_p)}

    constant INV_SQRT_DK_INT : integer := {int(round(inv_sqrt_dk * (2 ** FRAC)))};
end package param_golden_pkg;
"""

    config_pkg = f"""package param_config_pkg is
    constant P_SEQ_LEN  : integer := {seq_len};
    constant P_D_MODEL  : integer := {d_model};
    constant P_D_K      : integer := {d_k};
    constant P_PARALLEL : integer := {parallel};
end package param_config_pkg;
"""

    with open(args.out_data, "w") as f:
        f.write(data_pkg)
    with open(args.out_config, "w") as f:
        f.write(config_pkg)

    print(f"seq_len={seq_len} d_model={d_model} d_k={d_k} G_PARALLEL={parallel} "
          f"-> {args.out_data}, {args.out_config}")

if __name__ == "__main__":
    main()

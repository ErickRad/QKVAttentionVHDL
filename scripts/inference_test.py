from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = ROOT / "tb" / "golden_data_pkg.vhd"
OUTDIR = ROOT / "sim" / "inference"
PLOTS_DIR = OUTDIR / "plots"
TOL = 2
FRAC_BITS = 8

def parse_matrix_constant(text: str, name: str) -> np.ndarray:
    pattern = re.compile(
        rf"constant\s+{name}\s*:\s*x_init_t\s*:=\s*\((.*?)\n\s*\);",
        re.S,
    )
    match = pattern.search(text)
    if not match:
        raise ValueError(f"Nao foi possivel encontrar a constante {name}")

    body = match.group(1)
    rows = []
    for row_text in re.findall(r"\(([^()]*)\)", body):
        values = [int(value) for value in re.findall(r"-?\d+", row_text)]
        if values:
            rows.append(values)

    if not rows:
        raise ValueError(f"Constante {name} vazia ou fora do formato esperado")

    return np.array(rows, dtype=int)

def parse_integer_constant(text: str, name: str) -> int:
    match = re.search(rf"constant\s+{name}\s*:\s*integer\s*:=\s*(-?\d+)\s*;", text)
    if not match:
        raise ValueError(f"Nao foi possivel encontrar a constante {name}")
    return int(match.group(1))

def to_real(matrix: np.ndarray) -> np.ndarray:
    return matrix.astype(float) / float(2**FRAC_BITS)

def to_fixed(matrix: np.ndarray) -> np.ndarray:
    return np.rint(matrix * float(2**FRAC_BITS)).astype(int)

def positional_encoding(seq_len: int, d_model: int) -> np.ndarray:
    pe = np.zeros((seq_len, d_model), dtype=float)
    for position in range(seq_len):
        for index in range(0, d_model, 2):
            angle = position / (10000 ** (index / d_model))
            pe[position, index] = math.sin(angle)
            if index + 1 < d_model:
                pe[position, index + 1] = math.cos(angle)
    return pe

def save_csv(path: Path, matrix: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, matrix, delimiter=",", fmt="%.6f")

def print_matrix(label: str, matrix: np.ndarray) -> None:
    print(f"\n[{label}]")
    for row in matrix:
        values = " ".join(f"{value:10.6f}" for value in row)
        print(f"  {values}")

def compare_fixed(name: str, actual: np.ndarray, expected: np.ndarray) -> dict:
    actual_fixed = to_fixed(actual)
    diff = np.abs(actual_fixed - expected)
    max_diff = int(diff.max())
    ok = bool(np.all(diff <= TOL))
    return {
        "name": name,
        "ok": ok,
        "max_abs_diff": max_diff,
        "actual_fixed": actual_fixed.tolist(),
        "expected_fixed": expected.tolist(),
        "diff_fixed": diff.tolist(),
    }

def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    golden_text = GOLDEN_PATH.read_text()
    x_fixed = parse_matrix_constant(golden_text, "X_INIT")
    wq_fixed = parse_matrix_constant(golden_text, "WQ_INIT")
    wk_fixed = parse_matrix_constant(golden_text, "WK_INIT")
    wv_fixed = parse_matrix_constant(golden_text, "WV_INIT")
    q_expected = parse_matrix_constant(golden_text, "Q_EXPECTED")
    k_expected = parse_matrix_constant(golden_text, "K_EXPECTED")
    v_expected = parse_matrix_constant(golden_text, "V_EXPECTED")
    inv_sqrt_dk_int = parse_integer_constant(golden_text, "INV_SQRT_DK_INT")

    x = to_real(x_fixed)
    wq = to_real(wq_fixed)
    wk = to_real(wk_fixed)
    wv = to_real(wv_fixed)

    seq_len, d_model = x.shape

    pe = positional_encoding(seq_len, d_model)
    feature_map = x
    feature_map_with_pe = feature_map + pe

    q_base = feature_map @ wq
    k_base = feature_map @ wk
    v_base = feature_map @ wv

    q_pe = feature_map_with_pe @ wq
    k_pe = feature_map_with_pe @ wk
    v_pe = feature_map_with_pe @ wv

    comparisons = {
        "Q_BASE": compare_fixed("Q_BASE", q_base, q_expected),
        "K_BASE": compare_fixed("K_BASE", k_base, k_expected),
        "V_BASE": compare_fixed("V_BASE", v_base, v_expected),
    }

    for key, result in comparisons.items():
        status = "PASS" if result["ok"] else "FAIL"
        print(f"[{status}] {key} max diff = {result['max_abs_diff']} LSB")

    print_matrix("feature_map (entrada X, em Q8.8 real)", feature_map)
    print_matrix("positional_encoding (sinusoidal, em Q8.8 real)", pe)
    print_matrix("feature_map + positional_encoding", feature_map_with_pe)
    print_matrix("linear_projection Q (baseline)", q_base)
    print_matrix("linear_projection K (baseline)", k_base)
    print_matrix("linear_projection V (baseline)", v_base)
    print_matrix("linear_projection Q (com PE)", q_pe)
    print_matrix("linear_projection K (com PE)", k_pe)
    print_matrix("linear_projection V (com PE)", v_pe)

    save_csv(OUTDIR / "feature_map.csv", feature_map)
    save_csv(OUTDIR / "positional_encoding.csv", pe)
    save_csv(OUTDIR / "feature_map_plus_pe.csv", feature_map_with_pe)
    save_csv(OUTDIR / "q_base.csv", q_base)
    save_csv(OUTDIR / "k_base.csv", k_base)
    save_csv(OUTDIR / "v_base.csv", v_base)
    save_csv(OUTDIR / "q_with_pe.csv", q_pe)
    save_csv(OUTDIR / "k_with_pe.csv", k_pe)
    save_csv(OUTDIR / "v_with_pe.csv", v_pe)

    summary = {
        "seq_len": int(seq_len),
        "d_model": int(d_model),
        "frac_bits": FRAC_BITS,
        "inv_sqrt_dk_int": inv_sqrt_dk_int,
        "tolerance_lsb": TOL,
        "comparisons": comparisons,
        "paths": {
            "feature_map": str((OUTDIR / "feature_map.csv").relative_to(ROOT)),
            "positional_encoding": str((OUTDIR / "positional_encoding.csv").relative_to(ROOT)),
            "feature_map_plus_pe": str((OUTDIR / "feature_map_plus_pe.csv").relative_to(ROOT)),
            "q_base": str((OUTDIR / "q_base.csv").relative_to(ROOT)),
            "k_base": str((OUTDIR / "k_base.csv").relative_to(ROOT)),
            "v_base": str((OUTDIR / "v_base.csv").relative_to(ROOT)),
            "q_with_pe": str((OUTDIR / "q_with_pe.csv").relative_to(ROOT)),
            "k_with_pe": str((OUTDIR / "k_with_pe.csv").relative_to(ROOT)),
            "v_with_pe": str((OUTDIR / "v_with_pe.csv").relative_to(ROOT)),
        },
    }

    with (OUTDIR / "summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)

    if not all(result["ok"] for result in comparisons.values()):
        raise SystemExit("Comparacao das projeções base falhou")

    print(f"\nArtefatos de inferencia salvos em {OUTDIR}")

if __name__ == "__main__":
    main()

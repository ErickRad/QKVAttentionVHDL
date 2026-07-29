from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTDIR = ROOT / "sim" / "inference"
PLOTS_DIR = OUTDIR / "plots"

def load_matrix(name: str) -> np.ndarray:
    return np.loadtxt(OUTDIR / name, delimiter=",")

def heatmap(ax, matrix, title, cmap="viridis", annotate=False, vmin=None, vmax=None):
    image = ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.set_xlabel("coluna")
    ax.set_ylabel("linha")
    ax.set_xticks(range(matrix.shape[1]))
    ax.set_yticks(range(matrix.shape[0]))
    if annotate:
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white")
    return image

def save_figure(path: Path, fig):
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)

def main() -> None:
    summary_path = OUTDIR / "summary.json"
    if not summary_path.exists():
        raise SystemExit("Execute scripts/inference_test.py antes de plotar os resultados")

    summary = json.loads(summary_path.read_text())
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    feature_map = load_matrix("feature_map.csv")
    pe = load_matrix("positional_encoding.csv")
    feature_map_plus_pe = load_matrix("feature_map_plus_pe.csv")

    q_base = load_matrix("q_base.csv")
    k_base = load_matrix("k_base.csv")
    v_base = load_matrix("v_base.csv")
    q_with_pe = load_matrix("q_with_pe.csv")
    k_with_pe = load_matrix("k_with_pe.csv")
    v_with_pe = load_matrix("v_with_pe.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    heatmap(axes[0], feature_map, "Feature map (X)", cmap="Blues", annotate=True)
    heatmap(axes[1], pe, "Positional encoding", cmap="coolwarm", annotate=True)
    heatmap(axes[2], feature_map_plus_pe, "X + PE", cmap="viridis", annotate=True)
    save_figure(PLOTS_DIR / "feature_map_and_pe.png", fig)

    projections = [
        ("Q", q_base, q_with_pe),
        ("K", k_base, k_with_pe),
        ("V", v_base, v_with_pe),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(14, 11))
    for row, (name, base, with_pe) in enumerate(projections):
        delta = with_pe - base
        vmax = max(np.max(np.abs(base)), np.max(np.abs(with_pe)))
        heatmap(axes[row, 0], base, f"{name} base", cmap="magma", annotate=True, vmin=-vmax, vmax=vmax)
        heatmap(axes[row, 1], with_pe, f"{name} com PE", cmap="magma", annotate=True, vmin=-vmax, vmax=vmax)
        heatmap(axes[row, 2], delta, f"{name} delta (PE - base)", cmap="coolwarm", annotate=True)
    save_figure(PLOTS_DIR / "linear_projection_comparison.png", fig)

    comparisons = summary.get("comparisons", {})
    fig, ax = plt.subplots(figsize=(9, 3.5))
    labels = ["Q_BASE", "K_BASE", "V_BASE"]
    diffs = [comparisons[label]["max_abs_diff"] for label in labels]
    bars = ax.bar(labels, diffs, color=["#4c78a8", "#f58518", "#54a24b"])
    ax.axhline(summary.get("tolerance_lsb", 2), color="red", linestyle="--", linewidth=1, label="tolerância")
    ax.set_title("Diferença máxima das projeções base vs golden")
    ax.set_ylabel("LSB")
    ax.legend()
    for bar, diff in zip(bars, diffs):
        ax.text(bar.get_x() + bar.get_width() / 2, diff + 0.05, str(diff), ha="center", va="bottom")
    save_figure(PLOTS_DIR / "baseline_diff_summary.png", fig)

    print(f"Graficos gerados em {PLOTS_DIR}")

if __name__ == "__main__":
    main()

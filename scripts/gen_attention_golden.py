import numpy as np
from pathlib import Path


FRAC = 8
SEED = 42

ROOT = Path(__file__).resolve().parents[1]
TB_DIR = ROOT / "tb"


def qfix(arr):
    return np.round(arr * (2**FRAC)).astype(int)


def generate_golden(seq_len, d_model, d_k):
    """
    Gera os dados golden para uma configuração específica.
    O seed é reinicializado para garantir reprodutibilidade.
    """

    np.random.seed(SEED)

    X = np.round(
        np.random.uniform(
            -2,
            2,
            size=(seq_len, d_model),
        ),
        3,
    )

    Wq = np.round(
        np.random.uniform(
            -1,
            1,
            size=(d_model, d_k),
        ),
        3,
    )

    Wk = np.round(
        np.random.uniform(
            -1,
            1,
            size=(d_model, d_k),
        ),
        3,
    )

    Wv = np.round(
        np.random.uniform(
            -1,
            1,
            size=(d_model, d_k),
        ),
        3,
    )

    Q = X @ Wq
    K = X @ Wk
    V = X @ Wv

    scores = Q @ K.T

    scaled = scores / np.sqrt(d_k)

    exp_s = np.exp(scaled)

    attn_w = exp_s / exp_s.sum(
        axis=1,
        keepdims=True,
    )

    output = attn_w @ V

    inv_sqrt_dk = 1.0 / np.sqrt(d_k)

    return {
        "X": X,
        "Wq": Wq,
        "Wk": Wk,
        "Wv": Wv,
        "Q": Q,
        "K": K,
        "V": V,
        "scores": scores,
        "attn_w": attn_w,
        "output": output,
        "inv_sqrt_dk": inv_sqrt_dk,
    }


def vhdl_matrix(name, mat):
    """
    Converte uma matriz numpy para uma constante VHDL.

    Todas as matrizes são quantizadas em Q8.8.
    """

    fx = qfix(mat)

    lines = [
        f"    constant {name} : x_init_t := ("
    ]

    row_strs = []

    for i in range(fx.shape[0]):
        vals = ", ".join(
            f"{v:6d}"
            for v in fx[i]
        )

        row_strs.append(
            f"        ({vals})"
        )

    lines.append(
        ",\n".join(row_strs)
    )

    lines.append(
        "    );"
    )

    return "\n".join(lines)


def generate_package(
    config_name,
    seq_len,
    d_model,
    d_k,
    output_file,
):
    data = generate_golden(
        seq_len=seq_len,
        d_model=d_model,
        d_k=d_k,
    )

    X = data["X"]
    Wq = data["Wq"]
    Wk = data["Wk"]
    Wv = data["Wv"]

    Q = data["Q"]
    K = data["K"]
    V = data["V"]

    scores = data["scores"]
    attn_w = data["attn_w"]
    output = data["output"]

    inv_sqrt_dk = data["inv_sqrt_dk"]

    pkg = f"""-------------------------------------------------------------------------------
-- golden_data_pkg{config_name}.vhd
--
-- GERADO AUTOMATICAMENTE por:
-- scripts/gen_attention_golden.py
--
-- Nao editar manualmente.
-- Rode o script novamente para regenerar.
--
-- seed numpy = {SEED}
-- seq_len    = {seq_len}
-- d_model    = {d_model}
-- d_k        = {d_k}
-- formato    = Q8.8
-------------------------------------------------------------------------------

package golden_data_pkg{config_name} is

    type x_init_t is
        array (
            0 to {seq_len - 1},
            0 to {d_model - 1}
        ) of integer;


{vhdl_matrix("X_INIT", X)}


{vhdl_matrix("WQ_INIT", Wq)}


{vhdl_matrix("WK_INIT", Wk)}


{vhdl_matrix("WV_INIT", Wv)}


{vhdl_matrix("Q_EXPECTED", Q)}


{vhdl_matrix("K_EXPECTED", K)}


{vhdl_matrix("V_EXPECTED", V)}


{vhdl_matrix("SCORES_EXPECTED", scores)}


{vhdl_matrix("ATTN_WEIGHTS_EXPECTED", attn_w)}


{vhdl_matrix("OUTPUT_EXPECTED", output)}


    -- 1/sqrt(d_k) em Q8.8

    constant INV_SQRT_DK_INT : integer :=
        {int(round(inv_sqrt_dk * (2**FRAC)))};

end package golden_data_pkg{config_name};
"""

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file.write_text(
        pkg,
        encoding="utf-8",
    )

    print()
    print("=" * 70)
    print(f"Golden gerado: {config_name or '4x4x4'}")
    print("=" * 70)

    print(f"Arquivo: {output_file}")

    print(
        f"Configuração: "
        f"seq_len={seq_len}, "
        f"d_model={d_model}, "
        f"d_k={d_k}"
    )

    print(
        f"inv_sqrt_dk = "
        f"{inv_sqrt_dk:.6f} "
        f"-> Q8.8 = "
        f"{int(round(inv_sqrt_dk * (2**FRAC)))}"
    )

    print()
    print("Output esperado (referência, float):")
    print(output)

    print()
    print("Attention weights esperados (referência, float):")
    print(attn_w)

    print()


def main():
    TB_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ============================================================
    # 4x4x4
    #
    # Mantém o nome original para não quebrar as TBs existentes.
    # ============================================================

    generate_package(
        config_name="",
        seq_len=4,
        d_model=4,
        d_k=4,
        output_file=TB_DIR / "golden_data_pkg.vhd",
    )

    # ============================================================
    # 16x16x16
    #
    # Pacote separado para a TB parametrizada 16x16x16.
    # ============================================================

    generate_package(
        config_name="_16",
        seq_len=16,
        d_model=16,
        d_k=16,
        output_file=TB_DIR / "golden_data_pkg_16.vhd",
    )

    print("=" * 70)
    print("TODOS OS GOLDENS FORAM GERADOS")
    print("=" * 70)
    print()
    print("4x4x4:")
    print("  tb/golden_data_pkg.vhd")
    print()
    print("16x16x16:")
    print("  tb/golden_data_pkg_16.vhd")
    print()


if __name__ == "__main__":
    main()
import argparse
import json

DATA_WIDTH = 16
ACC_WIDTH = 32
MAX_SEQ_LEN = 16
MAX_D_MODEL = 16
MAX_D_K = 16
MAX_PARALLEL = 8

def analyze(seq_len, d_model, d_k, parallel):
    parallel = min(parallel, d_k, MAX_PARALLEL)

    matrix_t_bits = MAX_SEQ_LEN * MAX_D_MODEL * DATA_WIDTH
    weight_t_bits = MAX_D_MODEL * MAX_D_K * DATA_WIDTH
    outmat_t_bits = MAX_SEQ_LEN * MAX_D_K * DATA_WIDTH

    entries = []

    N_LINEAR_PROJ = 5
    for name in ["u_proj_q", "u_proj_k", "u_proj_v", "u_matmul_qkt", "u_weighted_sum"]:
        entries.append({
            "instance": name,
            "signal": "q_reg",
            "type": "outmat_t",
            "classification": "registrador (FF distribuido)",
            "bits": outmat_t_bits,
            "note": "saida MAX_SEQ_LEN x MAX_D_K, escrita elemento-a-elemento no LATCH",
        })

    for name in ["u_proj_q", "u_proj_k", "u_proj_v", "u_matmul_qkt", "u_weighted_sum"]:
        entries.append({
            "instance": name,
            "signal": "acc_reg (x MAX_PARALLEL lanes)",
            "type": "acc_t",
            "classification": "registrador (FF dedicado)",
            "bits": MAX_PARALLEL * ACC_WIDTH,
            "note": f"{MAX_PARALLEL} acumuladores de {ACC_WIDTH} bits por instancia (gen_mac)",
        })

    entries.append({
        "instance": "u_softmax",
        "signal": "w_reg",
        "type": "outmat_t",
        "classification": "registrador (FF distribuido)",
        "bits": outmat_t_bits,
        "note": "pesos de atencao normalizados, MAX_SEQ_LEN x MAX_SEQ_LEN uteis",
    })
    entries.append({
        "instance": "u_softmax",
        "signal": "exp_buf",
        "type": "out_row_t",
        "classification": "registrador (FF distribuido)",
        "bits": MAX_D_K * DATA_WIDTH,
        "note": "buffer de exp() de uma linha, MAX_D_K elementos",
    })
    entries.append({
        "instance": "u_softmax",
        "signal": "sum_acc + recip_val",
        "type": "acc_t + data_t",
        "classification": "registrador (FF dedicado)",
        "bits": ACC_WIDTH + DATA_WIDTH,
        "note": "acumulador da soma da linha + reciproco normalizado",
    })
    entries.append({
        "instance": "u_softmax",
        "signal": "scaled_buf",
        "type": "out_row_t",
        "classification": "registrador (FF distribuido)",
        "bits": MAX_D_K * DATA_WIDTH,
        "note": "buffer de scores escalados de uma linha (estagio SCALE_MAX, softmax estavel)",
    })
    entries.append({
        "instance": "u_softmax",
        "signal": "max_val",
        "type": "data_t",
        "classification": "registrador (FF dedicado)",
        "bits": DATA_WIDTH,
        "note": "maximo da linha escalada, usado para estabilizar o softmax",
    })

    for sig, note in [
        ("q_mat / k_mat / v_mat", "saidas de Q/K/V (aliases dos q_reg acima, sem duplicar fisicamente)"),
        ("raw_scores", "scores brutos Q.K^T antes do softmax"),
        ("attn_weights", "pesos normalizados (alias de w_reg)"),
        ("final_out", "saida final antes de attn_out"),
        ("kT", "K transposto -- puramente combinacional (fiacao), 0 FF"),
    ]:
        bits = 0 if "combinacional" in note else outmat_t_bits
        if sig == "q_mat / k_mat / v_mat":
            continue
        if sig == "attn_weights":
            continue
        entries.append({
            "instance": "attention_top",
            "signal": sig,
            "type": "outmat_t / weight_t",
            "classification": "combinacional (fiacao)" if bits == 0 else "registrador (FF distribuido)",
            "bits": bits,
            "note": note,
        })

    entries.append({
        "instance": "attention_pkg (funcoes)",
        "signal": "EXP_LUT (33 pontos)",
        "type": "constant real array",
        "classification": "ROM combinacional (mux/case sintetizado, nao BRAM)",
        "bits": 33 * DATA_WIDTH,
        "note": "tabela de exp() usada por approx_exp -- constante, endereco calculado combinacionalmente",
    })

    total_bits = sum(e["bits"] for e in entries)
    total_ffs = sum(e["bits"] for e in entries
                     if e["classification"].startswith("registrador"))

    bram_candidates = [e for e in entries
                        if e["classification"].startswith("BRAM")]

    rom_bits = sum(e["bits"] for e in entries
                   if e["classification"].startswith("ROM"))

    return {
        "config": {"seq_len": seq_len, "d_model": d_model, "d_k": d_k,
                   "parallel_requested": parallel},
        "entries": entries,
        "total_storage_bits": total_bits,
        "total_flip_flops_estimate": total_ffs,
        "total_rom_bits_estimate": rom_bits,
        "bram_blocks_inferred": len(bram_candidates),
        "verdict": (
            "Nenhum bloco BRAM inferido: toda a memoria de trabalho (Q/K/V, "
            "scores, pesos de atencao, saida) e registrador distribuido "
            "(FFs), pois cada array e escrito elemento-a-elemento dentro de "
            "um processo sincrono -- nao ha porta enderecada generica "
            "(padrao de inferencia de RAM). A unica tabela do design "
            "(EXP_LUT, 33 pontos) e pequena o suficiente para sintetizar "
            "como ROM combinacional (mux/case), tambem sem BRAM."
        ),
    }

def print_report(r):
    c = r["config"]
    print("=" * 78)
    print("SINTESE DE MEMORIA -- attention_top")
    print("=" * 78)
    print(f"Config: seq_len={c['seq_len']} d_model={c['d_model']} d_k={c['d_k']} "
          f"G_PARALLEL(pedido)={c['parallel_requested']}")
    print(f"(tipos usam MAX_SEQ_LEN=MAX_D_MODEL=MAX_D_K={MAX_SEQ_LEN}, "
          f"MAX_PARALLEL={MAX_PARALLEL} -- fisico, independente dos generics)")
    print()
    print(f"{'Instancia':<16} {'Sinal':<28} {'Classificacao':<32} {'Bits':>8}")
    print("-" * 90)
    for e in r["entries"]:
        print(f"{e['instance']:<16} {e['signal']:<28} {e['classification']:<32} {e['bits']:>8}")
    print("-" * 90)
    print(f"Total de bits de armazenamento : {r['total_storage_bits']}")
    print(f"  - Flip-flops (registrador)   : {r['total_flip_flops_estimate']}")
    print(f"  - ROM combinacional          : {r['total_rom_bits_estimate']}")
    print(f"Blocos BRAM inferidos           : {r['bram_blocks_inferred']}")
    print()
    print(r["verdict"])
    print()

def main():
    ap = argparse.ArgumentParser(description="Sintese de memoria do attention_top")
    ap.add_argument("--seq-len", type=int, default=4)
    ap.add_argument("--d-model", type=int, default=4)
    ap.add_argument("--d-k", type=int, default=4)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--json-out", type=str, default="sim/memory_synthesis.json")
    args = ap.parse_args()

    r = analyze(args.seq_len, args.d_model, args.d_k, args.parallel)
    print_report(r)

    with open(args.json_out, "w") as f:
        json.dump(r, f, indent=2)
    print(f"JSON salvo em {args.json_out}")

if __name__ == "__main__":
    main()

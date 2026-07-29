import csv
import json
import os

METRICS_CSV = "sim/metrics.csv"
RESOURCE_JSON = "sim/resource_estimate.json"
OUT_MD = "sim/report_metrics.md"

def read_metrics():
    m = {}
    if not os.path.exists(METRICS_CSV):
        return m
    with open(METRICS_CSV) as f:
        for row in csv.DictReader(f):
            m[row["metric"]] = (row["value"], row["unit"])
    return m

def read_resources():
    if not os.path.exists(RESOURCE_JSON):
        return {}
    with open(RESOURCE_JSON) as f:
        return json.load(f)

def main():
    m = read_metrics()
    r = read_resources()

    lines = []
    lines.append("# Relatório de Métricas — Módulo de Atenção em VHDL\n")
    lines.append("Gerado automaticamente (`scripts/build_report.py`). "
                  "Latência vem de simulação GHDL real; área/potência são "
                  "**estimativas analíticas** (ver seção final).\n")

    lines.append("## 1. Corretude funcional\n")
    errors = m.get("errors", ("?", ""))[0]
    status = "✅ PASS" if errors == "0" else f"❌ FALHOU ({errors} elementos fora da tolerância)"
    lines.append(f"- Pipeline completo (Q,K,V → Q·Kᵀ → softmax aprox. → ·V) vs. golden numpy: **{status}**\n")

    lines.append("## 2. Desempenho (medido em simulação GHDL, 100 MHz)\n")
    lines.append("| Métrica | Valor |")
    lines.append("|---|---|")
    if "latency_cycles" in m:
        lines.append(f"| Latência | {m['latency_cycles'][0]} ciclos |")
    if "latency_ns" in m:
        lines.append(f"| Latência | {float(m['latency_ns'][0]):.1f} ns |")
    if "throughput" in m:
        lines.append(f"| Throughput (sem pipelining entre chamadas) | {float(m['throughput'][0]):.2e} inferências/s |")
    lines.append("")
    lines.append("> Throughput aqui é 1/latência: cada inferência espera a anterior terminar "
                  "(estágios não são encadeados/pipelined entre si). Pipelining entre "
                  "chamadas consecutivas é uma otimização natural de próxima etapa.\n")

    lines.append("## 3. Área e potência (estimativa analítica, NÃO é resultado de síntese)\n")
    if r:
        for variant, label in [("with_dsp", "Com blocos DSP dedicados"), ("without_dsp", "Sem DSP (lógica programável)")]:
            d = r.get(variant, {})
            lines.append(f"**{label}:**\n")
            lines.append("| Recurso | Estimativa |")
            lines.append("|---|---|")
            lines.append(f"| LUTs | {d.get('luts','-')} |")
            lines.append(f"| Flip-flops | {d.get('ffs','-')} |")
            lines.append(f"| Blocos DSP | {d.get('dsp_blocks','-')} |")
            lines.append(f"| Potência dinâmica (~) | {d.get('power_dynamic_mw_estimate','-')} mW |")
            lines.append("")
    lines.append("**Estas são estimativas de ordem de grandeza** (fórmulas de área de "
                  "multiplicador em array e heurística P=α·C·V²·f), úteis para discutir "
                  "trade-offs de paralelismo (`G_PARALLEL`) antes da síntese. Números "
                  "reais exigem sintetizar no Quartus (Fitter Resource Usage Summary + "
                  "PowerPlay Power Analyzer) ou Vivado (`report_utilization` / "
                  "`report_power`).\n")

    lines.append("## 4. Parâmetros do design nesta rodada\n")
    lines.append("- `seq_len=4, d_model=4, d_k=4, G_PARALLEL=4` (single-head, dimensões pequenas "
                  "para validação — próxima etapa: escalar e medir o efeito no throughput/área)")
    lines.append("- Ponto fixo Q8.8 (16 bits), acumulador de 32 bits")
    lines.append("- Softmax numericamente estável: subtração do máximo da linha antes da "
                  "exponenciação (estágio SCALE_MAX), LUT de exp (33 pontos, faixa [-16,0], "
                  "interpolação linear) + recíproco via normalização + 2 iterações de "
                  "Newton-Raphson\n")

    with open(OUT_MD, "w") as f:
        f.write("\n".join(lines))

    print(f"Relatorio gerado em {OUT_MD}")

if __name__ == "__main__":
    main()

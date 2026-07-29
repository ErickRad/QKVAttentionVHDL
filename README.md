# QKV Attention Module em VHDL

Implementação de um módulo de **Self-Attention** em VHDL-2008, desenvolvido para estudar a implementação de mecanismos de atenção em hardware digital utilizando **aritmética de ponto fixo Q8.8**, unidades MAC, máquinas de estados e aproximações sintetizáveis para funções matemáticas de alto custo.

O projeto implementa o pipeline completo de atenção:

```text
X
│
├── X · Wq ──→ Q
├── X · Wk ──→ K
└── X · Wv ──→ V
                │
                ▼
             Q · Kᵀ
                │
                ▼
          Scale por √dₖ
                │
                ▼
          Softmax aproximado
                │
                ▼
             Attention
                │
                ▼
           Attention · V
                │
                ▼
             Output
```

A arquitetura foi desenvolvida com foco em:

* implementação RTL em VHDL-2008;
* aritmética inteira de ponto fixo;
* implementação de Self-Attention em hardware;
* redução do custo computacional do softmax;
* validação contra golden model em Python/NumPy;
* parametrização de dimensões;
* avaliação de latência;
* avaliação de throughput;
* análise de memória;
* estimativa de recursos;
* síntese RTL com GHDL;
* geração de netlists;
* validação de uma segunda implementação totalmente sintetizável.

---

# Visão geral

O mecanismo de atenção implementado é baseado na formulação de **Scaled Dot-Product Attention**:

[
Attention(Q,K,V)
================

softmax
\left(
\frac{QK^T}{\sqrt{d_k}}
\right)V
]

As projeções de entrada são:

[
Q = XW_Q
]

[
K = XW_K
]

[
V = XW_V
]

O fluxo completo pode ser visualizado como:

```text
                    ┌─────────────┐
                    │   Input X   │
                    └──────┬──────┘
                           │
              ┌────────────┼────────────┐
              │            │            │
              ▼            ▼            ▼
           X · Wq       X · Wk       X · Wv
              │            │            │
              ▼            ▼            ▼
              Q            K            V
               \           │           /
                \          │          /
                 └──── Q · Kᵀ ───────┘
                         │
                         ▼
                  Scale by 1/√dₖ
                         │
                         ▼
                   Softmax approx.
                         │
                         ▼
                       Attn
                         │
                         ▼
                     Attn · V
                         │
                         ▼
                       Output
```

---

# Arquitetura RTL

O projeto possui uma hierarquia RTL composta pelo módulo principal `attention_top`, pelas projeções lineares, pelo bloco de softmax e pelas unidades MAC.

A hierarquia lógica é:

```text
attention_top
│
├── linear_proj
│   └── mac_unit
│
├── linear_proj
│   └── mac_unit
│
├── linear_proj
│   └── mac_unit
│
├── scale_softmax
│
├── linear_proj
│   └── mac_unit
│
└── linear_proj
    └── mac_unit
```

O diagrama abaixo representa a hierarquia de instâncias do RTL:

![Hierarquia RTL do módulo de atenção](doc/rtl_hierarchy.svg)

> **Nota:** este diagrama representa a hierarquia estrutural do RTL. Ele não é um netlist sintetizado e não representa a quantidade real de primitivas lógicas após síntese.

---

# Teoria do mecanismo de atenção

## Query, Key e Value

O mecanismo de atenção utiliza três representações:

* **Query (Q)** — representa o que cada posição está procurando;
* **Key (K)** — representa as características usadas para calcular relevância;
* **Value (V)** — contém a informação efetivamente agregada.

Para uma entrada:

[
X \in \mathbb{R}^{S \times d_{model}}
]

as projeções são:

[
Q = XW_Q
]

[
K = XW_K
]

[
V = XW_V
]

onde:

* (S) é o comprimento da sequência;
* (d_{model}) é a dimensão do modelo;
* (d_k) é a dimensão dos vetores Query e Key.

---

## Produto Q·Kᵀ

A matriz de scores é:

[
Scores = QK^T
]

Cada elemento é calculado como:

[
Score_{ij}
==========

\sum_{k=0}^{d_k-1}
Q_{ik}K_{jk}
]

No hardware, isso corresponde a uma sequência de operações MAC:

```text
Q[i][0] × K[j][0]
        +
Q[i][1] × K[j][1]
        +
Q[i][2] × K[j][2]
        +
...
        +
Q[i][dk-1] × K[j][dk-1]
        =
Score[i][j]
```

Essa operação mede a similaridade entre uma Query e todas as Keys.

---

## Escalonamento

Os scores são escalados por:

[
\frac{1}{\sqrt{d_k}}
]

resultando em:

[
ScaledScores
============

\frac{QK^T}{\sqrt{d_k}}
]

O escalonamento reduz a magnitude dos produtos escalares quando a dimensão (d_k) aumenta.

Sem essa etapa, os valores de entrada do softmax podem apresentar magnitudes elevadas, fazendo com que a distribuição de atenção fique excessivamente concentrada.

No hardware, a operação é implementada utilizando a representação de ponto fixo e aproximações compatíveis com a arquitetura.

---

## Softmax

O softmax é definido como:

[
softmax(x_i)
============

\frac{e^{x_i}}
{\sum_j e^{x_j}}
]

O resultado possui:

[
0 \leq softmax(x_i) \leq 1
]

e:

[
\sum_i softmax(x_i)=1
]

Isso transforma os scores em pesos de atenção.

---

## Softmax numericamente estável

A implementação utiliza a forma numericamente estável:

[
softmax(x_i)
============

\frac{e^{x_i-\max(x)}}
{\sum_j e^{x_j-\max(x)}}
]

Como:

[
x_i-\max(x)\leq0
]

os argumentos da exponencial ficam limitados a uma faixa mais adequada para a aproximação utilizada no hardware.

O pipeline interno pode ser representado como:

```text
SCORES
   │
   ▼
SCALE
   │
   ▼
SCALE_MAX
   │
   ├── encontra máximo da linha
   │
   ▼
SUB_MAX
   │
   ▼
EXP LUT
   │
   ▼
SUM EXP
   │
   ▼
RECIPROCAL
   │
   ▼
NORMALIZE
   │
   ▼
ATTENTION
```

O estágio `SCALE_MAX` foi introduzido para aumentar a estabilidade numérica em dimensões maiores.

---

# Aritmética de ponto fixo Q8.8

O projeto utiliza a representação **Q8.8**.

```text
┌───────────────┬───────────────┐
│  8 bits       │  8 bits       │
│  parte inteira│  parte fracion│
└───────────────┴───────────────┘
       16 bits totais
```

A escala utilizada é:

[
2^8=256
]

Portanto:

[
real=\frac{integer}{256}
]

Exemplos:

| Valor real | Representação inteira |
| ---------: | --------------------: |
|        1,0 |                   256 |
|        0,5 |                   128 |
|       0,25 |                    64 |
|       -1,0 |                  -256 |

Para uma multiplicação:

[
a_{Q8.8}\times b_{Q8.8}
]

o resultado possui escala (2^{16}).

Por isso, após a multiplicação, é necessário ajustar novamente a escala:

[
result=
\frac{a\times b}{2^8}
]

Em hardware, isso pode ser representado conceitualmente por:

```text
result = (a × b) >> 8
```

A utilização de ponto fixo evita a necessidade de unidades de ponto flutuante e torna a implementação mais adequada para FPGA.

---

# Unidade MAC

A unidade MAC é o principal bloco computacional da arquitetura.

Sua operação é:

[
ACC_{novo}
==========

ACC_{anterior}
+
A\times B
]

A estrutura conceitual é:

```text
        A ─────┐
               │
               ▼
            ┌──────┐
        B ─►│ MUL  │
            └──┬───┘
               │
               ▼
            ┌──────┐
            │ ADD  │◄──── ACC
            └──┬───┘
               │
               ▼
              ACC
```

As unidades MAC são utilizadas nas operações:

* `X·Wq`;
* `X·Wk`;
* `X·Wv`;
* `Q·Kᵀ`;
* `Attention·V`.

O netlist sintetizado da unidade MAC pode ser visualizado abaixo:

![Netlist sintetizado da unidade MAC](doc/mac_unit_RTL.jpg)

O netlist mostra primitivas geradas durante o processo de síntese, incluindo operações como:

```text
$sext
$smul
$mux2
$iadff
```

---

# Aproximação da exponencial

A exponencial é uma operação relativamente cara de implementar diretamente em lógica digital.

Por isso, o projeto utiliza uma LUT:

```text
x
│
▼
Índice
│
▼
EXP_LUT
│
▼
Aproximação de eˣ
```

Na versão sintetizável, a síntese realizada pelo GHDL identificou uma ROM:

```text
ROM "n10426"
width: 32 bits
depth: 33
```

Isso confirma que a LUT utilizada pela aproximação da exponencial é representada como uma estrutura ROM combinacional real no circuito sintetizado.

---

# Aproximação do recíproco

Após o cálculo:

[
S=\sum_j e^{x_j}
]

é necessário calcular:

[
\frac{1}{S}
]

para normalizar o softmax.

A implementação original utiliza uma aproximação iterativa baseada em Newton-Raphson.

A família sintetizável `_synth` substitui essa abordagem por uma LUT de recíproco baseada em mantissa normalizada.

O fluxo é:

```text
Valor
│
▼
Normalização
│
▼
Barrel Shift
│
▼
Extração da mantissa
│
▼
Índice da LUT
│
▼
Recíproco aproximado
```

Essa alteração permite que a implementação seja sintetizada sem utilizar o tipo `real`.

---

# Pipeline completo

O módulo `attention_top` coordena os estágios através de uma FSM.

A sequência é:

```text
IDLE
 │
 ▼
Q_PROJECTION
 │
 ▼
K_PROJECTION
 │
 ▼
V_PROJECTION
 │
 ▼
SCORE
 │
 ▼
SCALE_SOFTMAX
 │
 ▼
OUTPUT
 │
 ▼
DONE
```

O sinal `start` inicia uma operação.

O sinal `done` indica que o resultado final está disponível.

A arquitetura atual executa os estágios sequencialmente.

Não existe pipelining entre chamadas consecutivas.

---

# Métricas de desempenho

## Resumo

| Métrica                      |              Resultado | Origem             |
| ---------------------------- | ---------------------: | ------------------ |
| Corretude funcional          |                   PASS | Simulação GHDL     |
| Configurações parametrizadas |               8/8 PASS | GHDL               |
| Configuração máxima validada |               16×16×16 | GHDL               |
| Latência 4×4×4               |             141 ciclos | Simulação          |
| Latência 8×8×8               |             457 ciclos | Simulação          |
| Latência 16×16×16            |            2529 ciclos | Simulação          |
| Clock de referência          |                100 MHz | Configuração       |
| Período de clock             |                  10 ns | Configuração       |
| Latência 4×4×4               |                1,41 µs | Derivada           |
| Throughput 4×4×4             | ≈709.220 inferências/s | Derivado           |
| BRAM inferidas               |                      0 | Análise estrutural |
| ROM sintetizada              |  32 bits × 33 posições | GHDL Synth         |
| Netlist `attention_top`      |             ≈2.746 nós | GHDL Synth         |
| Tolerância pipeline          |                 40 LSB | Testbench          |

---

## Latência

As latências documentadas para a implementação são:

| Configuração |    Latência |
| ------------ | ----------: |
| 4×4×4        |  141 ciclos |
| 8×8×8        |  457 ciclos |
| 16×16×16     | 2529 ciclos |

Com frequência de:

[
f=100MHz
]

temos:

[
T_{clock}=10ns
]

Para a configuração 4×4×4:

[
T_{latência}
============

141\times10ns
]

[
T_{latência}
============

1410ns
]

ou:

```text
1,41 µs
```

---

## Throughput

Sem pipelining entre chamadas:

[
Throughput
==========

\frac{1}{T_{latência}}
]

Para 4×4×4:

[
Throughput
\approx
\frac{1}{1,41\mu s}
]

resultando em aproximadamente:

```text
709.220 inferências/s
```

Esse número representa o throughput teórico derivado da latência de uma chamada completa.

Ele não significa que 709 mil entradas são processadas simultaneamente.

A arquitetura atual opera no modelo:

```text
start
  │
  ▼
Processamento completo
  │
  ▼
done
  │
  ▼
Nova chamada
```

---

# Crescimento da latência

O aumento da dimensão da sequência eleva significativamente a latência.

```text
4 × 4 × 4
141 ciclos
   │
   ▼
8 × 8 × 8
457 ciclos
   │
   ▼
16 × 16 × 16
2529 ciclos
```

Isso ocorre principalmente porque a atenção possui termos quadráticos em relação ao comprimento da sequência.

O custo aproximado é:

[
O(3Sd_{model}d_k + 2S^2d_k)
]

O primeiro termo representa as três projeções:

[
Q=XW_Q
]

[
K=XW_K
]

[
V=XW_V
]

Enquanto os termos quadráticos representam:

[
QK^T
]

e:

[
Attention\cdot V
]

Portanto, à medida que `S` cresce, o custo da atenção tende a dominar a execução.

---

# Gráficos de métricas

Se os gráficos estiverem presentes no diretório `doc/`, eles podem ser exibidos diretamente no README.

## Latência por configuração

![Latência por configuração](doc/plot_latency_by_config.png)

## DSPs versus Throughput

![DSPs versus Throughput](doc/plot_dsp_vs_throughput.png)

## Distribuição do erro

![Distribuição do erro](doc/plot_error_histogram.png)

## Hardware versus Golden Model

![Comparação Hardware versus Golden Model](doc/plot_hw_vs_golden_scatter.png)

---

# Corretude funcional

A corretude é validada comparando a saída do RTL com um golden model gerado em Python/NumPy.

O fluxo é:

```text
Python / NumPy
      │
      ▼
Golden Reference
      │
      ▼
golden_data_pkg.vhd
      │
      ▼
Testbench VHDL
      │
      ▼
GHDL
      │
      ▼
Comparação
```

O resultado documentado atualmente apresenta:

```text
errors = 0
```

A comparação considera as tolerâncias definidas para cada estágio.

---

# Tolerâncias numéricas

## Projeção linear

A projeção linear utiliza aritmética inteira determinística.

Tolerância:

```text
2 LSB
```

---

## Softmax

O softmax utiliza:

* LUT de exponencial;
* aproximação do recíproco;
* representação Q8.8.

Tolerância:

```text
15 LSB
```

---

## Pipeline completo

O erro produzido pelo softmax propaga-se para:

[
Attention\cdot V
]

Na versão parametrizada atual:

```text
40 LSB
```

A tolerância foi aumentada de 25 para 40 LSB após análise da precisão Q8.8.

Em situações de softmax quase one-hot, uma diferença de apenas 1 LSB:

[
\frac{1}{256}
]

pode ser amplificada na saída final após a multiplicação pela matriz `V`.

Esse comportamento é consequência da quantização e não necessariamente representa um erro estrutural do RTL.

---

# Parametrização

A arquitetura suporta dimensões máximas:

```text
MAX_SEQ_LEN = 16
MAX_D_MODEL = 16
MAX_D_K     = 16
```

As configurações são expressas como:

```text
(seq_len, d_model, d_k)
```

Exemplos:

```text
4 × 4 × 4
8 × 8 × 8
16 × 16 × 16
```

O projeto também possui o parâmetro:

```text
G_PARALLEL
```

que controla o grau de paralelismo.

A parametrização é validada por simulação real com GHDL.

---

# Testes parametrizados

O script:

```text
scripts/param_sweep.py
```

executa uma varredura de configurações.

O resultado documentado é:

```text
8 / 8 configurações PASS
```

incluindo:

```text
16 × 16 × 16
```

Os resultados são armazenados em:

```text
sim/param_sweep_report.md
sim/param_sweep.csv
```

A validação demonstra que a arquitetura suporta diferentes combinações de dimensões dentro dos limites definidos.

---

# Síntese de memória

A ferramenta:

```text
scripts/memory_synthesis_report.py
```

analisa as estruturas de armazenamento utilizadas pelo RTL.

São avaliados elementos como:

* `q_reg`;
* `w_reg`;
* `exp_buf`;
* `acc_reg`;
* `EXP_LUT`.

O resultado documentado é:

```text
BRAM inferidas: 0
```

A arquitetura atual utiliza arrays acessados elemento a elemento dentro de processos síncronos.

Esse padrão tende a produzir:

```text
Flip-Flops
+
Lógica combinacional
```

em vez de:

```text
Block RAM
```

A única estrutura identificada como ROM durante a síntese é a LUT da exponencial.

---

# Limitação dos arrays

Os tipos de array são dimensionados para os valores máximos:

```text
MAX_SEQ_LEN  = 16
MAX_D_MODEL  = 16
MAX_D_K      = 16
```

Assim, uma configuração lógica:

```text
4 × 4 × 4
```

pode utilizar estruturas fisicamente dimensionadas para:

```text
16 × 16 × 16
```

Isso ocorre devido às limitações práticas da parametrização de tipos de arrays em VHDL-2008.

Portanto, existe uma diferença entre:

```text
Dimensão lógica
```

e:

```text
Dimensão física reservada
```

Uma futura otimização poderia utilizar:

* BRAM;
* RAM distribuída;
* memória externa;
* buffers parametrizados;
* streaming.

---

# Estimativa de recursos

O script:

```text
scripts/resource_estimate.py
```

realiza estimativas analíticas para:

* LUTs;
* Flip-Flops;
* DSPs;
* potência dinâmica.

Esses valores são estimativas e não representam uma implementação física específica.

A classificação correta é:

| Métrica            | Tipo               |
| ------------------ | ------------------ |
| Corretude          | Medida             |
| Latência           | Medida             |
| Clock da simulação | Definido           |
| Throughput         | Derivado           |
| LUTs               | Estimado           |
| FFs                | Estimado           |
| DSPs               | Estimado           |
| Potência           | Estimada           |
| BRAM               | Análise estrutural |
| Netlist            | Sintetizado        |

---

# Estimativa de potência

A potência dinâmica é estimada utilizando:

[
P=\alpha CV^2f
]

onde:

* (\alpha) é o fator de atividade;
* (C) é a capacitância efetiva;
* (V) é a tensão;
* (f) é a frequência.

Essa abordagem é útil para análises didáticas e comparações relativas.

Não representa uma medição física real.

Para resultados reais, é necessário utilizar a ferramenta de implementação da FPGA alvo.

---

# Síntese RTL real com GHDL

O projeto possui uma segunda família de módulos com sufixo:

```text
_synth
```

Arquivos:

```text
src/attention_pkg_synth.vhd
src/mac_unit_synth.vhd
src/linear_proj_synth.vhd
src/scale_softmax_synth.vhd
src/attention_top_synth.vhd
```

Essa família foi criada porque alguns componentes da implementação original utilizam construções adequadas para simulação, mas incompatíveis com síntese tradicional.

O principal exemplo é o uso de:

```vhdl
real
```

A família `_synth` substitui essas operações por aritmética inteira e estruturas sintetizáveis.

---

# Netlist sintetizado

O comando:

```bash
make synth
```

utiliza o motor:

```text
ghdl synth
```

para gerar um netlist RTL sintetizado.

São gerados artefatos como:

```text
sim_synth/attention_top_netlist.vhd
doc/attention_top_netlist.dot
doc/mac_unit_netlist.dot
```

O netlist completo do módulo de atenção é visualizado abaixo:

![Netlist sintetizado do Attention Top](doc/attention_top_RTL_synth.jpg)

O circuito possui aproximadamente:

```text
2.746 nós
```

O layout foi gerado utilizando `sfdp`/force-directed, pois o layout hierárquico tradicional torna-se ilegível nessa escala.

O `linear_proj` completamente expandido pode chegar a aproximadamente:

```text
25.000 nós
```

Por isso, uma visualização estática não é adequada para inspeção detalhada desse módulo.

---

# Verificação da implementação sintetizável

O comando:

```bash
make synth-verify
```

executa:

```text
tb/tb_attention_param_synth.vhd
```

contra os módulos:

```text
*_synth.vhd
```

As configurações validadas são:

| Configuração | Resultado |    Latência |
| ------------ | --------- | ----------: |
| 4×4×4        | PASS      |  141 ciclos |
| 8×8×8        | PASS      |  457 ciclos |
| 16×16×16     | PASS      | 2529 ciclos |

A implementação sintetizável apresenta as mesmas latências documentadas da versão original nessas configurações.

O erro permanece dentro da tolerância:

```text
40 LSB
```

---

# Diferença entre RTL, simulação e síntese

É importante diferenciar os seguintes níveis:

```text
RTL
│
├── Estrutura VHDL escrita pelo desenvolvedor
│
▼
Simulação GHDL
│
├── Valida comportamento
├── Mede ciclos
└── Compara com golden
│
▼
Síntese GHDL
│
├── Expande operações
├── Cria netlist
└── Identifica primitivas
│
▼
Síntese FPGA
│
├── LUTs reais
├── FFs reais
├── DSPs reais
├── BRAMs reais
└── Timing real
```

O GHDL consegue validar função e comportamento temporal, mas não fornece sozinho os recursos físicos de uma FPGA específica.

---

# Entradas do Makefile

## Limpeza

```bash
make clean
```

Remove os artefatos gerados.

---

## Compilação e validação completa

```bash
make all
```

Compila os módulos e executa o fluxo principal de validação.

---

## Projeção linear

```bash
make linear
```

Valida:

[
Q=XW_Q
]

e a implementação de projeção linear/MAC.

---

## Softmax

```bash
make softmax
```

Valida:

```text
Scale
+
Softmax aproximado
```

---

## Pipeline completo

```bash
make wf
```

Executa o pipeline end-to-end:

```text
Q
↓
K
↓
V
↓
QKᵀ
↓
Scale
↓
Softmax
↓
Attention·V
```

---

## Métricas

```bash
make metrics
```

Gera os relatórios de métricas e recursos.

Artefatos principais:

```text
sim/metrics.csv
sim/resource_estimate.txt
sim/report_metrics.md
```

---

## Síntese de memória

```bash
make memsynth
```

Gera:

```text
sim/memory_synthesis.json
```

---

## Varredura paramétrica

```bash
make param
```

Executa a suite completa de parametrização.

Gera:

```text
sim/param_sweep_report.md
sim/param_sweep.csv
```

---

## Varredura rápida

```bash
make param-quick
```

Executa apenas uma quantidade reduzida de configurações para validação rápida.

---

## Síntese RTL

```bash
make synth
```

Executa:

```text
ghdl synth
```

e gera os netlists.

---

## Verificação sintetizável

```bash
make synth-verify
```

Executa o testbench contra os módulos `_synth`.

---

## Inferência VHDL

```bash
make inference-vhdl
```

Gera os sinais internos da inferência.

---

## Inferência 16×16×16

```bash
make inference-vhdl-16
```

Executa a versão de maior dimensão.

---

## Todas as inferências

```bash
make inference-vhdl-all
```

Executa as inferências disponíveis.

---

# Fluxo recomendado

Para uma validação completa:

```bash
make clean
make all
make linear
make softmax
make wf
make metrics
make memsynth
make param
make synth
make synth-verify
make inference-vhdl-all
```

Para uma validação rápida:

```bash
make clean
make metrics
make param-quick
make synth-verify
```

---

# Golden Model

O golden model é gerado utilizando Python/NumPy.

Scripts principais:

```text
scripts/gen_attention_golden.py
scripts/gen_param_golden.py
scripts/gen_golden.py
```

O fluxo é:

```text
Python / NumPy
      │
      ▼
Golden Data
      │
      ▼
VHDL Package
      │
      ▼
Testbench
```

Arquivos gerados:

```text
tb/golden_data_pkg.vhd
tb/golden_data_pkg_16.vhd
tb/param_golden_pkg.vhd
```

Esses arquivos são gerados automaticamente e não devem ser editados manualmente.

Se as dimensões ou pesos forem modificados, o golden deve ser regenerado.

---

# Inferência e análise dos sinais

O projeto permite exportar sinais intermediários da execução.

Entre os artefatos estão:

```text
feature_map.csv
feature_map_plus_pe.csv
positional_encoding.csv
q_linear.csv
k_linear.csv
v_linear.csv
comparison_q.csv
comparison_k.csv
comparison_v.csv
summary.txt
```

O fluxo de análise é:

```text
Feature Map
    │
    ▼
Feature Map + Positional Encoding
    │
    ▼
Q / K / V
    │
    ▼
Comparação HW × Golden
```

Isso permite localizar eventuais erros em cada estágio da arquitetura.

---

# Métricas: medido versus estimado

## Medido diretamente

```text
Corretude funcional
Latência em ciclos
Período de clock da simulação
Número de erros
```

## Derivado

```text
Throughput
```

## Estimado

```text
LUTs
FFs
DSPs
Potência
```

## Sintetizado

```text
Netlist
Primitivas lógicas
Estrutura de ROM/LUT
Número de nós
```

---

# Obtenção de recursos reais da FPGA

Para obter métricas físicas reais, o projeto deve ser sintetizado para a FPGA alvo.

## Intel Quartus

Fluxo típico:

```text
Processing
    ↓
Start Compilation
    ↓
Compilation Report
    ↓
Fitter
    ↓
Resource Usage Summary
```

As métricas obtidas incluem:

* ALMs;
* registradores;
* LUTs;
* DSPs;
* memória.

Para potência:

```text
Power Analyzer Tool
```

pode ser utilizado.

---

## AMD/Xilinx Vivado

Fluxo típico:

```text
synth_design
    ↓
report_utilization
    ↓
report_power
```

Esses fluxos fornecem informações que o GHDL não consegue fornecer sozinho, como:

* utilização física;
* frequência máxima;
* slack;
* DSPs reais;
* BRAMs reais;
* potência.

---

# Limitações conhecidas

## 1. Sem compartilhamento de recursos

Atualmente os principais estágios possuem recursos independentes.

Isso simplifica o controle, mas aumenta a área.

Uma alternativa seria compartilhar um banco de MACs:

```text
             ┌─────────────┐
             │   MAC Pool  │
             └──────┬──────┘
                    │
          ┌─────────┼─────────┐
          ▼         ▼         ▼
          Q         K         V
```

Isso reduziria a área, mas aumentaria:

* latência;
* complexidade da FSM;
* multiplexação;
* número de ciclos.

---

## 2. Softmax aproximado

O softmax é aproximado por construção:

```text
LUT de exponencial
+
Recíproco aproximado
+
Q8.8
```

Essa decisão reduz o custo de hardware, mas introduz erro numérico.

O erro é medido e reportado pelos testbenches.

---

## 3. Ausência de pipeline entre chamadas

A arquitetura atual não sobrepõe inferências.

O modelo atual é:

```text
Inferência 1
───────────────►

Inferência 2
                ───────────────►

Inferência 3
                                ───────────────►
```

Uma arquitetura futura poderia executar:

```text
Entrada 1 → Estágio A → Estágio B → Estágio C
Entrada 2             → Estágio A → Estágio B → Estágio C
Entrada 3                       → Estágio A → Estágio B → Estágio C
```

A principal consequência seria um aumento significativo do throughput.

---

## 4. Dimensões pequenas

O projeto suporta dimensões de até:

```text
16 × 16 × 16
```

O objetivo é validar o conceito e estudar a arquitetura.

Uma implementação maior exigiria:

* BRAM;
* streaming;
* tiling;
* buffers;
* maior paralelismo;
* gerenciamento eficiente de pesos.

---

## 5. Arrays superdimensionados

As estruturas físicas são dimensionadas pelos valores máximos.

Isso pode aumentar a quantidade de registradores utilizada mesmo em configurações pequenas.

Uma futura otimização seria migrar os buffers para:

```text
BRAM
RAM distribuída
SRAM
Memória externa
```

---

# Resultados principais

O projeto demonstra que é possível implementar o pipeline de Self-Attention em VHDL utilizando aritmética de ponto fixo e aproximações compatíveis com hardware.

Os resultados documentados mostram:

* pipeline completo de atenção funcional;
* representação Q8.8;
* validação contra golden model;
* 8/8 configurações parametrizadas aprovadas;
* suporte até 16×16×16;
* latência de 141 ciclos em 4×4×4;
* latência de 457 ciclos em 8×8×8;
* latência de 2529 ciclos em 16×16×16;
* throughput teórico de aproximadamente 709 mil inferências/s em 4×4×4 a 100 MHz;
* ausência de BRAM inferida na análise estrutural atual;
* LUT/ROM de 32 bits × 33 posições identificada na síntese;
* netlist sintetizado com aproximadamente 2.746 nós para `attention_top`;
* implementação `_synth` validada em 4×4×4, 8×8×8 e 16×16×16;
* geração de netlist real através do `ghdl synth`.

---

# Próximas otimizações

## Compartilhamento de MACs

Reduzir área através da reutilização das unidades MAC.

## Pipeline

Pipeline entre:

```text
Q/K/V
↓
QKᵀ
↓
Softmax
↓
Attention·V
```

## Paralelismo

Avaliar diferentes valores de:

```text
G_PARALLEL
```

buscando o melhor equilíbrio:

```text
Área × Latência × Throughput
```

## Memória

Migrar estruturas de armazenamento para:

```text
BRAM
RAM distribuída
```

## Quantização

Avaliar diferentes formatos:

```text
Q8.8
Q6.10
Q4.12
Q10.6
```

## Softmax

Avaliar:

* LUT segmentada;
* CORDIC;
* aproximações polinomiais;
* LUT de recíproco;
* maior precisão fracionária.

## Implementação FPGA

Fluxo futuro:

```text
RTL
  ↓
Síntese
  ↓
Place & Route
  ↓
Timing Analysis
  ↓
Power Analysis
```

Com isso será possível obter:

* frequência máxima;
* utilização real;
* potência;
* slack;
* DSPs;
* BRAMs;
* recursos físicos.

---

# Estrutura do projeto

```text
QKVAttentionModule/
│
├── Makefile
├── README.md
│
├── src/
│   ├── attention_pkg.vhd
│   ├── mac_unit.vhd
│   ├── linear_proj.vhd
│   ├── scale_softmax.vhd
│   ├── attention_top.vhd
│   │
│   ├── attention_pkg_synth.vhd
│   ├── mac_unit_synth.vhd
│   ├── linear_proj_synth.vhd
│   ├── scale_softmax_synth.vhd
│   └── attention_top_synth.vhd
│
├── tb/
│   ├── tb_linear_proj.vhd
│   ├── tb_scale_softmax.vhd
│   ├── tb_attention_top.vhd
│   ├── tb_attention_param.vhd
│   ├── tb_attention_param_synth.vhd
│   ├── tb_inference_dump.vhd
│   ├── tb_inference_dump_16.vhd
│   └── golden_data_pkg.vhd
│
├── scripts/
│   ├── gen_attention_golden.py
│   ├── gen_param_golden.py
│   ├── gen_golden.py
│   ├── param_sweep.py
│   ├── memory_synthesis_report.py
│   ├── resource_estimate.py
│   ├── build_report.py
│   ├── inference_test.py
│   └── plot_inference_results.py
│
├── sim/
│   ├── metrics.csv
│   ├── report_metrics.md
│   ├── param_sweep_report.md
│   ├── param_sweep.csv
│   ├── memory_synthesis.json
│   └── inference/
│
├── sim_synth/
│   └── attention_top_netlist.vhd
│
└── doc/
    ├── rtl_hierarchy.svg
    ├── mac_unit_RTL.jpg
    ├── attention_top_RTL_synth.jpg
    ├── mac_unit_netlist.dot
    ├── attention_top_netlist.dot
    ├── plot_latency_by_config.png
    ├── plot_dsp_vs_throughput.png
    ├── plot_error_histogram.png
    └── plot_hw_vs_golden_scatter.png
```

---

# Resumo da arquitetura

```text
┌───────────────────────────────────────────────┐
│                 ATTENTION TOP                 │
│                                               │
│  ┌────────┐  ┌────────┐  ┌────────┐          │
│  │ X · Wq │  │ X · Wk │  │ X · Wv │          │
│  └───┬────┘  └───┬────┘  └───┬────┘          │
│      │            │            │              │
│      ▼            ▼            ▼              │
│      Q            K            V              │
│       \           │           /               │
│        \          │          /                │
│         └──── Q · Kᵀ ───────┘                 │
│                 │                             │
│                 ▼                             │
│          Scale + Softmax                      │
│                 │                             │
│                 ▼                             │
│               Attn                            │
│                 │                             │
│                 ▼                             │
│             Attn · V                          │
│                 │                             │
│                 ▼                             │
│              OUTPUT                           │
└───────────────────────────────────────────────┘
```

---

# Conclusão

O projeto implementa uma arquitetura funcional de **Scaled Dot-Product Attention em VHDL**, utilizando aritmética de ponto fixo, unidades MAC e aproximações matemáticas voltadas para hardware.

A validação ocorre em múltiplos níveis:

```text
Python / NumPy
      │
      ▼
Golden Model
      │
      ▼
Simulação GHDL
      │
      ▼
Testes unitários
      │
      ▼
Teste end-to-end
      │
      ▼
Sweep paramétrico
      │
      ▼
Implementação _synth
      │
      ▼
ghdl synth
      │
      ▼
Netlist
```

Os resultados demonstram que a arquitetura é funcionalmente válida e fornece uma base para estudos de otimização de hardware.

O projeto atual prioriza:

```text
Validação
+
Simplicidade arquitetural
+
Parametrização
+
Reprodutibilidade
```

enquanto as próximas etapas devem priorizar:

```text
Menor área
+
Maior frequência
+
Maior throughput
+
Uso eficiente de memória
+
Pipeline
+
Compartilhamento de recursos
```

A implementação de pipelining, compartilhamento de MACs, armazenamento em BRAM e síntese direcionada à FPGA alvo são os próximos passos naturais para transformar a implementação atual em uma arquitetura mais eficiente e próxima de uma implementação de hardware de produção.

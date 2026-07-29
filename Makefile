GHDL      = ghdl
STD       = --std=08
WORKDIR   = sim

PKGS       = src/attention_pkg.vhd \
             tb/golden_data_pkg.vhd \
             tb/golden_data_pkg_16.vhd

SRC        = src/mac_unit.vhd \
             src/linear_proj.vhd \
             src/scale_softmax.vhd \
             src/attention_top.vhd

TB_LINEAR    = tb/tb_linear_proj.vhd
TB_SOFTMAX   = tb/tb_scale_softmax.vhd
TB_TOP       = tb/tb_attention_top.vhd
TB_INFERENCE = tb/tb_inference_dump.vhd
TB_INFERENCE_16 = tb/tb_inference_dump_16.vhd

INFERENCE_SCRIPT = scripts/inference_test.py
PLOT_SCRIPT      = scripts/plot_inference_results.py

BLUE   = \033[1;34m
GREEN  = \033[1;32m
YELLOW = \033[1;33m
RED    = \033[1;31m
CYAN   = \033[1;36m
RESET  = \033[0m

define title
	@printf "\n$(GREEN)%s$(RESET)\n" "$(1)"
endef

define step
	@printf "\n$(BLUE)->$(RESET) %s\n" "$(1)"
endef

define ok
	@printf "\n$(GREEN)✓$(RESET) %s\n" "$(1)"
endef

define warn
	@printf "\n$(YELLOW)!$(RESET) %s\n" "$(1)"
endef

define fail
	@printf "\n$(RED)✗$(RESET) %s\n" "$(1)"
endef


all: $(WORKDIR)

	$(call title,Compiling VHDL sources)

	$(GHDL) -a $(STD) --workdir=$(WORKDIR) \
		$(PKGS) \
		$(SRC) \
		$(TB_LINEAR) \
		$(TB_SOFTMAX) \
		$(TB_TOP) \
		$(TB_INFERENCE) \
		$(TB_INFERENCE_16)

	$(call ok,Done)

	$(call title,Teste end-to-end Attention)

	$(call step,Building tb_attention_top)
	$(GHDL) -e $(STD) --workdir=$(WORKDIR) tb_attention_top

	$(call step,Executing simulations)
	$(GHDL) -r $(STD) --workdir=$(WORKDIR) tb_attention_top \
		--wave=$(WORKDIR)/tb_attention_top.ghw

	$(call ok,Waveform saved on $(WORKDIR)/tb_attention_top.ghw)


linear: all

	$(call title,Linear projection test)

	$(call step,Building tb_linear_proj)
	$(GHDL) -e $(STD) --workdir=$(WORKDIR) tb_linear_proj

	$(call step,Executing simulation)
	$(GHDL) -r $(STD) --workdir=$(WORKDIR) tb_linear_proj \
		--wave=$(WORKDIR)/tb_linear_proj.ghw

	$(call ok,Waveform saved on $(WORKDIR)/tb_linear_proj.ghw)


softmax: all

	$(call title,Scale + Softmax test)

	$(call step,Building tb_scale_softmax)
	$(GHDL) -e $(STD) --workdir=$(WORKDIR) tb_scale_softmax

	$(call step,Executing simulation)
	$(GHDL) -r $(STD) --workdir=$(WORKDIR) tb_scale_softmax \
		--wave=$(WORKDIR)/tb_scale_softmax.ghw

	$(call ok,Waveform saved on $(WORKDIR)/tb_scale_softmax.ghw)


wf: all

	$(call title,End-to-end Attention Test)

	$(call step,Elaborating tb_attention_top)
	$(GHDL) -e $(STD) --workdir=$(WORKDIR) tb_attention_top

	$(call step,Executing simulation)
	$(GHDL) -r $(STD) --workdir=$(WORKDIR) tb_attention_top \
		--wave=$(WORKDIR)/tb_attention_top.ghw

	$(call ok,Waveform saved on $(WORKDIR)/tb_attention_top.ghw)


metrics: wf

	$(call title,Evaluating metrics)

	$(call step,Estimating resource usage)
	@python3 scripts/resource_estimate.py > $(WORKDIR)/resource_estimate.txt

	$(call step,Building report)
	@python3 scripts/build_report.py

	$(call ok,Report available at $(WORKDIR)/report_metrics.md)


memsynth:

	$(call title,Sintese de memoria (registradores vs BRAM))

	@python3 scripts/memory_synthesis_report.py \
		--seq-len 4 \
		--d-model 4 \
		--d-k 4 \
		--parallel 4

	$(call ok,Relatorio salvo em sim/memory_synthesis.json)


param:

	$(call title,Suite de testes de parametrizacao)

	@python3 scripts/param_sweep.py

	$(call ok,Relatorio salvo em sim/param_sweep_report.md e sim/param_sweep.csv)


param-quick:

	$(call title,Suite de testes de parametrizacao (rapida, 3 configs))

	@python3 scripts/param_sweep.py --quick

	$(call ok,Relatorio salvo em sim/param_sweep_report.md e sim/param_sweep.csv)


synth:

	$(call title,Sintese real via ghdl synth (netlist gate-level))

	@rm -rf sim_synth && mkdir -p sim_synth

	@ghdl -a --std=08 --workdir=sim_synth \
		src/attention_pkg_synth.vhd \
		src/mac_unit_synth.vhd \
		src/linear_proj_synth.vhd \
		src/scale_softmax_synth.vhd \
		src/attention_top_synth.vhd

	@ghdl synth --std=08 \
		--workdir=sim_synth \
		--out=vhdl \
		attention_top_synth \
		> sim_synth/attention_top_netlist.vhd

	@ghdl synth --std=08 \
		--workdir=sim_synth \
		--out=dot \
		attention_top_synth \
		> doc/attention_top_netlist.dot

	@ghdl synth --std=08 \
		--workdir=sim_synth \
		--out=dot \
		mac_unit_synth \
		> doc/mac_unit_netlist.dot

	$(call ok,Netlists salvos em sim_synth/attention_top_netlist.vhd e doc/*.dot)


synth-verify:

	$(call title,Verificando corretude da versao sintetizavel (_synth) contra o golden)

	@ghdl -a --std=08 \
		--workdir=sim_synth \
		tb/param_config_pkg.vhd \
		tb/param_golden_pkg.vhd \
		tb/tb_attention_param_synth.vhd

	@ghdl -e --std=08 \
		--workdir=sim_synth \
		tb_attention_param_synth

	@ghdl -r --std=08 \
		--workdir=sim_synth \
		tb_attention_param_synth

	$(call ok,Versao sintetizavel validada)


inference-vhdl: all

	$(call title,Gerando dump da inferencia VHDL 4x4x4)

	@mkdir -p sim/inference

	$(call step,Elaborando tb_inference_dump)
	$(GHDL) -e $(STD) --workdir=$(WORKDIR) tb_inference_dump

	$(call step,Executando tb_inference_dump)
	$(GHDL) -r $(STD) --workdir=$(WORKDIR) tb_inference_dump

	$(call ok,Dumps 4x4x4 salvos em sim/inference/)


inference-vhdl-16: all

	$(call title,Gerando dump da inferencia VHDL 16x16x16)

	@mkdir -p sim/inference/16x16x16

	$(call step,Elaborando tb_inference_dump_16)
	$(GHDL) -e $(STD) --workdir=$(WORKDIR) tb_inference_dump_16

	$(call step,Executando tb_inference_dump_16)
	$(GHDL) -r $(STD) --workdir=$(WORKDIR) tb_inference_dump_16

	$(call ok,Dumps 16x16x16 salvos em sim/inference/16x16x16/)


inference-vhdl-all: inference-vhdl inference-vhdl-16

	$(call title,Todas as inferencias VHDL foram geradas)

	$(call ok,4x4x4: sim/inference/)
	$(call ok,16x16x16: sim/inference/16x16x16/)


clean:

	$(call title,Cleaning)

	@rm -rf $(WORKDIR) *.o *.cf work-obj*.cf
	@mkdir -p sim

	$(call ok,Done)
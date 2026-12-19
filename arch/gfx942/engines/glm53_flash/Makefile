ROOT := ../../../..
NASM_INC := -I$(ROOT)/toolchain/isa/ -I$(ROOT)/arch/gfx942/runtime/ -I$(ROOT)/tools/prof/ -I$(ROOT)/serving/
BUILD := build
ARCH ?= gfx942

GLM_KERNELS := \
	k_glm_rmsnorm_bf16w \
	k_glm_hc_sinkhorn \
	k_glm_hc_collapse \
	k_glm_hc_expand_mix \
	k_glm_gemv_bf16 \
	k_glm_gemv_fp8 \
	k_glm_conv1d_silu \
	k_glm_kda_step \
	k_glm_mla_q_absorb \
	k_glm_mla_attn \
	k_glm_mla_v_expand \
	k_glm_swiglu_clamp \
	k_glm_router_288 \
	k_glm_moe_mxfp4_gu_swiglu \
	k_glm_moe_mxfp4_dn_accum \
	k_glm_add_f32 \
	k_glm_argmax \
	k_glm_fill_u32

ALL_BINS := $(patsubst %,$(BUILD)/%.bin,$(GLM_KERNELS))

.PHONY: all bins verify-isa clean

all: $(ALL_BINS) $(BUILD)/glm53_flash_gfx950_kfd

bins: $(ALL_BINS)

$(BUILD):
	mkdir -p $@

$(BUILD)/k_glm_%.bin: kernels/k_glm_%.asm glm950_common.inc $(ROOT)/toolchain/isa/cdna3_gfx942.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -I $(ROOT)/toolchain/isa -I . -f bin $< -o $@

$(BUILD)/kfd.o: $(ROOT)/arch/gfx942/runtime/kfd.asm $(ROOT)/arch/gfx942/runtime/kfd_consts.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx942/runtime -f elf64 $< -o $@

$(BUILD)/safetensors_glm53_950.o: safetensors_glm53_950.asm glm53_consts.inc $(ROOT)/arch/gfx942/runtime/kfd_consts.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx942/runtime -I. -f elf64 $< -o $@

$(BUILD)/glm53_main_950.o: glm53_main_950.asm glm53_consts.inc $(ROOT)/arch/gfx942/runtime/kfd_consts.inc $(ALL_BINS) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx942/runtime -I. -f elf64 $< -o $@

$(BUILD)/glm53_flash_gfx950_kfd: $(BUILD)/glm53_main_950.o $(BUILD)/safetensors_glm53_950.o $(BUILD)/kfd.o
	ld -static -nostdlib -o $@ $^
	@! readelf -lW $@ | grep -q INTERP && echo "STATIC_ELF_OK: $@"

verify-isa: $(ALL_BINS)
	@OBJDUMP=$${LLVM_OBJDUMP:-$$(command -v llvm-objdump || echo /opt/rocm/llvm/bin/llvm-objdump)}; \
	PASS=0; TOTAL=0; \
	for b in $(ALL_BINS); do \
		TOTAL=$$((TOTAL+1)); \
		python3 $(ROOT)/toolchain/verify/amdgpu.py "$$b" --arch $(ARCH) --skip-desc 256 --objdump "$$OBJDUMP" >/dev/null || exit 1; \
		PASS=$$((PASS+1)); \
	done; \
	echo "ISA_VERIFY_OK: $$PASS/$$TOTAL PASS (0 invalid on $(ARCH))"

clean:
	rm -rf $(BUILD)

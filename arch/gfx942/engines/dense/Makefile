ROOT := ../../../..
NASM_INC := -I$(ROOT)/toolchain/isa/ -I$(ROOT)/arch/gfx942/runtime/ -I$(ROOT)/tools/prof/ -I$(ROOT)/serving/
OBJDUMP ?= /opt/rocm/llvm/bin/llvm-objdump
BUILD := build
KERNELS := k_embed k_rmsnorm k_gemv_q8 k_gemv_q4k k_rope k_attn k_swiglu k_argmax
KERNEL_BINS := $(patsubst %,$(BUILD)/%.bin,$(KERNELS))

.PHONY: all verify test clean

all: $(BUILD)/test_kernels

$(BUILD):
	mkdir -p $@

$(BUILD)/%.bin: %.asm $(ROOT)/toolchain/isa/cdna3_gfx942.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -f bin $< -o $@

$(BUILD)/kfd.o: $(ROOT)/arch/gfx942/runtime/kfd.asm $(ROOT)/arch/gfx942/runtime/kfd_consts.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx942/runtime -f elf64 $< -o $@

$(BUILD)/test_kernels.o: test_kernels.asm $(ROOT)/arch/gfx942/runtime/kfd_consts.inc $(KERNEL_BINS) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx942/runtime -f elf64 $< -o $@

$(BUILD)/test_kernels: $(BUILD)/test_kernels.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

verify: $(KERNEL_BINS) $(BUILD)/test_kernels
	@for k in $(KERNELS); do \
		report=$$(python3 $(ROOT)/toolchain/verify/rdna.py --arch gfx942 --objdump $(OBJDUMP) --skip-desc 256 $(BUILD)/$$k.bin) || exit 1; \
		printf '%s\n' "$$report" | tail -n 1; \
	done
	! readelf -lW $(BUILD)/test_kernels | grep -q INTERP
	readelf -lW $(BUILD)/test_kernels | grep GNU_STACK

test: all
	python3 verify_kernels.py --gen
	./$(BUILD)/test_kernels
	python3 verify_kernels.py --check

clean:
	rm -rf $(BUILD)
	rm -f jobs/test_inputs.bin jobs/test_outputs.bin

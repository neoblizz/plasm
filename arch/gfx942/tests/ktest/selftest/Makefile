ROOT := ../../../../..
NASM_INC := -I$(ROOT)/toolchain/isa/ -I$(ROOT)/arch/gfx942/runtime/ -I$(ROOT)/tools/prof/ -I$(ROOT)/serving/
NASM ?= nasm
BUILD := build
BLOBS := $(addprefix $(BUILD)/,k_red_test.bin k_cvt_test.bin k_math_test.bin)
OBJDUMP ?= /opt/rocm/llvm/bin/llvm-objdump
.PHONY: all verify clean
all: $(BLOBS)
verify: $(BLOBS)
	@set -e; for bin in $^; do \
		python3 $(ROOT)/toolchain/verify/rdna.py --arch gfx942 --objdump $(OBJDUMP) --skip-desc 256 $$bin; \
	done
$(BUILD)/%.bin: %.asm $(ROOT)/toolchain/isa/cdna3_gfx942.inc
	@mkdir -p $(BUILD)
	$(NASM) $(NASM_INC) -f bin -Wall -Werror -o $@ $<
clean:
	rm -rf $(BUILD) jobs

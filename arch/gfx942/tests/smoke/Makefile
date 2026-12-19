ROOT := ../../../..
NASM_INC := -I$(ROOT)/toolchain/isa/ -I$(ROOT)/arch/gfx942/runtime/ -I$(ROOT)/tools/prof/ -I$(ROOT)/serving/
BUILD := build
INC   := $(ROOT)/toolchain/isa/cdna3_gfx942.inc
OBJDUMP ?= /opt/rocm/llvm/bin/llvm-objdump

.PHONY: all verify run clean

all: $(BUILD)/kfd_smoke $(BUILD)/k_xcc.bin

$(BUILD):
	mkdir -p $@

$(BUILD)/%.bin: %.asm $(INC) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -f bin $< -o $@

$(BUILD)/kfd.o: $(ROOT)/arch/gfx942/runtime/kfd.asm $(ROOT)/arch/gfx942/runtime/kfd_consts.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-reloc-rel -w-reloc-abs -f elf64 $< -o $@

$(BUILD)/kfd_smoke.o: kfd_smoke.asm $(ROOT)/arch/gfx942/runtime/kfd_consts.inc $(BUILD)/k_smoke.bin | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-reloc-rel -w-reloc-abs -f elf64 $< -o $@

$(BUILD)/kfd_smoke: $(BUILD)/kfd_smoke.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

# verify: encoder tests vs llvm-mc, smoke kernel decodes cleanly, static ELF
verify: $(BUILD)/k_smoke.bin $(BUILD)/k_xcc.bin $(BUILD)/kfd_smoke
	python3 $(ROOT)/toolchain/verify/cdna4_verify.py --mcpu gfx942 --inc $(INC)
	python3 $(ROOT)/toolchain/verify/cdna4_verify.py --mcpu gfx942 --inc $(INC) --tests $(ROOT)/toolchain/isa/tests/cdna3_gfx942_tests.asm
	python3 $(ROOT)/toolchain/verify/rdna.py --arch gfx942 --objdump $(OBJDUMP) --skip-desc 256 $(BUILD)/k_smoke.bin
	python3 $(ROOT)/toolchain/verify/rdna.py --arch gfx942 --objdump $(OBJDUMP) --skip-desc 256 $(BUILD)/k_xcc.bin
	! readelf -lW $(BUILD)/kfd_smoke | grep -q INTERP
	readelf -lW $(BUILD)/kfd_smoke | grep GNU_STACK

run: $(BUILD)/kfd_smoke
	./$(BUILD)/kfd_smoke

clean:
	rm -rf $(BUILD) jobs/smoke_gtt jobs/smoke_vram

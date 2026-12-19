# arch/gfx942/bench/Makefile - dispatch-overhead benchmark (gfx942)
ROOT := ../../..
NASM_INC := -I$(ROOT)/toolchain/isa/ -I$(ROOT)/arch/gfx942/runtime/ -I$(ROOT)/tools/prof/ -I$(ROOT)/serving/
BUILD := build
NASMH := nasm -Wall -Werror -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx942/runtime
.PHONY: all probes
all: $(BUILD)/dispatch_bench
probes: all $(BUILD)/k_gridbar.bin $(BUILD)/k_kapatch.bin $(BUILD)/k_karead.bin $(BUILD)/k_mksynth.bin
$(BUILD):
	mkdir -p $@
$(BUILD)/%.bin: %.asm $(ROOT)/toolchain/isa/cdna3_gfx942.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -f bin $< -o $@
$(BUILD)/kfd.o: $(ROOT)/arch/gfx942/runtime/kfd.asm $(ROOT)/arch/gfx942/runtime/kfd_consts.inc | $(BUILD)
	$(NASMH) -f elf64 $< -o $@
$(BUILD)/dispatch_bench.o: dispatch_bench.asm $(BUILD)/k_empty.bin $(BUILD)/k_store.bin $(BUILD)/k_load.bin | $(BUILD)
	$(NASMH) -f elf64 $< -o $@
$(BUILD)/dispatch_bench: $(BUILD)/dispatch_bench.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

ROOT := ../../../../..
NASM_INC := -I$(ROOT)/toolchain/isa/ -I$(ROOT)/arch/gfx942/runtime/ -I$(ROOT)/tools/prof/ -I$(ROOT)/serving/
NASM ?= nasm
BUILD := build
all: $(BUILD)/k_red_test.bin
$(BUILD)/%.bin: %.asm $(ROOT)/toolchain/isa/cdna3_gfx942.inc
	@mkdir -p $(BUILD)
	$(NASM) $(NASM_INC) -f bin -Wall -Werror -o $@ $<
clean:
	rm -rf $(BUILD) jobs

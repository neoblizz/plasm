# Plasm top-level build. Nothing here needs a GPU.
#
#   make verify     assemble every kernel, run the static ISA verifier (toolchain/verify), link every
#                   engine and check that it is static with a non-executable stack
#   make test-cpu   the tests that run on the CPU
#   make gfx1151    gfx1151 port: translate the gfx1201 kernels and build the qwen4 engine
#                   (ROCm LLVM >= 20; some kernels do not round-trip with newer LLVM)
#   make clean
#
# Needs NASM >= 3.0 (baremetal), GNU binutils, gcc >= 14 (baremetal: -march=znver5), python3 with
# numpy, and ROCm LLVM (llvm-mc, llvm-objdump, ld.lld) in $(LLVM) for gfx950, gfx1151 and gfx1250.

LLVM ?= /opt/rocm/llvm/bin
export LLVM
# some gfx950 builds call llvm-mc / llvm-objdump by name
export PATH := $(PATH):$(LLVM)
OBJDUMP := $(LLVM)/llvm-objdump

G1201 := arch/gfx1201
G1250 := arch/gfx1250
G1151 := arch/gfx1151
G950  := arch/gfx950
G942  := arch/gfx942

TARGET ?=
ifneq ($(TARGET),)
G1250_ARCH := $(TARGET)
else
G1250_ARCH := $(if $(ARCH),$(ARCH),gfx1250)
endif

.PHONY: all verify verify-gfx950 verify-gfx942 verify-gfx1201 verify-gfx1250 verify-gfx1250-strict verify-gfx1151 verify-serving verify-baremetal \
        test-cpu gfx1151 clean

all: verify

verify: verify-gfx950 verify-gfx942 verify-gfx1201 verify-gfx1250 verify-gfx1151 verify-serving verify-baremetal

verify-gfx950:
	$(MAKE) -C $(G950)/tests/smoke all verify OBJDUMP=$(OBJDUMP)
	$(MAKE) -C $(G950)/engines/dense all verify OBJDUMP=$(OBJDUMP)
	$(MAKE) -C $(G950)/engines/qwen4 all verify OBJDUMP=$(OBJDUMP)
	$(MAKE) -C $(G950)/engines/qwen4/kernels -f Makefile.gdn all verify OBJDUMP=$(OBJDUMP)
	$(MAKE) -C $(G950)/engines/qwen4/kernels -f Makefile.misc all verify OBJDUMP=$(OBJDUMP)
	$(MAKE) -C $(G950)/engines/qwen4/kernels -f Makefile.gemv gemv gemv-verify OBJDUMP=$(OBJDUMP)
	$(MAKE) -C $(G950)/engines/qwen4/kernels -f Makefile.moe moe moe-verify OBJDUMP=$(OBJDUMP)
	$(MAKE) -C $(G950)/engines/qwen4/kernels -f Makefile.pf all OBJDUMP=$(OBJDUMP)
	$(MAKE) -C $(G950)/bench all
	$(MAKE) -C $(G950)/tests/ktest all
	$(MAKE) -C $(G950)/tests/ktest/selftest all
	$(MAKE) -C $(G950)/engines/glm53_744b all verify OBJDUMP=$(OBJDUMP)
	$(MAKE) -C $(G950)/engines/glm53_flash all bins verify-isa OBJDUMP=$(OBJDUMP)
	$(MAKE) -C $(G950)/engines/kimi_k3 all kernels verify OBJDUMP=$(OBJDUMP)
	$(MAKE) -C $(G950)/engines/minimax_m31 all verify OBJDUMP=$(OBJDUMP)

# gfx942 (MI300X, CDNA3): arch/gfx942 (ported from arch/gfx950), kernels checked by cdna3_check.py
verify-gfx942:
	$(MAKE) -C $(G942)/tests/smoke all verify OBJDUMP=$(OBJDUMP)
	$(MAKE) -C $(G942)/engines/dense all verify OBJDUMP=$(OBJDUMP)
	$(MAKE) -C $(G942)/engines/qwen4 all verify OBJDUMP=$(OBJDUMP)
	$(MAKE) -C $(G942)/engines/qwen4/kernels -f Makefile.gdn all verify OBJDUMP=$(OBJDUMP)
	$(MAKE) -C $(G942)/engines/qwen4/kernels -f Makefile.misc all verify OBJDUMP=$(OBJDUMP)
	$(MAKE) -C $(G942)/engines/qwen4/kernels -f Makefile.gemv gemv gemv-verify OBJDUMP=$(OBJDUMP)
	$(MAKE) -C $(G942)/engines/qwen4/kernels -f Makefile.moe moe moe-verify OBJDUMP=$(OBJDUMP)
	$(MAKE) -C $(G942)/engines/qwen4/kernels -f Makefile.pf all OBJDUMP=$(OBJDUMP)
	$(MAKE) -C $(G942)/bench all
	$(MAKE) -C $(G942)/tests/ktest all
	$(MAKE) -C $(G942)/tests/ktest/selftest all
	$(MAKE) -C $(G942)/engines/glm53_744b all verify OBJDUMP=$(OBJDUMP)
	$(MAKE) -C $(G942)/engines/glm53_flash all bins verify-isa OBJDUMP=$(OBJDUMP)
	$(MAKE) -C $(G942)/engines/kimi_k3 all kernels verify OBJDUMP=$(OBJDUMP)
	$(MAKE) -C $(G942)/engines/minimax_m31 all verify OBJDUMP=$(OBJDUMP)
	python3 toolchain/verify/cdna3_check.py --objdump "$(OBJDUMP)" $(G942)/bench/build $(G942)/tests/smoke/build $(G942)/tests/ktest/selftest/build $(G942)/engines/*/build $(G942)/engines/qwen4/kernels/build

verify-gfx1201:
	$(MAKE) -C $(G1201)/tests/smoke all verify
	$(MAKE) -C $(G1201)/engines/dense all verify
	$(MAKE) -C $(G1201)/engines/qwen4 all verify
	$(MAKE) -C $(G1201)/engines/qwen4-dflash2 all verify
	$(MAKE) -C $(G1201)/engines/qwen4-dflash2 -f Makefile_e2e all cpu verify
	$(MAKE) -C $(G1201)/engines/qwen4-exl3 -f Makefile_exl3 all cpu int8 int8_cpu int8_b16 int8_b16_cpu verify

# muse_spark links the top-level serving objects: build them first, not in parallel with verify-serving
verify-gfx1250: verify-serving
	$(MAKE) -C $(G1250)/tests/smoke all verify ARCH=$(G1250_ARCH) OBJDUMP=$(LLVM)/llvm-objdump
	$(MAKE) -C $(G1250)/engines/muse_spark all verify ARCH=$(G1250_ARCH) OBJDUMP=$(LLVM)/llvm-objdump
	$(MAKE) -C $(G1250)/engines/muse_spark/dflash2 all verify ARCH=$(G1250_ARCH) OBJDUMP=$(LLVM)/llvm-objdump
	$(MAKE) -C $(G1250)/engines/muse_spark/serving all ARCH=$(G1250_ARCH)
	$(MAKE) -C $(G1250)/engines/ergo all ARCH=$(G1250_ARCH)
	$(MAKE) -C $(G1250)/engines/glm53_744b all verify ARCH=$(G1250_ARCH) OBJDUMP=$(OBJDUMP)
	$(MAKE) -C $(G1250)/engines/glm53_flash all bins verify-isa ARCH=$(G1250_ARCH) OBJDUMP=$(OBJDUMP)
	$(MAKE) -C $(G1250)/engines/kimi_k3 all kernels verify ARCH=$(G1250_ARCH) OBJDUMP=$(OBJDUMP)
	$(MAKE) -C $(G1250)/engines/minimax_m31 all verify ARCH=$(G1250_ARCH) OBJDUMP=$(OBJDUMP)

verify-gfx1250-strict:
	$(MAKE) verify-gfx1250 TARGET=gfx1250-strict OBJDUMP=$(OBJDUMP)

verify-gfx1151:
	bash $(G1151)/engines/qwen4ctx/build_qsa.sh
	bash $(G1151)/engines/qwen4ctx/build_prefill.sh
	bash $(G1151)/engines/qwen4ctx/pf_gemm/build_pf.sh
	bash $(G1151)/tests/qwen4ctx/build_gpu_tests.sh
	bash $(G1151)/tests/p1/build.sh

verify-serving:
	$(MAKE) -C serving all verify-zero-libc

verify-baremetal:
	$(MAKE) -C baremetal all qwen4-exl3-int8-b16-efi

test-cpu:
	$(MAKE) -C serving test
	$(MAKE) -C baremetal test-gpuvm
	cd $(G1151)/tests/qwen4ctx && for t in test_*_cpu.py; do python3 -I $$t || exit 1; done

gfx1151:
	bash $(G1151)/translate/build_kernels.sh -o $(CURDIR)/$(G1151)/build/isa $(G1151)/translate/lists/*.txt
	bash $(G1151)/tools/build_qwen4.sh

clean:
	for d in tests/smoke engines/dense engines/qwen4 bench tests/ktest tests/ktest/selftest \
	         engines/glm53_744b engines/glm53_flash engines/kimi_k3 engines/minimax_m31; do \
	  $(MAKE) -C $(G950)/$$d clean; $(MAKE) -C $(G942)/$$d clean; done
	for d in glm53_744b glm53_flash kimi_k3 minimax_m31; do $(MAKE) -C $(G1250)/engines/$$d clean; done
	$(MAKE) -C $(G1201)/tests/smoke clean
	$(MAKE) -C $(G1201)/engines/dense clean
	$(MAKE) -C $(G1201)/engines/qwen4 clean
	$(MAKE) -C $(G1201)/engines/qwen4-dflash2 clean
	$(MAKE) -C $(G1201)/engines/qwen4-dflash2 -f Makefile_e2e clean
	$(MAKE) -C $(G1201)/engines/qwen4-dflash2/cpu_drafter clean
	$(MAKE) -C $(G1201)/engines/qwen4-exl3 -f Makefile_exl3 clean
	$(MAKE) -C $(G1250)/tests/smoke clean
	$(MAKE) -C $(G1250)/engines/muse_spark clean
	$(MAKE) -C $(G1250)/engines/muse_spark/dflash2 clean
	$(MAKE) -C $(G1250)/engines/muse_spark/serving clean
	$(MAKE) -C $(G1250)/engines/ergo clean
	$(MAKE) -C serving clean
	$(MAKE) -C baremetal clean
	rm -rf $(G1151)/engines/qwen4ctx/build $(G1151)/engines/qwen4ctx/build-prefill \
	       $(G1151)/engines/qwen4ctx/pf_gemm/build $(G1151)/build $(G1151)/tests/p1/build

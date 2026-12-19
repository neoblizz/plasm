"""CPU regression for the actual GGUF upload, with host RAM in place of the BAR."""

from pathlib import Path
import subprocess
import tempfile

import ml_dtypes
import numpy as np


ARCH = Path(__file__).resolve().parents[3]
ENGINE = ARCH / "engines/qwen4"
HARNESS = r"""
%define FP8 1
%include "gguf_qwen4.asm"
section .rodata
src: incbin "input.bin"
src_size equ $-src
section .bss
dst: resb src_size
section .text
global _start
_start:
    lea rax,[src]
    mov [s1_data],rax
    lea rax,[dst]
    mov [g_vram_weights],rax
    mov qword [g_fp8_data_bytes],src_size
    mov qword [tensor_count],3
    lea rax,[tensors]
    mov dword [rax+GGTensor.type],GGML_TYPE_F32
    mov qword [rax+GGTensor.offset],SCALE_OFF
    mov qword [rax+GGTensor.bytes],32
    add rax,GGTensor_size
    mov dword [rax+GGTensor.type],GGML_TYPE_F8_E4M3
    mov qword [rax+GGTensor.offset],0
    add rax,GGTensor_size
    mov dword [rax+GGTensor.type],GGML_TYPE_F8_E4M3
    mov qword [rax+GGTensor.offset],256
    mov qword [rax+GGTensor.bytes],256
    call upload_fp8_weights
    mov eax,SYS_write
    mov edi,1
    lea rsi,[dst]
    mov edx,src_size
    syscall
    xor edi,edi
    mov eax,SYS_exit
    syscall
"""


def main():
    codes = np.arange(256, dtype=np.uint8)
    scales = np.geomspace(2**-20, 2**8, 8).astype(np.float32)
    with tempfile.TemporaryDirectory(dir=ENGINE) as folder:
        work = Path(folder)
        (work / "input.bin").write_bytes(codes.tobytes() * 2 + b"*" * 32 + scales.tobytes() + b"tail")
        (work / "test.asm").write_text(HARNESS)
        (work / "stubs.asm").write_text(
            "global kfd_alloc, kfd_print_hex64, kfd_print_str\n"
            "kfd_alloc:\nkfd_print_hex64:\nkfd_print_str:\n    ret\n"
        )
        subprocess.run(["nasm", "-felf64", "stubs.asm"], cwd=work, check=True)
        for offset in (544, 480, 560, 640):
            subprocess.run(
                ["nasm", "-felf64", f"-I{ARCH / 'runtime'}/", f"-I{ENGINE}/", f"-DSCALE_OFF={offset}", "test.asm"],
                cwd=work,
                check=True,
            )
            subprocess.run(["ld", "-o", "test", "test.o", "stubs.o"], cwd=work, check=True)
            proc = subprocess.run(["./test"], cwd=work, stdout=subprocess.PIPE)
            if offset != 544:
                assert proc.returncode == 1, f"expected invalid scale offset {offset} to fail"
                continue
            proc.check_returncode()
            assert proc.stdout[:256] == codes.tobytes()
            assert proc.stdout[512:544] == b"*" * 32 and proc.stdout[576:] == b"tail"
            converted = np.frombuffer(proc.stdout[256:512], dtype=ml_dtypes.float8_e4m3fnuz)
            np.testing.assert_array_equal(
                converted.astype(np.float32) * 2, codes.view(ml_dtypes.float8_e4m3fn).astype(np.float32)
            )
            np.testing.assert_array_equal(np.frombuffer(proc.stdout[544:576], dtype=np.float32), scales * 2)
    print("PASS: 256 expert codes, 8 scales, unmodified PLE/gaps/tail, 3 invalid spans rejected")


if __name__ == "__main__":
    main()

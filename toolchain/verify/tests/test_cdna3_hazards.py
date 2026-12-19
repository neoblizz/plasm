"""CPU-only dependency and exact wait-boundary tests."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cdna3_hazards import lint, passes


class Hazards(unittest.TestCase):
    def boundary(self, producer, consumer, gap):
        for slots in {0, max(0, gap - 1), gap}:
            code = [producer] + ([f's_nop {slots - 1}'] if slots else []) + [consumer]
            warnings = list(lint(enumerate(code), ds_advisory=True))
            self.assertEqual(bool(warnings), slots < gap, code)
            if warnings:
                self.assertIn(f'{slots}/{gap} intervening', warnings[0])

    def test_valu(self):
        self.boundary('v_readfirstlane_b32 s5, v1', 'global_load_dword v0, v1, s[4:5]', 5)
        self.boundary('v_rcp_f32_e32 v1, v3', 'v_mul_f32_e32 v5, v1, v2', 1)
        self.boundary('v_rcp_f32_e32 v1, v3', 'v_exp_f32_e32 v5, v1', 0)
        self.boundary('v_mov_b32_e32 v1, v0', 'v_mov_b32_dpp v0, v1 row_shr:1', 2)
        self.boundary('v_mov_b32_e32 v1, v0', 'ds_bpermute_b32 v0, v1, v2', 2)
        self.boundary('v_mov_b32_e32 v1, v0', 'ds_swizzle_b32 v0, v1', 2)
        self.assertFalse(list(lint(enumerate(['v_mov_b32_e32 v1, v0', 'ds_swizzle_b32 v0, v1']))))

    def test_readlane(self):
        producer = 'v_add_f32_e32 v28, s25, v28'
        self.boundary(producer, 'v_readfirstlane_b32 s17, v28', 1)
        self.boundary(producer, 'v_readlane_b32 s17, v28, 0', 1)
        self.boundary(producer, 'v_readfirstlane_b32 s17, v27', 0)
        self.boundary('v_readfirstlane_b32 s2, v28', 'v_readlane_b32 s17, v28, s2', 0)
        self.boundary('v_mfma_f32_16x16x16_bf16 v[0:3], v[4:5], v[6:7], v[0:3]',
                      'v_readfirstlane_b32 s17, v2', 7)

    def test_scalar(self):
        dma = 'global_load_lds_dword v[2:3], off'
        self.boundary('s_mov_b32 m0, s0', dma, 1)
        self.boundary('s_add_u32 m0, s0, 4', dma, 1)
        self.boundary('s_lshl_b32 m0, m0, 2', dma, 1)
        self.boundary('s_cmp_eq_u32 m0, s0', dma, 0)
        self.boundary('s_add_u32 m0, s0, 4', 's_cmp_eq_u32 m0, s0', 0)
        write = 's_setreg_b32 hwreg(HW_REG_MODE, 0, 2), s1'
        self.boundary(write, write, 2)
        self.boundary(write, 's_getreg_b32 s2, hwreg(HW_REG_MODE)', 2)
        self.boundary(write, 's_getreg_b32 s2, hwreg(HW_REG_STATUS)', 0)

    def test_matrix(self):
        prod = 'v_mfma_f32_16x16x16_bf16 v[0:3], v[4:5], v[6:7], v[0:3]'
        self.boundary(prod, prod, 0)
        self.boundary(prod, prod.replace('bf16', 'f16'), 5)
        self.boundary(prod, prod.replace('[4:5]', '[0:1]'), 7)
        self.boundary(prod, prod.replace('[6:7]', '[2:3]'), 7)
        self.boundary(prod, 'v_add_f32_e32 v4, v3, v3', 7)
        self.boundary(prod, 'global_store_dword v0, v1, s[0:1]', 7)
        self.boundary(prod, 'global_load_dword v0, v5, s[0:1]', 0)
        self.boundary('v_mov_b32_e32 v5, v1', prod, 2)
        self.assertEqual(passes('v_mfma_f32_32x32x8_bf16'), 8)
        self.assertEqual(passes('v_mfma_f32_32x32x2_f32'), 16)
        self.assertEqual(passes('v_mfma_f32_4x4x1_16b_f32'), 2)


if __name__ == '__main__':
    unittest.main()

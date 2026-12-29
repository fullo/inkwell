//! Scalar reference dequantization for every ggml type used by the model.
//! Ported from ggml-quants.c (MIT, The ggml authors); kept simple and exact,
//! the fast paths live in the GPU kernels.

use crate::gguf::GgmlType;
use crate::tables::*;

#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign << 31
        } else {
            // subnormal
            let mut e = 0i32;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            (sign << 31) | (((127 - 15 + 1 + e) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xff << 23) | (man << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

#[inline]
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

#[inline]
fn rd16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

#[inline]
fn hf(b: &[u8], o: usize) -> f32 {
    f16_to_f32(rd16(b, o))
}

/// E8M0 scale as ggml_e8m0_to_fp32_half: 2^(x-128), subnormal for x < 2.
#[inline]
pub fn e8m0_to_f32_half(x: u8) -> f32 {
    let bits = if x < 2 { 0x0020_0000u32 << x } else { ((x - 1) as u32) << 23 };
    f32::from_bits(bits)
}

/// Unsigned E4M3 scale as in ggml_ue4m3_to_fp32 (includes the 0.5 that undoes the doubled FP4 table).
#[inline]
pub fn ue4m3_to_f32(x: u8) -> f32 {
    if x == 0 || x == 0x7f {
        return 0.0;
    }
    let exp = ((x >> 3) & 0xf) as i32;
    let man = (x & 7) as f32;
    let raw = if exp == 0 {
        man * (2f32).powi(-9)
    } else {
        (1.0 + man / 8.0) * (2f32).powi(exp - 7)
    };
    raw * 0.5
}

#[inline]
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Dequantize `n` consecutive elements (a multiple of the block size) from `src` into `y`.
pub fn dequant(ty: GgmlType, src: &[u8], y: &mut [f32]) {
    let n = y.len();
    match ty {
        GgmlType::F32 => {
            for i in 0..n {
                y[i] = f32::from_le_bytes(src[4 * i..4 * i + 4].try_into().unwrap());
            }
        }
        GgmlType::Q2_0 => {
            // 64 values: f16 scale, 2-bit codes, 4 per byte from the low bits; code q means (q - 1) * d
            for (b, yb) in src.chunks_exact(18).zip(y.chunks_exact_mut(64)) {
                let d = hf(b, 0);
                for (j, v) in yb.iter_mut().enumerate() {
                    *v = (((b[2 + j / 4] >> (2 * (j % 4))) & 3) as f32 - 1.0) * d;
                }
            }
        }
        GgmlType::IQ1_S => {
            // 256 values: f16 scale, 32 low index bytes, 8 u16 (3 high index bits x 4, 3-bit scale, delta sign)
            for (b, yb) in src.chunks_exact(50).zip(y.chunks_exact_mut(256)) {
                let d = hf(b, 0);
                for ib in 0..8 {
                    let qh = rd16(b, 34 + 2 * ib) as usize;
                    let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
                    let delta = if qh & 0x8000 != 0 { -0.125 } else { 0.125 };
                    for l in 0..4 {
                        let gi = b[2 + 4 * ib + l] as usize | (((qh >> (3 * l)) & 7) << 8);
                        let g = IQ1S_GRID[gi].to_le_bytes();
                        for j in 0..8 {
                            yb[ib * 32 + l * 8 + j] = dl * (g[j] as i8 as f32 + delta);
                        }
                    }
                }
            }
        }
        GgmlType::IQ4_XS => {
            // 256 values: f16 scale, 6-bit sub-block scales (2 high bits in scales_h), IQ4_NL codes
            for (b, yb) in src.chunks_exact(136).zip(y.chunks_exact_mut(256)) {
                let d = hf(b, 0);
                let sh = rd16(b, 2) as i32;
                for ib in 0..8 {
                    let ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) as i32 | (((sh >> (2 * ib)) & 3) << 4);
                    let dl = d * (ls - 32) as f32;
                    let qs = &b[8 + 16 * ib..8 + 16 * ib + 16];
                    for j in 0..16 {
                        yb[ib * 32 + j] = dl * KVALUES_IQ4NL[(qs[j] & 0xf) as usize] as f32;
                        yb[ib * 32 + j + 16] = dl * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
                    }
                }
            }
        }
        GgmlType::F16 => (0..n).for_each(|i| y[i] = hf(src, 2 * i)),
        GgmlType::BF16 => (0..n).for_each(|i| y[i] = bf16_to_f32(rd16(src, 2 * i))),
        GgmlType::Q8_0 => {
            for (bi, (b, yb)) in src.chunks_exact(34).zip(y.chunks_exact_mut(32)).enumerate() {
                let _ = bi;
                let d = hf(b, 0);
                for j in 0..32 {
                    yb[j] = (b[2 + j] as i8) as f32 * d;
                }
            }
        }
        GgmlType::IQ4_NL => {
            for (b, yb) in src.chunks_exact(18).zip(y.chunks_exact_mut(32)) {
                let d = hf(b, 0);
                for j in 0..16 {
                    yb[j] = d * KVALUES_IQ4NL[(b[2 + j] & 0xf) as usize] as f32;
                    yb[j + 16] = d * KVALUES_IQ4NL[(b[2 + j] >> 4) as usize] as f32;
                }
            }
        }
        GgmlType::MXFP4 => {
            // E8M0 scale (2^(e-128), the half that undoes the doubled FP4 table), then 16 bytes of packed E2M1:
            // low nibbles are the first 16 values, high nibbles the last 16 (dequantize_row_mxfp4)
            for (b, yb) in src.chunks_exact(17).zip(y.chunks_exact_mut(32)) {
                let d = e8m0_to_f32_half(b[0]);
                for j in 0..16 {
                    yb[j] = KVALUES_FP4[(b[1 + j] & 0xf) as usize] as f32 * d;
                    yb[j + 16] = KVALUES_FP4[(b[1 + j] >> 4) as usize] as f32 * d;
                }
            }
        }
        GgmlType::NVFP4 => {
            // 4 UE4M3 sub-block scales, then 32 bytes of packed E2M1
            for (b, yb) in src.chunks_exact(36).zip(y.chunks_exact_mut(64)) {
                for s in 0..4 {
                    let d = ue4m3_to_f32(b[s]);
                    let q = &b[4 + s * 8..4 + s * 8 + 8];
                    let ys = &mut yb[s * 16..s * 16 + 16];
                    for j in 0..8 {
                        ys[j] = KVALUES_FP4[(q[j] & 0xf) as usize] as f32 * d;
                        ys[j + 8] = KVALUES_FP4[(q[j] >> 4) as usize] as f32 * d;
                    }
                }
            }
        }
        GgmlType::Q4_K => {
            for (b, yb) in src.chunks_exact(144).zip(y.chunks_exact_mut(256)) {
                let d = hf(b, 0);
                let dmin = hf(b, 2);
                let sc = &b[4..16];
                let mut q = &b[16..144];
                let mut yo = 0;
                let mut is = 0;
                for _ in 0..4 {
                    let (s1, m1) = scale_min_k4(is, sc);
                    let (s2, m2) = scale_min_k4(is + 1, sc);
                    let (d1, m1) = (d * s1 as f32, dmin * m1 as f32);
                    let (d2, m2) = (d * s2 as f32, dmin * m2 as f32);
                    for l in 0..32 {
                        yb[yo + l] = d1 * (q[l] & 0xf) as f32 - m1;
                        yb[yo + 32 + l] = d2 * (q[l] >> 4) as f32 - m2;
                    }
                    yo += 64;
                    q = &q[32..];
                    is += 2;
                }
            }
        }
        GgmlType::Q5_K => {
            for (b, yb) in src.chunks_exact(176).zip(y.chunks_exact_mut(256)) {
                let d = hf(b, 0);
                let dmin = hf(b, 2);
                let sc = &b[4..16];
                let qh = &b[16..48];
                let mut ql = &b[48..176];
                let (mut u1, mut u2) = (1u8, 2u8);
                let mut yo = 0;
                let mut is = 0;
                for _ in 0..4 {
                    let (s1, m1) = scale_min_k4(is, sc);
                    let (s2, m2) = scale_min_k4(is + 1, sc);
                    let (d1, m1) = (d * s1 as f32, dmin * m1 as f32);
                    let (d2, m2) = (d * s2 as f32, dmin * m2 as f32);
                    for l in 0..32 {
                        let h1 = if qh[l] & u1 != 0 { 16 } else { 0 };
                        let h2 = if qh[l] & u2 != 0 { 16 } else { 0 };
                        yb[yo + l] = d1 * ((ql[l] & 0xf) + h1) as f32 - m1;
                        yb[yo + 32 + l] = d2 * ((ql[l] >> 4) + h2) as f32 - m2;
                    }
                    yo += 64;
                    ql = &ql[32..];
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        GgmlType::Q6_K => {
            for (b, yb) in src.chunks_exact(210).zip(y.chunks_exact_mut(256)) {
                let d = hf(b, 208);
                for half in 0..2 {
                    let ql = &b[half * 64..half * 64 + 64];
                    let qh = &b[128 + half * 32..128 + half * 32 + 32];
                    let sc = &b[192 + half * 8..192 + half * 8 + 8];
                    let y = &mut yb[half * 128..half * 128 + 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0xf) | ((qh[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        y[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                        y[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                        y[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                        y[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                    }
                }
            }
        }
        GgmlType::IQ2_XXS => {
            for (b, yb) in src.chunks_exact(66).zip(y.chunks_exact_mut(256)) {
                let d = hf(b, 0);
                for ib in 0..8 {
                    let o = 2 + ib * 8;
                    let a0 = u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
                    let a1 = u32::from_le_bytes(b[o + 4..o + 8].try_into().unwrap());
                    let db = d * (0.5 + (a1 >> 28) as f32) * 0.25;
                    for l in 0..4 {
                        let gi = ((a0 >> (8 * l)) & 0xff) as usize;
                        let grid = IQ2XXS_GRID[gi].to_le_bytes();
                        let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                        for j in 0..8 {
                            let s = if signs & KMASK_IQ2XS[j] != 0 {
                                -1.0
                            } else {
                                1.0
                            };
                            yb[ib * 32 + l * 8 + j] = db * grid[j] as f32 * s;
                        }
                    }
                }
            }
        }
        GgmlType::IQ2_XS => {
            for (b, yb) in src.chunks_exact(74).zip(y.chunks_exact_mut(256)) {
                let d = hf(b, 0);
                let scales = &b[66..74];
                for ib in 0..8 {
                    let db = [
                        d * (0.5 + (scales[ib] & 0xf) as f32) * 0.25,
                        d * (0.5 + (scales[ib] >> 4) as f32) * 0.25,
                    ];
                    for l in 0..4 {
                        let q = rd16(b, 2 + 2 * (4 * ib + l));
                        let grid = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
                        let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                        for j in 0..8 {
                            let s = if signs & KMASK_IQ2XS[j] != 0 {
                                -1.0
                            } else {
                                1.0
                            };
                            yb[ib * 32 + l * 8 + j] = db[l / 2] * grid[j] as f32 * s;
                        }
                    }
                }
            }
        }
        GgmlType::IQ2_S => {
            for (b, yb) in src.chunks_exact(82).zip(y.chunks_exact_mut(256)) {
                let d = hf(b, 0);
                let qs = &b[2..34];
                let signs = &b[34..66];
                let qh = &b[66..74];
                let scales = &b[74..82];
                for ib in 0..8 {
                    let db = [
                        d * (0.5 + (scales[ib] & 0xf) as f32) * 0.25,
                        d * (0.5 + (scales[ib] >> 4) as f32) * 0.25,
                    ];
                    for l in 0..4 {
                        let gi =
                            qs[4 * ib + l] as usize | (((qh[ib] as usize) << (8 - 2 * l)) & 0x300);
                        let grid = IQ2S_GRID[gi].to_le_bytes();
                        let sg = signs[4 * ib + l];
                        for j in 0..8 {
                            let s = if sg & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 };
                            yb[ib * 32 + l * 8 + j] = db[l / 2] * grid[j] as f32 * s;
                        }
                    }
                }
            }
        }
        GgmlType::IQ3_XXS => {
            for (b, yb) in src.chunks_exact(98).zip(y.chunks_exact_mut(256)) {
                let d = hf(b, 0);
                let qs = &b[2..66];
                let ss = &b[66..98];
                for ib in 0..8 {
                    let a = u32::from_le_bytes(ss[4 * ib..4 * ib + 4].try_into().unwrap());
                    let db = d * (0.5 + (a >> 28) as f32) * 0.5;
                    for l in 0..4 {
                        let signs = KSIGNS_IQ2XS[((a >> (7 * l)) & 127) as usize];
                        let g1 = IQ3XXS_GRID[qs[8 * ib + 2 * l] as usize].to_le_bytes();
                        let g2 = IQ3XXS_GRID[qs[8 * ib + 2 * l + 1] as usize].to_le_bytes();
                        for j in 0..4 {
                            let s1 = if signs & KMASK_IQ2XS[j] != 0 {
                                -1.0
                            } else {
                                1.0
                            };
                            let s2 = if signs & KMASK_IQ2XS[j + 4] != 0 {
                                -1.0
                            } else {
                                1.0
                            };
                            yb[ib * 32 + l * 8 + j] = db * g1[j] as f32 * s1;
                            yb[ib * 32 + l * 8 + j + 4] = db * g2[j] as f32 * s2;
                        }
                    }
                }
            }
        }
        GgmlType::IQ3_S => {
            // llama.cpp dequantize_row_iq3_s: f16 d, 64 low index bytes, 8 high-bit bytes, 32 sign bytes,
            // 4 bytes of 4-bit scales (one per 32 values)
            for (b, yb) in src.chunks_exact(110).zip(y.chunks_exact_mut(256)) {
                let d = hf(b, 0);
                let (qs, qh, signs, scales) = (&b[2..66], &b[66..74], &b[74..106], &b[106..110]);
                for ib in 0..8 {
                    let db = d * (1 + 2 * ((scales[ib / 2] >> (4 * (ib % 2))) & 0xf) as i32) as f32;
                    for l in 0..4 {
                        let h = qh[ib] as usize;
                        let g1 = IQ3S_GRID[qs[8 * ib + 2 * l] as usize | ((h << (8 - 2 * l)) & 256)].to_le_bytes();
                        let g2 = IQ3S_GRID[qs[8 * ib + 2 * l + 1] as usize | ((h << (7 - 2 * l)) & 256)].to_le_bytes();
                        let sg = signs[4 * ib + l];
                        for j in 0..4 {
                            let s1 = if sg & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 };
                            let s2 = if sg & KMASK_IQ2XS[j + 4] != 0 { -1.0 } else { 1.0 };
                            yb[ib * 32 + l * 8 + j] = db * g1[j] as f32 * s1;
                            yb[ib * 32 + l * 8 + j + 4] = db * g2[j] as f32 * s2;
                        }
                    }
                }
            }
        }
        GgmlType::Other(t) => panic!("unsupported ggml type {t}"),
    }
}

/// Bytes occupied by `n` elements of `ty`.
pub fn row_bytes(ty: GgmlType, n: usize) -> usize {
    match ty {
        GgmlType::NVFP4 => n / 64 * 36,
        _ => {
            let (be, bb) = ty.block().expect("block layout");
            n / be * bb
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every block type against the reference of llama.cpp (gguf-py `gguf.quants.dequantize`, version 0.19.0):
    /// random blocks and the values that reference gives for them, written by tools/gen_dequant_golden.py.
    #[test]
    fn dequant_matches_the_gguf_py_reference() {
        let g: serde_json::Value = serde_json::from_str(include_str!("testdata/dequant_golden.json")).unwrap();
        let types = g["types"].as_object().unwrap();
        assert_eq!(types.len(), 14);
        for (name, t) in types {
            let ty = match name.as_str() {
                "F16" => GgmlType::F16,
                "BF16" => GgmlType::BF16,
                "Q8_0" => GgmlType::Q8_0,
                "Q4_K" => GgmlType::Q4_K,
                "Q5_K" => GgmlType::Q5_K,
                "Q6_K" => GgmlType::Q6_K,
                "IQ2_XXS" => GgmlType::IQ2_XXS,
                "IQ2_XS" => GgmlType::IQ2_XS,
                "IQ2_S" => GgmlType::IQ2_S,
                "IQ3_XXS" => GgmlType::IQ3_XXS,
                "IQ4_NL" => GgmlType::IQ4_NL,
                "IQ4_XS" => GgmlType::IQ4_XS,
                "IQ1_S" => GgmlType::IQ1_S,
                "NVFP4" => GgmlType::NVFP4,
                o => panic!("type {o} not mapped"),
            };
            let hex = t["bytes"].as_str().unwrap();
            let src: Vec<u8> = (0..hex.len() / 2).map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap()).collect();
            let want: Vec<f32> = t["values"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
            assert_eq!(row_bytes(ty, want.len()), src.len(), "{name}: block layout");
            let mut y = vec![0f32; want.len()];
            dequant(ty, &src, &mut y);
            for (i, (a, b)) in y.iter().zip(&want).enumerate() {
                let tol = 1e-6 * b.abs().max(1e-6);
                assert!((a - b).abs() <= tol, "{name} value {i}: {a} here, {b} in gguf-py");
            }
        }
    }

    /// IQ3_S (the expert down matrices of Unsloth's Qwen4 UD-IQ3_XXS): 4 random blocks with fixed scales, the values
    /// from llama.cpp's own dequantize_row_iq3_s (ggml-quants.c and the iq3s_grid of ggml-common.h compiled as C).
    #[test]
    fn dequant_iq3_s_matches_llama_cpp() {
        let g: serde_json::Value = serde_json::from_str(include_str!("testdata/dequant_iq3s_golden.json")).unwrap();
        let hex = g["bytes"].as_str().unwrap();
        let src: Vec<u8> = (0..hex.len() / 2).map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap()).collect();
        let want: Vec<f32> = g["values"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        assert_eq!(row_bytes(GgmlType::IQ3_S, want.len()), src.len());
        let mut y = vec![0f32; want.len()];
        dequant(GgmlType::IQ3_S, &src, &mut y);
        for (i, (a, b)) in y.iter().zip(&want).enumerate() {
            assert_eq!(a, b, "IQ3_S value {i}");
        }
    }

    /// MXFP4 (the routed experts of Mistral 5 Nano): 6 blocks with random codes and scales 0, 1, 2, 100, 127 and
    /// 200 (subnormal, normal, large), the values from llama.cpp's gguf-py at b13759 (MXFP4.dequantize_blocks).
    #[test]
    fn dequant_mxfp4_matches_gguf_py() {
        let g: serde_json::Value = serde_json::from_str(include_str!("testdata/dequant_mxfp4_golden.json")).unwrap();
        let hex = g["bytes"].as_str().unwrap();
        let src: Vec<u8> = (0..hex.len() / 2).map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap()).collect();
        let want: Vec<f32> = g["values"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        assert_eq!(row_bytes(GgmlType::MXFP4, want.len()), src.len());
        let mut y = vec![0f32; want.len()];
        dequant(GgmlType::MXFP4, &src, &mut y);
        for (i, (a, b)) in y.iter().zip(&want).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "MXFP4 value {i}: {a} here, {b} in gguf-py");
        }
    }

    /// Q2_0 (Unsloth's llama.cpp, not in gguf-py): 64 values, f16 scale, 2-bit codes 4 per byte from the low
    /// bits, code q means (q - 1) * d. A block written by hand.
    #[test]
    fn q2_0_by_hand() {
        let mut b = vec![0u8; 18];
        b[0..2].copy_from_slice(&0x4000u16.to_le_bytes()); // d = 2.0
        b[2] = 0b11_10_01_00; // codes 0, 1, 2, 3 -> -2, 0, 2, 4
        let mut y = vec![0f32; 64];
        dequant(GgmlType::Q2_0, &b, &mut y);
        assert_eq!(&y[..4], &[-2.0, 0.0, 2.0, 4.0]);
        assert!(y[4..].iter().all(|&v| v == -2.0), "code 0 elsewhere");
    }

    #[test]
    fn half_floats() {
        // IEEE 754 binary16: 1.0, -2.0, the smallest subnormal, the largest normal, infinity
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
    }
}

//! Hybrid SIMD/Rayon CPU + wgpu Vulkan GPU SGEMM dispatcher.

use crate::nn::gpu::GpuEngine;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ComputeMode {
    Auto = 0,
    Cpu = 1,
    Gpu = 2,
}

static COMPUTE_MODE: AtomicU8 = AtomicU8::new(ComputeMode::Auto as u8);
static GPU_ENGINE: OnceLock<Option<GpuEngine>> = OnceLock::new();

pub fn set_compute_mode(mode: ComputeMode) {
    COMPUTE_MODE.store(mode as u8, Ordering::Relaxed);
}

pub fn compute_mode() -> ComputeMode {
    match COMPUTE_MODE.load(Ordering::Relaxed) {
        1 => ComputeMode::Cpu,
        2 => ComputeMode::Gpu,
        _ => ComputeMode::Auto,
    }
}

pub fn gpu_engine() -> Option<&'static GpuEngine> {
    GPU_ENGINE.get_or_init(GpuEngine::try_new).as_ref()
}

pub fn gpu_device_name() -> Option<&'static str> {
    gpu_engine().map(|g| g.adapter_name.as_str())
}

#[inline(always)]
fn dot_f32_unrolled(a: &[f32], b: &[f32]) -> f32 {
    let k = a.len();
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut s4 = 0.0f32;
    let mut s5 = 0.0f32;
    let mut s6 = 0.0f32;
    let mut s7 = 0.0f32;
    let mut p = 0;
    let k8 = k & !7;
    while p < k8 {
        s0 += a[p] * b[p];
        s1 += a[p + 1] * b[p + 1];
        s2 += a[p + 2] * b[p + 2];
        s3 += a[p + 3] * b[p + 3];
        s4 += a[p + 4] * b[p + 4];
        s5 += a[p + 5] * b[p + 5];
        s6 += a[p + 6] * b[p + 6];
        s7 += a[p + 7] * b[p + 7];
        p += 8;
    }
    let mut acc = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    while p < k {
        acc += a[p] * b[p];
        p += 1;
    }
    acc
}

/// Core FP32 GEMM: C[m, n] = op(A) @ op(B) (+ C if `add_to_c`).
/// Automatically dispatches compute-intense matmuls to GTX 1060 Vulkan GPU in Auto/Gpu mode
/// and bandwidth-bound / small matmuls (e.g. single-token KV-cache GEMV) to parallel Rayon SIMD CPU
/// with zero PCIe upload stall.
pub fn sgemm(
    m: usize,
    k: usize,
    n: usize,
    trans_a: bool,
    trans_b: bool,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    add_to_c: bool,
) {
    if m == 0 || k == 0 || n == 0 {
        return;
    }
    let work = (m as u64) * (k as u64) * (n as u64);
    let bytes_io = ((m as u64) * (k as u64) + (k as u64) * (n as u64) + (m as u64) * (n as u64)) * 4;
    let mode = compute_mode();
    let use_gpu = match mode {
        ComputeMode::Cpu => false,
        ComputeMode::Gpu => work >= 65_536,
        // Dispatch to discrete Vulkan GPU only when arithmetic intensity exceeds PCIe transfer cost.
        ComputeMode::Auto => work >= 8_000_000 && (2 * work) >= bytes_io * 6,
    };

    if use_gpu {
        if let Some(gpu) = gpu_engine() {
            if gpu.sgemm(m, k, n, trans_a, trans_b, a, b, c, add_to_c).is_ok() {
                return;
            }
        }
    }

    cpu_sgemm(m, k, n, trans_a, trans_b, a, b, c, add_to_c);
}

/// Cache-friendly Rayon-parallel FP32 SGEMM optimized for LLVM auto-vectorization.
/// Includes full multi-core GEMV parallelization along `n` for single-token autoregressive decoding.
pub fn cpu_sgemm(
    m: usize,
    k: usize,
    n: usize,
    trans_a: bool,
    trans_b: bool,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    add_to_c: bool,
) {
    if !add_to_c {
        c[..m * n].fill(0.0);
    }

    match (trans_a, trans_b) {
        // NN: C[i, j] += sum_p A[i, p] * B[p, j] (inner j loop contiguous -> AVX vectorization)
        (false, false) => {
            let par = (m * k * n) >= 32_768 && m >= 4;
            let row_op = |(i, c_row): (usize, &mut [f32])| {
                let a_row = &a[i * k..(i + 1) * k];
                for p in 0..k {
                    let av = a_row[p];
                    if av == 0.0 {
                        continue;
                    }
                    let b_row = &b[p * n..(p + 1) * n];
                    for j in 0..n {
                        c_row[j] += av * b_row[j];
                    }
                }
            };
            if par {
                c[..m * n].par_chunks_mut(n).enumerate().for_each(row_op);
            } else {
                c[..m * n].chunks_mut(n).enumerate().for_each(row_op);
            }
        }
        // NT: C[i, j] += sum_p A[i, p] * B[j, p] (both contiguous dot product -> 8-way unrolled)
        (false, true) => {
            let work = m * k * n;
            if work >= 32_768 && m < 8 && n >= 128 {
                // Parallelize across output columns `n` so 1..7-token decode saturates all CPU cores!
                let col_block = (n / 32).clamp(32, 256);
                for i in 0..m {
                    let a_row = &a[i * k..(i + 1) * k];
                    let c_row = &mut c[i * n..(i + 1) * n];
                    c_row.par_chunks_mut(col_block).enumerate().for_each(|(blk, c_blk)| {
                        let j0 = blk * col_block;
                        for (off, dst) in c_blk.iter_mut().enumerate() {
                            let j = j0 + off;
                            let b_row = &b[j * k..(j + 1) * k];
                            *dst += dot_f32_unrolled(a_row, b_row);
                        }
                    });
                }
            } else {
                let par = work >= 32_768 && m >= 2;
                let row_op = |(i, c_row): (usize, &mut [f32])| {
                    let a_row = &a[i * k..(i + 1) * k];
                    for j in 0..n {
                        let b_row = &b[j * k..(j + 1) * k];
                        c_row[j] += dot_f32_unrolled(a_row, b_row);
                    }
                };
                if par {
                    c[..m * n].par_chunks_mut(n).enumerate().for_each(row_op);
                } else {
                    c[..m * n].chunks_mut(n).enumerate().for_each(row_op);
                }
            }
        }
        // TN: C[i, j] += sum_p A[p, i] * B[p, j] (A is [k, m], B is [k, n])
        (true, false) => {
            let par = (m * k * n) >= 32_768 && m >= 4;
            let row_op = |(i, c_row): (usize, &mut [f32])| {
                for p in 0..k {
                    let av = a[p * m + i];
                    if av == 0.0 {
                        continue;
                    }
                    let b_row = &b[p * n..(p + 1) * n];
                    for j in 0..n {
                        c_row[j] += av * b_row[j];
                    }
                }
            };
            if par {
                c[..m * n].par_chunks_mut(n).enumerate().for_each(row_op);
            } else {
                c[..m * n].chunks_mut(n).enumerate().for_each(row_op);
            }
        }
        // TT: C[i, j] += sum_p A[p, i] * B[j, p]
        (true, true) => {
            let par = (m * k * n) >= 32_768 && m >= 2;
            let row_op = |(i, c_row): (usize, &mut [f32])| {
                for j in 0..n {
                    let b_row = &b[j * k..(j + 1) * k];
                    let mut acc = 0.0f32;
                    for p in 0..k {
                        acc += a[p * m + i] * b_row[p];
                    }
                    c_row[j] += acc;
                }
            };
            if par {
                c[..m * n].par_chunks_mut(n).enumerate().for_each(row_op);
            } else {
                c[..m * n].chunks_mut(n).enumerate().for_each(row_op);
            }
        }
    }
}

/// Standard Linear forward: Y[rows, out_dim] = X[rows, in_dim] @ W[out_dim, in_dim]^T.
pub fn linear_fwd(x: &[f32], w: &[f32], rows: usize, in_dim: usize, out_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * out_dim];
    sgemm(rows, in_dim, out_dim, false, true, x, w, &mut out, false);
    out
}

/// Accumulating Linear forward: out[rows, out_dim] += X[rows, in_dim] @ W[out_dim, in_dim]^T.
pub fn linear_fwd_add(
    x: &[f32],
    w: &[f32],
    out: &mut [f32],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) {
    sgemm(rows, in_dim, out_dim, false, true, x, w, out, true);
}

/// Exact Linear backward:
///   dX[rows, in_dim]  += dY[rows, out_dim] @ W[out_dim, in_dim]
///   dW[out_dim, in_dim] += dY[rows, out_dim]^T @ X[rows, in_dim]
pub fn linear_bwd(
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    dx: &mut [f32],
    dw: &mut [f32],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) {
    sgemm(rows, out_dim, in_dim, false, false, dy, w, dx, true);
    sgemm(out_dim, rows, in_dim, true, false, dy, x, dw, true);
}

pub fn matmul_nn(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    sgemm(m, k, n, false, false, a, b, &mut c, false);
    c
}

pub fn matmul_nt(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    sgemm(m, k, n, false, true, a, b, &mut c, false);
    c
}

pub fn matmul_tn(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    sgemm(m, k, n, true, false, a, b, &mut c, false);
    c
}
/*
 * mkw_ftz.cuh -- Gekko/Dolphin FTZ+DAZ semantics on the GPU.
 *
 * The host step runs under MXCSR FTZ|DAZ (race.c mkw_step_kart), matching the
 * Gekko FPSCR non-IEEE mode Dolphin emulates. To match it bit-for-bit the CUDA
 * sim is built with -ftz=true, so every f32 op flushes subnormal inputs and
 * results exactly like the host (IEEE mode leaves e.g. move.dir.y as a
 * denormal on flat ground where FTZ yields a normal just above FLT_MIN: gv2
 * pad 809, yf pad 764).
 *
 * Catch: with -ftz=true NVVM folds `x / C` for a literal C into
 * `mul.rn.ftz.f32 x, 1/C`, which is NOT correctly rounded (x / 7.0f differs on
 * 9.2M of 16.8M inputs; it breaks t06_kb_wr_superslide). The Makefile rewrites
 * every literal divisor in the generated *_cuda.c copies to MKW_CDIV(C), which
 * hides C behind an opaque mov so the division stays `div.rn.ftz.f32`
 * (correctly rounded, same as the host divss). The host pass sees plain C.
 */
#pragma once

#if defined(__CUDA_ARCH__)
static __device__ __forceinline__ float mkw_cdiv_opaque(float c) {
    float r;
    asm("mov.b32 %0, %1;" : "=f"(r) : "f"(c));
    return r;
}
#define MKW_CDIV(c) mkw_cdiv_opaque(c)
#else
#define MKW_CDIV(c) (c)
#endif

#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern "C" {
#include "mkw_types.h"
}

#include "mkw_ftz.cuh"

namespace mkw_dev {
/* Unity-include all MK_HD simulation translation units */
#include "build/math_cuda.c"
#include "build/kcl_cuda.c"
#include "build/dynamics_cuda.c"
#undef MKW_DEG2RAD
#undef MKW_FIDX2RAD
#include "build/susp_cuda.c"
#include "build/collide_cuda.c"
#undef MKW_DEG2RAD
#undef MKW_FIDX2RAD
#include "build/move_cuda.c"
#undef MKW_DEG2RAD
#undef MKW_FIDX2RAD
#include "build/race_cuda.c"
} /* namespace mkw_dev */

__global__ void mkw_parity_kernel(MkwKart *d_kart, const MkwCourse *d_course,
                                  const MkwParam *d_param,
                                  const MkwPadIn *d_pads, uint32_t intro_frames,
                                  uint32_t num_frames, uint32_t *d_out_words) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    mkw_dev::mkw_init_kart(d_kart, d_course, d_param);

    MkwPadIn zpad = {0, 0, 0, 0};
    for (uint32_t j = 0; j < intro_frames; j++) {
        mkw_dev::mkw_step_kart(d_kart, d_course, zpad);
    }

    mkw_dev::mkw_export_raw(d_kart, d_out_words);
    for (uint32_t f = 1; f <= num_frames; f++) {
        mkw_dev::mkw_step_kart(d_kart, d_course, d_pads[f - 1]);
        mkw_dev::mkw_export_raw(d_kart, d_out_words + (size_t)f * MKW_NF);
    }
}

__global__ __launch_bounds__(128, 4) void mkw_step_kernel(
    MkwKart *d_karts, const MkwCourse *d_course, const MkwParam *d_param,
    uint32_t batch_size, uint32_t num_steps) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    MkwKart k;
    mkw_dev::mkw_init_kart(&k, d_course, d_param);

    MkwPadIn pad;
    pad.button = 0x0100u; /* A button */
    pad.stick_x = (int8_t)((idx % 15) - 7);
    pad.stick_y = 0;
    pad._pad = 0;

    for (uint32_t s = 0; s < num_steps; s++) {
        mkw_dev::mkw_step_kart(&k, d_course, pad);
    }

    const uint32_t *src = (const uint32_t *)&k;
    uint32_t *dst = (uint32_t *)&d_karts[idx];
    #pragma unroll 1
    for (uint32_t i = 0; i < (uint32_t)(sizeof(MkwKart) / sizeof(uint32_t)); i++) {
        dst[i] = src[i];
    }
}

extern "C" void mkw_cuda_launch_parity(MkwKart *d_kart, const MkwCourse *d_course,
                                       const MkwParam *d_param,
                                       const MkwPadIn *d_pads,
                                       uint32_t intro_frames,
                                       uint32_t num_frames,
                                       uint32_t *d_out_words) {
    mkw_parity_kernel<<<1, 1>>>(d_kart, d_course, d_param, d_pads,
                                intro_frames, num_frames, d_out_words);
}

extern "C" void mkw_cuda_launch_batch(MkwKart *d_karts, const MkwCourse *d_course,
                                      const MkwParam *d_param,
                                      uint32_t batch_size, uint32_t num_steps,
                                      int block_size) {
    int grid = (int)((batch_size + (uint32_t)block_size - 1u) / (uint32_t)block_size);
    mkw_step_kernel<<<grid, block_size>>>(d_karts, d_course, d_param,
                                          batch_size, num_steps);
}

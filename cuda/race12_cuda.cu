/* race12_cuda.cu -- compile race12.c under nvcc (--fmad=false -ftz=true) and
 * check GPU vs CPU state after N frames of a 12-kart Tier 2 race.
 *
 *   ./race12_gpu [--disc DIR] [--frames N] [--races N]
 *
 * Pads are a pure function of (frame, player) so the CPU reference sees the
 * identical input stream. Parity = memcmp of every MkwRace12 byte.
 */
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern "C" {
#include "mkw_types.h"
}

#include "mkw_ftz.cuh"

namespace mkw_dev {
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
#include "build/race12_cuda.c"
} /* namespace mkw_dev */

/* Host CPU implementation (gcc objects). */
extern "C" {
int  mkw_load_course(MkwCourse *c, const char *disc_root, const char *course_szs);
void mkw_free_course(MkwCourse *c);
int  mkw_load_param(MkwParam *p, const char *disc_root, uint32_t driver_id, uint32_t vehicle_id, uint32_t auto_drift);
int  mkw_load_item_slot(mkw_dev::MkwItemSlotTable *t, const char *disc_root);
mkw_dev::MkwRace12Config mkw_race12_default_config(void);
void mkw_race12_init(mkw_dev::MkwRace12 *r, const MkwCourse *c, const MkwParam *params,
                     const mkw_dev::MkwItemSlotTable *item_table, mkw_dev::MkwRace12Config cfg);
void mkw_race12_step(mkw_dev::MkwRace12 *r, const MkwCourse *c, const MkwPadIn *pads);
}

using mkw_dev::MkwRace12;
using mkw_dev::MkwRace12Config;
using mkw_dev::MkwItemSlotTable;

#define CUDA_CHECK(x)                                                                      \
    do {                                                                                   \
        cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess) {                                                           \
            fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
            exit(1);                                                                       \
        }                                                                                  \
    } while (0)

static __host__ __device__ MkwPadIn scripted_pad(uint32_t frame, uint32_t p, uint32_t race) {
    uint32_t h = (frame / 30u) * 2654435761u ^ (p * 40503u) ^ (race * 97u);
    MkwPadIn pad;
    pad.button = 0x0100u;
    if (((frame + p * 7u) % 90u) < 20u) pad.button |= 0x0040u;
    if ((h >> 7) % 11u == 0u) pad.button |= 0x0200u;
    pad.stick_x = (int8_t)(3u + (h >> 3) % 9u); /* 3..11 of 0..14 */
    pad.stick_y = 7;
    pad._pad = 1;
    return pad;
}

__global__ void k_race12(MkwRace12 *races, const MkwCourse *c, const MkwParam *params,
                         const MkwItemSlotTable *tbl, uint32_t nraces, uint32_t frames, uint32_t seed0) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nraces) return;
    MkwRace12 *r = &races[i];
    MkwRace12Config cfg;
    cfg.tier = 2;
    cfg.num_players = 12;
    cfg.target_lap = 4;
    cfg._pad = 0;
    cfg.seed = seed0 + i;
    mkw_dev::mkw_race12_init(r, c, params, tbl, cfg);
    MkwPadIn pads[12];
    for (uint32_t f = 0; f < frames; f++) {
        for (uint32_t p = 0; p < 12; p++) pads[p] = scripted_pad(f, p, i);
        mkw_dev::mkw_race12_step(r, c, pads);
    }
}

static const uint32_t ROSTER[12][2] = {{22, 23}, {4, 27}, {15, 22}, {21, 32}, {13, 30}, {0, 16},
                                       {3, 8},   {12, 21}, {16, 25}, {19, 35}, {5, 33}, {10, 7}};

int main(int argc, char **argv) {
    const char *disc = getenv("MKW_DISC_DIR") ? getenv("MKW_DISC_DIR") : "./data/files";
    uint32_t frames = 900, nraces = 1;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--disc") && i + 1 < argc) disc = argv[++i];
        else if (!strcmp(argv[i], "--frames") && i + 1 < argc) frames = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--races") && i + 1 < argc) nraces = (uint32_t)atoi(argv[++i]);
    }
    static MkwCourse h_course;
    if (mkw_load_course(&h_course, disc, "Race/Course/beginner_course.szs") != 0) {
        fprintf(stderr, "course load failed\n");
        return 2;
    }
    MkwParam params[12];
    for (int p = 0; p < 12; p++)
        if (mkw_load_param(&params[p], disc, ROSTER[p][0], ROSTER[p][1], 0) != 0) return 2;
    MkwItemSlotTable tbl;
    ::mkw_load_item_slot(&tbl, disc);

    /* Upload the course (deep-copy KCL arrays, same scheme as mkw_bench). */
    MkwCourse tmp = h_course;
    auto up = [](const void *src, size_t n) -> void * {
        void *d = nullptr;
        if (!src || n == 0) return nullptr;
        CUDA_CHECK(cudaMalloc(&d, n));
        CUDA_CHECK(cudaMemcpy(d, src, n, cudaMemcpyHostToDevice));
        return d;
    };
    auto up_kcl = [&](MkwKcl *k) {
        k->pos = (MkwVec3 *)up(k->pos, k->num_pos * sizeof(MkwVec3));
        k->nrm = (MkwVec3 *)up(k->nrm, k->num_nrm * sizeof(MkwVec3));
        k->prisms = (MkwKclPrism *)up(k->prisms, (k->num_prisms + 1u) * sizeof(MkwKclPrism));
        k->prisms_fast = (MkwKclPrismFast *)up(k->prisms_fast, (k->num_prisms + 1u) * sizeof(MkwKclPrismFast));
        k->octree = (uint8_t *)up(k->octree, k->octree_size);
    };
    up_kcl(&tmp.kcl);
    for (uint32_t i = 0; i < tmp.num_obj_kcls; i++) up_kcl(&tmp.obj_kcls[i]);
    MkwCourse *d_course = (MkwCourse *)up(&tmp, sizeof(MkwCourse));
    MkwParam *d_params = (MkwParam *)up(params, sizeof(params));
    MkwItemSlotTable *d_tbl = (MkwItemSlotTable *)up(&tbl, sizeof(tbl));
    MkwRace12 *d_races = nullptr;
    CUDA_CHECK(cudaMalloc(&d_races, (size_t)nraces * sizeof(MkwRace12)));
    CUDA_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, 16384));

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    uint32_t block = 64;
    k_race12<<<(nraces + block - 1) / block, block>>>(d_races, d_course, d_params, d_tbl, nraces, frames, 500u);
    CUDA_CHECK(cudaGetLastError());
    cudaEventRecord(e1);
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    uint64_t steps = (uint64_t)nraces * 12u * (frames + 172u);
    printf("[gpu] %u races x 12 karts x %u frames (+172 intro): %.1f ms, %.0f agent-steps/s\n", nraces, frames, ms,
           steps / (ms * 1e-3));

    /* CPU reference for race 0 and the last race. */
    MkwRace12 *g = (MkwRace12 *)malloc(sizeof(MkwRace12));
    MkwRace12 *h = (MkwRace12 *)malloc(sizeof(MkwRace12));
    int mismatches = 0;
    uint32_t check[2] = {0, nraces - 1};
    for (int ci = 0; ci < (nraces > 1 ? 2 : 1); ci++) {
        uint32_t i = check[ci];
        CUDA_CHECK(cudaMemcpy(g, d_races + i, sizeof(MkwRace12), cudaMemcpyDeviceToHost));
        MkwRace12Config cfg = mkw_race12_default_config();
        cfg.tier = 2;
        cfg.num_players = 12;
        cfg.seed = 500u + i;
        ::mkw_race12_init(h, &h_course, params, &tbl, cfg); /* host gcc build */
        MkwPadIn pads[12];
        for (uint32_t f = 0; f < frames; f++) {
            for (uint32_t p = 0; p < 12; p++) pads[p] = scripted_pad(f, p, i);
            ::mkw_race12_step(h, &h_course, pads);
        }
        const uint8_t *a = (const uint8_t *)g, *b = (const uint8_t *)h;
        size_t diff = 0, first = (size_t)-1;
        for (size_t k = 0; k < sizeof(MkwRace12); k++)
            if (a[k] != b[k]) {
                diff++;
                if (first == (size_t)-1) first = k;
            }
        uint32_t used = 0, hits = 0;
        for (int p = 0; p < 12; p++) {
            used += h->mp[p].stat_items_used;
            hits += h->mp[p].stat_hits_taken;
        }
        printf("[parity] race %u: %zu/%zu bytes differ (first at offset %zd), cpu items_used=%u hits=%u\n", i, diff,
               sizeof(MkwRace12), diff ? (ssize_t)first : (ssize_t)-1, used, hits);
        if (diff) mismatches++;
    }
    printf("%s\n", mismatches ? "RACE12_GPU_PARITY FAIL" : "RACE12_GPU_PARITY PASS");
    free(g);
    free(h);
    return mismatches ? 1 : 0;
}

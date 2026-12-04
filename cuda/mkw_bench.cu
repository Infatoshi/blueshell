#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

extern "C" {
#include "mkw_sim.h"
}

extern "C" {
void mkw_cuda_launch_parity(MkwKart *d_kart, const MkwCourse *d_course,
                            const MkwParam *d_param, const MkwPadIn *d_pads,
                            uint32_t intro_frames, uint32_t num_frames,
                            uint32_t *d_out_words);
void mkw_cuda_launch_batch(MkwKart *d_karts, const MkwCourse *d_course,
                           const MkwParam *d_param, uint32_t batch_size,
                           uint32_t num_steps, int block_size);
}

/* Data roots: MKW_DISC_DIR / MKW_ORACLE_DIR env vars or --disc / --oracle.
 * Defaults are ./data/files and ./oracle relative to the working directory. */
static const char *DISC_ROOT = "./data/files";
static const char *ORACLE_DIR = "./oracle";

static bool is_dir(const char *p) {
    struct stat st;
    return p && stat(p, &st) == 0 && S_ISDIR(st.st_mode);
}

static void usage(const char *argv0) {
    printf("usage: %s [--disc DIR] [--oracle DIR] [--parity] [--batch N] [--steps N] [--block N]\n"
           "          [--skip-parity] [--skip-batch] [--sizes-only]\n"
           "  --disc DIR     disc DATA/files (env MKW_DISC_DIR, default ./data/files)\n"
           "  --oracle DIR   .mkbin oracle tapes (env MKW_ORACLE_DIR, default ./oracle)\n"
           "  --parity       GPU vs CPU 48-word bit parity on t01 and t06 tapes; batch bench\n"
           "                 runs only if --batch is also given\n"
           "  --batch N      single batch-size throughput run (default: sweep 1K..128K)\n",
           argv0);
}

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err__));                                \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

typedef struct {
    MkwTapeHeader hdr;
    MkwTapeFrame *frames;
} LoadedTape;

static int load_tape(const char *path, LoadedTape *out) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return -1; }
    if (fread(&out->hdr, sizeof(out->hdr), 1, f) != 1) { fclose(f); return -1; }
    if (out->hdr.magic != MKW_TAPE_MAGIC || out->hdr.version != MKW_TAPE_VERSION) {
        fprintf(stderr, "bad magic in %s\n", path);
        fclose(f);
        return -1;
    }
    size_t n = (size_t)out->hdr.num_frames + 1;
    out->frames = (MkwTapeFrame *)malloc(n * sizeof(MkwTapeFrame));
    if (!out->frames || fread(out->frames, sizeof(MkwTapeFrame), n, f) != n) {
        free(out->frames);
        fclose(f);
        return -1;
    }
    fclose(f);
    return 0;
}

typedef struct {
    MkwVec3 *d_pos;
    MkwVec3 *d_nrm;
    MkwKclPrism *d_prisms;
    MkwKclPrismFast *d_prisms_fast;
    uint8_t *d_octree;
} DeviceKcl;

typedef struct {
    MkwCourse *d_course;
    DeviceKcl kcl;
    DeviceKcl obj_kcls[16];
    uint32_t num_obj_kcls;
} DeviceCourse;

static void upload_kcl(const MkwKcl *hk, DeviceKcl *dk, MkwKcl *out_k) {
    memset(dk, 0, sizeof(*dk));
    *out_k = *hk;

    if (hk->pos && hk->num_pos > 0) {
        size_t bytes = (size_t)hk->num_pos * sizeof(MkwVec3);
        CUDA_CHECK(cudaMalloc(&dk->d_pos, bytes));
        CUDA_CHECK(cudaMemcpy(dk->d_pos, hk->pos, bytes, cudaMemcpyHostToDevice));
        out_k->pos = dk->d_pos;
    } else {
        out_k->pos = NULL;
    }

    if (hk->nrm && hk->num_nrm > 0) {
        size_t bytes = (size_t)hk->num_nrm * sizeof(MkwVec3);
        CUDA_CHECK(cudaMalloc(&dk->d_nrm, bytes));
        CUDA_CHECK(cudaMemcpy(dk->d_nrm, hk->nrm, bytes, cudaMemcpyHostToDevice));
        out_k->nrm = dk->d_nrm;
    } else {
        out_k->nrm = NULL;
    }

    if (hk->prisms && hk->num_prisms > 0) {
        size_t bytes = (size_t)(hk->num_prisms + 1) * sizeof(MkwKclPrism);
        CUDA_CHECK(cudaMalloc(&dk->d_prisms, bytes));
        CUDA_CHECK(cudaMemcpy(dk->d_prisms, hk->prisms, bytes, cudaMemcpyHostToDevice));
        out_k->prisms = dk->d_prisms;
    } else {
        out_k->prisms = NULL;
    }

    if (hk->prisms_fast && hk->num_prisms > 0) {
        size_t bytes = (size_t)(hk->num_prisms + 1) * sizeof(MkwKclPrismFast);
        CUDA_CHECK(cudaMalloc(&dk->d_prisms_fast, bytes));
        CUDA_CHECK(cudaMemcpy(dk->d_prisms_fast, hk->prisms_fast, bytes, cudaMemcpyHostToDevice));
        out_k->prisms_fast = dk->d_prisms_fast;
    } else {
        out_k->prisms_fast = NULL;
    }

    if (hk->octree && hk->octree_size > 0) {
        size_t bytes = (size_t)hk->octree_size;
        CUDA_CHECK(cudaMalloc(&dk->d_octree, bytes));
        CUDA_CHECK(cudaMemcpy(dk->d_octree, hk->octree, bytes, cudaMemcpyHostToDevice));
        out_k->octree = dk->d_octree;
    } else {
        out_k->octree = NULL;
    }
}

static void free_device_kcl(DeviceKcl *dk) {
    cudaFree(dk->d_pos);
    cudaFree(dk->d_nrm);
    cudaFree(dk->d_prisms);
    cudaFree(dk->d_prisms_fast);
    cudaFree(dk->d_octree);
    memset(dk, 0, sizeof(*dk));
}

static DeviceCourse upload_course(const MkwCourse *h_c) {
    DeviceCourse dc;
    memset(&dc, 0, sizeof(dc));

    MkwCourse tmp = *h_c;
    upload_kcl(&h_c->kcl, &dc.kcl, &tmp.kcl);

    dc.num_obj_kcls = (h_c->num_obj_kcls <= 16u) ? h_c->num_obj_kcls : 16u;
    tmp.num_obj_kcls = dc.num_obj_kcls;
    for (uint32_t i = 0; i < dc.num_obj_kcls; i++) {
        upload_kcl(&h_c->obj_kcls[i], &dc.obj_kcls[i], &tmp.obj_kcls[i]);
    }
    for (uint32_t i = dc.num_obj_kcls; i < 16u; i++) {
        memset(&tmp.obj_kcls[i], 0, sizeof(tmp.obj_kcls[i]));
    }

    CUDA_CHECK(cudaMalloc(&dc.d_course, sizeof(MkwCourse)));
    CUDA_CHECK(cudaMemcpy(dc.d_course, &tmp, sizeof(MkwCourse), cudaMemcpyHostToDevice));
    return dc;
}

static void free_device_course(DeviceCourse *dc) {
    free_device_kcl(&dc->kcl);
    for (uint32_t i = 0; i < dc->num_obj_kcls; i++) {
        free_device_kcl(&dc->obj_kcls[i]);
    }
    cudaFree(dc->d_course);
    dc->d_course = NULL;
}

static int run_parity_tape(const MkwCourse *h_course, const DeviceCourse *dc,
                           const char *tape_name) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s.mkbin", ORACLE_DIR, tape_name);
    LoadedTape t;
    if (load_tape(path, &t) != 0) {
        fprintf(stderr, "[parity] %s: failed to load %s\n", tape_name, path);
        return 1;
    }

    MkwParam h_param;
    if (mkw_load_param(&h_param, DISC_ROOT, t.hdr.driver_id, t.hdr.vehicle_id, t.hdr.drift_type) != 0) {
        fprintf(stderr, "mkw_load_param failed for %s\n", tape_name);
        free(t.frames);
        return -1;
    }

    uint32_t exp0[MKW_NF];
    memcpy(exp0, &t.frames[0].w[0], sizeof(exp0));
    uint32_t intro_frames = exp0[MKW_F_PLAYER_FRAME];
    uint32_t N = t.hdr.num_frames;

    /* CPU reference run */
    uint32_t *cpu_words = (uint32_t *)malloc((size_t)(N + 1) * MKW_NF * sizeof(uint32_t));
    MkwPadIn *h_pads = (MkwPadIn *)malloc((size_t)N * sizeof(MkwPadIn));

    MkwKart h_kart;
    mkw_init_kart(&h_kart, h_course, &h_param);
    MkwPadIn zpad = {0, 0, 0, 0};
    for (uint32_t j = 0; j < intro_frames; j++) {
        mkw_step_kart(&h_kart, h_course, zpad);
    }
    mkw_export_raw(&h_kart, cpu_words);
    for (uint32_t f = 1; f <= N; f++) {
        MkwPadIn pad;
        pad.button = t.frames[f - 1].button;
        pad.stick_x = t.frames[f - 1].stick_x;
        pad.stick_y = t.frames[f - 1].stick_y;
        pad._pad = 0;
        h_pads[f - 1] = pad;
        mkw_step_kart(&h_kart, h_course, pad);
        mkw_export_raw(&h_kart, cpu_words + (size_t)f * MKW_NF);
    }

    /* GPU run */
    MkwKart *d_kart = NULL;
    MkwParam *d_param = NULL;
    MkwPadIn *d_pads = NULL;
    uint32_t *d_out_words = NULL;
    uint32_t *gpu_words = (uint32_t *)malloc((size_t)(N + 1) * MKW_NF * sizeof(uint32_t));

    CUDA_CHECK(cudaMalloc(&d_kart, sizeof(MkwKart)));
    CUDA_CHECK(cudaMalloc(&d_param, sizeof(MkwParam)));
    CUDA_CHECK(cudaMalloc(&d_pads, (size_t)N * sizeof(MkwPadIn)));
    CUDA_CHECK(cudaMalloc(&d_out_words, (size_t)(N + 1) * MKW_NF * sizeof(uint32_t)));

    CUDA_CHECK(cudaMemcpy(d_param, &h_param, sizeof(MkwParam), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pads, h_pads, (size_t)N * sizeof(MkwPadIn), cudaMemcpyHostToDevice));

    mkw_cuda_launch_parity(d_kart, dc->d_course, d_param, d_pads, intro_frames, N, d_out_words);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(gpu_words, d_out_words,
                          (size_t)(N + 1) * MKW_NF * sizeof(uint32_t),
                          cudaMemcpyDeviceToHost));

    uint64_t total_words = (uint64_t)(N + 1) * MKW_NF;
    uint64_t mismatched_words = 0;
    uint64_t mismatched_bits = 0;
    int first_f = -1, first_w = -1;
    uint32_t first_cpu = 0, first_gpu = 0;

    for (uint32_t f = 0; f <= N; f++) {
        for (int w = 0; w < MKW_NF; w++) {
            uint32_t cw = cpu_words[(size_t)f * MKW_NF + w];
            uint32_t gw = gpu_words[(size_t)f * MKW_NF + w];
            if (cw != gw) {
                mismatched_words++;
                uint32_t x = cw ^ gw;
                mismatched_bits += (uint64_t)__builtin_popcount(x);
                if (first_f < 0) {
                    first_f = (int)f;
                    first_w = w;
                    first_cpu = cw;
                    first_gpu = gw;
                }
            }
        }
    }

    printf("[parity] %-22s frames=%u words=%llu mismatched_words=%llu mismatched_bits=%llu",
           tape_name, N, (unsigned long long)total_words,
           (unsigned long long)mismatched_words,
           (unsigned long long)mismatched_bits);
    if (first_f >= 0) {
        printf(" FIRST_DIFF(f=%d,w=%d: cpu=0x%08x gpu=0x%08x)\n",
               first_f, first_w, first_cpu, first_gpu);
    } else {
        printf(" PASS (0 ULP exact)\n");
    }

    cudaFree(d_kart);
    cudaFree(d_param);
    cudaFree(d_pads);
    cudaFree(d_out_words);
    free(cpu_words);
    free(gpu_words);
    free(h_pads);
    free(t.frames);
    return (mismatched_bits == 0) ? 0 : 1;
}

static void run_batch_bench(const MkwCourse *h_course, const DeviceCourse *dc,
                            uint32_t batch_size, uint32_t num_steps, int block_size) {
    MkwParam h_param;
    if (mkw_load_param(&h_param, DISC_ROOT, 0, 0, 0) != 0) {
        fprintf(stderr, "mkw_load_param failed\n");
        exit(1);
    }
    (void)h_course;

    MkwKart *d_karts = NULL;
    MkwParam *d_param = NULL;
    CUDA_CHECK(cudaMalloc(&d_karts, (size_t)batch_size * sizeof(MkwKart)));
    CUDA_CHECK(cudaMalloc(&d_param, sizeof(MkwParam)));
    CUDA_CHECK(cudaMemcpy(d_param, &h_param, sizeof(MkwParam), cudaMemcpyHostToDevice));

    /* Warmup */
    mkw_cuda_launch_batch(d_karts, dc->d_course, d_param, batch_size, 10, block_size);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    CUDA_CHECK(cudaEventRecord(ev_start));
    mkw_cuda_launch_batch(d_karts, dc->d_course, d_param, batch_size, num_steps, block_size);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev_stop));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
    double sec = (double)ms / 1000.0;
    double total_steps = (double)batch_size * (double)num_steps;
    double mfps = (total_steps / sec) / 1e6;

    printf("[batch] B=%6u steps=%u block=%d time=%8.3f ms ms/step=%.4f steps/s=%.3e Mfps=%.3f\n",
           batch_size, num_steps, block_size, ms, (double)ms / (double)num_steps,
           total_steps / sec, mfps);

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    cudaFree(d_karts);
    cudaFree(d_param);
}

int main(int argc, char **argv) {
    uint32_t single_batch = 0;
    uint32_t single_steps = 600;
    int block_size = 128;
    bool skip_parity = false;
    bool skip_batch = false;
    bool sizes_only = false;
    bool parity_only = false;

    if (getenv("MKW_DISC_DIR") && *getenv("MKW_DISC_DIR")) DISC_ROOT = getenv("MKW_DISC_DIR");
    if (getenv("MKW_ORACLE_DIR") && *getenv("MKW_ORACLE_DIR")) ORACLE_DIR = getenv("MKW_ORACLE_DIR");

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            usage(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--disc") == 0 && i + 1 < argc) {
            DISC_ROOT = argv[++i];
        } else if (strcmp(argv[i], "--oracle") == 0 && i + 1 < argc) {
            ORACLE_DIR = argv[++i];
        } else if (strcmp(argv[i], "--parity") == 0) {
            parity_only = true;
        } else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc) {
            single_batch = (uint32_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) {
            single_steps = (uint32_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "--block") == 0 && i + 1 < argc) {
            block_size = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--skip-parity") == 0) {
            skip_parity = true;
        } else if (strcmp(argv[i], "--skip-batch") == 0) {
            skip_batch = true;
        } else if (strcmp(argv[i], "--sizes-only") == 0) {
            sizes_only = true;
        } else {
            fprintf(stderr, "error: unknown or incomplete option: %s\n", argv[i]);
            usage(argv[0]);
            return 1;
        }
    }
    if (parity_only && single_batch == 0) skip_batch = true;

    if (!is_dir(DISC_ROOT)) {
        fprintf(stderr, "error: disc directory not found: %s\n"
                        "  set MKW_DISC_DIR=<dir> or pass --disc <dir> (DATA/files from your own RMCE01 disc). See README.md.\n",
                DISC_ROOT);
        return 1;
    }
    if (!skip_parity && !sizes_only && !is_dir(ORACLE_DIR)) {
        fprintf(stderr, "error: oracle directory not found: %s\n"
                        "  set MKW_ORACLE_DIR=<dir> or pass --oracle <dir> (.mkbin oracle tapes). See README.md.\n",
                ORACLE_DIR);
        return 1;
    }

    MkwCourse h_course;
    if (mkw_load_course(&h_course, DISC_ROOT, "Race/Course/beginner_course.szs") != 0) {
        fprintf(stderr, "error: failed to load %s/Race/Course/beginner_course.szs\n", DISC_ROOT);
        return 1;
    }

    size_t pos_b = (size_t)h_course.kcl.num_pos * sizeof(MkwVec3);
    size_t nrm_b = (size_t)h_course.kcl.num_nrm * sizeof(MkwVec3);
    size_t pri_b = (size_t)(h_course.kcl.num_prisms + 1) * sizeof(MkwKclPrism);
    size_t oct_b = (size_t)h_course.kcl.octree_size;
    size_t kcl_tot = pos_b + nrm_b + pri_b + oct_b;

    printf("[sizes] sizeof(MkwKart)=%zu B, sizeof(MkwCourse)=%zu B, sizeof(MkwParam)=%zu B\n",
           sizeof(MkwKart), sizeof(MkwCourse), sizeof(MkwParam));
    printf("[sizes] KCL(LC): pos=%u (%zu B), nrm=%u (%zu B), prisms=%u (%zu B), octree=%u B, total=%zu B (%.2f KB)\n",
           h_course.kcl.num_pos, pos_b,
           h_course.kcl.num_nrm, nrm_b,
           h_course.kcl.num_prisms, pri_b,
           h_course.kcl.octree_size, kcl_tot, (double)kcl_tot / 1024.0);
    printf("[sizes] KMP(LC): ckpts=%u, jgpts=%u, gobjs=%u\n",
           h_course.num_ckpts, h_course.num_jgpts, h_course.num_gobjs);

    if (sizes_only) {
        mkw_free_course(&h_course);
        return 0;
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("[gpu] device=%s sm=%d.%d SMs=%d\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    CUDA_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, 32768));

    DeviceCourse dc = upload_course(&h_course);

    int rc = 0;
    if (!skip_parity) {
        rc |= run_parity_tape(&h_course, &dc, "t01_lc_straight");
        rc |= run_parity_tape(&h_course, &dc, "t06_kb_wr_superslide");
    }

    if (!skip_batch) {
        if (single_batch > 0) {
            run_batch_bench(&h_course, &dc, single_batch, single_steps, block_size);
        } else {
            const uint32_t batches[] = {1024, 4096, 16384, 32768, 65536, 131072};
            for (int i = 0; i < 6; i++) {
                run_batch_bench(&h_course, &dc, batches[i], single_steps, block_size);
            }
        }
    }

    free_device_course(&dc);
    mkw_free_course(&h_course);
    return rc;
}

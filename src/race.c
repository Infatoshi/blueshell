#include "mkw_sim.h"
#include <string.h>
#include <stdio.h>

extern MK_HD void mkw_kcl_set_time(uint32_t race_timer, uint32_t player_frame);

/* RaceManager + RaceManager::Player + CourseMap checkpoints + ItemDirector + KartSub tick order.
 * Reference: Kinoko game/system/RaceManager, CourseMap, map/MapdataCheckPoint,
 *            map/MapdataCheckPath, game/item/KartItem, game/kart/KartSub */

#define MKW_STAGE_INTRO     0u
#define MKW_STAGE_COUNTDOWN 1u
#define MKW_STAGE_RACE      2u
#define MKW_STAGE_FINISH    4u

#define MKW_ITEM_NONE       20
#define MKW_ITEM_TRIPLE_SHROOM 5

#define MKW_ITEM_FLG_HOLD     (1 << 0)
#define MKW_ITEM_FLG_ACTIVATE (1 << 1)
#define MKW_ITEM_FLG_LOCKOUT  (1 << 2)

#define MKW_SECTOR_INSIDE  0
#define MKW_SECTOR_OUTSIDE 1
#define MKW_SECTOR_BETWEEN 2

typedef struct { float x, z; } MkwVec2;

typedef struct { uint64_t base; int64_t dec; } RaceBaseDec64;

#ifdef __CUDACC__
static __device__ const RaceBaseDec64 s_race_rsqrte_tbl[32] = {
#else
static const RaceBaseDec64 s_race_rsqrte_tbl[32] = {
#endif
    {0x69fa000000000ULL, -0x15a0000000LL}, {0x5f2e000000000ULL, -0x13cc000000LL},
    {0x554a000000000ULL, -0x1234000000LL}, {0x4c30000000000ULL, -0x10d4000000LL},
    {0x43c8000000000ULL, -0x0f9c000000LL}, {0x3bfc000000000ULL, -0x0e88000000LL},
    {0x34b8000000000ULL, -0x0d94000000LL}, {0x2df0000000000ULL, -0x0cb8000000LL},
    {0x2794000000000ULL, -0x0bf0000000LL}, {0x219c000000000ULL, -0x0b40000000LL},
    {0x1bfc000000000ULL, -0x0aa0000000LL}, {0x16ae000000000ULL, -0x0a0c000000LL},
    {0x11a8000000000ULL, -0x0984000000LL}, {0x0ce6000000000ULL, -0x090c000000LL},
    {0x0862000000000ULL, -0x0898000000LL}, {0x0416000000000ULL, -0x082c000000LL},
    {0xffe8000000000ULL, -0x1e90000000LL}, {0xf0a4000000000ULL, -0x1c00000000LL},
    {0xe2a8000000000ULL, -0x19c0000000LL}, {0xd5c8000000000ULL, -0x17c8000000LL},
    {0xc9e4000000000ULL, -0x1610000000LL}, {0xbedc000000000ULL, -0x1490000000LL},
    {0xb498000000000ULL, -0x1330000000LL}, {0xab00000000000ULL, -0x11f8000000LL},
    {0xa204000000000ULL, -0x10e8000000LL}, {0x9994000000000ULL, -0x0fe8000000LL},
    {0x91a0000000000ULL, -0x0f08000000LL}, {0x8a1c000000000ULL, -0x0e38000000LL},
    {0x8304000000000ULL, -0x0d78000000LL}, {0x7c48000000000ULL, -0x0cc8000000LL},
    {0x75e4000000000ULL, -0x0c28000000LL}, {0x6fd0000000000ULL, -0x0b98000000LL},
};

static inline MK_HD float race_frsqrt_raw(float x) {
    uint64_t u;
    double val = (double)x;
    memcpy(&u, &val, 8);
    uint64_t mantissa = u & 0x000fffffffffffffULL;
    int64_t exponent = (int64_t)(u & 0x7ff0000000000000ULL);
    uint64_t sign = u & 0x8000000000000000ULL;
    double est;
    if (mantissa == 0 && exponent == 0) {
        uint64_t r = sign | 0x7ff0000000000000ULL;
        memcpy(&est, &r, 8);
    } else if ((uint64_t)exponent == 0x7ff0000000000000ULL) {
        if (mantissa == 0) {
            uint64_t r = sign ? 0x7ff8000000000000ULL : 0ULL;
            memcpy(&est, &r, 8);
        } else {
            est = val;
        }
    } else if (sign) {
        uint64_t r = 0x7ff8000000000000ULL;
        memcpy(&est, &r, 8);
    } else {
        uint32_t key = (uint32_t)(((uint64_t)exponent | mantissa) >> 37);
        uint64_t new_exp = ((uint64_t)((0xbfcLL << 52) - exponent) >> 1) & 0x7ff0000000000000ULL;
        const RaceBaseDec64 *entry = &s_race_rsqrte_tbl[0x1fU & (key >> 11)];
        uint64_t new_mantissa = (uint64_t)((int64_t)entry->base + entry->dec * (int64_t)(key & 0x7ffU));
        uint64_t r = new_exp | new_mantissa;
        memcpy(&est, &r, 8);
    }
    uint64_t v;
    memcpy(&v, &est, 8);
    v = (v & 0xFFFFFFFFF8000000ULL) + (v & 0x8000000ULL);
    double est25;
    memcpy(&est25, &v, 8);
    float tmp0 = (float)(est * est25);
    float tmp1 = (float)(est * (double)0.5f);
    float tmp2 = (float)((double)3.0f - (double)tmp0 * (double)x);
    return tmp1 * tmp2;
}

/* Matches Kinoko EGG::Vector3f::normalise2() using Gekko frsqrt directly. */
static inline MK_HD MkwVec3 v3_normalise2(MkwVec3 a) {
    float sq = mkw_v3_sqlen(a);
    if (sq > 1.1920928955078125e-7f) {
        return mkw_v3_scale(a, race_frsqrt_raw(sq));
    }
    return a;
}

static MK_HD MkwVec2 ckpt_dir(const MkwCkpt *ck) {
    MkwVec2 d = {ck->rz - ck->lz, ck->lx - ck->rx};
    float len = mkw_sqrtf(d.x * d.x + d.z * d.z);
    if (len != 0.0f) {
        float inv = 1.0f / len;
        d.x *= inv;
        d.z *= inv;
    }
    return d;
}

static MK_HD int ckpt_check_sector(const MkwCkpt *ck, const MkwCkpt *next_ck,
                                   MkwVec2 p0, MkwVec2 p1) {
    MkwVec2 p0diff = {next_ck->lx - ck->lx, next_ck->lz - ck->lz};
    MkwVec2 p1diff = {next_ck->rx - ck->rx, next_ck->rz - ck->rz};
    if (-p0diff.z * p0.x + p0diff.x * p0.z < 0.0f) return 0;
    if (p1diff.z * p1.x - p1diff.x * p1.z < 0.0f) return 0;
    return 1;
}

static MK_HD int ckpt_check_distance_ratio(const MkwCkpt *ck, const MkwCkpt *next_ck,
                                           MkwVec2 p0, MkwVec2 p1, float *out_ratio) {
    MkwVec2 dir = ckpt_dir(ck);
    MkwVec2 ndir = ckpt_dir(next_ck);
    float d1 = dir.x * p1.x + dir.z * p1.z;
    float d2 = -(ndir.x * p0.x + ndir.z * p0.z);
    float r = d1 / (d1 + d2);
    *out_ratio = r;
    return (r >= 0.0f && r <= 1.0f);
}

static MK_HD int ckpt_check_sector_and_ratio(const MkwCourse *c, uint16_t ck_idx,
                                             MkwVec3 pos, float *out_ratio) {
    const MkwCkpt *ck = &c->ckpts[ck_idx];
    MkwVec2 p1 = {pos.x - ck->rx, pos.z - ck->rz};
    int between_sides = 0;

    for (uint8_t i = 0; i < ck->n_next; i++) {
        uint8_t nidx = ck->next[i];
        if (nidx >= c->num_ckpts) continue;
        const MkwCkpt *next_ck = &c->ckpts[nidx];
        MkwVec2 p0 = {pos.x - next_ck->lx, pos.z - next_ck->lz};
        if (ckpt_check_sector(ck, next_ck, p0, p1)) {
            if (ckpt_check_distance_ratio(ck, next_ck, p0, p1, out_ratio)) {
                return MKW_SECTOR_INSIDE;
            }
            between_sides = 1;
        }
    }
    return between_sides ? MKW_SECTOR_BETWEEN : MKW_SECTOR_OUTSIDE;
}

typedef struct {
    int16_t depth;
    uint8_t ck_idx;
    uint8_t search_back_first;
    uint8_t player_is_forwards;
    uint8_t forward;
    uint8_t phase;
    uint8_t child_i;
} CkptSearchFrame;

static MK_HD int16_t find_recursive_sector(const MkwCourse *c, MkwVec3 pos, int16_t depth,
                                           int search_back_first, uint16_t ck_idx,
                                           float *distance_ratio, int player_is_forwards,
                                           uint8_t searched[128]) {
    CkptSearchFrame stack[64];
    int sp = 0;
    stack[sp++] = (CkptSearchFrame){
        .depth = depth,
        .ck_idx = (uint8_t)ck_idx,
        .search_back_first = (uint8_t)(search_back_first != 0),
        .player_is_forwards = (uint8_t)(player_is_forwards != 0),
        .forward = 0,
        .phase = 0,
        .child_i = 0,
    };

    while (sp > 0) {
        CkptSearchFrame *f = &stack[sp - 1];
        const MkwCkpt *ck = &c->ckpts[f->ck_idx];

        if (f->phase == 0) {
            if (f->depth >= 0 && f->depth > 6) {
                sp--;
                continue;
            }

            int occupancy = MKW_SECTOR_OUTSIDE;
            if (!searched[f->ck_idx]) {
                occupancy = ckpt_check_sector_and_ratio(c, f->ck_idx, pos, distance_ratio);
                searched[f->ck_idx] = 1;
            }

            if (occupancy == MKW_SECTOR_INSIDE) {
                return (int16_t)f->ck_idx;
            }

            if (!f->search_back_first) {
                if (f->player_is_forwards && occupancy == MKW_SECTOR_BETWEEN && *distance_ratio < 0.0f) {
                    *distance_ratio = 0.0f;
                    return (int16_t)f->ck_idx;
                }
                if (ck->type >= 0) {
                    sp--;
                    continue;
                }
                f->forward = (uint8_t)(occupancy == MKW_SECTOR_BETWEEN && *distance_ratio > 0.0f);
            } else {
                if (f->player_is_forwards && occupancy == MKW_SECTOR_BETWEEN && *distance_ratio > 1.0f) {
                    *distance_ratio = 1.0f;
                    return (int16_t)f->ck_idx;
                }
                if (ck->type >= 0) {
                    sp--;
                    continue;
                }
                f->forward = (uint8_t)(occupancy == MKW_SECTOR_BETWEEN && *distance_ratio < 0.0f);
            }
            f->phase = 1;
            f->child_i = 0;
        }

        int16_t d = (f->depth >= 0) ? (int16_t)(f->depth + 1) : -1;

        if (f->phase == 1) {
            int pushed = 0;
            if (!f->search_back_first) {
                while (f->child_i < ck->n_next) {
                    uint8_t nidx = ck->next[f->child_i++];
                    if (nidx >= c->num_ckpts) continue;
                    if (sp < 64) {
                        stack[sp++] = (CkptSearchFrame){
                            .depth = d,
                            .ck_idx = nidx,
                            .search_back_first = 0,
                            .player_is_forwards = f->forward,
                            .forward = 0,
                            .phase = 0,
                            .child_i = 0,
                        };
                        pushed = 1;
                    }
                    break;
                }
            } else {
                while (f->child_i < ck->n_prev) {
                    uint8_t pidx = ck->prev[f->child_i++];
                    if (pidx >= c->num_ckpts) continue;
                    if (sp < 64) {
                        stack[sp++] = (CkptSearchFrame){
                            .depth = d,
                            .ck_idx = pidx,
                            .search_back_first = 1,
                            .player_is_forwards = f->forward,
                            .forward = 0,
                            .phase = 0,
                            .child_i = 0,
                        };
                        pushed = 1;
                    }
                    break;
                }
            }
            if (pushed) continue;
            f->phase = 2;
            f->child_i = 0;
        }

        /* phase == 2: use_cache = 1 */
        {
            int pushed = 0;
            if (!f->search_back_first) {
                while (f->child_i < ck->n_prev) {
                    uint8_t pidx = ck->prev[f->child_i++];
                    if (pidx >= c->num_ckpts || searched[pidx]) continue;
                    if (sp < 64) {
                        stack[sp++] = (CkptSearchFrame){
                            .depth = d,
                            .ck_idx = pidx,
                            .search_back_first = 1,
                            .player_is_forwards = f->forward,
                            .forward = 0,
                            .phase = 0,
                            .child_i = 0,
                        };
                        pushed = 1;
                    }
                    break;
                }
            } else {
                while (f->child_i < ck->n_next) {
                    uint8_t nidx = ck->next[f->child_i++];
                    if (nidx >= c->num_ckpts || searched[nidx]) continue;
                    if (sp < 64) {
                        stack[sp++] = (CkptSearchFrame){
                            .depth = d,
                            .ck_idx = nidx,
                            .search_back_first = 0,
                            .player_is_forwards = f->forward,
                            .forward = 0,
                            .phase = 0,
                            .child_i = 0,
                        };
                        pushed = 1;
                    }
                    break;
                }
            }
            if (pushed) continue;
            sp--;
        }
    }
    return -1;
}

static MK_HD int16_t search_next_ckpt(const MkwCourse *c, MkwVec3 pos, int16_t depth,
                                      const MkwCkpt *ck, float *completion,
                                      int player_is_forwards, int use_cache,
                                      uint8_t searched[128]) {
    int16_t d = (depth >= 0) ? (int16_t)(depth + 1) : -1;
    for (uint8_t i = 0; i < ck->n_next; i++) {
        uint8_t nidx = ck->next[i];
        if (nidx >= c->num_ckpts) continue;
        if (!use_cache || !searched[nidx]) {
            int16_t id = find_recursive_sector(c, pos, d, 0, nidx, completion,
                                               player_is_forwards, searched);
            if (id != -1) return id;
        }
    }
    return -1;
}

static MK_HD int16_t search_prev_ckpt(const MkwCourse *c, MkwVec3 pos, int16_t depth,
                                      const MkwCkpt *ck, float *completion,
                                      int player_is_forwards, int use_cache,
                                      uint8_t searched[128]) {
    int16_t d = (depth >= 0) ? (int16_t)(depth + 1) : -1;
    for (uint8_t i = 0; i < ck->n_prev; i++) {
        uint8_t pidx = ck->prev[i];
        if (pidx >= c->num_ckpts) continue;
        if (!use_cache || !searched[pidx]) {
            int16_t id = find_recursive_sector(c, pos, d, 1, pidx, completion,
                                               player_is_forwards, searched);
            if (id != -1) return id;
        }
    }
    return -1;
}

static MK_HD int16_t find_sector_between_sides(const MkwCourse *c, MkwVec3 pos, uint16_t ck_idx,
                                               float *distance_ratio, uint8_t searched[128]) {
    const MkwCkpt *ck = &c->ckpts[ck_idx];
    int16_t id = -1;

    if (*distance_ratio > 0.5f) {
        id = search_next_ckpt(c, pos, 0, ck, distance_ratio, 0, 0, searched);
        if (id != -1) return id;

        for (uint8_t i = 0; i < ck->n_next; i++) {
            uint8_t nidx = ck->next[i];
            if (nidx >= c->num_ckpts) continue;
            const MkwCkpt *next_ck = &c->ckpts[nidx];
            for (uint8_t j = 0; j < next_ck->n_prev; j++) {
                uint8_t pidx = next_ck->prev[j];
                if (pidx == ck_idx || pidx >= c->num_ckpts) continue;
                id = find_recursive_sector(c, pos, 1, 1, pidx, distance_ratio, 0, searched);
                if (id != -1) return id;
            }
        }
        for (uint8_t i = 0; i < ck->n_prev; i++) {
            uint8_t pidx = ck->prev[i];
            if (pidx >= c->num_ckpts) continue;
            const MkwCkpt *prev_ck = &c->ckpts[pidx];
            for (uint8_t j = 0; j < prev_ck->n_next; j++) {
                uint8_t nidx = prev_ck->next[j];
                if (nidx == ck_idx || nidx >= c->num_ckpts) continue;
                id = find_recursive_sector(c, pos, 1, 0, nidx, distance_ratio, 0, searched);
                if (id != -1) return id;
            }
        }
        return search_prev_ckpt(c, pos, 0, ck, distance_ratio, 0, 0, searched);
    } else {
        id = search_prev_ckpt(c, pos, 0, ck, distance_ratio, 0, 0, searched);
        if (id != -1) return id;

        for (uint8_t i = 0; i < ck->n_prev; i++) {
            uint8_t pidx = ck->prev[i];
            if (pidx >= c->num_ckpts) continue;
            const MkwCkpt *prev_ck = &c->ckpts[pidx];
            for (uint8_t j = 0; j < prev_ck->n_next; j++) {
                uint8_t nidx = prev_ck->next[j];
                if (nidx == ck_idx || nidx >= c->num_ckpts) continue;
                id = find_recursive_sector(c, pos, 1, 0, nidx, distance_ratio, 0, searched);
                if (id != -1) return id;
            }
        }
        for (uint8_t i = 0; i < ck->n_next; i++) {
            uint8_t nidx = ck->next[i];
            if (nidx >= c->num_ckpts) continue;
            const MkwCkpt *next_ck = &c->ckpts[nidx];
            for (uint8_t j = 0; j < next_ck->n_prev; j++) {
                uint8_t pidx = next_ck->prev[j];
                if (pidx == ck_idx || pidx >= c->num_ckpts) continue;
                id = find_recursive_sector(c, pos, 1, 1, pidx, distance_ratio, 0, searched);
                if (id != -1) return id;
            }
        }
        return search_next_ckpt(c, pos, 0, ck, distance_ratio, 0, 0, searched);
    }
}

static MK_HD int16_t find_sector_outside(const MkwCourse *c, MkwVec3 pos, uint16_t ck_idx,
                                         float *distance_ratio, uint8_t searched[128]) {
    const MkwCkpt *ck = &c->ckpts[ck_idx];
    int16_t id = -1;

    for (uint8_t i = 0; i < ck->n_next; i++) {
        uint8_t nidx = ck->next[i];
        if (nidx >= c->num_ckpts) continue;
        const MkwCkpt *next_ck = &c->ckpts[nidx];
        for (uint8_t j = 0; j < next_ck->n_prev; j++) {
            uint8_t pidx = next_ck->prev[j];
            if (pidx == ck_idx || pidx >= c->num_ckpts) continue;
            id = find_recursive_sector(c, pos, 1, 1, pidx, distance_ratio, 0, searched);
            if (id != -1) return id;
        }
    }
    for (uint8_t i = 0; i < ck->n_prev; i++) {
        uint8_t pidx = ck->prev[i];
        if (pidx >= c->num_ckpts) continue;
        const MkwCkpt *prev_ck = &c->ckpts[pidx];
        for (uint8_t j = 0; j < prev_ck->n_next; j++) {
            uint8_t nidx = prev_ck->next[j];
            if (nidx == ck_idx || nidx >= c->num_ckpts) continue;
            id = find_recursive_sector(c, pos, 1, 0, nidx, distance_ratio, 0, searched);
            if (id != -1) return id;
        }
    }
    for (uint8_t i = 0; i < ck->n_next; i++) {
        uint8_t nidx = ck->next[i];
        if (nidx >= c->num_ckpts) continue;
        id = find_recursive_sector(c, pos, 1, 0, nidx, distance_ratio, 0, searched);
        if (id != -1) return id;
    }
    for (uint8_t i = 0; i < ck->n_prev; i++) {
        uint8_t pidx = ck->prev[i];
        if (pidx >= c->num_ckpts) continue;
        id = find_recursive_sector(c, pos, 1, 1, pidx, distance_ratio, 0, searched);
        if (id != -1) return id;
    }
    return -1;
}

static MK_HD int16_t find_sector_regional(const MkwCourse *c, MkwVec3 pos, uint16_t ck_idx,
                                          float *distance_ratio, uint8_t searched[128]) {
    const MkwCkpt *ck = &c->ckpts[ck_idx];
    for (uint8_t i = 0; i < ck->n_next; i++) {
        uint8_t nidx = ck->next[i];
        if (nidx >= c->num_ckpts) continue;
        int16_t id = find_recursive_sector(c, pos, -1, 0, nidx, distance_ratio, 0, searched);
        if (id != -1) return id;
    }
    for (uint8_t i = 0; i < ck->n_prev; i++) {
        uint8_t pidx = ck->prev[i];
        if (pidx >= c->num_ckpts) continue;
        int16_t id = find_recursive_sector(c, pos, -1, 1, pidx, distance_ratio, 0, searched);
        if (id != -1) return id;
    }
    return -1;
}

static MK_HD int16_t coursemap_find_sector(const MkwCourse *c, MkwVec3 pos,
                                           uint16_t ck_idx, float *distance_ratio) {
    if (c->num_ckpts == 0 || ck_idx >= c->num_ckpts) return -1;
    uint8_t searched[128];
    memset(searched, 0, c->num_ckpts);

    int occupancy = ckpt_check_sector_and_ratio(c, ck_idx, pos, distance_ratio);
    searched[ck_idx] = 1;

    int16_t id = -1;
    if (occupancy == MKW_SECTOR_INSIDE) {
        id = (int16_t)ck_idx;
    } else if (occupancy == MKW_SECTOR_BETWEEN) {
        id = find_sector_between_sides(c, pos, ck_idx, distance_ratio, searched);
    } else {
        id = find_sector_outside(c, pos, ck_idx, distance_ratio, searched);
    }
    return (id > -1) ? id : find_sector_regional(c, pos, ck_idx, distance_ratio, searched);
}

/* Reconstruct checkpath group info for a checkpoint from c->ckpts[] */
static MK_HD void get_checkpath_info(const MkwCourse *c, uint16_t ck_idx,
                                      uint16_t *out_start, uint16_t *out_size,
                                      int *out_depth, float *out_lap_prop) {
    uint16_t g_start[64];
    uint16_t g_end[64];
    int8_t   g_depth[64];
    uint16_t n_grp = 0;

    uint16_t i = 0;
    while (i < c->num_ckpts && n_grp < 64) {
        uint16_t s = i;
        while ((uint32_t)i + 1u < c->num_ckpts) {
            if (c->ckpts[i].n_next != 1 || c->ckpts[i].next[0] != (uint8_t)(i + 1)) break;
            if (c->ckpts[i + 1].n_prev != 1 || c->ckpts[i + 1].prev[0] != (uint8_t)i) break;
            i++;
        }
        g_start[n_grp] = s;
        g_end[n_grp] = i;
        g_depth[n_grp] = -1;
        n_grp++;
        i++;
    }

    /* BFS/DFS depth from group 0 */
    uint16_t stack[64];
    int sp = 0;
    if (n_grp > 0) {
        g_depth[0] = 0;
        stack[sp++] = 0;
    }
    while (sp > 0) {
        uint16_t g = stack[--sp];
        const MkwCkpt *last_ck = &c->ckpts[g_end[g]];
        for (uint8_t k = 0; k < last_ck->n_next; k++) {
            uint8_t nck = last_ck->next[k];
            for (uint16_t ng = 0; ng < n_grp; ng++) {
                if (nck >= g_start[ng] && nck <= g_end[ng]) {
                    if (g_depth[ng] == -1) {
                        g_depth[ng] = (int8_t)(g_depth[g] + 1);
                        if (sp < 64) stack[sp++] = ng;
                    }
                    break;
                }
            }
        }
    }

    int8_t max_depth = 0;
    uint16_t found_g = 0;
    for (uint16_t g = 0; g < n_grp; g++) {
        if (g_depth[g] > max_depth) max_depth = g_depth[g];
        if (ck_idx >= g_start[g] && ck_idx <= g_end[g]) found_g = g;
    }

    *out_start = g_start[found_g];
    *out_size = (uint16_t)(g_end[found_g] - g_start[found_g] + 1);
    *out_depth = (g_depth[found_g] >= 0) ? g_depth[found_g] : 0;
    *out_lap_prop = 1.0f / ((float)max_depth + 1.0f);
}

static MK_HD int are_checkpoints_subsequent(const MkwCkpt *ck, uint16_t next_id) {
    for (uint8_t i = 0; i < ck->n_next; i++) {
        if (ck->next[i] == next_id) return 1;
    }
    return 0;
}

static MK_HD void race_player_calc(MkwKart *k, const MkwCourse *c) {
    if (c->num_ckpts == 0 || mkw_bit_on(&k->st, MK_ST_BEFORE_RESPAWN)) {
        return;
    }

    float distance_ratio = 0.0f;
    int16_t ckpt_id = coursemap_find_sector(c, k->dyn.pos, k->race.checkpoint_id, &distance_ratio);
    if (ckpt_id == -1) {
        return;
    }

    float ck_factor = k->race.extra_f[0];
    float ck_start_lap = k->race.extra_f[1];

    if (ck_factor < 0.0f || k->race.checkpoint_id != (uint16_t)ckpt_id) {
        uint16_t old_id = k->race.checkpoint_id;
        k->race.checkpoint_id = (uint16_t)ckpt_id;

        uint16_t g_start = 0, g_size = 1;
        int g_depth = 0;
        float lap_prop = 1.0f;
        get_checkpath_info(c, (uint16_t)ckpt_id, &g_start, &g_size, &g_depth, &lap_prop);

        ck_factor = (1.0f / (float)g_size) * lap_prop;
        ck_start_lap = (float)g_depth * lap_prop +
                       (ck_factor * (float)((uint16_t)ckpt_id - g_start));
        k->race.extra_f[0] = ck_factor;
        k->race.extra_f[1] = ck_start_lap;

        float new_lap_comp = ck_start_lap + distance_ratio * ck_factor;
        float delta_lap_comp = k->race.lap_completion - new_lap_comp;

        const MkwCkpt *new_ck = &c->ckpts[ckpt_id];
        const MkwCkpt *old_ck = &c->ckpts[old_id];

        if (new_ck->respawn >= 0) {
            k->race.respawn_id = (uint8_t)new_ck->respawn;
        }

        int8_t last_kcp = (int8_t)k->race.extra_i[2];
        if (new_ck->type != -1) {
            k->race.current_kcp = new_ck->type;
            if (new_ck->type > k->race.max_kcp) {
                k->race.max_kcp = new_ck->type;
            } else if (k->race.max_kcp == last_kcp) {
                if ((new_ck->type == 0 && are_checkpoints_subsequent(old_ck, (uint16_t)ckpt_id)) ||
                    delta_lap_comp > 0.95f) {
                    k->race.max_kcp = 0;
                    if (++k->race.current_lap > k->race.max_lap) {
                        uint8_t laps = c->lap_count > 0 ? c->lap_count : 3;
                        if (k->race.max_lap >= (int8_t)laps) {
                            k->race.stage = MKW_STAGE_FINISH;
                            k->race.rmp_flags |= 2u;
                        } else {
                            k->race.max_lap = (int8_t)k->race.current_lap;
                        }
                    }
                }
            }
        }

        if ((old_ck->type == 0 && are_checkpoints_subsequent(new_ck, old_id)) ||
            delta_lap_comp < -0.95f) {
            k->race.max_kcp = last_kcp;
            k->race.current_lap--;
        }

        k->race.lap_completion = new_lap_comp;
    }

    float rc = (float)k->race.current_lap + (ck_start_lap + ck_factor * distance_ratio);
    float rc_cap = (float)k->race.current_lap + 0.99999f;
    if (rc > rc_cap) rc = rc_cap;
    k->race.race_completion = rc;
    if (rc > k->race.race_completion_max) {
        k->race.race_completion_max = rc;
    }

    /* Wrong-way flag (bit 2 of rmp_flags) */
    MkwVec3 fwd = k->phys.z_axis;
    if (fwd.x != 0.0f && fwd.z != 0.0f) {
        float flen = mkw_sqrtf(fwd.x * fwd.x + fwd.z * fwd.z);
        if (flen != 0.0f) {
            float fx = fwd.x / flen;
            float fz = fwd.z / flen;
            MkwVec2 cdir = ckpt_dir(&c->ckpts[k->race.checkpoint_id]);
            if (cdir.x * fx + cdir.z * fz <= -0.5f) {
                k->race.rmp_flags |= 4u;
            } else {
                k->race.rmp_flags &= ~4u;
            }
        }
    }
}

static MK_HD void item_director_calc(MkwKart *k, MkwPadIn pad) {
    int flags = k->race.extra_i[1];
    int prev_btn = (flags & MKW_ITEM_FLG_HOLD) != 0;
    flags &= ~(MKW_ITEM_FLG_HOLD | MKW_ITEM_FLG_ACTIVATE);

    if (pad.button & 0x0040u) {
        flags |= MKW_ITEM_FLG_HOLD;
        if (!prev_btn) {
            flags |= MKW_ITEM_FLG_ACTIVATE;
        }
    }

    if (flags & MKW_ITEM_FLG_LOCKOUT) {
        if (!mkw_bit_on(&k->st, MK_ST_BEFORE_RESPAWN) &&
            !mkw_bit_on(&k->st, MK_ST_IN_ACTION) &&
            !mkw_bit_on(&k->st, MK_ST_TRIGGER_RESPAWN) &&
            !mkw_bit_on(&k->st, MK_ST_CANNON_START) &&
            !mkw_bit_on(&k->st, MK_ST_IN_CANNON)) {
            flags &= ~MKW_ITEM_FLG_LOCKOUT;
        }
    } else {
        if (mkw_bit_on(&k->st, MK_ST_IN_RESPAWN) ||
            mkw_bit_on(&k->st, MK_ST_IN_ACTION) ||
            mkw_bit_on(&k->st, MK_ST_TRIGGER_RESPAWN) ||
            mkw_bit_on(&k->st, MK_ST_CANNON_START) ||
            mkw_bit_on(&k->st, MK_ST_IN_CANNON)) {
            flags |= MKW_ITEM_FLG_LOCKOUT;
        } else if ((flags & MKW_ITEM_FLG_ACTIVATE) &&
                   k->race.stage >= MKW_STAGE_RACE &&
                   !mkw_bit_on(&k->st, MK_ST_IN_ACTION) &&
                   !mkw_bit_on(&k->st, MK_ST_BURNOUT) &&
                   k->race.item_id != MKW_ITEM_NONE) {
            if (!mkw_bit_on(&k->st, MK_ST_BEFORE_RESPAWN) &&
                !mkw_bit_on(&k->st, MK_ST_IN_ACTION)) {
                if (!k->move.boost_active[1] || k->move.boost_mush_timer < 90) {
                    k->move.boost_mush_timer = 90;
                    k->move.boost_active[1] = 1;
                    k->move.boost_types |= 0x0004u;
                    mkw_bit_set(&k->st, MK_ST_BOOST);
                }
                k->move.extra_i[4] = 90;
                mkw_bit_set(&k->st, MK_ST_MUSHROOM_BOOST);
                if (k->move.offroad_invinc < 90) {
                    k->move.offroad_invinc = 90;
                }
                mkw_bit_set(&k->st, MK_ST_BOOST_OFFROAD_INVINC);
            }
            k->race.item_count--;
            if (k->race.item_count <= 0) {
                k->race.item_count = 0;
                k->race.item_id = MKW_ITEM_NONE;
            }
        }
    }

    k->race.extra_i[1] = flags;
}

static MK_HD MkwVec3 find_kart_start_point(const MkwCourse *c) {
    /* MapdataStartPoint::findKartStartPoint (placement=0, playerCount=1) */
    const float DEG2RAD = 3.1415927f / 180.0f;
    MkwQuat rotation = mkw_q_from_rpy_deg(c->ktpt_rot_deg);
    MkwVec3 z_axis = mkw_q_rotate(rotation, (MkwVec3){0.0f, 0.0f, -1.0f});
    MkwVec3 x_axis = mkw_q_rotate(rotation, (MkwVec3){-1.0f, 0.0f, 0.0f});

    int translation_dir = (c->pole_pos == 1) ? -1 : 1;
    float start_tmp_angle = (c->narrow_start == 1) ? 25.0f : 30.0f;
    float start_tmp0 = 800.0f;

    float cos_v = mkw_cosf(start_tmp_angle * DEG2RAD);
    float sin_v = mkw_sinf(start_tmp_angle * DEG2RAD) * (float)translation_dir;

    /* X_TRANSLATION_TABLE[0][0] = 0, Z_TRANSLATION_TABLE[0][0] = 0 */
    float x_scalar = sin_v * (start_tmp0 * 10.0f / 10.0f) / cos_v;
    MkwVec3 x_tmp = mkw_v3_scale(z_axis, -x_scalar);
    MkwVec3 tmp1 = mkw_v3_scale(x_axis, start_tmp0);
    MkwVec3 tmp2 = mkw_v3_sub(x_tmp, tmp1);
    MkwVec3 tmp_pos = mkw_v3_add(tmp2, c->ktpt_pos);

    MkwVec3 v_cos = mkw_v3_scale(x_axis, cos_v);
    MkwVec3 v_sin = mkw_v3_scale(z_axis, sin_v);
    MkwVec3 v_res = mkw_v3_add(v_cos, v_sin);
    float tmp_scalar = start_tmp0 * 10.0f / (cos_v * 10.0f);
    MkwVec3 tmp_res = mkw_v3_scale(v_res, tmp_scalar);

    return mkw_v3_add(tmp_pos, tmp_res);
}

MK_HD void mkw_init_kart(MkwKart *k, const MkwCourse *c, const MkwParam *p) {
    memset(k, 0, sizeof(*k));
    k->param = *p;
    mkw_dyn_init(k);
    mkw_susp_init(k);
    mkw_collide_init(k);
    mkw_state_init(k);
    mkw_move_init(k);
    k->pull_path.area_id = -1;
    k->pull_path.road_speed_decay = 1.0f;
    k->pull_path.distance = -1.0f;
    k->pull_path.current_idx = -1;
    k->pull_path.incoming_idx = -1;
    k->pull_path.rail_id = -1;

    /* KartObject::prepare() -> RaceManager::findKartStartPoint + KartMove::setInitialPhysicsValues */
    MkwVec3 pos = find_kart_start_point(c);
    MkwQuat rot = mkw_q_from_rpy_deg(c->ktpt_rot_deg);
    MkwVec3 inf_pos = {1e30f, 1e30f, 1e30f};
    MkwVec3 push = {0.0f, 0.0f, 0.0f};
    MkwColInfo col_info;
    memset(&col_info, 0, sizeof(col_info));
    mkw_kcl_check_sphere_full_push(&c->kcl, pos, inf_pos, 100.0f, 0xFFFFFFFFu, &push, &col_info);
    if (col_info.hit_floor) {
        pos = mkw_v3_add(mkw_v3_add(pos, col_info.tangent_off), mkw_v3_scale(col_info.floor_nrm, -100.0f));
        pos = mkw_v3_add(pos, mkw_v3_scale(col_info.floor_nrm, k->param.bsp.initial_y_pos));
    } else {
        pos.y += k->param.bsp.initial_y_pos;
    }

    k->dyn.pos = pos;
    k->dyn.main_rot = rot;
    k->dyn.full_rot = rot;
    mkw_phys_update_pose(k);
    mkw_collide_set_hitbox_last_pos(k);
    k->phys.pos = k->dyn.pos;
    k->phys.vel = k->dyn.vel;
    k->move.dir = k->phys.z_axis;
    k->move.vel1_dir = k->phys.z_axis;
    k->move.landing_dir = k->phys.z_axis;
    k->move.up = k->phys.y_axis;
    k->move.smoothed_up = (MkwVec3){0.0f, 1.0f, 0.0f};
    k->dyn.top = k->move.up;

    /* RaceManager::RaceManager() + RaceManager::Player::Player() + RaceManager::Player::init() */
    k->race.stage = MKW_STAGE_INTRO;
    k->race.race_timer = 0;
    k->race.player_frame = 0;
    k->race.position = 1;
    k->race.rmp_flags = 1;
    k->race.current_lap = 0;
    k->race.max_lap = 1;
    k->race.lap_completion = 0.999999f;
    k->race.extra_f[0] = -1.0f; /* checkpoint_factor */
    k->race.extra_f[1] = 0.0f;  /* checkpoint_start_lap_completion */
    k->race.extra_i[0] = 0;     /* intro_timer */
    k->race.extra_i[1] = 0;     /* item_flags */

    int8_t last_kcp = -1;
    for (uint32_t i = 0; i < c->num_ckpts; i++) {
        if (c->ckpts[i].type > last_kcp) {
            last_kcp = c->ckpts[i].type;
        }
    }
    k->race.extra_i[2] = last_kcp;
    k->race.max_kcp = last_kcp;
    k->race.current_kcp = last_kcp;

    if (c->num_ckpts > 0) {
        float dummy_ratio = 0.0f;
        int16_t ckpt_id = coursemap_find_sector(c, k->dyn.pos, 0, &dummy_ratio);
        k->race.checkpoint_id = (ckpt_id > 0) ? (uint16_t)ckpt_id : 0u;
        int8_t jid = c->ckpts[k->race.checkpoint_id].respawn;
        k->race.respawn_id = (jid >= 0) ? (uint8_t)jid : 0u;
    }

    /* ItemDirector::init() */
    k->race.item_id = MKW_ITEM_TRIPLE_SHROOM;
    k->race.item_count = 3;

    /* Rail-following ObjectCollidable init (PenguinS=0xd7, PenguinM=0xd8, DossunSyuukai=0xdb) */
    k->race.num_rail_objs = 0;
    for (uint32_t i = 0; i < c->num_gobjs && k->race.num_rail_objs < 24u; i++) {
        const MkwGobj *g = &c->gobjs[i];
        if ((g->presence_flag & 1u) == 0 || g->route_id < 0) continue;
        if ((uint32_t)g->route_id >= c->num_poti_routes) continue;
        bool is_rail_obj = (g->id == 0x0d7u || g->id == 0x0d8u ||
                            (g->id == 0x0dbu && g->settings[1] == 1u));
        if (!is_rail_obj) continue;
        const MkwPotiRoute *rt = &c->poti_routes[g->route_id];
        if (rt->count < 2) continue;
        const MkwPotiPoint *pts = &c->poti_points[rt->start];
        MkwRailObjState *ro = &k->race.rail_objs[k->race.num_rail_objs++];
        ro->gobj_idx = (uint16_t)i;
        ro->curr_idx = 0;
        ro->next_idx = 1;
        ro->forward = 1;
        ro->active = 1;
        ro->seg_t = 0.0f;
        ro->pos = pts[0].pos;
        ro->curr_vel = mkw_v3_sub(pts[1].pos, pts[0].pos);
        ro->vel_len = mkw_v3_len(ro->curr_vel);
        ro->curr_speed = (float)g->settings[0];
        ro->seg_vel = (ro->vel_len > 1.1920929e-7f) ? (ro->curr_speed / ro->vel_len) : 0.0f;
    }

    /* ObjectBasabasa (0xcd) spawner + bat pool init */
    k->race.rng_x = 0x74A1B095ULL;
    k->race.num_basa_spawners = 0;
    k->race.num_basa_bats = 0;
    for (uint32_t i = 0; i < c->num_gobjs && k->race.num_basa_spawners < 8u; i++) {
        const MkwGobj *g = &c->gobjs[i];
        if (g->id != 0x0cdu || (g->presence_flag & 1u) == 0 || g->route_id < 0) continue;
        if ((uint32_t)g->route_id >= c->num_poti_routes) continue;
        const MkwPotiRoute *rt = &c->poti_routes[g->route_id];
        if (rt->count < 2) continue;
        const MkwPotiPoint *pts = &c->poti_points[rt->start];
        float rail_len = 0.0f;
        if (rt->settings[0] == 1u && rt->count >= 3u) {
            uint32_t tc = (rt->settings[1] == 1u) ? (uint32_t)rt->count - 1u : (uint32_t)rt->count;
            for (uint32_t p = 0; p < tc; p++) {
                rail_len += c->spline_trans[rt->start + p].length;
            }
        } else {
            for (uint16_t p = 0; p + 1 < rt->count; p++) {
                rail_len += mkw_v3_len(mkw_v3_sub(pts[p + 1].pos, pts[p].pos));
            }
        }
        float spd = (float)g->settings[0];
        uint32_t init_t = (uint32_t)g->settings[1];
        uint32_t per_grp = (uint32_t)g->settings[2];
        if (spd <= 0.0f || init_t == 0u || per_grp == 0u) continue;
        uint32_t grp_cnt = (uint32_t)(rail_len / spd / (float)init_t) + 1u;
        uint32_t n_bats = grp_cnt * per_grp;
        if ((uint32_t)k->race.num_basa_bats + n_bats > 32u) {
            n_bats = 32u - (uint32_t)k->race.num_basa_bats;
        }
        if (n_bats == 0u) continue;
        uint8_t sidx = k->race.num_basa_spawners++;
        MkwBasaSpawner *sp = &k->race.basa_spawners[sidx];
        sp->gobj_idx = (uint16_t)i;
        sp->cycle_timer = (uint16_t)init_t;
        sp->bat_spacing = (uint16_t)((uint32_t)((float)g->settings[5] / spd / (float)per_grp));
        sp->bats_active = 0;
        sp->num_bats = (uint8_t)n_bats;
        sp->bat_start = k->race.num_basa_bats;
        for (uint32_t b = 0; b < n_bats; b++) {
            MkwBasaBat *bat = &k->race.basa_bats[k->race.num_basa_bats++];
            memset(bat, 0, sizeof(*bat));
            bat->spawner_idx = sidx;
            k->race.rng_x = 0x690379B2B2E3D431ULL * k->race.rng_x + 0x508EBDU;
            k->race.rng_x = 0x690379B2B2E3D431ULL * k->race.rng_x + 0x508EBDU;
            bat->off_y = c->basa_init_y_range * ((1.0f / 4294967296.0f) * (float)(uint32_t)(k->race.rng_x >> 32));
            k->race.rng_x = 0x690379B2B2E3D431ULL * k->race.rng_x + 0x508EBDU;
            bat->off_x = c->basa_init_x_range * ((1.0f / 4294967296.0f) * (float)(uint32_t)(k->race.rng_x >> 32)) -
                         c->basa_init_x_range * 0.5f;
        }
    }

    /* ObjectWoodboxW (0xd3) spawner + WoodboxWSub rail box pool init */
    k->race.num_woodbox_spawners = 0;
    k->race.num_woodbox_boxes = 0;
    for (uint32_t i = 0; i < c->num_gobjs && k->race.num_woodbox_spawners < 4u; i++) {
        const MkwGobj *g = &c->gobjs[i];
        if (g->id != 0x0d3u || (g->presence_flag & 1u) == 0 || g->route_id < 0) continue;
        if ((uint32_t)g->route_id >= c->num_poti_routes) continue;
        const MkwPotiRoute *rt = &c->poti_routes[g->route_id];
        if (rt->count < 2) continue;
        uint32_t n_boxes = (g->settings[6] == 0u) ? 5u : (uint32_t)g->settings[6];
        if ((uint32_t)k->race.num_woodbox_boxes + n_boxes > 16u) {
            n_boxes = 16u - (uint32_t)k->race.num_woodbox_boxes;
        }
        if (n_boxes == 0u) continue;
        uint8_t sidx = k->race.num_woodbox_spawners++;
        MkwWoodboxWSpawner *sp = &k->race.woodbox_spawners[sidx];
        sp->gobj_idx = (uint16_t)i;
        sp->spawn_interval = g->settings[5];
        sp->spawn_timer = (int16_t)((g->settings[4] == 0u) ? g->settings[5] : g->settings[4]);
        sp->box_count = (uint8_t)n_boxes;
        sp->box_start = k->race.num_woodbox_boxes;
        sp->next_box = 0;
        for (uint32_t b = 0; b < n_boxes; b++) {
            MkwWoodboxWBox *wb = &k->race.woodbox_boxes[k->race.num_woodbox_boxes++];
            memset(wb, 0, sizeof(*wb));
            wb->spawner_idx = sidx;
        }
    }
}

/* ---- Clean-room GJK object collision (Kinoko ObjectCollisionBase / ObjectCollisionKart) ---- */

typedef struct {
    int      kind; /* 0 = convex hull, 1 = sphere, 2 = cylinder */
    float    radius;
    MkwVec3  pts[8];
    uint32_t n_pts;
    MkwVec3  top;
    MkwVec3  bottom;
} GJKShape;

typedef struct {
    uint32_t flags;
    uint32_t idx;
    uint32_t mask;
    uint32_t candidate_mask;
    MkwVec3  min_diff[4];
    MkwVec3  support1[4];
    MkwVec3  support2[4];
    float    scales[16][4];
    float    dot_cache[4][4];
} GJKState;

static MK_HD MkwVec3 gjk_support(const GJKShape *s, MkwVec3 v) {
    if (s->kind == 1) {
        return s->pts[0];
    }
    if (s->kind == 2) {
        return (mkw_v3_dot(s->top, v) > mkw_v3_dot(s->bottom, v)) ? s->top : s->bottom;
    }
    uint32_t best = 0;
    float max_dot = mkw_v3_dot(v, s->pts[0]);
    for (uint32_t i = 1; i < s->n_pts; i++) {
        float d = mkw_v3_dot(v, s->pts[i]);
        if (max_dot < d) {
            max_dot = d;
            best = i;
        }
    }
    return s->pts[best];
}

static MK_HD void gjk_calc_simplex(GJKState *st) {
    uint32_t idx = st->idx;
    for (uint32_t i = 0, m = 1; i < 4; i++, m <<= 1) {
        if ((st->flags & m) == 0) continue;
        float res = mkw_v3_dot(st->min_diff[i], st->min_diff[idx]);
        st->dot_cache[idx][i] = res;
        st->dot_cache[i][idx] = res;
    }
    st->scales[st->mask][idx] = 1.0f;
    st->dot_cache[idx][idx] = mkw_v3_sqlen(st->min_diff[idx]);

    for (uint32_t i = 0, im = 1; i < 4; i++, im <<= 1) {
        if ((st->flags & im) == 0) continue;
        uint32_t ism = im | st->mask;
        st->scales[ism][i] = st->dot_cache[idx][idx] - st->dot_cache[idx][i];
        st->scales[ism][idx] = st->dot_cache[i][i] - st->dot_cache[i][idx];
        for (uint32_t j = 0, jm = 1; j < i; j++, jm <<= 1) {
            if ((st->flags & jm) == 0) continue;
            uint32_t jism = jm | ism;
            uint32_t jsm = jm | st->mask;
            st->scales[jism][j] =
                st->scales[ism][i] * (st->dot_cache[i][i] - st->dot_cache[i][j]) +
                st->scales[ism][idx] * (st->dot_cache[idx][i] - st->dot_cache[idx][j]);
            st->scales[jism][i] =
                st->scales[jsm][j] * (st->dot_cache[j][j] - st->dot_cache[i][j]) +
                st->scales[jsm][idx] * (st->dot_cache[idx][j] - st->dot_cache[idx][i]);
            st->scales[jism][idx] =
                st->scales[jm | im][j] * (st->dot_cache[j][j] - st->dot_cache[j][idx]) +
                st->scales[jm | im][i] * (st->dot_cache[i][j] - st->dot_cache[i][idx]);
        }
    }

    if (st->candidate_mask != 15u) return;

    float _1_1 = st->dot_cache[0][0] - st->dot_cache[0][1];
    float _2_2 = st->dot_cache[0][0] - st->dot_cache[0][2];
    float _3_2 = st->dot_cache[0][0] - st->dot_cache[0][3];
    float _0_2 = st->dot_cache[1][1] - st->dot_cache[1][0];
    float _0_3 = st->dot_cache[2][1] - st->dot_cache[2][0];
    float _1_2 = st->dot_cache[3][0] - st->dot_cache[3][1];
    float _1_3 = st->dot_cache[2][0] - st->dot_cache[2][1];
    float _2_1 = st->dot_cache[3][0] - st->dot_cache[3][2];
    float _0_1 = st->dot_cache[3][1] - st->dot_cache[3][0];
    float _2_3 = st->dot_cache[1][0] - st->dot_cache[1][2];
    float _3_1 = st->dot_cache[2][0] - st->dot_cache[2][3];
    float _3_3 = st->dot_cache[1][0] - st->dot_cache[1][3];

    st->scales[15][0] = _0_1 * st->scales[14][3] +
                        (_0_2 * st->scales[14][1] + _0_3 * st->scales[14][2]);
    st->scales[15][1] = _1_2 * st->scales[13][3] +
                        (_1_1 * st->scales[13][0] + _1_3 * st->scales[13][2]);
    st->scales[15][2] = _2_1 * st->scales[11][3] +
                        (_2_2 * st->scales[11][0] + _2_3 * st->scales[11][1]);
    st->scales[15][3] = _3_1 * st->scales[7][2] +
                        (_3_2 * st->scales[7][0] + _3_3 * st->scales[7][1]);
}

static MK_HD bool gjk_encloses_origin(const GJKState *st, uint32_t idx) {
    for (uint32_t i = 0, m = 1; i < 4; i++, m <<= 1) {
        if ((idx & m) && st->scales[idx][i] <= 0.0f) return false;
    }
    return true;
}

static MK_HD bool gjk_is_valid_simplex(const GJKState *st, uint32_t idx) {
    for (uint32_t i = 0, m = 1; i < 4; i++, m <<= 1) {
        if ((st->candidate_mask & m) == 0) continue;
        if (idx & m) {
            if (st->scales[idx][i] <= 0.0f) return false;
        } else if (st->scales[idx | m][i] > 0.0f) {
            return false;
        }
    }
    return true;
}

static MK_HD MkwVec3 gjk_nearest_point(const GJKState *st, uint32_t idx) {
    MkwVec3 v = {0.0f, 0.0f, 0.0f};
    float sum = 0.0f;
    for (uint32_t i = 0, m = 1; i < 4; i++, m <<= 1) {
        if ((idx & m) == 0) continue;
        sum += st->scales[idx][i];
        v = mkw_v3_add(v, mkw_v3_scale(st->min_diff[i], st->scales[idx][i]));
    }
    return mkw_v3_scale(v, 1.0f / sum);
}

static MK_HD void gjk_nearest_points(const GJKState *st, uint32_t idx, MkwVec3 *v0, MkwVec3 *v1) {
    *v0 = (MkwVec3){0.0f, 0.0f, 0.0f};
    *v1 = (MkwVec3){0.0f, 0.0f, 0.0f};
    float sum = 0.0f;
    for (uint32_t i = 0, m = 1; i < 4; i++, m <<= 1) {
        if ((idx & m) == 0) continue;
        sum += st->scales[idx][i];
        *v0 = mkw_v3_add(*v0, mkw_v3_scale(st->support1[i], st->scales[idx][i]));
        *v1 = mkw_v3_add(*v1, mkw_v3_scale(st->support2[i], st->scales[idx][i]));
    }
    float inv = 1.0f / sum;
    *v0 = mkw_v3_scale(*v0, inv);
    *v1 = mkw_v3_scale(*v1, inv);
}

static MK_HD bool gjk_get_nearest_simplex(GJKState *st, MkwVec3 *v) {
    gjk_calc_simplex(st);
    for (uint32_t i = st->flags; i != 0; i--) {
        if (i != (i & st->flags) || !gjk_is_valid_simplex(st, i | st->mask)) continue;
        st->flags = i | st->mask;
        *v = gjk_nearest_point(st, st->flags);
        return true;
    }
    if (gjk_is_valid_simplex(st, st->mask)) {
        st->flags = st->mask;
        *v = st->min_diff[st->idx];
        return true;
    }
    return false;
}

static MK_HD void gjk_find_nearest_enclosing(GJKState *st, MkwVec3 *v) {
    float best = 3.402823466e+38f;
    for (uint32_t m = st->candidate_mask; m != 0; m--) {
        if (m != (m & st->candidate_mask) || !gjk_encloses_origin(st, m)) continue;
        MkwVec3 tmp = gjk_nearest_point(st, m);
        float sq = mkw_v3_sqlen(tmp);
        if (sq < best) {
            st->flags = m;
            *v = tmp;
            best = sq;
        }
    }
}

static MK_HD void gjk_calc_separation(const GJKState *st, float r0, float r1,
                                      MkwVec3 dir, float dir_len, MkwVec3 *dist) {
    MkwVec3 v0, v1;
    gjk_nearest_points(st, st->flags, &v0, &v1);
    v0 = mkw_v3_sub(v0, mkw_v3_scale(dir, r0 / dir_len));
    v1 = mkw_v3_add(v1, mkw_v3_scale(dir, r1 / dir_len));
    *dist = mkw_v3_sub(v1, v0);
}

static MK_HD bool gjk_check(const GJKShape *lhs, const GJKShape *rhs, MkwVec3 *dist) {
    const float init_max = 1.1529215e+19f; /* 0x5f7fffff */
    const float conv_tol = 0.000001f;
    const float eps = 1.1920928955078125e-7f;

    float rsum = lhs->radius + rhs->radius;
    float rsum_sq = rsum * rsum;
    float dir_len = init_max;
    MkwVec3 dir = {0.0f, 0.0f, 0.0f};
    GJKState st;
    memset(&st, 0, sizeof(st));

    do {
        st.idx = 0;
        while ((st.flags & (1u << st.idx)) != 0) st.idx++;
        st.mask = 1u << st.idx;

        st.support1[st.idx] = gjk_support(lhs, (MkwVec3){-dir.x, -dir.y, -dir.z});
        st.support2[st.idx] = gjk_support(rhs, dir);

        MkwVec3 min_diff = mkw_v3_sub(st.support1[st.idx], st.support2[st.idx]);
        float dir_len_sq = dir_len * dir_len;
        float dot = mkw_v3_dot(dir, min_diff);

        if (dot > 0.0f && dot * dot > rsum_sq * dir_len_sq) {
            return false;
        }

        bool in_s = false;
        for (uint32_t i = 0, m = 1; i < 4; i++, m <<= 1) {
            if ((st.candidate_mask & m) &&
                st.min_diff[i].x == min_diff.x &&
                st.min_diff[i].y == min_diff.y &&
                st.min_diff[i].z == min_diff.z) {
                in_s = true;
                break;
            }
        }
        if (in_s || (dir_len_sq - dot) < dir_len_sq * conv_tol) {
            gjk_calc_separation(&st, lhs->radius, rhs->radius, dir, dir_len, dist);
            return true;
        }

        st.min_diff[st.idx] = min_diff;
        st.candidate_mask = st.flags | st.mask;

        if (!gjk_get_nearest_simplex(&st, &dir)) {
            gjk_calc_separation(&st, lhs->radius, rhs->radius, dir, dir_len, dist);
            return true;
        }

        dir_len = mkw_v3_len(dir);
        if (dir_len_sq - dir_len * dir_len <= eps * dir_len_sq) {
            gjk_find_nearest_enclosing(&st, &dir);
            gjk_calc_separation(&st, lhs->radius, rhs->radius, dir, mkw_v3_len(dir), dist);
            return true;
        }
    } while (st.flags < 15u && dir_len > eps);

    return false;
}

static MK_HD uint32_t get_vehicle_hull_verts(uint32_t vehicle_id, MkwVec3 out[8]) {
    switch (vehicle_id) {
    case 0: /* Standard Kart S */
        out[0] = (MkwVec3){0.0f, 35.0f, -40.0f};
        out[1] = (MkwVec3){0.0f, 35.0f, 25.0f};
        return 2;
    case 1: /* Standard Kart M */
        out[0] = (MkwVec3){0.0f, 60.0f, 10.0f};
        out[1] = (MkwVec3){10.0f, 35.0f, -50.0f};
        out[2] = (MkwVec3){-10.0f, 35.0f, -50.0f};
        out[3] = (MkwVec3){0.0f, 35.0f, 65.0f};
        return 4;
    case 2: /* Standard Kart L */
        out[0] = (MkwVec3){0.0f, 135.0f, 30.0f};
        out[1] = (MkwVec3){25.0f, 35.0f, -95.0f};
        out[2] = (MkwVec3){-25.0f, 35.0f, -95.0f};
        out[3] = (MkwVec3){0.0f, 35.0f, 105.0f};
        return 4;
    case 3: /* Booster Seat */
        out[0] = (MkwVec3){0.0f, 120.0f, 0.0f};
        out[1] = (MkwVec3){0.0f, 95.0f, -55.0f};
        out[2] = (MkwVec3){0.0f, 10.0f, -15.0f};
        out[3] = (MkwVec3){0.0f, 10.0f, 20.0f};
        return 4;
    case 4: /* Classic Dragster */
        out[0] = (MkwVec3){0.0f, 55.0f, -25.0f};
        out[1] = (MkwVec3){20.0f, -5.0f, -85.0f};
        out[2] = (MkwVec3){-20.0f, -5.0f, -85.0f};
        out[3] = (MkwVec3){20.0f, -5.0f, 60.0f};
        out[4] = (MkwVec3){-20.0f, -5.0f, 60.0f};
        return 5;
    case 5: /* Offroader */
        out[0] = (MkwVec3){0.0f, 85.0f, 30.0f};
        out[1] = (MkwVec3){60.0f, 5.0f, -95.0f};
        out[2] = (MkwVec3){-60.0f, 5.0f, -95.0f};
        out[3] = (MkwVec3){50.0f, 5.0f, 130.0f};
        out[4] = (MkwVec3){-50.0f, 5.0f, 130.0f};
        return 5;
    case 6: /* Mini Beast */
        out[0] = (MkwVec3){0.0f, 25.0f, -10.0f};
        out[1] = (MkwVec3){0.0f, 5.0f, -60.0f};
        out[2] = (MkwVec3){0.0f, 5.0f, 40.0f};
        return 3;
    case 7: /* Wild Wing */
        out[0] = (MkwVec3){0.0f, 60.0f, -10.0f};
        out[1] = (MkwVec3){15.0f, 25.0f, -80.0f};
        out[2] = (MkwVec3){-15.0f, 25.0f, -80.0f};
        out[3] = (MkwVec3){0.0f, 25.0f, 80.0f};
        return 4;
    case 8: /* Flame Flyer */
        out[0] = (MkwVec3){0.0f, 80.0f, 0.0f};
        out[1] = (MkwVec3){30.0f, 0.0f, -105.0f};
        out[2] = (MkwVec3){-30.0f, 0.0f, -105.0f};
        out[3] = (MkwVec3){25.0f, 0.0f, 105.0f};
        out[4] = (MkwVec3){-25.0f, 0.0f, 105.0f};
        return 5;
    case 9: /* Cheep Charger */
        out[0] = (MkwVec3){0.0f, 40.0f, 0.0f};
        out[1] = (MkwVec3){0.0f, 25.0f, -10.0f};
        out[2] = (MkwVec3){0.0f, 25.0f, 10.0f};
        return 3;
    case 10: /* Super Blooper */
        out[0] = (MkwVec3){0.0f, 50.0f, 0.0f};
        out[1] = (MkwVec3){0.0f, 25.0f, 50.0f};
        out[2] = (MkwVec3){-25.0f, 25.0f, -20.0f};
        out[3] = (MkwVec3){25.0f, 25.0f, -20.0f};
        return 4;
    case 11: /* Piranha Prowler */
        out[0] = (MkwVec3){0.0f, 95.0f, -10.0f};
        out[1] = (MkwVec3){35.0f, -25.0f, -115.0f};
        out[2] = (MkwVec3){-35.0f, -25.0f, -115.0f};
        out[3] = (MkwVec3){35.0f, -25.0f, 85.0f};
        out[4] = (MkwVec3){-35.0f, -25.0f, 85.0f};
        return 5;
    case 12: /* Tiny Titan */
        out[0] = (MkwVec3){0.0f, 55.0f, -10.0f};
        out[1] = (MkwVec3){25.0f, -10.0f, -40.0f};
        out[2] = (MkwVec3){-25.0f, -10.0f, -40.0f};
        out[3] = (MkwVec3){-25.0f, -10.0f, 30.0f};
        out[4] = (MkwVec3){25.0f, -10.0f, 30.0f};
        return 5;
    case 13: /* Daytripper */
        out[0] = (MkwVec3){0.0f, 60.0f, 0.0f};
        out[1] = (MkwVec3){12.0f, 5.0f, -55.0f};
        out[2] = (MkwVec3){-12.0f, 5.0f, -55.0f};
        out[3] = (MkwVec3){8.0f, 5.0f, 35.0f};
        out[4] = (MkwVec3){-8.0f, 5.0f, 35.0f};
        return 5;
    case 14: /* Jetsetter */
        out[0] = (MkwVec3){0.0f, 120.0f, 30.0f};
        out[1] = (MkwVec3){25.0f, 30.0f, -75.0f};
        out[2] = (MkwVec3){-25.0f, 30.0f, -75.0f};
        out[3] = (MkwVec3){20.0f, 30.0f, 115.0f};
        out[4] = (MkwVec3){-20.0f, 30.0f, 115.0f};
        return 5;
    case 15: /* Blue Falcon */
        out[0] = (MkwVec3){20.0f, 20.0f, -30.0f};
        out[1] = (MkwVec3){-20.0f, 20.0f, -30.0f};
        out[2] = (MkwVec3){0.0f, 20.0f, 80.0f};
        return 3;
    case 16: /* Sprinter */
        out[0] = (MkwVec3){0.0f, 60.0f, 0.0f};
        out[1] = (MkwVec3){25.0f, 20.0f, -60.0f};
        out[2] = (MkwVec3){-25.0f, 20.0f, -60.0f};
        out[3] = (MkwVec3){20.0f, 20.0f, 75.0f};
        out[4] = (MkwVec3){-20.0f, 20.0f, 75.0f};
        return 5;
    case 17: /* Honeycoupe */
        out[0] = (MkwVec3){0.0f, 100.0f, 50.0f};
        out[1] = (MkwVec3){60.0f, 20.0f, -110.0f};
        out[2] = (MkwVec3){-60.0f, 20.0f, -110.0f};
        out[3] = (MkwVec3){60.0f, -40.0f, -110.0f};
        out[4] = (MkwVec3){-60.0f, -40.0f, -110.0f};
        out[5] = (MkwVec3){50.0f, 0.0f, 130.0f};
        out[6] = (MkwVec3){-50.0f, 0.0f, 130.0f};
        return 7;
    case 18: /* Standard Bike S */
        out[0] = (MkwVec3){0.0f, 40.0f, 0.0f};
        out[1] = (MkwVec3){0.0f, 5.0f, -15.0f};
        out[2] = (MkwVec3){0.0f, 5.0f, 20.0f};
        return 3;
    case 19: /* Standard Bike M */
        out[0] = (MkwVec3){0.0f, 75.0f, 10.0f};
        out[1] = (MkwVec3){0.0f, 10.0f, -20.0f};
        out[2] = (MkwVec3){0.0f, 10.0f, 20.0f};
        return 3;
    case 20: /* Standard Bike L */
        out[0] = (MkwVec3){0.0f, 110.0f, -15.0f};
        out[1] = (MkwVec3){0.0f, -5.0f, -35.0f};
        out[2] = (MkwVec3){0.0f, -5.0f, 40.0f};
        return 3;
    case 21: /* Bullet Bike */
        out[0] = (MkwVec3){0.0f, 25.0f, 10.0f};
        out[1] = (MkwVec3){0.0f, -10.0f, -45.0f};
        out[2] = (MkwVec3){0.0f, -10.0f, 50.0f};
        return 3;
    case 22: /* Mach Bike */
        out[0] = (MkwVec3){0.0f, 50.0f, 15.0f};
        out[1] = (MkwVec3){0.0f, 5.0f, -30.0f};
        out[2] = (MkwVec3){0.0f, 5.0f, 35.0f};
        return 3;
    case 23: /* Flame Runner */
        out[0] = (MkwVec3){0.0f, 105.0f, -10.0f};
        out[1] = (MkwVec3){0.0f, -5.0f, -50.0f};
        out[2] = (MkwVec3){0.0f, -5.0f, 45.0f};
        return 3;
    case 24: /* Bit Bike */
        out[0] = (MkwVec3){0.0f, 40.0f, -10.0f};
        out[1] = (MkwVec3){0.0f, 15.0f, -15.0f};
        out[2] = (MkwVec3){0.0f, 15.0f, 5.0f};
        return 3;
    case 25: /* Sugarscoot */
        out[0] = (MkwVec3){0.0f, 70.0f, 10.0f};
        out[1] = (MkwVec3){0.0f, 10.0f, -40.0f};
        out[2] = (MkwVec3){0.0f, 10.0f, 15.0f};
        return 3;
    case 26: /* Wario Bike */
        out[0] = (MkwVec3){0.0f, 110.0f, 35.0f};
        out[1] = (MkwVec3){0.0f, 70.0f, -65.0f};
        out[2] = (MkwVec3){0.0f, -10.0f, -75.0f};
        out[3] = (MkwVec3){0.0f, -5.0f, 85.0f};
        return 4;
    case 27: /* Quacker */
        out[0] = (MkwVec3){0.0f, 40.0f, 0.0f};
        out[1] = (MkwVec3){0.0f, 10.0f, 20.0f};
        out[2] = (MkwVec3){0.0f, 10.0f, -5.0f};
        return 3;
    case 28: /* Zip Zip */
        out[0] = (MkwVec3){0.0f, 75.0f, 10.0f};
        out[1] = (MkwVec3){0.0f, 10.0f, -25.0f};
        out[2] = (MkwVec3){0.0f, 10.0f, 20.0f};
        return 3;
    case 29: /* Shooting Star */
        out[0] = (MkwVec3){0.0f, 120.0f, 35.0f};
        out[1] = (MkwVec3){0.0f, -15.0f, -45.0f};
        out[2] = (MkwVec3){0.0f, -15.0f, 100.0f};
        return 3;
    case 30: /* Magikruiser */
        out[0] = (MkwVec3){0.0f, 35.0f, -20.0f};
        out[1] = (MkwVec3){0.0f, 0.0f, -70.0f};
        out[2] = (MkwVec3){0.0f, 0.0f, 20.0f};
        return 3;
    case 31: /* Sneakster */
        out[0] = (MkwVec3){0.0f, 50.0f, 20.0f};
        out[1] = (MkwVec3){0.0f, 15.0f, -50.0f};
        out[2] = (MkwVec3){0.0f, 15.0f, 30.0f};
        return 3;
    case 32: /* Spear */
        out[0] = (MkwVec3){0.0f, 105.0f, -20.0f};
        out[1] = (MkwVec3){0.0f, -15.0f, -60.0f};
        out[2] = (MkwVec3){0.0f, -15.0f, 75.0f};
        return 3;
    case 33: /* Jet Bubble */
        out[0] = (MkwVec3){0.0f, 35.0f, 10.0f};
        out[1] = (MkwVec3){0.0f, -5.0f, -45.0f};
        out[2] = (MkwVec3){0.0f, -5.0f, 50.0f};
        return 3;
    case 34: /* Dolphin Dasher */
        out[0] = (MkwVec3){0.0f, 50.0f, 20.0f};
        out[1] = (MkwVec3){0.0f, -5.0f, -35.0f};
        out[2] = (MkwVec3){0.0f, -5.0f, 42.0f};
        return 3;
    case 35: /* Phantom */
        out[0] = (MkwVec3){0.0f, 120.0f, 35.0f};
        out[1] = (MkwVec3){20.0f, -5.0f, -85.0f};
        out[2] = (MkwVec3){-20.0f, -5.0f, -85.0f};
        out[3] = (MkwVec3){0.0f, -5.0f, 100.0f};
        return 4;
    default:
        out[0] = (MkwVec3){0.0f, 140.0f, 10.0f};
        out[1] = (MkwVec3){-60.0f, 70.0f, 40.0f};
        out[2] = (MkwVec3){60.0f, 70.0f, 40.0f};
        out[3] = (MkwVec3){0.0f, -40.0f, -160.0f};
        out[4] = (MkwVec3){-60.0f, -40.0f, 50.0f};
        out[5] = (MkwVec3){60.0f, -40.0f, 50.0f};
        out[6] = (MkwVec3){0.0f, -40.0f, 160.0f};
        return 7;
    }
}

static MK_HD void action_move_clear(MkwKart *k) {
    if (mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER)) {
        mkw_bit_set(&k->st, 108); /* eStatus::ActionMidZipper */
    }
    k->move.boost_mt_timer = 0;
    k->move.boost_mush_timer = 0;
    k->move.boost_trick_timer = 0;
    k->move.boost_types = 0;
    for (int i = 0; i < 3; i++) k->move.boost_active[i] = 0;
    k->move.boost_multiplier = 1.0f;
    k->move.boost_accel = 0.0f;
    k->move.boost_speed_limit = -1.0f;
    mkw_bit_clr(&k->st, MK_ST_BOOST);

    k->move.extra_f[12] = 0.0f;
    mkw_bit_clr(&k->st, MK_ST_JUMP_PAD);
    k->move.ramp_boost_timer = 0;
    mkw_bit_clr(&k->st, MK_ST_RAMP_BOOST);
    k->move.ssmt_charge = 0;
    k->move.ssmt_leeway = 0;
    mkw_bit_clr(&k->st, MK_ST_CHARGING_SSMT);
    k->move.extra_i[0] &= ~((1 << 2) | (1 << 5)); /* MV_FL_SSMT_CHARGED | MV_FL_SSMT_LEEWAY */
    k->move.offroad_invinc = 0;
    mkw_bit_clr(&k->st, MK_ST_BOOST_OFFROAD_INVINC);
    mkw_bit_clr(&k->st, MK_ST_OVER_ZIPPER);
    mkw_bit_clr(&k->st, MK_ST_IN_A_TRICK);
    mkw_bit_clr(&k->st, MK_ST_REJECT_ROAD_TRIGGER);
    if (k->param.is_bike) {
        mkw_bit_clr(&k->st, MK_ST_WHEELIE);
        k->move.extra_f[10] = 0.0f;
        k->move.extra_i[3] = 0;
    }
}

static MK_HD void action_end(MkwKart *k, bool new_action_starting) {
    if (k->action.current_action == 0) return;
    if (new_action_starting && k->action.current_action == 2) {
        k->phys.decaying_extra_rot = mkw_q_mul(k->phys.decaying_extra_rot, k->action.rotation);
    }
    mkw_bit_clr(&k->st, MK_ST_IN_ACTION);
    mkw_bit_clr(&k->st, MK_ST_LARGE_FLIP_HIT);
    k->dyn.force_upright = 1;
    k->action.current_action = 0;
    k->action.priority = 0;
    k->action.flags = 0;
}

static MK_HD bool action_start(MkwKart *k, uint8_t act) {
    if (act == 0) return false;
    if (mkw_bit_on(&k->st, MK_ST_IN_RESPAWN) ||
        mkw_bit_on(&k->st, MK_ST_AFTER_RESPAWN) ||
        mkw_bit_on(&k->st, MK_ST_BEFORE_RESPAWN) ||
        mkw_bit_on(&k->st, MK_ST_IN_CANNON)) {
        return false;
    }

    int16_t prio = (act == 1) ? 1 : 2;
    if (k->action.current_action != 0 && prio <= k->action.priority) {
        return false;
    }

    action_end(k, true);
    k->action.current_action = act;
    k->action.priority = prio;
    k->action.calc_speed_mult = 0.98f;
    mkw_bit_set(&k->st, MK_ST_IN_ACTION);
    k->action.frame = 0;
    k->action.flags = 0;
    k->action.up = k->move.up;
    action_move_clear(k);

    /* applyStartSpeed */
    k->move.speed *= 0.98f;

    /* ON_START: SpinOnce has nullptr in Kinoko; SpinTwice calls startRotation(2) */
    if (act == 2) {
        k->action.rotation = mkw_q_ident();
        MkwVec3 dir = k->move.dir;
        if (k->move.speed < 0.0f) {
            dir = mkw_v3_scale(dir, -1.0f);
        }
        MkwVec3 body_up = {k->phys.pose.m[0][1], k->phys.pose.m[1][1], k->phys.pose.m[2][1]};
        MkwVec3 body_fwd = {k->phys.pose.m[0][2], k->phys.pose.m[1][2], k->phys.pose.m[2][2]};
        k->action.rotation_side = (mkw_v3_dot(mkw_v3_cross(dir, body_fwd), body_up) > 0.0f) ? 1.0f : -1.0f;

        k->action.rot_ang_vel = 11.0f;
        k->action.min_rot_speed = 1.5f;
        k->action.min_decay_rate = 0.9f;
        k->action.decay_rate_delta = 0.0028f;
        k->action.slowdown_threshold = 0.7f;
        k->action.final_rot_angle = 720.0f;
        k->action.rot_angle = 0.0f;
        k->action.decay_rate = 1.0f;
        k->action.flags = 1;
    }
    return true;
}

static MK_HD void action_calc(MkwKart *k) {
    if (k->action.current_action != 2) return;

    k->action.frame++;

    /* calcUp */
    k->action.up = mkw_v3_add(k->action.up, mkw_v3_scale(mkw_v3_sub(k->move.up, k->action.up), 0.3f));
    k->action.up = mkw_v3_norm(k->action.up, NULL);

    /* calcRotation */
    if (k->action.rot_angle > k->action.final_rot_angle * k->action.slowdown_threshold) {
        k->action.rot_ang_vel *= k->action.decay_rate;
        if (k->action.min_rot_speed > k->action.rot_ang_vel) {
            k->action.rot_ang_vel = k->action.min_rot_speed;
        }
        k->action.decay_rate -= k->action.decay_rate_delta;
        if (k->action.min_decay_rate > k->action.decay_rate) {
            k->action.decay_rate = k->action.min_decay_rate;
        }
    }
    k->action.rot_angle += k->action.rot_ang_vel;
    bool finished = false;
    if (k->action.final_rot_angle < k->action.rot_angle) {
        k->action.rot_angle = k->action.final_rot_angle;
        finished = true;
    }

    const float DEG2RAD = 0.017453292f;
    k->action.rotation = mkw_q_from_axis_angle(k->action.up, DEG2RAD * (k->action.rot_angle * k->action.rotation_side));
    k->phys.inst_extra_rot = mkw_q_mul(k->phys.inst_extra_rot, k->action.rotation);

    if (finished) {
        action_end(k, false);
    }
}

static MK_HD void calc_object_collision(MkwKart *k, const MkwCourse *c,
                                        MkwVec3 *out_tangent_off,
                                        MkwVec3 *out_wall_nrm,
                                        uint32_t *out_wall_flags) {
    *out_tangent_off = (MkwVec3){0.0f, 0.0f, 0.0f};
    *out_wall_nrm = (MkwVec3){0.0f, 0.0f, 0.0f};
    *out_wall_flags = 0;

    if (c->num_gobjs == 0) return;

    GJKShape kart_hull;
    int hull_built = 0;

    for (uint32_t i = 0; i < c->num_gobjs; i++) {
        const MkwGobj *g = &c->gobjs[i];
        if ((g->presence_flag & 1u) == 0) continue;
        if (g->col_mode == MKW_OBJ_COL_NONE || g->kart_reaction == 0) continue;
        if (g->col_mode != MKW_OBJ_COL_SPHERE &&
            g->col_mode != MKW_OBJ_COL_CYLINDER &&
            g->col_mode != MKW_OBJ_COL_BOX) {
            continue;
        }

        if (g->id == 0x0dbu && g->settings[1] == 2u) {
            continue; /* ObjectDossunTsuibiHolder has no collision */
        }
        if (g->id == 0x0cdu) {
            continue; /* ObjectBasabasa spawner has no collision; bats are in basa_bats[] */
        }
        if (g->id == 0x0d3u) {
            continue; /* ObjectWoodboxW spawner has no collision; boxes are in woodbox_boxes[] */
        }

        MkwVec3 obj_pos = g->pos;
        if (g->id == 0x144u) {
            uint16_t rf = k->race.pylon_respawn_frame[g->_pad_okcl & 31u];
            if (rf > 0u) {
                if (k->race.race_timer < (uint32_t)rf) {
                    continue;
                }
                obj_pos = g->obj_center;
            }
        }
        if (g->id == 0x0d7u || g->id == 0x0d8u || (g->id == 0x0dbu && g->settings[1] == 1u)) {
            for (uint32_t ri = 0; ri < k->race.num_rail_objs; ri++) {
                if (k->race.rail_objs[ri].gobj_idx == (uint16_t)i) {
                    obj_pos = k->race.rail_objs[ri].pos;
                    break;
                }
            }
        }
        if (g->id == 0x0dbu) {
            obj_pos.y += 400.0f * g->scale.x;
        }

        /* Broadphase AABB/radius reject matching BoxColManager */
        float obj_rad = (float)g->col_params[0] * g->scale.x;
        if (g->col_mode == MKW_OBJ_COL_BOX) {
            float rx = (float)g->col_params[0] * g->scale.x;
            float rz = (float)g->col_params[2] * g->scale.z;
            obj_rad = (rx > rz) ? rx : rz;
        }
        float max_dist = obj_rad + k->phys.bounding_radius + 150.0f;
        float dx = k->dyn.pos.x - obj_pos.x;
        float dz = k->dyn.pos.z - obj_pos.z;
        if (dx * dx + dz * dz > max_dist * max_dist) continue;

        if (!hull_built) {
            MkwMat34 kart_pose = k->phys.pose;
            memset(&kart_hull, 0, sizeof(kart_hull));
            kart_hull.kind = 0;
            kart_hull.radius = 70.0f;
            kart_hull.n_pts = get_vehicle_hull_verts(k->param.vehicle_id, kart_hull.pts);
            for (uint32_t j = 0; j < kart_hull.n_pts; j++) {
                kart_hull.pts[j] = mkw_m34_mul_pos(&kart_pose, kart_hull.pts[j]);
            }
            hull_built = 1;
        }

        MkwQuat obj_rot = mkw_q_from_rpy_deg(g->rot_deg);
        MkwMat34 obj_mat;
        mkw_m34_from_qt(&obj_mat, obj_rot, obj_pos);

        GJKShape obj_shape;
        memset(&obj_shape, 0, sizeof(obj_shape));
        if (g->col_mode == MKW_OBJ_COL_SPHERE) {
            obj_shape.kind = 1;
            obj_shape.radius = (float)g->col_params[0] * g->scale.x;
            obj_shape.pts[0] = obj_pos;
        } else if (g->col_mode == MKW_OBJ_COL_CYLINDER) {
            float h = (float)g->col_params[1] * g->scale.y;
            obj_shape.kind = 2;
            obj_shape.radius = (float)g->col_params[0] * g->scale.x;
            obj_shape.top = mkw_m34_mul_pos(&obj_mat, (MkwVec3){0.0f, h, 0.0f});
            obj_shape.bottom = mkw_m34_mul_pos(&obj_mat, (MkwVec3){0.0f, -h, 0.0f});
        } else { /* MKW_OBJ_COL_BOX */
            obj_shape.kind = 0;
            obj_shape.radius = 70.0f;
            obj_shape.n_pts = 8;
            float sx = (float)g->col_params[0] * g->scale.x - 70.0f;
            float sy = 2.0f * ((float)g->col_params[1] * g->scale.y - 70.0f);
            float sz = (float)g->col_params[2] * g->scale.z - 70.0f;
            for (uint32_t b = 0; b < 8; b++) {
                MkwVec3 lp = {
                    (b & 1u) ? sx : -sx,
                    (b & 2u) ? sy : -sy,
                    (b & 4u) ? sz : -sz,
                };
                obj_shape.pts[b] = mkw_m34_mul_pos(&obj_mat, lp);
            }
        }

        MkwVec3 hit_depth = {0.0f, 0.0f, 0.0f};
        if (!gjk_check(&kart_hull, &obj_shape, &hit_depth)) continue;

        uint16_t react = g->kart_reaction;
        if (k->move.speed_ratio_capped < 0.5f) {
            if (react == 10u) react = 8u;
            else if (react == 22u) react = 0u;
        } else {
            if (react == 22u) react = 10u;
        }

        if (g->id == 0x15du) { /* ObjectOilSFC */
            hit_depth = (MkwVec3){0.0f, 0.0f, 0.0f};
            if (!mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND)) {
                react = 0u;
            }
        } else if (g->id == 0x144u && react == 23u && k->move.speed_ratio_capped >= 0.7f) {
            k->race.pylon_respawn_frame[g->_pad_okcl & 31u] = (uint16_t)(k->race.race_timer + 1000u);
            float sq = hit_depth.x * hit_depth.x + hit_depth.y * hit_depth.y + hit_depth.z * hit_depth.z;
            if (sq > 1.1920929e-7f) {
                hit_depth = mkw_v3_scale(hit_depth, race_frsqrt_raw(sq));
            }
        }

        if (g->id == 0x66u) { /* ObjectDummyPole */
            MkwVec3 hit_dir = mkw_v3_norm(hit_depth, NULL);
            if (mkw_v3_dot(k->move.last_dir, hit_dir) < -0.707f) {
                MkwVec3 ang_vel = mkw_v3_cross(hit_dir, k->move.last_dir);
                float sign = (ang_vel.y > 0.0f) ? -1.0f : 1.0f;
                k->col.pole_ang_vel_timer = 3;
                k->col.pole_yaw = 0.005f * sign;
            }
        }

        if (hit_depth.y < 0.0f) hit_depth.y = 0.0f;

        if (react == 8u || react == 26u) {
            MkwVec3 hit_dir = mkw_v3_norm(hit_depth, NULL);
            *out_wall_nrm = mkw_v3_add(*out_wall_nrm, hit_dir);
            *out_wall_flags |= (react == 8u) ? (1u << 1) : (1u << 2);
            *out_tangent_off = mkw_v3_add(*out_tangent_off, hit_depth);
        } else if (react == 23u) { /* WeakWall (e.g. ObjectPylon) */
            k->move.speed *= 0.82f;
            *out_tangent_off = mkw_v3_add(*out_tangent_off, hit_depth);
            *out_wall_flags |= (1u << 16); /* non-wall tangent_off marker */
        } else if (g->id == 0x15du && (react == 9u || react == 10u)) {
            *out_tangent_off = mkw_v3_add(*out_tangent_off, hit_depth);
            action_start(k, (react == 9u) ? 1u : 2u);
        } else if (react == 28u) {
            *out_tangent_off = mkw_v3_add(*out_tangent_off, hit_depth);
            *out_wall_flags |= (1u << 16);
        }
    }

    if (k->col.pole_ang_vel_timer > 0 &&
        (mkw_bit_on(&k->st, MK_ST_ACCELERATE) || mkw_bit_on(&k->st, MK_ST_BRAKE))) {
        k->dyn.ang_vel2.y += k->col.pole_yaw;
    }
    if (k->col.pole_ang_vel_timer > 0) {
        k->col.pole_ang_vel_timer--;
    }

    for (uint32_t bi = 0; bi < (uint32_t)k->race.num_basa_bats; bi++) {
        const MkwBasaBat *bat = &k->race.basa_bats[bi];
        if (!bat->active) continue;
        const MkwBasaSpawner *sp = &k->race.basa_spawners[bat->spawner_idx];
        const MkwGobj *g = &c->gobjs[sp->gobj_idx];
        float obj_rad = (float)g->col_params[0] * g->scale.x;
        float max_dist = obj_rad + k->phys.bounding_radius + 150.0f;
        float dx = k->dyn.pos.x - bat->pos.x;
        float dz = k->dyn.pos.z - bat->pos.z;
        if (dx * dx + dz * dz > max_dist * max_dist) continue;

        if (!hull_built) {
            MkwMat34 kart_pose = k->phys.pose;
            memset(&kart_hull, 0, sizeof(kart_hull));
            kart_hull.kind = 0;
            kart_hull.radius = 70.0f;
            kart_hull.n_pts = get_vehicle_hull_verts(k->param.vehicle_id, kart_hull.pts);
            for (uint32_t j = 0; j < kart_hull.n_pts; j++) {
                kart_hull.pts[j] = mkw_m34_mul_pos(&kart_pose, kart_hull.pts[j]);
            }
            hull_built = 1;
        }

        GJKShape obj_shape;
        memset(&obj_shape, 0, sizeof(obj_shape));
        if (g->col_mode == MKW_OBJ_COL_SPHERE) {
            obj_shape.kind = 1;
            obj_shape.radius = obj_rad;
            obj_shape.pts[0] = bat->pos;
        } else if (g->col_mode == MKW_OBJ_COL_CYLINDER) {
            float h = (float)g->col_params[1] * g->scale.y;
            obj_shape.kind = 2;
            obj_shape.radius = obj_rad;
            obj_shape.top = mkw_v3_add(bat->pos, mkw_v3_scale(bat->up, h));
            obj_shape.bottom = mkw_v3_sub(bat->pos, mkw_v3_scale(bat->up, h));
        } else {
            obj_shape.kind = 1;
            obj_shape.radius = obj_rad;
            obj_shape.pts[0] = bat->pos;
        }

        MkwVec3 hit_depth = {0.0f, 0.0f, 0.0f};
        if (!gjk_check(&kart_hull, &obj_shape, &hit_depth)) continue;

        uint16_t react = g->kart_reaction;
        if (c->is_dry_dry_ruins && g->settings[7] == 1u) {
            react = c->basa_dummy_reaction;
        }
        if (g->id == 0x66u) { /* ObjectDummyPole */
            MkwVec3 hit_dir = mkw_v3_norm(hit_depth, NULL);
            if (mkw_v3_dot(k->move.last_dir, hit_dir) < -0.707f) {
                MkwVec3 ang_vel = mkw_v3_cross(hit_dir, k->move.last_dir);
                float sign = (ang_vel.y > 0.0f) ? -1.0f : 1.0f;
                k->col.pole_ang_vel_timer = 3;
                k->col.pole_yaw = 0.005f * sign;
            }
        }

        if (hit_depth.y < 0.0f) hit_depth.y = 0.0f;
        if (react == 18u) {
            /* Reaction::SmallBump: applyForce(30.0f, hitDir); not needed if react==28 */
        } else if (react == 28u) {
            *out_tangent_off = mkw_v3_add(*out_tangent_off, hit_depth);
            *out_wall_flags |= (1u << 16);
        } else if (react == 8u || react == 26u) {
            MkwVec3 hit_dir = mkw_v3_norm(hit_depth, NULL);
            *out_wall_nrm = mkw_v3_add(*out_wall_nrm, hit_dir);
            *out_wall_flags |= (react == 8u) ? (1u << 1) : (1u << 2);
            *out_tangent_off = mkw_v3_add(*out_tangent_off, hit_depth);
        }
    }

    for (uint32_t wi = 0; wi < (uint32_t)k->race.num_woodbox_boxes; wi++) {
        const MkwWoodboxWBox *wb = &k->race.woodbox_boxes[wi];
        if (!wb->active) continue;
        const MkwWoodboxWSpawner *sp = &k->race.woodbox_spawners[wb->spawner_idx];
        const MkwGobj *g = &c->gobjs[sp->gobj_idx];
        if (g->col_mode == MKW_OBJ_COL_NONE || g->kart_reaction == 0) continue;
        MkwVec3 obj_pos = {wb->pos.x, wb->pos.y + 100.0f, wb->pos.z};
        float obj_rad = (float)g->col_params[0] * g->scale.x;
        if (g->col_mode == MKW_OBJ_COL_BOX) {
            float rx = (float)g->col_params[0] * g->scale.x;
            float rz = (float)g->col_params[2] * g->scale.z;
            obj_rad = (rx > rz) ? rx : rz;
        }
        float max_dist = obj_rad + k->phys.bounding_radius + 150.0f;
        float dx = k->dyn.pos.x - obj_pos.x;
        float dz = k->dyn.pos.z - obj_pos.z;
        if (dx * dx + dz * dz > max_dist * max_dist) continue;

        if (!hull_built) {
            MkwMat34 kart_pose = k->phys.pose;
            memset(&kart_hull, 0, sizeof(kart_hull));
            kart_hull.kind = 0;
            kart_hull.radius = 70.0f;
            kart_hull.n_pts = get_vehicle_hull_verts(k->param.vehicle_id, kart_hull.pts);
            for (uint32_t j = 0; j < kart_hull.n_pts; j++) {
                kart_hull.pts[j] = mkw_m34_mul_pos(&kart_pose, kart_hull.pts[j]);
            }
            hull_built = 1;
        }

        MkwQuat obj_rot = mkw_q_from_rpy_deg(g->rot_deg);
        MkwMat34 obj_mat;
        mkw_m34_from_qt(&obj_mat, obj_rot, obj_pos);
        GJKShape obj_shape;
        memset(&obj_shape, 0, sizeof(obj_shape));
        if (g->col_mode == MKW_OBJ_COL_BOX) {
            obj_shape.kind = 0;
            obj_shape.radius = 70.0f;
            obj_shape.n_pts = 8;
            float sx = (float)g->col_params[0] * g->scale.x - 70.0f;
            float sy = 2.0f * ((float)g->col_params[1] * g->scale.y - 70.0f);
            float sz = (float)g->col_params[2] * g->scale.z - 70.0f;
            for (uint32_t b = 0; b < 8; b++) {
                MkwVec3 lp = {
                    (b & 1u) ? sx : -sx,
                    (b & 2u) ? sy : -sy,
                    (b & 4u) ? sz : -sz,
                };
                obj_shape.pts[b] = mkw_m34_mul_pos(&obj_mat, lp);
            }
        } else {
            obj_shape.kind = 1;
            obj_shape.radius = obj_rad;
            obj_shape.pts[0] = obj_pos;
        }

        MkwVec3 hit_depth = {0.0f, 0.0f, 0.0f};
        if (!gjk_check(&kart_hull, &obj_shape, &hit_depth)) continue;

        uint16_t react = g->kart_reaction;
        if (k->move.speed_ratio_capped < 0.5f) {
            if (react == 10u) react = 8u;
            else if (react == 22u) react = 0u;
        } else {
            if (react == 22u) react = 10u;
        }
        if (hit_depth.y < 0.0f) hit_depth.y = 0.0f;
        if (react == 8u || react == 26u) {
            MkwVec3 hit_dir = mkw_v3_norm(hit_depth, NULL);
            *out_wall_nrm = mkw_v3_add(*out_wall_nrm, hit_dir);
            *out_wall_flags |= (react == 8u) ? (1u << 1) : (1u << 2);
            *out_tangent_off = mkw_v3_add(*out_tangent_off, hit_depth);
        } else if (react == 28u) {
            *out_tangent_off = mkw_v3_add(*out_tangent_off, hit_depth);
            *out_wall_flags |= (1u << 16);
        }
    }
}

static MK_HD float ftz_f32(float x) {
    uint32_t u = mkw_f2u(x);
    if ((u & 0x7FFFFFFFu) < 0x00800000u) {
        return mkw_u2f(u & 0x80000000u);
    }
    return x;
}

static MK_HD void ftz_v3(MkwVec3 *v) {
    v->x = ftz_f32(v->x);
    v->y = ftz_f32(v->y);
    v->z = ftz_f32(v->z);
}

static MK_HD void trigger_respawn(MkwKart *k, const MkwCourse *c) {
    if (c->num_jgpts == 0) {
        mkw_bit_clr(&k->st, MK_ST_TRIGGER_RESPAWN);
        return;
    }
    const MkwJgpt *jg = &c->jgpts[0];
    for (uint32_t i = 0; i < c->num_jgpts; i++) {
        if (c->jgpts[i].id == (int16_t)k->race.respawn_id) {
            jg = &c->jgpts[i];
            break;
        }
    }

    bool auto_drift = mkw_bit_on(&k->st, MK_ST_AUTO_DRIFT);
    mkw_dyn_init(k);
    mkw_susp_init(k);
    mkw_collide_init(k);
    mkw_state_init(k);
    mkw_move_init(k);
    k->pull_path.area_id = -1;
    k->pull_path.road_speed_decay = 1.0f;
    k->pull_path.distance = -1.0f;
    k->pull_path.current_idx = -1;
    k->pull_path.incoming_idx = -1;
    k->pull_path.rail_id = -1;
    if (auto_drift) {
        mkw_bit_set(&k->st, MK_ST_AUTO_DRIFT);
    }

    MkwVec3 rpos = jg->pos;
    rpos.y += 700.0f;
    MkwVec3 rrot_deg = {0.0f, jg->rot_deg.y, 0.0f};
    MkwQuat rrot = mkw_q_from_rpy_deg(rrot_deg);

    k->dyn.pos = rpos;
    k->dyn.main_rot = rrot;
    k->dyn.full_rot = rrot;
    mkw_phys_update_pose(k);
    mkw_collide_set_hitbox_last_pos(k);
    k->phys.pos = k->dyn.pos;
    k->phys.vel = k->dyn.vel;
    k->move.dir = k->phys.z_axis;
    k->move.vel1_dir = k->phys.z_axis;
    k->move.landing_dir = k->phys.z_axis;
    k->move.up = k->phys.y_axis;
    k->move.smoothed_up = k->phys.y_axis;
    k->dyn.top = k->move.up;

    k->race.item_id = MKW_ITEM_NONE;
    k->race.item_count = 0;
    k->race.extra_i[3] = 0;
    k->race.extra_i[4] = 0;
    k->race.extra_i[5] = 0;
    k->race.extra_i[6] = 0;
    k->move.extra_i[0] &= ~(1 << 0);
    mkw_bit_clr(&k->st, MK_ST_TRIGGER_RESPAWN);
    mkw_bit_set(&k->st, MK_ST_IN_RESPAWN);
}

static MK_HD void race_calc_in_respawn(MkwKart *k) {
    k->dyn.pos.y -= 1.5f;
    k->dyn.no_gravity = 1;
    if (++k->race.extra_i[3] > 110) {
        mkw_bit_clr(&k->st, MK_ST_IN_RESPAWN);
        mkw_bit_set(&k->st, MK_ST_AFTER_RESPAWN);
        mkw_bit_set(&k->st, MK_ST_RESPAWN_KILL_Y);
        k->race.extra_i[3] = 0;
        k->move.extra_i[0] |= (1 << 0);
        k->dyn.no_gravity = 0;
    }
}

static MK_HD void race_calc_respawn_boost(MkwKart *k) {
    if (mkw_bit_on(&k->st, MK_ST_AFTER_RESPAWN)) {
        if (mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND)) {
            if (k->race.extra_i[4] > 0) {
                if (!mkw_bit_on(&k->st, MK_ST_BEFORE_RESPAWN) && !mkw_bit_on(&k->st, MK_ST_IN_ACTION)) {
                    if (!k->move.boost_active[0] || k->move.boost_mt_timer < 30) {
                        k->move.boost_mt_timer = 30;
                        k->move.boost_active[0] = 1;
                        mkw_bit_set(&k->st, MK_ST_BOOST);
                    }
                    k->race.extra_i[6] = 30;
                }
            } else {
                k->race.extra_i[5] = 4;
            }
            mkw_bit_clr(&k->st, MK_ST_AFTER_RESPAWN);
            k->move.extra_i[0] &= ~(1 << 0);
        }
        if (k->race.extra_i[4] > 0) k->race.extra_i[4]--;
        if ((k->move.extra_i[0] & (1 << 0)) && mkw_bit_on(&k->st, MK_ST_ACCELERATE_START)) {
            k->race.extra_i[4] = 4;
            k->move.extra_i[0] &= ~(1 << 0);
        }
    } else {
        if (k->race.extra_i[5] > 0) {
            if (mkw_bit_on(&k->st, MK_ST_ACCELERATE_START)) {
                if (!mkw_bit_on(&k->st, MK_ST_BEFORE_RESPAWN) && !mkw_bit_on(&k->st, MK_ST_IN_ACTION)) {
                    if (!k->move.boost_active[0] || k->move.boost_mt_timer < 30) {
                        k->move.boost_mt_timer = 30;
                        k->move.boost_active[0] = 1;
                        mkw_bit_set(&k->st, MK_ST_BOOST);
                    }
                    k->race.extra_i[6] = 30;
                }
                k->race.extra_i[5] = 0;
            }
            if (k->race.extra_i[5] > 0) k->race.extra_i[5]--;
        } else {
            mkw_bit_clr(&k->st, MK_ST_RESPAWN_KILL_Y);
        }
    }
    if (k->race.extra_i[6] > 0) k->race.extra_i[6]--;
}

static MK_HD bool race_calc_belt_road_vel(const MkwCourse *c, uint32_t race_timer, uint16_t attr,
                                          MkwVec3 pos, MkwVec3 *out_vel) {
    uint16_t variant = (attr >> 5) & 7u;
    for (uint32_t i = 0; i < c->num_gobjs; ++i) {
        const MkwGobj *g = &c->gobjs[i];
        if (g->id == 0x25au) { /* BeltEasy */
            if (variant == 2u) { *out_vel = (MkwVec3){20.0f, 0.0f, 0.0f}; return true; }
            if (variant == 3u) { *out_vel = (MkwVec3){-20.0f, 0.0f, 0.0f}; return true; }
        } else if (g->id == 0x25bu) { /* BeltCrossing */
            if (variant == 0u) { *out_vel = (MkwVec3){-28.0f, 0.0f, 0.0f}; return true; }
            if (variant == 1u) { *out_vel = (MkwVec3){28.0f, 0.0f, 0.0f}; return true; }
        } else if (g->id == 0x25cu) { /* BeltCurveA */
            if (variant == 4u || variant == 5u) {
                float dx = pos.x - g->pos.x;
                float dz = pos.z - g->pos.z;
                MkwVec3 tan_vel = {dz, 0.0f, -dx};
                bool start_fwd = (g->settings[1] == 1);
                uint32_t ch1 = (uint32_t)g->settings[2] * 60u;
                uint32_t ch2 = (uint32_t)g->settings[3] * 60u;
                bool fwd = (race_timer <= ch1) ? start_fwd :
                           (race_timer <= ch2) ? !start_fwd : start_fwd;
                int32_t d1 = (int32_t)race_timer - (int32_t)ch1;
                int32_t d2 = (int32_t)race_timer - (int32_t)ch2;
                uint32_t a1 = (uint32_t)(d1 < 0 ? -d1 : d1);
                uint32_t a2 = (uint32_t)(d2 < 0 ? -d2 : d2);
                uint32_t delta = (a1 < a2) ? a1 : a2;
                float ang_spd = (delta > 60u) ? 0.006f : (0.006f * (float)delta / 60.0f);
                float sign = (variant == 4u) ? (fwd ? 1.0f : -1.0f) : (fwd ? -1.0f : 1.0f);
                *out_vel = mkw_v3_scale(tan_vel, sign * ang_spd);
                return true;
            }
        }
    }
    const MkwGobj *best_esc = NULL;
    float best_d2 = 1e30f;
    for (uint32_t i = 0; i < c->num_gobjs; ++i) {
        const MkwGobj *g = &c->gobjs[i];
        if (g->id != 0x25eu) continue;
        MkwVec3 d = mkw_v3_sub(pos, g->obj_center);
        float max_r = g->obj_radius + 300.0f;
        float d2 = mkw_v3_sqlen(d);
        if (d2 <= max_r * max_r && d2 < best_d2) {
            best_d2 = d2;
            best_esc = g;
        }
    }
    if (best_esc) {
        const MkwGobj *g = best_esc;
        float sp0 = 0.15f * (float)(int16_t)g->settings[1] / 100.0f;
        float sp1 = 0.15f * (float)(int16_t)g->settings[3] / 100.0f;
        float sp2 = 0.15f * (float)(int16_t)g->settings[5] / 100.0f;
        int32_t st0 = (int32_t)g->settings[2] * 60;
        int32_t st1 = (int32_t)g->settings[4] * 60;
        float stop0 = (float)st0 - 240.0f, stop1 = (float)st1 - 240.0f;
        float start0 = (float)st0 + 50.0f, start1 = (float)st1 + 50.0f;
        float ft = (float)race_timer;
        float spd = sp2;
        if (ft < stop0) spd = sp0;
        else if ((int32_t)race_timer < st0) spd = sp0 * (float)(st0 - (int32_t)race_timer) / 240.0f;
        else if (ft <= start0) spd = 0.0f;
        else if (ft < 240.0f + start0) spd = sp1 * (ft - start0) / 240.0f;
        else if (ft < stop1) spd = sp1;
        else if ((int32_t)race_timer < st1) spd = sp1 * (float)(st1 - (int32_t)race_timer) / 240.0f;
        else if (ft <= start1) spd = 0.0f;
        else if (ft < 240.0f + start1) spd = sp2 * (ft - start1) / 240.0f;
        MkwVec3 rot_rad = mkw_v3_scale(g->rot_deg, 3.14159265358979323846f / 180.0f);
        MkwMat34 esc_m;
        float sx = mkw_sinf(rot_rad.x), cx = mkw_cosf(rot_rad.x);
        float sy = mkw_sinf(rot_rad.y), cy = mkw_cosf(rot_rad.y);
        float sz = mkw_sinf(rot_rad.z), cz = mkw_cosf(rot_rad.z);
        esc_m.m[0][0] = cy * cz; esc_m.m[0][1] = sx * sy * cz - cx * sz; esc_m.m[0][2] = cx * sy * cz + sx * sz; esc_m.m[0][3] = 0.0f;
        esc_m.m[1][0] = cy * sz; esc_m.m[1][1] = sx * sy * sz + cx * cz; esc_m.m[1][2] = cx * sy * sz - sx * cz; esc_m.m[1][3] = 0.0f;
        esc_m.m[2][0] = -sy;     esc_m.m[2][1] = sx * cy;                esc_m.m[2][2] = cx * cy;                esc_m.m[2][3] = 0.0f;
        MkwVec3 step_dims = mkw_m34_mul_vec(&esc_m, (MkwVec3){0.0f, 10.0f, -30.0f});
        *out_vel = mkw_v3_scale(step_dims, spd);
        return true;
    }
    return false;
}

static MK_HD void race_m34_make_rt(MkwMat34 *m, MkwVec3 rot_rad, MkwVec3 pos) {
    float sx = mkw_sinf(rot_rad.x), cx = mkw_cosf(rot_rad.x);
    float sy = mkw_sinf(rot_rad.y), cy = mkw_cosf(rot_rad.y);
    float sz = mkw_sinf(rot_rad.z), cz = mkw_cosf(rot_rad.z);
    float sx_sy = sx * sy, cx_sy = cx * sy;
    m->m[0][0] = cy * cz;
    m->m[0][1] = sx_sy * cz - cx * sz;
    m->m[0][2] = cx_sy * cz + sx * sz;
    m->m[0][3] = pos.x;
    m->m[1][0] = cy * sz;
    m->m[1][1] = sx_sy * sz + cx * cz;
    m->m[1][2] = cx_sy * sz - sx * cz;
    m->m[1][3] = pos.y;
    m->m[2][0] = -sy;
    m->m[2][1] = sx * cy;
    m->m[2][2] = cx * cy;
    m->m[2][3] = pos.z;
}

static MK_HD bool race_m34_ps_inverse(const MkwMat34 *src, MkwMat34 *dst) {
    float det = src->m[0][0] * src->m[1][1] * src->m[2][2]
              + src->m[0][1] * src->m[1][2] * src->m[2][0]
              + src->m[0][2] * src->m[1][0] * src->m[2][1]
              - src->m[2][0] * src->m[1][1] * src->m[0][2]
              - src->m[1][0] * src->m[0][1] * src->m[2][2]
              - src->m[0][0] * src->m[2][1] * src->m[1][2];
    if (det == 0.0f) return false;
    float inv = 1.0f / det;
    dst->m[0][0] = (src->m[1][1] * src->m[2][2] - src->m[2][1] * src->m[1][2]) * inv;
    dst->m[0][1] = (src->m[0][2] * src->m[2][1] - src->m[2][2] * src->m[0][1]) * inv;
    dst->m[0][2] = (src->m[0][1] * src->m[1][2] - src->m[1][1] * src->m[0][2]) * inv;
    dst->m[1][0] = (src->m[1][2] * src->m[2][0] - src->m[2][2] * src->m[1][0]) * inv;
    dst->m[1][1] = (src->m[0][0] * src->m[2][2] - src->m[2][0] * src->m[0][2]) * inv;
    dst->m[1][2] = (src->m[0][2] * src->m[1][0] - src->m[1][2] * src->m[0][0]) * inv;
    dst->m[2][0] = (src->m[1][0] * src->m[2][1] - src->m[2][0] * src->m[1][1]) * inv;
    dst->m[2][1] = (src->m[0][1] * src->m[2][0] - src->m[2][1] * src->m[0][0]) * inv;
    dst->m[2][2] = (src->m[0][0] * src->m[1][1] - src->m[1][0] * src->m[0][1]) * inv;
    dst->m[0][3] = -(dst->m[0][0] * src->m[0][3] + dst->m[0][1] * src->m[1][3] + dst->m[0][2] * src->m[2][3]);
    /* fix translation using src */
    float tx = src->m[0][3], ty = src->m[1][3], tz = src->m[2][3];
    dst->m[0][3] = -(dst->m[0][0] * tx + dst->m[0][1] * ty + dst->m[0][2] * tz);
    dst->m[1][3] = -(dst->m[1][0] * tx + dst->m[1][1] * ty + dst->m[1][2] * tz);
    dst->m[2][3] = -(dst->m[2][0] * tx + dst->m[2][1] * ty + dst->m[2][2] * tz);
    return true;
}

static MK_HD MkwVec3 race_crane_disp(const MkwGobj *g, uint32_t pf) {
    uint32_t x_per = (g->settings[1] > 2u) ? (uint32_t)g->settings[1] : 2u;
    uint32_t y_per = (g->settings[4] > 2u) ? (uint32_t)g->settings[4] : 2u;
    uint32_t xt = g->settings[3], yt = 0u;
    for (uint32_t st = 0; st < pf; ++st) {
        if (yt++ > y_per) yt = 0u;
        if (xt++ > x_per) xt = 0u;
    }
    float xd = mkw_cosf((2.0f * 3.141592741f / (float)x_per) * (float)xt) * (float)g->settings[2];
    float yd = mkw_cosf((2.0f * 3.141592741f / (float)y_per) * (float)yt) * (float)g->settings[5];
    return mkw_q_rotate(g->obj_q, (MkwVec3){xd, yd, 0.0f});
}

static MK_HD float race_bulldozer_off_x(const MkwGobj *g, uint32_t t) {
    uint32_t t_off = (uint32_t)g->settings[3] * 2u;
    uint32_t per = (g->settings[2] > 2u) ? (uint32_t)g->settings[2] : 2u;
    uint32_t rest = (uint32_t)g->settings[4];
    uint32_t full_per = per + rest * 2u;
    uint32_t half_per = full_per / 2u;
    uint32_t ph = (t_off + t) % full_per;
    if (ph >= half_per - rest) {
        if (ph < half_per) ph = per / 2u;
        else if (ph < full_per - rest) ph -= rest;
        else ph = per;
    }
    float ang_freq = (2.0f * 3.141592741f) / (float)per;
    float off_x = (float)g->settings[1] * (1.0f + mkw_cosf(ang_freq * (float)ph)) * 0.5f;
    return (g->id == 0x1f9u) ? -off_x : off_x;
}

static MK_HD bool race_calc_moving_obj_kcl_vel(const MkwCourse *c, uint32_t t, uint32_t pf,
                                               const MkwGobj *g, MkwVec3 pos, MkwVec3 prev_pos,
                                               float rad, MkwVec3 *out_rv) {
    if (g->obj_kcl_idx < 0) return false;
    if (g->id != 0x1f7u && g->id != 0x1f8u && g->id != 0x1f9u && g->id != 0x1fbu && g->id != 0x1fcu) return false;

    MkwVec3 rot_rad = {
        g->rot_deg.x * 0.017453292f,
        g->rot_deg.y * 0.017453292f,
        g->rot_deg.z * 0.017453292f
    };
    MkwMat34 tm;
    race_m34_make_rt(&tm, rot_rad, (MkwVec3){0.0f, 0.0f, 0.0f});

    MkwVec3 disp = {0.0f, 0.0f, 0.0f};
    MkwVec3 disp_p = {0.0f, 0.0f, 0.0f};
    if (g->id == 0x1f7u) {
        int32_t z_per = (int16_t)g->settings[1] > 2 ? (int32_t)(int16_t)g->settings[1] : 2;
        int32_t y_per = (int16_t)g->settings[4] > 2 ? (int32_t)(int16_t)g->settings[4] : 2;
        float z_amp = (float)(int16_t)g->settings[2];
        float y_amp = (float)(int16_t)g->settings[5];
        int32_t phase = (int16_t)g->settings[3];
        float tz = (float)(((int32_t)t + phase) % z_per);
        float ty = (float)((int32_t)t % y_per);
        float z_off = mkw_cosf((2.0f * 3.141592741f / (float)z_per) * tz) * z_amp;
        float y_off = mkw_cosf((2.0f * 3.141592741f / (float)y_per) * ty) * y_amp;
        disp = mkw_m34_mul_vec(&tm, (MkwVec3){0.0f, y_off, z_off});
        uint32_t tp = (t > 0u) ? (t - 1u) : 0u;
        float tzp = (float)(((int32_t)tp + phase) % z_per);
        float typ = (float)((int32_t)tp % y_per);
        float z_off_p = mkw_cosf((2.0f * 3.141592741f / (float)z_per) * tzp) * z_amp;
        float y_off_p = mkw_cosf((2.0f * 3.141592741f / (float)y_per) * typ) * y_amp;
        disp_p = mkw_m34_mul_vec(&tm, (MkwVec3){0.0f, y_off_p, z_off_p});
    } else if (g->id == 0x1fbu) {
        disp = race_crane_disp(g, (pf > 0u) ? (pf - 1u) : 0u);
        disp_p = race_crane_disp(g, (pf > 1u) ? (pf - 2u) : 0u);
    } else if (g->id == 0x1fcu) {
        uint32_t rest_end = (uint32_t)g->settings[1] * 60u;
        uint32_t shake_end = rest_end + (uint32_t)g->settings[2] * 60u;
        uint32_t quake_end = shake_end + (uint32_t)g->settings[7] + 1u;
        if (t >= quake_end + 100u) return false;
        for (int ki = 0; ki < 2; ++ki) {
            uint32_t tk = (ki == 0) ? t : ((t > 0u) ? (t - 1u) : 0u);
            float dy = 0.0f;
            if (tk >= rest_end && tk < shake_end) {
                int32_t step = (int32_t)(tk - rest_end) % 8 + 1;
                if (step > 4) step = 4 - step;
                dy = 5.0f * (float)step;
            } else if (tk >= quake_end && tk < quake_end + 100u) {
                dy = -10.0f * (float)(tk - quake_end);
            } else if (tk >= quake_end + 100u) {
                dy = -1000.0f;
            }
            if (ki == 0) disp.y = dy;
            else disp_p.y = dy;
        }
    } else {
        disp.x = race_bulldozer_off_x(g, t);
        disp_p.x = race_bulldozer_off_x(g, (t > 0u) ? (t - 1u) : 0u);
    }

    MkwVec3 gpos = mkw_v3_add(g->pos, disp);
    MkwVec3 gcenter = mkw_v3_add(g->obj_center, disp);
    MkwVec3 d = mkw_v3_sub(pos, gcenter);
    float max_r = g->obj_radius + rad + 250.0f;
    if (mkw_v3_sqlen(d) > max_r * max_r) return false;
    float s = (g->scale.y != 0.0f) ? g->scale.y : 1.0f;
    float inv_s = 1.0f / s;
    MkwMat34 obj_mtx, obj_inv_mtx;
    race_m34_make_rt(&obj_mtx, rot_rad, gpos);
    if (!race_m34_ps_inverse(&obj_mtx, &obj_inv_mtx)) return false;
    MkwVec3 lp = mkw_v3_scale(mkw_m34_mul_pos(&obj_inv_mtx, pos), inv_s);
    MkwVec3 lprev = (prev_pos.y > 1e29f) ? prev_pos :
                    mkw_v3_scale(mkw_m34_mul_pos(&obj_inv_mtx, prev_pos), inv_s);
    MkwVec3 opush;
    MkwColInfo oinfo;
    mkw_kcl_check_sphere_full_push(&c->obj_kcls[g->obj_kcl_idx], lp, lprev,
                                   rad * inv_s, 0x20E80FFFu, &opush, &oinfo);
    if (!oinfo.hit_floor && g->id == 0x1fcu && g->obj_kcl_alts[0] >= 0 &&
        t >= (uint32_t)g->settings[1] * 60u) {
        mkw_kcl_check_sphere_full_push(&c->obj_kcls[g->obj_kcl_alts[0]], lp, lprev,
                                       rad * inv_s, 0x20E80FFFu, &opush, &oinfo);
    }
    if (!oinfo.hit_floor) return false;
    MkwVec3 gpos_p = mkw_v3_add(g->pos, disp_p);
    *out_rv = mkw_v3_sub(gpos, gpos_p);
    return true;
}

static MK_HD void calc_moving_obj(MkwKart *k, const MkwCourse *c, const MkwVec3 wheel_prev[4]) {
    uint16_t tire_cnt = k->param.tire_count;
    if (tire_cnt > 4) tire_cnt = 4;
    for (uint16_t i = 0; i < tire_cnt; ++i) {
        if (!k->wheels[i].has_floor) continue;
        if (k->wheels[i].col_flags & (1u << 21)) {
            uint16_t mr_attr = k->wheels[i].kcl_attr;
            if ((mr_attr & 0x1Fu) != 21u) {
                float wr = k->param.bsp.wheels[k->wheels[i].extra_i[0]].sphere_radius;
                MkwVec3 mr_push;
                MkwColInfo mr_info;
                mkw_kcl_check_sphere_full_push(&c->kcl, k->wheels[i].col_pos,
                                               wheel_prev[i], wr, (1u << 21),
                                               &mr_push, &mr_info);
                if (mr_info.hit_floor) mr_attr = mr_info.floor_attr;
            }
            MkwVec3 rv;
            if ((mr_attr & 0x1Fu) == 21u &&
                race_calc_belt_road_vel(c, k->race.race_timer, mr_attr, k->wheels[i].col_pos, &rv)) {
                if (k->col.moving_obj_col_count == 0) {
                    k->col.obj_vel = (MkwVec3){0.0f, 0.0f, 0.0f};
                }
                k->col.moving_obj_col_count++;
                k->col.obj_vel = mkw_v3_add(k->col.obj_vel, rv);
            }
        }
        for (uint32_t gi = 0; gi < c->num_gobjs; ++gi) {
            MkwVec3 rv;
            if (race_calc_moving_obj_kcl_vel(c, k->race.race_timer, k->race.player_frame,
                                             &c->gobjs[gi], k->wheels[i].col_pos,
                                             wheel_prev[i],
                                             k->param.bsp.wheels[i].sphere_radius, &rv)) {
                if (k->col.moving_obj_col_count == 0) {
                    k->col.obj_vel = (MkwVec3){0.0f, 0.0f, 0.0f};
                }
                k->col.moving_obj_col_count++;
                k->col.obj_vel = mkw_v3_add(k->col.obj_vel, rv);
            }
        }
    }

    if (k->col.moving_obj_col_count == 0) {
        float scalar = (k->st.airtime < 20) ? 1.0f : 0.9f;
        float f = (k->col.floor_col_count != 0) ? 0.7f : scalar;
        k->dyn.moving_obj_vel = mkw_v3_scale(k->dyn.moving_obj_vel, f);
    } else if (k->col.floor_col_count > 0) {
        MkwVec3 avg = mkw_v3_scale(k->col.obj_vel, 1.0f / (float)k->col.floor_col_count);
        k->dyn.moving_obj_vel = mkw_v3_add(k->dyn.moving_obj_vel,
                                           mkw_v3_scale(mkw_v3_sub(avg, k->dyn.moving_obj_vel), 0.2f));
    }
}

static MK_HD bool area_test(const MkwArea *a, MkwVec3 pos) {
    MkwVec3 diff = mkw_v3_sub(a->pos, pos);
    if (mkw_v3_dot(diff, diff) > a->sq_bounding_radius) {
        return false;
    }
    MkwVec3 rel = mkw_v3_sub(pos, a->pos);
    if (a->shape == 0) {
        float u = mkw_v3_dot(rel, a->up);
        if (u > a->dimensions.y || u < 0.0f) return false;
        float r = mkw_v3_dot(rel, a->right);
        if (r > a->dimensions.x || r < -a->dimensions.x) return false;
        float f = mkw_v3_dot(rel, a->forward);
        if (f > a->dimensions.z || f < -a->dimensions.z) return false;
        return true;
    } else {
        if (mkw_v3_dot(rel, a->up) > a->dimensions.y) return false;
        float f = a->ellipse_aspect_ratio * mkw_v3_dot(rel, a->forward);
        float r = mkw_v3_dot(rel, a->right);
        if (r * r + f * f < a->ellipse_radius_sq) return false;
        return true;
    }
}

static MK_HD int16_t get_current_area_id(const MkwCourse *c, int16_t cur_id, MkwVec3 pos) {
    if (c->num_areas == 0) return -1;
    if (cur_id >= 0 && (uint32_t)cur_id < c->num_areas && area_test(&c->areas[cur_id], pos)) {
        return cur_id;
    }
    for (uint32_t i = 0; i < c->num_areas; i++) {
        if (area_test(&c->areas[i], pos)) {
            return c->areas[i].index;
        }
    }
    return -1;
}

static MK_HD void pull_path_calc_point_change(MkwKart *k, const MkwCourse *c, const MkwPotiRoute *route) {
    if (k->pull_path.current_idx == k->pull_path.incoming_idx) return;
    int16_t idx = k->pull_path.incoming_idx;
    if (idx < 0 || (uint16_t)(idx + 1) >= route->count) return;
    const MkwPotiPoint *pts = &c->poti_points[route->start];
    MkwVec3 cur_pos = pts[idx].pos;
    MkwVec3 next_pos = pts[idx + 1].pos;
    k->pull_path.pull_speed = (float)pts[idx].setting[0];
    uint16_t pull_influence = pts[idx + 1].setting[1];

    k->pull_path.pull_dir = mkw_v3_norm(mkw_v3_sub(next_pos, cur_pos), NULL);
    if (pull_influence == 1 || pull_influence == 2) {
        MkwVec3 ey = {0.0f, 1.0f, 0.0f};
        if (mkw_v3_dot(ey, k->pull_path.pull_dir) == 1.0f) {
            k->pull_path.pull_dir = (MkwVec3){0.0f, 0.0f, 0.0f};
        } else {
            MkwVec3 nrm = mkw_v3_norm(mkw_v3_cross(ey, k->pull_path.pull_dir), NULL);
            if (pull_influence == 1) {
                nrm = mkw_v3_scale(nrm, -1.0f);
            }
            k->pull_path.pull_dir = nrm;
        }
    }
    k->pull_path.current_idx = k->pull_path.incoming_idx;
}

static MK_HD void pull_path_change_point(MkwKart *k, const MkwCourse *c, const MkwPotiRoute *route,
                                         int16_t idx, float dist) {
    if ((k->pull_path.distance >= 0.0f || dist >= 3000.0f) && dist >= k->pull_path.distance) {
        return;
    }
    k->pull_path.incoming_idx = idx;
    k->pull_path.distance = dist;
    k->pull_path.regional_idx = idx;
    pull_path_calc_point_change(k, c, route);
}

static MK_HD bool pull_path_search(const MkwCourse *c, const MkwPotiRoute *route,
                                   MkwVec3 kart_pos, int16_t tracker_idx, int dir_mode,
                                   int16_t *out_idx, MkwVec3 *out_pt, MkwVec3 *out_dir) {
    int16_t p, cur, n;
    if (dir_mode == 0) {
        *out_idx = tracker_idx; p = -1; cur = 0; n = 1;
    } else if (dir_mode == 1) {
        *out_idx = (int16_t)(tracker_idx + 1); p = 0; cur = 1; n = 2;
    } else {
        *out_idx = (int16_t)(tracker_idx - 1); p = -2; cur = -1; n = 0;
    }
    int16_t ci = (int16_t)(tracker_idx + cur);
    int16_t ni = (int16_t)(tracker_idx + n);
    if (ci < 0 || (uint16_t)ci >= route->count) return false;
    if (ni < 0 || (uint16_t)ni >= route->count) return false;

    const MkwPotiPoint *pts = &c->poti_points[route->start];
    MkwVec3 cur_pos = pts[ci].pos;
    MkwVec3 next_pos = pts[ni].pos;

    MkwVec3 back = mkw_v3_norm(mkw_v3_sub(cur_pos, next_pos), NULL);
    MkwVec3 front = mkw_v3_scale(back, -1.0f);

    int16_t pi = (int16_t)(tracker_idx + p);
    if (pi >= 0 && (uint16_t)pi < route->count) {
        back = mkw_v3_norm(mkw_v3_sub(pts[pi].pos, cur_pos), NULL);
    }

    float back_d = -mkw_v3_dot(back, cur_pos);
    float front_d = -mkw_v3_dot(front, next_pos);
    if ((back_d + mkw_v3_dot(back, kart_pos)) <= 0.0f &&
        (front_d + mkw_v3_dot(front, kart_pos)) <= 0.0f) {
        *out_pt = cur_pos;
        *out_dir = front;
        return true;
    }
    return false;
}

static MK_HD float pull_path_get_dist(MkwVec3 kart_pos, MkwVec3 pt, MkwVec3 dir) {
    MkwVec3 diff = mkw_v3_sub(kart_pos, pt);
    float dist = mkw_sqrtf(mkw_v3_dot(diff, diff));
    float x = mkw_v3_dot(diff, dir);
    if (x < 0.0f) x = -x;
    float sq = dist * dist - x * x;
    return sq > 0.0f ? mkw_sqrtf(sq) : 0.0f;
}

static MK_HD void pull_path_calc(MkwKart *k, const MkwCourse *c) {
    int16_t prev_area = k->pull_path.area_id;
    k->pull_path.area_id = get_current_area_id(c, prev_area, k->dyn.pos);
    if (k->pull_path.area_id < 0) {
        k->pull_path.current_idx = -1;
        k->pull_path.incoming_idx = -1;
        k->pull_path.pull_dir = (MkwVec3){0.0f, 0.0f, 0.0f};
        return;
    }
    const MkwArea *area = &c->areas[k->pull_path.area_id];
    if (area->rail_id < 0 || (uint32_t)area->rail_id >= c->num_poti_routes) return;
    const MkwPotiRoute *route = &c->poti_routes[area->rail_id];
    if (route->count < 2) return;

    if (prev_area < 0 || prev_area != k->pull_path.area_id) {
        k->pull_path.distance = -1.0f;
        k->pull_path.current_idx = -1;
        k->pull_path.incoming_idx = -1;
        k->pull_path.pull_dir = (MkwVec3){0.0f, 0.0f, 0.0f};
        k->pull_path.pull_speed = 0.0f;
        k->pull_path.max_pull_speed = 0.0f;
        k->pull_path.rail_id = area->rail_id;
        if (route->count > 2) {
            k->pull_path.global_idx = 0;
            k->pull_path.regional_idx = 0;
        } else {
            k->pull_path.incoming_idx = 0;
            pull_path_calc_point_change(k, c, route);
        }
        k->pull_path.road_speed_decay = 0.9f + 0.001f * (float)area->params[0];
        k->pull_path.max_pull_speed = (float)area->params[1];
    }

    if (route->count > 2) {
        int16_t idx;
        MkwVec3 pt, dir;
        if (pull_path_search(c, route, k->dyn.pos, k->pull_path.global_idx, 0, &idx, &pt, &dir)) {
            pull_path_change_point(k, c, route, idx, pull_path_get_dist(k->dyn.pos, pt, dir));
        }
        if ((uint16_t)(++k->pull_path.global_idx) >= (uint16_t)(route->count - 1)) {
            k->pull_path.global_idx = 0;
        }

        if (k->pull_path.incoming_idx >= 0) {
            if (pull_path_search(c, route, k->dyn.pos, k->pull_path.regional_idx, 0, &idx, &pt, &dir)) {
                pull_path_change_point(k, c, route, idx, pull_path_get_dist(k->dyn.pos, pt, dir));
            } else {
                k->pull_path.distance = -1.0f;
                if (pull_path_search(c, route, k->dyn.pos, k->pull_path.regional_idx, 1, &idx, &pt, &dir)) {
                    pull_path_change_point(k, c, route, idx, pull_path_get_dist(k->dyn.pos, pt, dir));
                } else if (pull_path_search(c, route, k->dyn.pos, k->pull_path.regional_idx, 2, &idx, &pt, &dir)) {
                    pull_path_change_point(k, c, route, idx, pull_path_get_dist(k->dyn.pos, pt, dir));
                }
            }
        }
    }
}

static MK_HD void apply_moving_water_variant(MkwKart *k, uint16_t attr) {
    uint16_t variant = (attr >> 5) & 7u;
    bool decay_speed = (variant == 2u || variant == 3u);
    bool disable_accel = (variant == 1u || variant == 3u);
    bool vertical = (variant == 3u);
    bool sticky_road = (variant == 1u);
    mkw_bit_chg(&k->st, MK_ST_MOVING_WATER_DECAY_SPEED, decay_speed);
    mkw_bit_chg(&k->st, MK_ST_DISABLE_ACCEL, disable_accel);
    mkw_bit_chg(&k->st, MK_ST_MOVING_WATER_VERTICAL, vertical);
    mkw_bit_chg(&k->st, MK_ST_MOVING_WATER_STICKY_ROAD, sticky_road);
}

static MK_HD void clear_moving_water_bits(MkwKart *k) {
    mkw_bit_clr(&k->st, MK_ST_MOVING_WATER_DECAY_SPEED);
    mkw_bit_clr(&k->st, MK_ST_DISABLE_ACCEL);
    mkw_bit_clr(&k->st, MK_ST_MOVING_WATER_VERTICAL);
    mkw_bit_clr(&k->st, MK_ST_MOVING_WATER_STICKY_ROAD);
}

static inline MK_HD MkwVec3 race_v3_perp_in_plane(MkwVec3 v, MkwVec3 n, bool normalise) {
    float d = mkw_v3_dot(v, n);
    if (d == 1.0f || d == -1.0f) {
        return (MkwVec3){0.0f, 0.0f, 0.0f};
    }
    float _x = (n.z * v.x - n.x * v.z) * n.z - (n.x * v.y - n.y * v.x) * n.y;
    float _y = (n.x * v.y - n.y * v.x) * n.x - (n.y * v.z - n.z * v.y) * n.z;
    float _z = (n.y * v.z - n.z * v.y) * n.y - (n.z * v.x - n.x * v.z) * n.x;
    MkwVec3 ret = {_x, _y, _z};
    if (normalise) {
        ret = mkw_v3_norm(ret, NULL);
    }
    return ret;
}

static MK_HD void calc_moving_water(MkwKart *k, const MkwCourse *c) {
    if (k->col.moving_water_col_count > 0) {
        apply_moving_water_variant(k, k->col.floor_kcl_attr);
    } else if ((k->col.extra_i[6] & (1 << 0)) != 0) {
        clear_moving_water_bits(k);
    }

    uint16_t tire_cnt = k->param.tire_count;
    if (tire_cnt > 4) tire_cnt = 4;
    for (uint16_t i = 0; i < tire_cnt; ++i) {
        if (k->wheels[i].has_floor) {
            if (k->wheels[i].col_flags & (1u << 11)) {
                uint16_t mw_attr = k->wheels[i].kcl_attr;
                if ((mw_attr & 0x1Fu) != 11u) {
                    const MkwBspWheel *bw = &k->param.bsp.wheels[k->wheels[i].extra_i[0]];
                    MkwVec3 mw_push;
                    MkwColInfo mw_info;
                    mkw_kcl_check_sphere_full_push(&c->kcl, k->wheels[i].tire_pos,
                                                   k->wheels[i].tire_last_pos, bw->sphere_radius,
                                                   (1u << 11), &mw_push, &mw_info);
                    if (mw_info.hit_floor) mw_attr = mw_info.floor_attr;
                }
                k->col.moving_water_col_count++;
                apply_moving_water_variant(k, mw_attr);
            } else {
                clear_moving_water_bits(k);
            }
        }
    }

    if (k->col.moving_water_col_count > 0) {
        float ratio = (k->col.floor_col_count > 0)
            ? ((float)k->col.moving_water_col_count / (float)k->col.floor_col_count) : 1.0f;
        MkwVec3 dir = race_v3_perp_in_plane(k->pull_path.pull_dir, k->move.smoothed_up, true);
        if (!mkw_bit_on(&k->st, MK_ST_MOVING_WATER_DECAY_SPEED)) {
            MkwVec3 vel = mkw_v3_scale(mkw_v3_scale(dir, k->pull_path.pull_speed), ratio);
            k->pull_path.phys_moving_road_vel = mkw_v3_add(
                k->pull_path.phys_moving_road_vel,
                mkw_v3_scale(mkw_v3_sub(vel, k->pull_path.phys_moving_road_vel), 0.2f));
            k->dyn.moving_road_vel = k->pull_path.phys_moving_road_vel;
        } else {
            MkwVec3 vel = mkw_v3_scale(dir, k->pull_path.pull_speed);
            k->pull_path.phys_moving_road_vel = mkw_v3_add(k->pull_path.phys_moving_road_vel, vel);
            float sq = mkw_v3_dot(k->pull_path.phys_moving_road_vel, k->pull_path.phys_moving_road_vel);
            if (sq > 1.1920929e-7f) {
                float len = 0.0f;
                k->pull_path.phys_moving_road_vel = mkw_v3_norm(k->pull_path.phys_moving_road_vel, &len);
                float spd = (len < k->pull_path.max_pull_speed) ? len : k->pull_path.max_pull_speed;
                k->pull_path.phys_moving_road_vel = mkw_v3_scale(k->pull_path.phys_moving_road_vel, spd);
                k->dyn.moving_road_vel = k->pull_path.phys_moving_road_vel;
            }
        }
    } else {
        float air_scalar = mkw_bit_on(&k->st, MK_ST_MOVING_WATER_STICKY_ROAD) ? 0.5f : 1.0f;
        if (c->is_koopa_cape && mkw_bit_on(&k->st, MK_ST_MOVING_WATER_DECAY_SPEED)) {
            air_scalar = 0.3f;
        }
        float f = (k->col.floor_col_count > 0) ? 0.7f : air_scalar;
        k->pull_path.phys_moving_road_vel = mkw_v3_scale(k->pull_path.phys_moving_road_vel, f);
        k->pull_path.phys_moving_road_vel.y = 0.0f;
        k->dyn.moving_road_vel = k->pull_path.phys_moving_road_vel;
    }

    if (mkw_bit_on(&k->st, MK_ST_MOVING_WATER_STICKY_ROAD)) {
        MkwVec3 dir = race_v3_perp_in_plane(k->pull_path.pull_dir, k->move.smoothed_up, true);
        k->dyn.moving_road_vel.y = dir.y * 50.0f;
    }
}

static MK_HD bool race_calc_rejection(MkwKart *k, const MkwCourse *c) {
    if (!c || c->kcl.num_prisms == 0) {
        mkw_bit_clr(&k->st, 75);
        return false;
    }
    mkw_bit_clr(&k->st, 75);
    MkwVec3 body_up = k->phys.y_axis;
    MkwVec3 local_d0 = mkw_q_rotate(k->dyn.main_rot, (MkwVec3){0.0f, 1.0f, 0.0f});
    MkwVec3 world_up_pos = mkw_v3_add(k->dyn.pos, mkw_v3_scale(body_up, 100.0f));
    float pos_scalar = 100.0f;
    float radius = 100.0f;

    for (int i = 0; i < 2; ++i) {
        MkwVec3 world_pos = mkw_v3_add(k->dyn.pos, mkw_v3_scale(local_d0, -pos_scalar));
        MkwVec3 push = {0.0f, 0.0f, 0.0f};
        MkwColInfo info;
        mkw_kcl_check_sphere_full_push(&c->kcl, world_pos, world_up_pos, radius,
                                       0xB0E82DFFu, &push, &info);
        if (info.surface_flags == 0 && !info.hit_floor && !info.hit_wall && !info.hit_wall3) {
            if (i == 0) pos_scalar = 0.0f;
            continue;
        }

        MkwVec3 tangent_off = {0.0f, 0.0f, 0.0f};
        bool ok = false;
        if (info.surface_flags & 0x80002000u) {
            if (info.hit_wall && (((info.wall_attr >> 5) & 7u) == 0u)) {
                tangent_off = info.wall_nrm;
                mkw_bit_set(&k->st, 75);
                ok = true;
            }
        }
        if (!ok && (info.surface_flags & (1u << 28))) {
            if (info.hit_wall) {
                tangent_off = info.wall_nrm;
                mkw_bit_set(&k->st, 75);
                ok = true;
            }
        }
        if (!ok && info.hit_floor && (info.floor_attr & (1u << 14))) {
            tangent_off = info.floor_nrm;
            ok = true;
        }
        if (!ok) continue;

        MkwVec3 tangent_up = mkw_v3_sub(tangent_off, k->move.up);
        k->move.up = mkw_v3_add(k->move.up, tangent_up);
        k->move.smoothed_up = k->move.up;

        bool bvar15 = (tangent_off.y < -0.17f);
        if (bvar15 || k->dyn.ext_vel.y < 0.0f || mkw_bit_on(&k->st, 75)) {
            float neg_r = -radius;
            MkwVec3 toff = mkw_v3_add(info.tangent_off, world_pos);
            float y_offset = k->param.bsp.initial_y_pos;
            float abs_spd = (k->move.speed < 0.0f) ? -k->move.speed : k->move.speed;
            float speed_scalar = bvar15 ? 1.0f : (float)((double)(abs_spd * 0.01f) - 0.3);
            if (speed_scalar < 0.0f) speed_scalar = 0.0f;
            if (speed_scalar > 1.0f) speed_scalar = 1.0f;

            MkwVec3 pos_offset = mkw_v3_add(mkw_v3_add(toff, mkw_v3_scale(tangent_off, neg_r)),
                                            mkw_v3_scale(tangent_off, y_offset));
            pos_offset.y += k->move.hop_pos_y;
            pos_offset = mkw_v3_sub(pos_offset, k->dyn.pos);
            k->dyn.pos = mkw_v3_add(k->dyn.pos, mkw_v3_scale(pos_offset, speed_scalar));
        }

        MkwVec3 local_13c = race_v3_perp_in_plane(k->move.last_dir, k->move.smoothed_up, true);
        k->move.dir = local_13c;
        k->move.vel1_dir = local_13c;
        return true;
    }

    return false;
}

#if defined(__CUDACC__)
#define MKW_STEP_IMPL_ATTR
#else
#define MKW_STEP_IMPL_ATTR __attribute__((noinline)) /* keep float ops behind the FP-mode switch */
#endif
static MKW_STEP_IMPL_ATTR MK_HD void step_kart_impl(MkwKart *k, const MkwCourse *c, MkwPadIn pad);

/* The game runs with the Gekko FPSCR non-IEEE bit, which Dolphin maps to host
 * flush-to-zero + denormals-are-zero: live Dolphin keeps dir_y pinned just above
 * FLT_MIN (0x0098xxxx) on flat ground where IEEE math drifts into denormals
 * (gv2 T=808, yf T=765). Emulate it per step on the host; CUDA builds need -ftz=true. */
#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(__i386__))
#include <xmmintrin.h>
__attribute__((noinline)) void mkw_step_kart(MkwKart *k, const MkwCourse *c, MkwPadIn pad) {
    unsigned int csr = _mm_getcsr();
    _mm_setcsr(csr | 0x8040u); /* FTZ | DAZ */
    step_kart_impl(k, c, pad);
    _mm_setcsr(csr);
}
#elif !defined(__CUDACC__) && defined(__aarch64__)
__attribute__((noinline)) void mkw_step_kart(MkwKart *k, const MkwCourse *c, MkwPadIn pad) {
    uint64_t fpcr;
    __asm__ __volatile__("mrs %0, fpcr" : "=r"(fpcr));
    __asm__ __volatile__("msr fpcr, %0" : : "r"(fpcr | (1ull << 24))); /* FZ */
    step_kart_impl(k, c, pad);
    __asm__ __volatile__("msr fpcr, %0" : : "r"(fpcr));
}
#else
MK_HD void mkw_step_kart(MkwKart *k, const MkwCourse *c, MkwPadIn pad) {
    step_kart_impl(k, c, pad);
}
#endif

static MKW_STEP_IMPL_ATTR MK_HD void step_kart_impl(MkwKart *k, const MkwCourse *c, MkwPadIn pad) {
    /* 1. RaceManager::calc() */
    k->race.player_frame++;
    race_player_calc(k, c);

    if (k->race.stage == MKW_STAGE_INTRO) {
        if (++k->race.extra_i[0] >= 172) {
            k->race.stage = MKW_STAGE_COUNTDOWN;
        }
    } else if (k->race.stage == MKW_STAGE_COUNTDOWN) {
        if (++k->race.race_timer >= 240) {
            k->race.stage = MKW_STAGE_RACE;
        }
    } else if (k->race.stage >= MKW_STAGE_RACE) {
        k->race.race_timer++;
    }
    mkw_kcl_set_time(k->race.race_timer, k->race.player_frame);

    /* ObjectDirector::calc() -> advance rail-following objects */
    for (uint32_t ri = 0; ri < k->race.num_rail_objs; ri++) {
        MkwRailObjState *ro = &k->race.rail_objs[ri];
        if (!ro->active) continue;
        const MkwGobj *g = &c->gobjs[ro->gobj_idx];
        const MkwPotiRoute *rt = &c->poti_routes[g->route_id];
        const MkwPotiPoint *pts = &c->poti_points[rt->start];
        int16_t cnt = (int16_t)rt->count;
        bool is_osc = (rt->settings[1] == 1);

        ro->seg_t += ro->seg_vel;
        ro->pos = mkw_v3_add(mkw_v3_scale(pts[ro->curr_idx].pos, 1.0f - ro->seg_t),
                             mkw_v3_scale(pts[ro->next_idx].pos, ro->seg_t));
        if (ro->seg_t > 1.0f) {
            if (ro->forward) {
                ro->curr_idx++;
                ro->next_idx++;
            } else {
                ro->curr_idx--;
                ro->next_idx--;
            }
            if (!is_osc) {
                if (ro->next_idx == cnt) ro->next_idx = 0;
                if (ro->curr_idx == cnt) ro->curr_idx = 0;
            }
            bool reached_end = !is_osc ? (ro->next_idx == cnt)
                                       : (ro->forward ? (ro->next_idx == cnt) : (ro->next_idx == -1));
            if (reached_end) {
                ro->seg_t = 0.0f;
                if (is_osc) {
                    ro->next_idx = ro->forward ? (ro->next_idx - 2) : (ro->next_idx + 2);
                    ro->forward = !ro->forward;
                }
            } else {
                float prev_len = ro->vel_len;
                ro->curr_vel = mkw_v3_sub(pts[ro->next_idx].pos, pts[ro->curr_idx].pos);
                ro->vel_len = mkw_v3_len(ro->curr_vel);
                ro->seg_t = (ro->vel_len > 1.1920929e-7f) ? (((ro->seg_t - 1.0f) * prev_len) / ro->vel_len) : 0.0f;
                if (ro->seg_t > 1.0f) ro->seg_t = 0.99f;
            }
            ro->curr_vel = mkw_v3_sub(pts[ro->next_idx].pos, pts[ro->curr_idx].pos);
            ro->vel_len = mkw_v3_len(ro->curr_vel);
            if (g->id == 0x0d7u) {
                ro->curr_speed = (float)pts[ro->curr_idx].setting[1];
            }
            ro->seg_vel = (ro->vel_len > 1.1920929e-7f) ? (ro->curr_speed / ro->vel_len) : 0.0f;
        }
    }

    /* ObjectBasabasaDummy::calc() + ObjectBasabasa::calc() */
    for (uint32_t bi = 0; bi < (uint32_t)k->race.num_basa_bats; bi++) {
        MkwBasaBat *bat = &k->race.basa_bats[bi];
        if (!bat->active) continue;
        const MkwBasaSpawner *sp = &k->race.basa_spawners[bat->spawner_idx];
        const MkwGobj *g = &c->gobjs[sp->gobj_idx];
        const MkwPotiRoute *rt = &c->poti_routes[g->route_id];
        const MkwPotiPoint *pts = &c->poti_points[rt->start];
        float spd = (float)g->settings[0];
        MkwVec3 cur_pos, tan_dir;
        if (rt->settings[0] == 1u && rt->count >= 3u) {
            const MkwSplineTrans *tr = &c->spline_trans[rt->start + bat->curr_idx];
            float st = 0.0f;
            for (uint16_t i = 0; i < 9u; i++) {
                if (tr->pct[i] <= bat->seg_t && tr->pct[i + 1u] > bat->seg_t) {
                    st = 0.1f * (float)i + 0.1f * (bat->seg_t - tr->pct[i]) / (tr->pct[i + 1u] - tr->pct[i]);
                    break;
                }
            }
            if (tr->pct[9] <= bat->seg_t && 1.0f >= bat->seg_t) {
                st = 0.9f + 0.1f * (bat->seg_t - tr->pct[9]) / (1.0f - tr->pct[9]);
            }
            float dt = 1.0f - st;
            cur_pos = mkw_v3_scale(tr->p0, dt * dt * dt);
            cur_pos = mkw_v3_add(cur_pos, mkw_v3_scale(tr->p1, 3.0f * st * (dt * dt)));
            cur_pos = mkw_v3_add(cur_pos, mkw_v3_scale(tr->p2, 3.0f * (st * st) * dt));
            cur_pos = mkw_v3_add(cur_pos, mkw_v3_scale(tr->p3, st * st * st));
            MkwVec3 c1 = mkw_v3_add(mkw_v3_sub(mkw_v3_add(mkw_v3_scale(tr->p0, -1.0f), mkw_v3_scale(tr->p1, 3.0f)), mkw_v3_scale(tr->p2, 3.0f)), tr->p3);
            MkwVec3 c2 = mkw_v3_add(mkw_v3_sub(mkw_v3_scale(tr->p0, 3.0f), mkw_v3_scale(tr->p1, 6.0f)), mkw_v3_scale(tr->p2, 3.0f));
            MkwVec3 c3 = mkw_v3_add(mkw_v3_scale(tr->p0, -3.0f), mkw_v3_scale(tr->p1, 3.0f));
            tan_dir = mkw_v3_add(mkw_v3_add(mkw_v3_scale(mkw_v3_scale(c1, 3.0f), st * st), mkw_v3_scale(mkw_v3_scale(c2, 2.0f), st)), c3);
            tan_dir = v3_normalise2(tan_dir);
            bat->seg_t += spd * tr->length_inv;
            if (bat->seg_t > 1.0f) {
                float next_t = bat->seg_t - 1.0f;
                uint16_t prev_curr = bat->curr_idx;
                bat->curr_idx++;
                bat->next_idx++;
                if (bat->next_idx >= rt->count) {
                    bat->active = 0;
                    continue;
                }
                bat->seg_t = next_t * c->spline_trans[rt->start + prev_curr].length *
                             c->spline_trans[rt->start + bat->curr_idx].length_inv;
                if (bat->seg_t > 1.0f) bat->seg_t = 0.99f;
            }
        } else {
            bat->seg_t += (bat->vel_len > 1.1920929e-7f) ? (spd / bat->vel_len) : 0.0f;
            cur_pos = mkw_v3_add(mkw_v3_scale(pts[bat->curr_idx].pos, 1.0f - bat->seg_t),
                                 mkw_v3_scale(pts[bat->next_idx].pos, bat->seg_t));
            if (bat->seg_t > 1.0f) {
                bat->curr_idx++;
                bat->next_idx++;
                if (bat->next_idx >= rt->count) {
                    bat->active = 0;
                    continue;
                }
                float prev_len = bat->vel_len;
                MkwVec3 cv = mkw_v3_sub(pts[bat->next_idx].pos, pts[bat->curr_idx].pos);
                bat->vel_len = mkw_v3_len(cv);
                bat->seg_t = (bat->vel_len > 1.1920929e-7f)
                    ? (((bat->seg_t - 1.0f) * prev_len) / bat->vel_len) : 0.0f;
            }
            tan_dir = mkw_v3_norm(mkw_v3_sub(pts[bat->next_idx].pos, pts[bat->curr_idx].pos), NULL);
        }
        MkwVec3 z = tan_dir;
        if ((z.y < 0.0f ? -z.y : z.y) < 0.001f) z.y = 0.001f;
        MkwVec3 h = {tan_dir.x, 0.0f, tan_dir.z};
        h = v3_normalise2(h);
        MkwVec3 x = mkw_v3_cross(h, z);
        if (z.y > 0.0f) x = mkw_v3_scale(x, -1.0f);
        x = v3_normalise2(x);
        MkwVec3 y = mkw_v3_cross(z, x);
        bat->up = y;
        bat->pos = mkw_v3_add(cur_pos, mkw_v3_add(mkw_v3_scale(x, bat->off_x),
                                                  mkw_v3_scale(y, bat->off_y)));
    }
    for (uint32_t si = 0; si < (uint32_t)k->race.num_basa_spawners; si++) {
        MkwBasaSpawner *sp = &k->race.basa_spawners[si];
        const MkwGobj *g = &c->gobjs[sp->gobj_idx];
        if (k->race.race_timer <= (uint32_t)g->settings[6]) continue;
        uint32_t per_grp = (uint32_t)g->settings[2];
        uint32_t target = (uint32_t)g->settings[1] +
                          (uint32_t)sp->bat_spacing * ((uint32_t)sp->bats_active % per_grp);
        if ((uint32_t)sp->cycle_timer == target) {
            MkwBasaBat *bat = &k->race.basa_bats[sp->bat_start + sp->bats_active++];
            const MkwPotiRoute *rt = &c->poti_routes[g->route_id];
            const MkwPotiPoint *pts = &c->poti_points[rt->start];
            bat->curr_idx = 0;
            bat->next_idx = 1;
            bat->seg_t = 0.0f;
            bat->active = 1;
            bat->pos = pts[0].pos;
            bat->vel_len = mkw_v3_len(mkw_v3_sub(pts[1].pos, pts[0].pos));
            k->race.rng_x = 0x690379B2B2E3D431ULL * k->race.rng_x + 0x508EBDU;
            k->race.rng_x = 0x690379B2B2E3D431ULL * k->race.rng_x + 0x508EBDU;
            bat->off_y = c->basa_init_y_range * ((1.0f / 4294967296.0f) * (float)(uint32_t)(k->race.rng_x >> 32));
            k->race.rng_x = 0x690379B2B2E3D431ULL * k->race.rng_x + 0x508EBDU;
            bat->off_x = c->basa_init_x_range * ((1.0f / 4294967296.0f) * (float)(uint32_t)(k->race.rng_x >> 32)) -
                         c->basa_init_x_range * 0.5f;
            if (((uint32_t)sp->bats_active % per_grp) == 0u) {
                sp->cycle_timer = (uint16_t)((uint32_t)sp->bat_spacing * per_grp);
            }
        }
        sp->bats_active = (uint8_t)((uint32_t)sp->bats_active % (uint32_t)sp->num_bats);
        sp->cycle_timer++;
    }

    /* ObjectWoodboxWSub::calc() then ObjectWoodboxW::calc() */
    for (uint32_t wi = 0; wi < (uint32_t)k->race.num_woodbox_boxes; wi++) {
        MkwWoodboxWBox *wb = &k->race.woodbox_boxes[wi];
        if (!wb->active) continue;
        const MkwWoodboxWSpawner *sp = &k->race.woodbox_spawners[wb->spawner_idx];
        const MkwGobj *g = &c->gobjs[sp->gobj_idx];
        const MkwPotiRoute *rt = &c->poti_routes[g->route_id];
        const MkwPotiPoint *pts = &c->poti_points[rt->start];
        int16_t cnt = (int16_t)rt->count;
        bool is_osc = (rt->settings[1] == 1);
        float base_spd = (float)g->settings[0];

        wb->curr_speed = (1.0f - wb->seg_t) * wb->curr_pt_vel + wb->seg_t * wb->next_pt_vel;
        wb->seg_vel = (wb->vel_len > 1.1920929e-7f) ? (wb->curr_speed / wb->vel_len) : 0.0f;
        wb->seg_t += wb->seg_vel;
        wb->pos = mkw_v3_add(mkw_v3_scale(pts[wb->curr_idx].pos, 1.0f - wb->seg_t),
                             mkw_v3_scale(pts[wb->next_idx].pos, wb->seg_t));
        if (wb->seg_t > 1.0f) {
            if (wb->forward) {
                wb->curr_idx++;
                wb->next_idx++;
            } else {
                wb->curr_idx--;
                wb->next_idx--;
            }
            if (!is_osc) {
                if (wb->next_idx == cnt) wb->next_idx = 0;
                if (wb->curr_idx == cnt) wb->curr_idx = 0;
            }
            bool reached_end = !is_osc ? (wb->next_idx == cnt)
                                       : (wb->forward ? (wb->next_idx == cnt) : (wb->next_idx == -1));
            if (reached_end) {
                wb->active = 0;
                wb->seg_t = 0.0f;
                if (is_osc) {
                    wb->next_idx = wb->forward ? (wb->next_idx - 2) : (wb->next_idx + 2);
                    wb->forward = !wb->forward;
                }
            } else {
                float prev_len = wb->vel_len;
                wb->vel_len = mkw_v3_len(mkw_v3_sub(pts[wb->next_idx].pos, pts[wb->curr_idx].pos));
                wb->seg_t = (wb->vel_len > 1.1920929e-7f) ? (((wb->seg_t - 1.0f) * prev_len) / wb->vel_len) : 0.0f;
                if (wb->seg_t > 1.0f) wb->seg_t = 0.99f;
            }
            if (wb->active) {
                wb->curr_pt_vel = (pts[wb->curr_idx].setting[0] != 0u) ? (float)pts[wb->curr_idx].setting[0] : base_spd;
                bool at_end = !is_osc ? (wb->next_idx == cnt)
                                      : (wb->forward ? (wb->next_idx == cnt) : (wb->next_idx == -1));
                wb->next_pt_vel = (!at_end && pts[wb->next_idx].setting[0] != 0u)
                                  ? (float)pts[wb->next_idx].setting[0] : base_spd;
                wb->vel_len = mkw_v3_len(mkw_v3_sub(pts[wb->next_idx].pos, pts[wb->curr_idx].pos));
                wb->seg_vel = (wb->vel_len > 1.1920929e-7f) ? (wb->curr_speed / wb->vel_len) : 0.0f;
            }
        }
    }
    for (uint32_t si = 0; si < (uint32_t)k->race.num_woodbox_spawners; si++) {
        MkwWoodboxWSpawner *sp = &k->race.woodbox_spawners[si];
        if (--sp->spawn_timer >= 1) continue;
        sp->spawn_timer = (int16_t)sp->spawn_interval;
        const MkwGobj *g = &c->gobjs[sp->gobj_idx];
        const MkwPotiRoute *rt = &c->poti_routes[g->route_id];
        const MkwPotiPoint *pts = &c->poti_points[rt->start];
        MkwWoodboxWBox *wb = &k->race.woodbox_boxes[sp->box_start + sp->next_box];
        wb->active = 1;
        wb->curr_idx = 0;
        wb->next_idx = 1;
        wb->forward = 1;
        wb->seg_t = 0.0f;
        wb->pos = pts[0].pos;
        float base_spd = (float)g->settings[0];
        wb->vel_len = mkw_v3_len(mkw_v3_sub(pts[1].pos, pts[0].pos));
        wb->curr_speed = base_spd;
        wb->seg_vel = (wb->vel_len > 1.1920929e-7f) ? (base_spd / wb->vel_len) : 0.0f;
        wb->curr_pt_vel = base_spd;
        wb->next_pt_vel = base_spd;
        sp->next_box = (uint8_t)((sp->next_box + 1u) % sp->box_count);
    }

    /* 2. KartObjectManager::calc() -> KartSub::calcPass0() + calcPass1() */
    mkw_collide_update_status(k);
    if (mkw_bit_on(&k->st, MK_ST_WALL_COL_START) &&
        k->col.wall_kcl_attr != 0xFFFFu &&
        (k->col.wall_kcl_attr & 0x1Fu) == 30u &&
        ((k->col.wall_kcl_attr >> 5) & 7u) == 0u &&
        !mkw_bit_on(&k->st, MK_ST_TRIGGER_RESPAWN) &&
        !mkw_bit_on(&k->st, MK_ST_IN_ACTION) &&
        !mkw_bit_on(&k->st, MK_ST_CANNON_START)) {
        action_start(k, 2);
    }
    k->col.tangent_off = (MkwVec3){0.0f, 0.0f, 0.0f};
    k->col.movement = (MkwVec3){0.0f, 0.0f, 0.0f};

    if (mkw_bit_on(&k->st, MK_ST_CANNON_START)) {
        mkw_collide_set_hitbox_last_pos(k);
        for (int i = 0; i < 4; i++) {
            k->wheels[i].tire_last_pos = k->dyn.pos;
        }
    }

    mkw_state_calc(k, pad);
    if (pad._pad == 1 && !(k->race.stage == 0 || (k->race.stage == 1 && k->race.race_timer == 0) || k->race.stage >= 4)) {
        /* RKG ghost inputs store pre-quantized 0..14 stick nibbles directly (KPadGhostController::calcImpl). */
        float sx = ((float)(uint8_t)pad.stick_x - 7.0f) / 7.0f;
        float sy = ((float)(uint8_t)pad.stick_y - 7.0f) / 7.0f;
        if (k->race.stage >= 2) {
            if (!mkw_bit_on(&k->st, MK_ST_IN_ACTION) &&
                !mkw_bit_on(&k->st, MK_ST_BEFORE_RESPAWN) &&
                !mkw_bit_on(&k->st, MK_ST_CANNON_START) &&
                !mkw_bit_on(&k->st, MK_ST_IN_CANNON) &&
                !mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER)) {
                k->st.stick_x = sx;
                k->st.stick_y = sy;
                mkw_bit_clr(&k->st, MK_ST_STICK_LEFT);
                mkw_bit_clr(&k->st, MK_ST_STICK_RIGHT);
                if (!mkw_bit_on(&k->st, MK_ST_REJECT_ROAD_TRIGGER)) {
                    if (sx < 0.0f) mkw_bit_set(&k->st, MK_ST_STICK_LEFT);
                    else if (sx > 0.0f) mkw_bit_set(&k->st, MK_ST_STICK_RIGHT);
                }
            }
        } else if (k->race.stage == 1) {
            k->st.stick_x = sx;
            k->st.stick_y = sy;
        }
    }
    if (mkw_bit_on(&k->st, MK_ST_TRIGGER_RESPAWN)) {
        trigger_respawn(k, c);
    }
    bool in_respawn = mkw_bit_on(&k->st, MK_ST_IN_RESPAWN);
    if (!in_respawn) {
        race_calc_respawn_boost(k);
    }
    if (mkw_bit_on(&k->st, MK_ST_IN_ACTION) && k->action.current_action != 0) {
        float sf = (k->race.stage >= 2) ? k->move.speed_fix : 0.0f;
        k->move.speed = (k->move.speed + sf) * k->action.calc_speed_mult;
        if (k->race.stage >= 2) k->move.speed_fix = 0.0f;
    }
    mkw_move_calc(k, c);
    if (in_respawn) {
        race_calc_in_respawn(k);
    }
    action_calc(k);
    pull_path_calc(k, c);
    ftz_v3(&k->dyn.ext_vel);
    ftz_v3(&k->dyn.int_vel);

    /* stage < MKW_STAGE_RACE velocity clamping is already performed inside mkw_move_calc */

    if (mkw_bit_on(&k->st, MK_ST_SKIP_WHEEL_CALC)) {
        for (int i = 0; i < 4; i++) {
            k->wheels[i].tire_last_pos = k->dyn.pos;
        }
    } else {
        bool was_reject_trigger = mkw_bit_on(&k->st, MK_ST_REJECT_ROAD_TRIGGER) &&
                                  !mkw_bit_on(&k->st, MK_ST_IN_ACTION);
        mkw_dyn_calc(k, 1.0f, k->move.hard_speed_limit, !mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND));
        if (was_reject_trigger) {
            bool did_reject = race_calc_rejection(k, c);
            if (!mkw_bit_on(&k->st, 75) && !did_reject) {
                mkw_bit_clr(&k->st, MK_ST_REJECT_ROAD_TRIGGER);
                mkw_bit_clr(&k->st, 75);
            }
        }
    }

    /* KartState::resetEjection() at start of KartSub::calcPass1() */
    mkw_bit_clr(&k->st, MK_ST_HALFPIPE_RAMP);
    mkw_bit_clr(&k->st, MK_ST_REJECT_ROAD);

    k->col.obj_tangent_off = (MkwVec3){0.0f, 0.0f, 0.0f};
    k->col.obj_wall_nrm = (MkwVec3){0.0f, 0.0f, 0.0f};
    k->col.obj_wall_flags = 0;
    calc_object_collision(k, c, &k->col.obj_tangent_off, &k->col.obj_wall_nrm, &k->col.obj_wall_flags);
    k->dyn.pos = mkw_v3_add(k->dyn.pos, k->col.obj_tangent_off);

    mkw_collide_calc(k, c);
    {
        int had_body_floor = (k->col.extra_i[6] & 1) != 0;
        MkwVec3 wheel_prev[4] = {0};
        for (int wi = 0; wi < 4; ++wi) {
            wheel_prev[wi] = mkw_bit_on(&k->st, MK_ST_SOFT_WALL_SUSP) ? k->dyn.pos : k->wheels[wi].col_pos;
        }
        mkw_susp_calc_all(k, c);
        float pre_rebound_ext_vel_y = k->dyn.ext_vel.y;
        mkw_collide_post_susp(k);
        {
            uint16_t tc = k->param.tire_count;
            if (tc > 4) tc = 4;
            for (uint16_t wi = 0; wi < tc; ++wi) {
                if (k->wheels[wi].has_floor && (k->wheels[wi].col_flags & (1u << 7)) &&
                    (k->wheels[wi].kcl_attr & 0x1Fu) != 7u) {
                    const MkwBspWheel *bw = &k->param.bsp.wheels[k->wheels[wi].extra_i[0]];
                    MkwVec3 bpush;
                    MkwColInfo binfo;
                    mkw_kcl_check_sphere_full_push(&c->kcl, k->wheels[wi].col_pos, wheel_prev[wi],
                                                   bw->sphere_radius, (1u << 7), &bpush, &binfo);
                    if (binfo.hit_floor) {
                        k->col.extra_i[6] = (k->col.extra_i[6] & ~0xF00) | (1 << 11) |
                                            ((int32_t)((binfo.floor_attr >> 5) & 7u) << 8);
                    }
                }
            }
        }
        calc_moving_obj(k, c, wheel_prev);
        calc_moving_water(k, c);
        /* In Kinoko KartSub::calcPass1, wheel overtravel calcRebound runs BEFORE calcSuspension.
         * When calcRebound raises ext_vel.y > 5.0f, calcSuspension clamps f_linear.y = 0.0f. */
        if (!had_body_floor && (k->col.extra_i[6] & 1) != 0 &&
            pre_rebound_ext_vel_y <= 5.0f && k->dyn.ext_vel.y > 5.0f) {
            k->dyn.total_force.y = 0.0f;
        }
    }

    /* 3. ItemDirector::calc() */
    item_director_calc(k, pad);

    ftz_v3(&k->dyn.ext_vel);
    ftz_v3(&k->dyn.int_vel);
    ftz_v3(&k->dyn.vel);
    ftz_v3(&k->dyn.ang_vel0);
    ftz_v3(&k->dyn.ang_vel2);
    k->race.rng_x = 0x690379B2B2E3D431ULL * k->race.rng_x + 0x508EBDU;
}

MK_HD void mkw_export_raw(const MkwKart *k, uint32_t w[MKW_NF]) {
    memset(w, 0, sizeof(uint32_t) * MKW_NF);
    w[MKW_F_RACE_TIMER]          = k->race.race_timer;
    w[MKW_F_STAGE]               = k->race.stage;
    w[MKW_F_PLAYER_FRAME]        = k->race.player_frame;
    w[MKW_F_CHECKPOINT_WORD]     = (uint32_t)k->race.checkpoint_id;
    w[MKW_F_LAP_WORD]            = ((uint32_t)(uint16_t)k->race.current_lap << 16) |
                                   ((uint32_t)(uint8_t)k->race.max_lap << 8) |
                                   (uint32_t)(uint8_t)k->race.current_kcp;
    w[MKW_F_RACE_COMPLETION]     = mkw_f2u(k->race.race_completion);
    w[MKW_F_RACE_COMPLETION_MAX] = mkw_f2u(k->race.race_completion_max);
    w[MKW_F_LAP_COMPLETION]      = mkw_f2u(k->race.lap_completion);
    w[MKW_F_POSITION_WORD]       = ((uint32_t)k->race.position << 24) |
                                   ((uint32_t)k->race.respawn_id << 16);
    w[MKW_F_KCP_WORD]            = ((uint32_t)(uint8_t)k->race.max_kcp << 24);
    w[MKW_F_RMP_FLAGS]           = k->race.rmp_flags;

    w[MKW_F_INPUT_WORD]          = ((uint32_t)k->st.buttons << 16) | (uint32_t)k->st.raw_buttons;
    w[MKW_F_STICK_X]             = mkw_f2u(k->st.stick_x);
    w[MKW_F_STICK_Y]             = mkw_f2u(k->st.stick_y);

    w[MKW_F_POS_X]               = mkw_f2u(k->dyn.pos.x);
    w[MKW_F_POS_Y]               = mkw_f2u(k->dyn.pos.y);
    w[MKW_F_POS_Z]               = mkw_f2u(k->dyn.pos.z);
    w[MKW_F_VEL_X]               = mkw_f2u(k->dyn.vel.x);
    w[MKW_F_VEL_Y]               = mkw_f2u(k->dyn.vel.y);
    w[MKW_F_VEL_Z]               = mkw_f2u(k->dyn.vel.z);
    w[MKW_F_ROT_X]               = mkw_f2u(k->dyn.full_rot.x);
    w[MKW_F_ROT_Y]               = mkw_f2u(k->dyn.full_rot.y);
    w[MKW_F_ROT_Z]               = mkw_f2u(k->dyn.full_rot.z);
    w[MKW_F_ROT_W]               = mkw_f2u(k->dyn.full_rot.w);
    w[MKW_F_SPEED]               = mkw_f2u(k->move.speed);

    w[MKW_F_SOFT_SPEED_LIMIT]    = mkw_f2u(k->move.soft_speed_limit);
    w[MKW_F_DIR_X]               = mkw_f2u(k->move.dir.x);
    w[MKW_F_DIR_Y]               = mkw_f2u(k->move.dir.y);
    w[MKW_F_DIR_Z]               = mkw_f2u(k->move.dir.z);
    w[MKW_F_OUTSIDE_DRIFT_ANGLE] = mkw_f2u(k->move.outside_drift_angle);
    w[MKW_F_SPEED_RATIO_CAPPED]  = mkw_f2u(k->move.speed_ratio_capped);
    w[MKW_F_KCL_SPEED_FACTOR]    = mkw_f2u(k->move.kcl_speed_factor);
    w[MKW_F_HOP_STICK_X]         = (uint32_t)k->move.hop_stick_x;
    w[MKW_F_HOP_FRAME]           = (uint32_t)k->move.hop_frame;
    w[MKW_F_DRIFT_WORD]          = ((uint32_t)(uint16_t)k->move.drift_state << 16) |
                                   (uint32_t)(uint16_t)k->move.mt_charge;
    w[MKW_F_SMT_WORD]            = ((uint32_t)(uint16_t)k->move.smt_charge << 16) |
                                   (uint32_t)(uint16_t)k->move.mt_boost_timer;
    w[MKW_F_BOOST_MT_WORD]       = ((uint32_t)(uint16_t)k->move.boost_mt_timer << 16);
    w[MKW_F_BOOST_MUSHROOM_WORD] = ((uint32_t)(uint16_t)k->move.boost_mush_timer << 16);
    w[MKW_F_BOOST_TRICK_WORD]    = ((uint32_t)(uint16_t)k->move.boost_trick_timer << 16);
    w[MKW_F_BOOST_TYPES_WORD]    = ((uint32_t)k->move.boost_types << 16);

    w[MKW_F_STATE0]              = k->st.bits[0];
    w[MKW_F_STATE1]              = k->st.bits[1];
    w[MKW_F_STATE2]              = k->st.bits[2];
    w[MKW_F_STATE3]              = k->st.bits[3];
    w[MKW_F_AIRTIME]             = k->st.airtime;
    w[MKW_F_START_BOOST_CHARGE]  = mkw_f2u(k->st.start_boost_charge);
    w[MKW_F_ITEM_ID]             = (uint32_t)k->race.item_id;
    w[MKW_F_ITEM_COUNT]          = (uint32_t)k->race.item_count;
}

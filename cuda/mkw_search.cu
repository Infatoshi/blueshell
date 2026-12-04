/*
 * mkw_search.cu -- pure-CUDA Mario Kart Wii Time Trial search engine.
 *
 *   --mode beam       item-stratified receding-horizon beam search + local polish
 *   --mode goexplore  archive-based Go-Explore shortcut discovery + local polish
 *
 * Every GPU rollout runs the exact 0-ULP MK_HD simulator (unity-included from
 * ../src via the same sed-generated build/ *_cuda.c copies used by mkw_cuda.cu).
 * The only difference: build/kcl_search.c turns kcl.c's single __device__
 * race_timer/player_frame global into a per-thread __shared__ slot, so
 * thousands of karts at different frames can step concurrently without racing.
 *
 * Tape indexing: after mkw_init_kart, MKW_INTRO_STEPS (172) zero-input steps
 * bring the kart to stage 1 / race_timer 0. Tape pad i is applied on the step
 * that advances race_timer i -> i+1 (pads 0..239 = countdown, 240.. = race).
 * finish_frame = race_timer after the step on which stage became 4.
 */
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include <algorithm>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#define MKW_SEARCH_BLOCK 128

extern "C" {
#include "mkw_types.h"
}

#include "mkw_ftz.cuh"

namespace mkw_dev {
#include "build/math_cuda.c"
#include "build/kcl_search.c"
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

/* CPU reference (gcc -ffp-contract=off objects from ../build) */
extern "C" {
int  mkw_load_course(MkwCourse *c, const char *disc_root, const char *course_szs);
void mkw_free_course(MkwCourse *c);
int  mkw_load_param(MkwParam *p, const char *disc_root, uint32_t driver_id,
                    uint32_t vehicle_id, uint32_t auto_drift);
void mkw_init_kart(MkwKart *k, const MkwCourse *c, const MkwParam *p);
void mkw_step_kart(MkwKart *k, const MkwCourse *c, MkwPadIn pad);
void mkw_export_raw(const MkwKart *k, uint32_t out_w[MKW_NF]);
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

#define MKW_INTRO_STEPS 172u
#define MKW_RACE_START  240u
#define MKW_STAGE_DONE  4u

/* ------------------------------------------------------------------------- */
/* Exact GC PADStatus inverse table: [x_idx 0..14][y_idx 0..14] -> raw s8 x,y */
/* (same table as the PufferLib ocean env's mkw.h)                           */
/* ------------------------------------------------------------------------- */
#define MKW_STICK_S8_INIT { \
    {{-101,-63},{-101,-63},{-101,-63},{-101,-63},{-101,-52},{-101,-37},{-103,-23},{-127,  0},{-101, 37},{-101, 52},{-101, 63},{-101, 63},{-101, 63},{-101, 63},{-101, 63}}, \
    {{ -97,-90},{ -97,-90},{ -97,-90},{-103,-68},{ -64,-37},{ -64,-28},{ -68,-16},{ -64,  0},{ -64, 28},{ -64, 37},{-103, 68},{ -97, 90},{ -97, 90},{ -97, 90},{ -97, 90}}, \
    {{ -82,-105},{ -82,-105},{ -97,-96},{ -55,-46},{ -55,-37},{ -55,-28},{ -59,-16},{ -55,  0},{ -55, 28},{ -55, 37},{ -55, 46},{ -96, 96},{ -83,103},{ -83,103},{ -83,103}}, \
    {{ -59,-105},{ -72,-99},{ -46,-55},{ -46,-46},{ -46,-37},{ -46,-28},{ -50,-16},{ -46,  0},{ -46, 28},{ -46, 37},{ -46, 46},{ -46, 55},{ -73, 97},{ -59,104},{ -59,104}}, \
    {{ -47,-106},{ -37,-64},{ -37,-55},{ -37,-46},{ -37,-37},{ -37,-28},{ -41,-16},{ -37,  0},{ -37, 28},{ -37, 37},{ -37, 46},{ -37, 55},{ -37, 64},{ -45,107},{ -45,107}}, \
    {{ -31,-107},{ -28,-64},{ -28,-55},{ -28,-46},{ -28,-37},{ -28,-28},{ -32,-16},{ -28,  0},{ -28, 28},{ -28, 37},{ -28, 46},{ -28, 55},{ -28, 64},{ -33,106},{ -27, 87}}, \
    {{ -21,-105},{ -23,-61},{ -23,-52},{ -23,-43},{ -23,-34},{ -23,-25},{ -19,-20},{ -19,  0},{ -23, 25},{ -23, 34},{ -23, 43},{ -23, 52},{ -23, 61},{ -20, 73},{ -26,102}}, \
    {{   0,-127},{   0,-64},{   0,-55},{   0,-46},{   0,-37},{   0,-28},{   0,-19},{   0,  0},{   0, 28},{   0, 37},{   0, 46},{   0, 55},{   0, 64},{   0, 73},{   0,127}}, \
    {{  37,-101},{  28,-64},{  28,-55},{  28,-46},{  28,-37},{  28,-28},{  25,-23},{  28,  0},{  28, 28},{  28, 37},{  28, 46},{  28, 55},{  28, 64},{  36,103},{  26, 88}}, \
    {{  52,-101},{  37,-64},{  37,-55},{  37,-46},{  37,-37},{  37,-28},{  34,-23},{  37,  0},{  37, 28},{  37, 37},{  37, 46},{  37, 55},{  37, 64},{  53, 99},{  53, 99}}, \
    {{  63,-101},{  68,-103},{  46,-55},{  46,-46},{  46,-37},{  46,-28},{  43,-23},{  46,  0},{  46, 28},{  46, 37},{  46, 46},{  46, 55},{  67,103},{  63,100},{  63,100}}, \
    {{  90, -97},{  90, -97},{  96, -96},{  55,-46},{  55,-37},{  55,-28},{  52,-23},{  55,  0},{  55, 28},{  55, 37},{  55, 46},{  96, 95},{  88, 98},{  88, 98},{  88, 98}}, \
    {{ 103, -83},{ 103, -83},{ 103, -83},{  97,-73},{  64,-37},{  64,-28},{  61,-23},{  64,  0},{  64, 28},{  64, 37},{  97, 73},{ 103, 83},{ 103, 83},{ 103, 83},{ 103, 83}}, \
    {{ 104, -59},{ 104, -59},{ 104, -59},{ 104,-59},{ 107,-45},{ 106,-33},{  73,-20},{  73,  0},{ 106, 33},{ 107, 45},{ 104, 59},{ 104, 59},{ 104, 59},{ 104, 59},{ 104, 59}}, \
    {{  87, -27},{  87, -27},{  87, -27},{  87,-27},{  87,-27},{  87,-27},{ 102,-26},{ 127,  0},{  87, 27},{  87, 27},{  87, 27},{  87, 27},{  87, 27},{  87, 27},{  87, 27}} }

#ifndef __CUDA_ARCH__
static const int8_t h_stick_s8[15][15][2] = MKW_STICK_S8_INIT;
#endif
__constant__ int8_t c_stick_s8[15][15][2] = MKW_STICK_S8_INIT;

/* Raw GCN buttons */
#define BTN_A     0x0100u
#define BTN_B     0x0200u
#define BTN_R     0x0020u
#define BTN_L     0x0040u
#define DP_UP     0x0008u
#define DP_DOWN   0x0004u
#define DP_LEFT   0x0001u
#define DP_RIGHT  0x0002u

__constant__ uint16_t c_btn_set[8] = {0x0000, 0x0100, 0x0020, 0x0120, 0x0140, 0x0160, 0x0200, 0x0300};
__constant__ uint16_t c_dpad_set[5] = {0x0000, 0x0008, 0x0004, 0x0001, 0x0002};
#ifndef __CUDA_ARCH__
static const uint16_t h_btn_set[8] = {0x0000, 0x0100, 0x0020, 0x0120, 0x0140, 0x0160, 0x0200, 0x0300};
static const uint16_t h_dpad_set[5] = {0x0000, 0x0008, 0x0004, 0x0001, 0x0002};
#endif

/* Action word: button(16) | x_idx(4)<<16 | y_idx(4)<<20 */
static inline MK_HD uint32_t mk_act(uint32_t btn, uint32_t ix, uint32_t iy) {
    return (btn & 0xFFFFu) | ((ix & 15u) << 16) | ((iy & 15u) << 20);
}
static inline MK_HD uint32_t act_btn(uint32_t a) { return a & 0xFFFFu; }
static inline MK_HD uint32_t act_ix(uint32_t a) { return (a >> 16) & 15u; }
static inline MK_HD uint32_t act_iy(uint32_t a) { return (a >> 20) & 15u; }

static inline MK_HD MkwPadIn act_to_pad(uint32_t a) {
    MkwPadIn p;
    uint32_t ix = act_ix(a), iy = act_iy(a);
    if (ix > 14u) ix = 14u;
    if (iy > 14u) iy = 14u;
    p.button = (uint16_t)act_btn(a);
#ifdef __CUDA_ARCH__
    p.stick_x = c_stick_s8[ix][iy][0];
    p.stick_y = c_stick_s8[ix][iy][1];
#else
    p.stick_x = h_stick_s8[ix][iy][0];
    p.stick_y = h_stick_s8[ix][iy][1];
#endif
    p._pad = 0;
    return p;
}

static inline MK_HD uint16_t btn_set(uint32_t i) {
#ifdef __CUDA_ARCH__
    return c_btn_set[i & 7u];
#else
    return h_btn_set[i & 7u];
#endif
}
static inline MK_HD uint16_t dpad_set(uint32_t i) {
#ifdef __CUDA_ARCH__
    return c_dpad_set[i % 5u];
#else
    return h_dpad_set[i % 5u];
#endif
}

/* ------------------------------------------------------------------------- */
/* RNG + piecewise-constant macro generator                                  */
/* ------------------------------------------------------------------------- */
static inline MK_HD uint32_t hash32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}
static inline MK_HD uint32_t seed_mix(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    uint32_t h = hash32(a ^ hash32(b ^ hash32(c ^ hash32(d + 0x9E3779B9u))));
    return h ? h : 0x6D2B79F5u;
}
static inline MK_HD uint32_t rnd(uint32_t *s) {
    uint32_t x = *s;
    if (x == 0) x = 2463534242u;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}
static inline MK_HD uint32_t rnd_range(uint32_t *s, uint32_t lo, uint32_t hi) { /* inclusive */
    return lo + rnd(s) % (hi - lo + 1u);
}

/* Two RNG streams: `rng` drives macro kind, segment lengths, buttons and drift
 * side and is shared by all 32 lanes of a warp (warp-coherent control flow in
 * the physics); `srng` is per-lane and only picks stick indices.
 *
 * v2 generator state. Every emitted frame is still a raw (button, stick) action
 * recorded into the tape, so state-aware decisions (drift held until the MT is
 * charged, auto trick on trickable ramps, wheelie pulses) replay open-loop
 * bit-exact on CPU and Dolphin. */
#define KIND_PLAIN 0u   /* act1 x n1, then act2 x n2 */
#define KIND_DRIFT 1u   /* act1 held until mt_charge>=270 (+n2 extra), n1 = timeout */

#define CHAIN_NONE    0u
#define CHAIN_WHEELIE 1u  /* 1-2f A|UP pulse, then A straight 20..80f */
#define CHAIN_DRIFT_L 2u  /* full-lock left drift-to-MT */
#define CHAIN_DRIFT_R 3u  /* full-lock right drift-to-MT */

#define GF_TRICK   0x01u  /* auto trick when MK_ST_TRICKABLE */
#define GF_WHEELIE 0x02u  /* auto rising-edge wheelie pulse while grounded + straight */
#define GF_WARM    0x04u  /* follow the warm-start tape with local mutations */
#define GF_TDIR_SHIFT 4u  /* bits 4..5: auto-trick d-pad (0 up, 1 left, 2 right) */

#define DRIFT_TIMEOUT 150u
#define TRICK_DONE    0x80u

typedef struct {
    uint32_t rng;
    uint32_t srng;
    uint32_t act1;
    uint32_t act2;
    uint16_t n1;
    uint16_t n2;
    uint8_t  kind;
    uint8_t  chain;
    uint8_t  flags;
    uint8_t  trick_n;   /* 1..2 = emitting trick, TRICK_DONE = wait for ramp exit */
    uint32_t prev;      /* last emitted action (rising-edge detection) */
    /* warm-start follow (GF_WARM): warm index = absolute tape frame + woff */
    int32_t  woff;
    uint32_t m_lo, m_hi; /* absolute-frame window of the local mutation */
    uint32_t up_at;      /* absolute frame of an inserted wheelie pulse */
    int8_t   m_sx;       /* stick-x delta inside [m_lo,m_hi) */
    int8_t   m_rsh;      /* R-bit read from warm[wi + m_rsh]: early/late drift */
    int8_t   m_lsh;      /* L-bit read from warm[wi + m_lsh]: moved shroom */
    int8_t   m_up;       /* inserted pulse length (0 = none) */
} MacroGen;

#define GEN_BEAM    0u
#define GEN_EXPLORE 1u

static inline MK_HD void gen_reset(MacroGen *g, uint32_t rng, uint32_t srng, uint32_t flags) {
    g->rng = rng; g->srng = srng; g->act1 = 0; g->act2 = 0; g->n1 = 0; g->n2 = 0;
    g->kind = KIND_PLAIN; g->chain = CHAIN_NONE; g->flags = (uint8_t)flags; g->trick_n = 0;
    g->prev = 0; g->woff = 0; g->m_lo = 0; g->m_hi = 0; g->up_at = 0;
    g->m_sx = 0; g->m_rsh = 0; g->m_lsh = 0; g->m_up = 0;
}

/* Random hook flags: auto trick on 75% of generators, auto wheelie on 50%. */
static inline MK_HD uint32_t gen_rand_flags(uint32_t *s) {
    uint32_t r = rnd(s);
    uint32_t f = 0;
    if ((r & 3u) != 0u) f |= GF_TRICK;
    if ((r >> 2) & 1u) f |= GF_WHEELIE;
    f |= ((r >> 3) % 3u) << GF_TDIR_SHIFT;
    return f;
}

static MK_HD void gen_wheelie_release(MacroGen *g) {
    uint32_t ix = 7u + rnd_range(&g->srng, 0, 2) - 1u;
    g->kind = KIND_PLAIN;
    g->act1 = mk_act(BTN_A | DP_UP, 7, 7);
    g->n1 = (uint16_t)rnd_range(&g->rng, 1, 2);
    g->act2 = mk_act(BTN_A, ix, 7);
    g->n2 = (uint16_t)rnd_range(&g->rng, 20, 80);
}

static MK_HD void gen_drift_mt(MacroGen *g, uint32_t right) {
    uint32_t r = rnd(&g->srng) & 7u;
    uint32_t lock = r < 5u ? 0u : (r < 7u ? 1u : 2u);   /* mostly full lock */
    uint32_t ix = right ? 14u - lock : lock;
    g->kind = KIND_DRIFT;
    g->act1 = mk_act(BTN_A | BTN_R, ix, 7);
    g->n1 = (uint16_t)DRIFT_TIMEOUT;
    g->n2 = (uint16_t)rnd_range(&g->rng, 0, 25);         /* extra hold for corner shaping */
    g->act2 = rnd(&g->rng) & 1u;                          /* karts: also wait for the SMT */
}

static MK_HD void macro_new(MacroGen *g, uint32_t mode, const MkwKart *k) {
    g->n1 = 0; g->n2 = 0; g->act2 = 0; g->kind = KIND_PLAIN;
    uint32_t chain = g->chain;
    g->chain = CHAIN_NONE;
    if (chain == CHAIN_WHEELIE) { gen_wheelie_release(g); return; }
    if (chain == CHAIN_DRIFT_L || chain == CHAIN_DRIFT_R) { gen_drift_mt(g, chain == CHAIN_DRIFT_R); return; }

    uint32_t r = rnd(&g->rng) % 100u;
    /* cut: wheelie, steer, drift-MT, shroom, trick, brake, glitch, else random */
    uint32_t cut[7];
    if (mode == GEN_BEAM) {
        cut[0] = 20; cut[1] = 36; cut[2] = 72; cut[3] = 80; cut[4] = 86; cut[5] = 87; cut[6] = 87;
    } else {
        cut[0] = 10; cut[1] = 22; cut[2] = 40; cut[3] = 50; cut[4] = 58; cut[5] = 64; cut[6] = 84;
    }
    if (r < cut[0]) {
        /* rising-edge wheelie: 1-2f A|UP pulse then A (mild steer) */
        uint32_t ix = 7u + rnd_range(&g->srng, 0, 4) - 2u;
        g->act1 = mk_act(BTN_A | DP_UP, ix, 7);
        g->n1 = (uint16_t)rnd_range(&g->rng, 1, 2);
        g->act2 = mk_act(BTN_A, ix, 7);
        g->n2 = (uint16_t)rnd_range(&g->rng, 8, 40);
    } else if (r < cut[1]) {
        /* plain steer */
        uint32_t ix = rnd_range(&g->srng, 0, 14);
        uint32_t iy = rnd_range(&g->srng, 6, 8);
        g->act1 = mk_act(BTN_A, ix, iy);
        g->n1 = (uint16_t)rnd_range(&g->rng, 4, 24);
    } else if (r < cut[2]) {
        /* full-lock inside drift held until the MT is charged, then wheelie */
        gen_drift_mt(g, rnd(&g->rng) & 1u);
    } else if (r < cut[3]) {
        /* straight shroom (A+L) -> wheelie, or hop-shroom (A+R+L) -> drift-to-MT */
        bool drift = (rnd(&g->rng) & 1u) != 0;
        uint32_t right = rnd(&g->rng) & 1u;
        uint32_t ix = drift ? (right ? rnd_range(&g->srng, 12, 14) : rnd_range(&g->srng, 0, 2))
                            : rnd_range(&g->srng, 5, 9);
        g->act1 = mk_act(BTN_A | BTN_L | (drift ? BTN_R : 0u), ix, 7);
        g->n1 = (uint16_t)rnd_range(&g->rng, 1, 2);
        g->chain = drift ? (uint8_t)(right ? CHAIN_DRIFT_R : CHAIN_DRIFT_L) : (uint8_t)CHAIN_WHEELIE;
    } else if (r < cut[4]) {
        /* trick ramps: A + UP/LEFT/RIGHT/DOWN */
        uint32_t d = rnd_range(&g->rng, 1, 4);
        uint32_t ix = rnd_range(&g->srng, 4, 10);
        g->act1 = mk_act(BTN_A | dpad_set(d), ix, 7);
        g->n1 = (uint16_t)rnd_range(&g->rng, 1, 8);
    } else if (r < cut[5]) {
        /* B brake / reverse, A+B */
        uint32_t b = (rnd(&g->rng) & 1u) ? BTN_B : (BTN_A | BTN_B);
        g->act1 = mk_act(b, rnd_range(&g->srng, 0, 14), rnd_range(&g->srng, 0, 14));
        g->n1 = (uint16_t)rnd_range(&g->rng, 4, 24);
    } else if (r < cut[6]) {
        /* Go-Explore glitch share: reverse-start turnaround, wall-climb wheelie,
         * high-angle hop-shroom, OOB seam push */
        uint32_t v = rnd(&g->rng) & 3u;
        bool early = k && k->race.race_timer < MKW_RACE_START + 120u;
        if (early && (rnd(&g->rng) & 1u)) v = 0;
        uint32_t right = rnd(&g->rng) & 1u;
        uint32_t lock = right ? 14u : 0u;
        if (v == 0u) {
            g->act1 = mk_act(BTN_B, lock, rnd_range(&g->srng, 0, 14));
            g->n1 = (uint16_t)rnd_range(&g->rng, 20, 60);
            g->act2 = mk_act(BTN_A, lock, 7);
            g->n2 = (uint16_t)rnd_range(&g->rng, 20, 60);
        } else if (v == 1u) {
            g->act1 = mk_act(BTN_A | DP_UP, lock, rnd_range(&g->srng, 10, 14));
            g->n1 = (uint16_t)rnd_range(&g->rng, 30, 90);
        } else if (v == 2u) {
            uint32_t iy = (rnd(&g->srng) & 1u) ? 14u : 0u;
            g->act1 = mk_act(BTN_A | BTN_R | BTN_L, lock, iy);
            g->n1 = (uint16_t)rnd_range(&g->rng, 1, 2);
            g->act2 = mk_act(BTN_A | BTN_R, lock, iy);
            g->n2 = (uint16_t)rnd_range(&g->rng, 10, 40);
        } else {
            g->act1 = mk_act(BTN_A | BTN_R, rnd_range(&g->srng, 0, 14), rnd_range(&g->srng, 0, 14));
            g->n1 = (uint16_t)rnd_range(&g->rng, 30, 90);
            g->act2 = mk_act(BTN_A | BTN_B, lock, 7);
            g->n2 = (uint16_t)rnd_range(&g->rng, 4, 20);
        }
    } else {
        /* random exploration, wild stick angles */
        uint32_t b = btn_set(rnd(&g->rng));
        if ((rnd(&g->rng) % 3u) == 0u) b |= dpad_set(rnd(&g->rng));
        g->act1 = mk_act(b, rnd_range(&g->srng, 0, 14), rnd_range(&g->srng, 0, 14));
        g->n1 = (uint16_t)rnd_range(&g->rng, 4, 24);
    }
}

/* Drift-to-MT step: returns true and sets *a while the drift is still held. */
static inline MK_HD bool drift_step(MacroGen *g, const MkwKart *k, uint32_t *a) {
    bool charged = k->move.mt_charge >= 270 &&
                   (k->param.is_bike || g->act2 == 0u || k->move.smt_charge >= 300);
    bool lost = g->n1 + 20u < DRIFT_TIMEOUT && k->move.drift_state == 0 &&
                !mkw_bit_on(&k->st, MK_ST_HOP);
    if (charged) {
        if (g->n2 > 0) { g->n2--; *a = g->act1; return true; }
        g->kind = KIND_PLAIN; g->n1 = 0; g->n2 = 0; g->chain = CHAIN_WHEELIE;
        return false;
    }
    if (g->n1 == 0 || lost) { g->kind = KIND_PLAIN; g->n1 = 0; g->n2 = 0; return false; }
    g->n1--;
    *a = g->act1;
    return true;
}

static inline MK_HD uint32_t macro_next(MacroGen *g, uint32_t mode, const MkwKart *k) {
    uint32_t a;
    if (g->kind == KIND_DRIFT && drift_step(g, k, &a)) return a;
    /* at most two fresh macros per frame (a new drift may release instantly into its chain) */
    for (uint32_t t = 0; t < 2u; t++) {
        if (g->n1 == 0 && g->n2 == 0 && g->kind == KIND_PLAIN) macro_new(g, mode, k);
        if (g->kind == KIND_DRIFT) {
            if (drift_step(g, k, &a)) return a;
            continue;
        }
        if (g->n1 > 0) { g->n1--; return g->act1; }
        if (g->n2 > 0) { g->n2--; return g->act2; }
    }
    return mk_act(BTN_A, 7, 7);
}

/* State-aware hooks on the generated action (auto trick, auto wheelie pulse). */
static inline MK_HD uint32_t gen_hooks(MacroGen *g, uint32_t a, const MkwKart *k) {
    if (g->flags & GF_TRICK) {
        bool tr = mkw_bit_on(&k->st, MK_ST_TRICKABLE);
        if (!tr) {
            if (g->trick_n == TRICK_DONE) g->trick_n = 0;
        } else if (g->trick_n == 0 && (g->prev & 0x000Fu) == 0u) {
            g->trick_n = (uint8_t)rnd_range(&g->rng, 1, 2);
        }
        if (g->trick_n > 0 && g->trick_n != TRICK_DONE) {
            uint32_t d = (g->flags >> GF_TDIR_SHIFT) & 3u;
            uint32_t dp = d == 0u ? DP_UP : (d == 1u ? DP_LEFT : DP_RIGHT);
            a = mk_act((act_btn(a) & ~0x000Fu) | BTN_A | dp, act_ix(a), act_iy(a));
            g->trick_n = (uint8_t)(g->trick_n == 1 ? TRICK_DONE : g->trick_n - 1);
        }
    }
    if ((g->flags & GF_WHEELIE) && k->param.is_bike) {
        uint32_t b = act_btn(a);
        if ((b & BTN_A) && !(b & (BTN_R | BTN_B | 0x000Fu)) && !(g->prev & DP_UP) &&
            mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND) && !mkw_bit_on(&k->st, MK_ST_WHEELIE) &&
            !mkw_bit_on(&k->st, MK_ST_DRIFT_MANUAL) && !mkw_bit_on(&k->st, MK_ST_HOP) &&
            k->move.drift_state == 0 && k->move.wheelie_cooldown <= 0)
            a |= DP_UP;
    }
    g->prev = a;
    return a;
}

/* Warm-start follow: read the warm tape at the aligned index, apply this
 * branch's local mutation inside [m_lo, m_hi). */
static inline MK_HD uint32_t warm_follow(const MacroGen *g, const uint32_t *warm, int32_t warm_len,
                                         uint32_t af, int32_t wi) {
    uint32_t a = warm[wi];
    if (af < g->m_lo || af >= g->m_hi) return a;
    uint32_t btn = act_btn(a), ix = act_ix(a), iy = act_iy(a);
    if (g->m_sx) {
        int nx = (int)ix + g->m_sx;
        ix = (uint32_t)(nx < 0 ? 0 : (nx > 14 ? 14 : nx));
    }
    if (g->m_rsh) {
        int32_t j = wi + g->m_rsh; j = j < 0 ? 0 : (j >= warm_len ? warm_len - 1 : j);
        btn = (btn & ~BTN_R) | (act_btn(warm[j]) & BTN_R);
    }
    if (g->m_lsh) {
        int32_t j = wi + g->m_lsh; j = j < 0 ? 0 : (j >= warm_len ? warm_len - 1 : j);
        btn = (btn & ~BTN_L) | (act_btn(warm[j]) & BTN_L);
    }
    if (g->m_up && af >= g->up_at && af < g->up_at + (uint32_t)g->m_up)
        btn = (btn & ~(0x000Fu | BTN_R)) | BTN_A | DP_UP;
    return mk_act(btn, ix, iy);
}

/* First warm index whose prefix-max race_completion reaches comp. */
static inline MK_HD int32_t warm_align(const float *wcmax, int32_t warm_len, float comp) {
    int32_t lo = 0, hi = warm_len;   /* wcmax has warm_len+1 entries */
    while (lo < hi) {
        int32_t mid = (lo + hi) >> 1;
        if (wcmax[mid] < comp) lo = mid + 1; else hi = mid;
    }
    return lo;
}

/* Polish mutation op applied to one frame's original action */
static MK_HD uint32_t mutate_apply(uint32_t op, uint32_t arg, uint32_t orig, uint32_t prev) {
    uint32_t btn = act_btn(orig), ix = act_ix(orig), iy = act_iy(orig);
    switch (op) {
    case 0: { /* stick x delta */
        int d = (int)(arg % 5u) - 2; if (d == 0) d = 1;
        int nx = (int)ix + d; nx = nx < 0 ? 0 : (nx > 14 ? 14 : nx);
        return mk_act(btn, (uint32_t)nx, iy);
    }
    case 1: return mk_act(btn ^ BTN_R, ix, iy);
    case 2: return mk_act((btn & ~0x000Fu) | ((btn & DP_UP) ? 0u : DP_UP), ix, iy);
    case 3: return mk_act(btn ^ BTN_L, ix, iy);
    case 4: return mk_act(btn, arg % 15u, (arg >> 8) % 15u);         /* random stick */
    case 5: return prev;                                               /* extend previous */
    case 6: return mk_act(btn ^ BTN_A, ix, iy);
    case 7: { /* stick y delta */
        int d = (int)(arg % 5u) - 2; if (d == 0) d = -1;
        int ny = (int)iy + d; ny = ny < 0 ? 0 : (ny > 14 ? 14 : ny);
        return mk_act(btn, ix, (uint32_t)ny);
    }
    default: return arg & 0x00FFFFFFu;                                 /* constant act */
    }
}

/* ------------------------------------------------------------------------- */
/* Device helpers + kernels                                                  */
/* ------------------------------------------------------------------------- */
typedef struct {
    int32_t  finish;   /* race_timer at finish, -1 if not finished */
    int32_t  lap;
    int32_t  kcp;
    float    comp;
    float    speed;
    int32_t  items;
    int32_t  boost;
    float    x, y, z;
    uint32_t stage;
    uint32_t nan;
    uint32_t frame;    /* race_timer at end */
} RollMeta;

typedef struct __attribute__((packed)) {
    uint32_t frame;
    uint32_t kart_id;
    float    x, y, z, comp;
    uint32_t lap;
} SwarmRec;

static __device__ __forceinline__ void kart_copy(MkwKart *dst, const MkwKart *src) {
    const uint32_t *s = (const uint32_t *)src;
    uint32_t *d = (uint32_t *)dst;
#pragma unroll 1
    for (uint32_t i = 0; i < (uint32_t)(sizeof(MkwKart) / sizeof(uint32_t)); i++) d[i] = s[i];
}

static MK_HD void fill_meta(RollMeta *m, const MkwKart *k, int32_t finish) {
    m->finish = finish;
    m->lap = k->race.current_lap;
    m->kcp = k->race.current_kcp;
    m->comp = k->race.race_completion;
    m->speed = k->move.speed;
    m->items = k->race.item_count;
    m->boost = (int32_t)k->move.boost_mt_timer + (int32_t)k->move.boost_mush_timer +
               (int32_t)k->move.boost_trick_timer;
    m->x = k->dyn.pos.x; m->y = k->dyn.pos.y; m->z = k->dyn.pos.z;
    m->stage = k->race.stage;
    bool bad = !(isfinite(m->x) && isfinite(m->y) && isfinite(m->z) && isfinite(m->comp) &&
                 isfinite(m->speed));
    m->nan = bad ? 1u : 0u;
    m->frame = k->race.race_timer;
}

/* Warm-start context for the beam (warm_len == 0 -> disabled). */
typedef struct {
    const uint32_t *tape;   /* warm tape actions [0, len) */
    const float *wcmax;     /* prefix-max race_completion before pad i, [0, len] */
    int32_t len;
    uint32_t exact;         /* tid 0 replays the warm tape verbatim (baseline slot) */
    uint32_t n_warm;        /* branches [1, n_warm) per parent follow + mutate the warm tape */
} WarmCtx;

static __device__ void child_gen_init(MacroGen *g, uint32_t b, uint32_t branch, uint32_t seed,
                                      uint32_t window, uint32_t tid, const WarmCtx &w,
                                      const MkwKart *k, uint32_t frame0, uint32_t horizon) {
    if (b == 0) return;                 /* branch 0: continue parent's plan exactly */
    uint32_t rng = seed_mix(seed, window, tid >> 5, 0xBEA3u);   /* warp-shared */
    uint32_t srng = seed_mix(seed, window, tid, 0x51C4u);       /* per-lane sticks */
    if (w.len > 0 && b < w.n_warm) {
        /* warm-perturb branch: align by race_completion, then time-shift + local mutation */
        gen_reset(g, rng, srng, GF_WARM);
        int32_t ia = warm_align(w.wcmax, w.len, k->race.race_completion);
        int32_t dt = (int32_t)rnd_range(&g->rng, 0, 16) - 8;
        g->woff = ia - (int32_t)frame0 + dt;
        uint32_t span = horizon > 24u ? horizon / 2u : horizon;
        g->m_lo = frame0 + rnd_range(&g->rng, 0, span);
        uint32_t nops = rnd_range(&g->rng, 1, 2);
        for (uint32_t i = 0; i < nops; i++) {
            uint32_t op = rnd(&g->rng) & 3u, hi;
            if (op == 0u) {          /* stick-x micro perturbation */
                int32_t d = (int32_t)rnd_range(&g->srng, 1, 3);
                g->m_sx = (int8_t)((rnd(&g->srng) & 1u) ? d : -d);
                hi = g->m_lo + rnd_range(&g->rng, 4, 24);
            } else if (op == 1u) {   /* early/late drift press + release */
                int32_t d = (int32_t)rnd_range(&g->rng, 1, 8);
                g->m_rsh = (int8_t)((rnd(&g->rng) & 1u) ? d : -d);
                hi = g->m_lo + rnd_range(&g->rng, 8, 48);
            } else if (op == 2u) {   /* move a shroom earlier/later */
                int32_t d = (int32_t)rnd_range(&g->rng, 1, 20);
                g->m_lsh = (int8_t)((rnd(&g->rng) & 1u) ? d : -d);
                hi = g->m_lo + 60u;
            } else {                 /* insert a rising-edge wheelie pulse */
                g->m_up = (int8_t)rnd_range(&g->rng, 1, 2);
                g->up_at = g->m_lo + rnd_range(&g->rng, 0, 8);
                hi = g->up_at + 2u;
            }
            if (hi > g->m_hi) g->m_hi = hi;
        }
        if (g->m_hi <= g->m_lo) g->m_hi = g->m_lo + 1u;
        return;
    }
    if (b >= branch / 2 || (g->flags & GF_WARM)) {
        /* upper half (and ex-warm parents): fresh WR-tech macro immediately */
        uint32_t fl = gen_rand_flags(&rng);
        gen_reset(g, rng, srng, fl);
    } else {
        /* lower half: finish current macro, new random tail + fresh hook flags */
        g->rng = rng; g->srng = srng;
        g->flags = (uint8_t)gen_rand_flags(&g->rng);
        g->trick_n = 0;
    }
}

__global__ __launch_bounds__(MKW_SEARCH_BLOCK, 4) void k_beam_rollout(
    const MkwKart *parents, const MacroGen *pgen, uint32_t n_threads, uint32_t branch,
    uint32_t horizon, uint32_t stride, uint32_t seed, uint32_t window, uint32_t frame0,
    WarmCtx warm, const MkwCourse *c, RollMeta *meta, uint32_t *child_pads, MacroGen *child_gen,
    uint32_t swarm_n, uint32_t swarm_tid_stride, uint32_t swarm_base, SwarmRec *swarm) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_threads) return;
    uint32_t p = tid / branch, b = tid % branch;

    MkwKart k;
    kart_copy(&k, &parents[p]);
    MacroGen g = pgen[p];
    child_gen_init(&g, b, branch, seed, window, tid, warm, &k, frame0, horizon);
    bool exact = warm.exact && tid == 0u;

    int32_t sw = -1;
    if (swarm && (tid % swarm_tid_stride) == 0u && tid / swarm_tid_stride < swarm_n)
        sw = (int32_t)(tid / swarm_tid_stride);
    uint32_t swarm_slots = horizon / 4u;

    int32_t finish = -1;
    for (uint32_t f = 0; f < horizon; f++) {
        uint32_t af = frame0 + f;
        uint32_t a;
        if (exact) {
            a = (int32_t)af < warm.len ? warm.tape[af] : mk_act(BTN_A, 7, 7);
        } else if (g.flags & GF_WARM) {
            int32_t wi = (int32_t)af + g.woff;
            if (wi >= 0 && wi < warm.len) {
                a = warm_follow(&g, warm.tape, warm.len, af, wi);
                g.prev = a;
            } else {
                g.flags = (uint8_t)(gen_rand_flags(&g.rng));
                g.n1 = 0; g.n2 = 0; g.kind = KIND_PLAIN; g.chain = CHAIN_NONE;
                a = gen_hooks(&g, macro_next(&g, GEN_BEAM, &k), &k);
            }
        } else {
            a = gen_hooks(&g, macro_next(&g, GEN_BEAM, &k), &k);
        }
        if (f < stride) child_pads[(size_t)tid * stride + f] = a;
        mkw_dev::mkw_step_kart(&k, c, act_to_pad(a));
        if (f + 1u == stride) child_gen[tid] = g;
        if (finish < 0 && k.race.stage >= MKW_STAGE_DONE) finish = (int32_t)k.race.race_timer;
        if (sw >= 0 && ((f + 1u) & 3u) == 0u) {
            SwarmRec *r = &swarm[(size_t)sw * swarm_slots + (f >> 2)];
            r->frame = k.race.race_timer; r->kart_id = swarm_base + (uint32_t)sw;
            r->x = k.dyn.pos.x; r->y = k.dyn.pos.y; r->z = k.dyn.pos.z;
            r->comp = k.race.race_completion; r->lap = (uint32_t)k.race.current_lap;
        }
        if (finish >= 0 && f + 1u >= stride && sw < 0) break;
    }
    fill_meta(&meta[tid], &k, finish);
}

__global__ __launch_bounds__(MKW_SEARCH_BLOCK, 4) void k_beam_commit(
    const MkwKart *parents, const uint32_t *sel, uint32_t nb, uint32_t branch, uint32_t stride,
    const uint32_t *child_pads, const MacroGen *child_gen, const MkwCourse *c,
    MkwKart *out_karts, MacroGen *out_gen, uint32_t *out_pads, RollMeta *out_meta) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nb) return;
    uint32_t tid = sel[i];
    MkwKart k;
    kart_copy(&k, &parents[tid / branch]);
    int32_t finish = -1;
    for (uint32_t f = 0; f < stride; f++) {
        uint32_t a = child_pads[(size_t)tid * stride + f];
        out_pads[(size_t)i * stride + f] = a;
        mkw_dev::mkw_step_kart(&k, c, act_to_pad(a));
        if (finish < 0 && k.race.stage >= MKW_STAGE_DONE) finish = (int32_t)k.race.race_timer;
    }
    kart_copy(&out_karts[i], &k);
    out_gen[i] = child_gen[tid];
    fill_meta(&out_meta[i], &k, finish);
}

/* Local window polish: candidates start from a cached checkpoint at frame c0,
 * replay the tape to t0, apply a mutated [t0, t0+W) window, replay to e. */
__global__ __launch_bounds__(MKW_SEARCH_BLOCK, 4) void k_polish(
    const MkwKart *ckpt, uint32_t c0, uint32_t t0, uint32_t W, uint32_t gran, uint32_t e,
    const uint32_t *tape, uint32_t n_threads, uint32_t seed, uint32_t iter, const MkwCourse *c,
    RollMeta *meta, uint32_t *mut) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_threads) return;
    uint32_t rng = seed_mix(seed, iter, tid, 0x9011u);
    uint32_t *mw = mut + (size_t)tid * W;

    uint32_t nblk = (W + gran - 1u) / gran;
    uint32_t forced = rnd(&rng) % nblk;
    uint32_t p_mut = 1500u / nblk; /* ~1.5 extra mutated blocks per candidate (per-mille) */
    uint32_t prev = t0 > 0 ? tape[t0 - 1u] : 0u;
    for (uint32_t j = 0; j < nblk; j++) {
        bool m = tid != 0u && (j == forced || (rnd(&rng) % 1000u) < p_mut);
        uint32_t op = 0, arg = 0;
        if (m) {
            op = rnd(&rng) % 9u;
            arg = rnd(&rng);
            if (op == 8u) {
                MacroGen g; gen_reset(&g, rnd(&rng) | 1u, rnd(&rng) | 1u, 0u);
                macro_new(&g, GEN_BEAM, nullptr);
                arg = g.act1;
            }
        }
        for (uint32_t f = j * gran; f < (j + 1u) * gran && f < W; f++) {
            uint32_t o = tape[t0 + f];
            uint32_t a = m ? mutate_apply(op, arg, o, prev) : o;
            mw[f] = a;
            prev = a;
        }
    }

    MkwKart k;
    kart_copy(&k, ckpt);
    int32_t finish = -1;
    for (uint32_t f = c0; f < e; f++) {
        uint32_t a = (f >= t0 && f < t0 + W) ? mw[f - t0] : tape[f];
        mkw_dev::mkw_step_kart(&k, c, act_to_pad(a));
        if (k.race.stage >= MKW_STAGE_DONE) { finish = (int32_t)k.race.race_timer; break; }
    }
    fill_meta(&meta[tid], &k, finish);
}

/* Go-Explore rollout: parents from the archive at arbitrary frames. */
__global__ __launch_bounds__(MKW_SEARCH_BLOCK, 4) void k_explore_rollout(
    const MkwKart *arch, const uint32_t *sel, uint32_t n_threads, uint32_t branch,
    uint32_t horizon, uint32_t rec_every, uint32_t seed, uint32_t iter, const MkwCourse *c,
    uint32_t *pads, RollMeta *recs, uint32_t swarm_n, uint32_t swarm_tid_stride,
    uint32_t swarm_base, SwarmRec *swarm) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_threads) return;
    uint32_t n_rec = horizon / rec_every;
    MkwKart k;
    kart_copy(&k, &arch[sel[tid / branch]]);
    MacroGen g;
    uint32_t grng = seed_mix(seed, iter, tid >> 5, 0xE8u);
    uint32_t gfl = gen_rand_flags(&grng);
    gen_reset(&g, grng, seed_mix(seed, iter, tid, 0x5E8u), gfl);

    int32_t sw = -1;
    if (swarm && (tid % swarm_tid_stride) == 0u && tid / swarm_tid_stride < swarm_n)
        sw = (int32_t)(tid / swarm_tid_stride);
    uint32_t swarm_slots = horizon / 4u;

    for (uint32_t r = 0; r < n_rec; r++) recs[(size_t)tid * n_rec + r].stage = 0xFFFFFFFFu;
    for (uint32_t f = 0; f < horizon; f++) {
        uint32_t a = gen_hooks(&g, macro_next(&g, GEN_EXPLORE, &k), &k);
        pads[(size_t)tid * horizon + f] = a;
        mkw_dev::mkw_step_kart(&k, c, act_to_pad(a));
        bool done = k.race.stage >= MKW_STAGE_DONE;
        if (sw >= 0 && ((f + 1u) & 3u) == 0u) {
            SwarmRec *s = &swarm[(size_t)sw * swarm_slots + (f >> 2)];
            s->frame = k.race.race_timer; s->kart_id = swarm_base + (uint32_t)sw;
            s->x = k.dyn.pos.x; s->y = k.dyn.pos.y; s->z = k.dyn.pos.z;
            s->comp = k.race.race_completion; s->lap = (uint32_t)k.race.current_lap;
        }
        if (((f + 1u) % rec_every) == 0u || done) {
            uint32_t r = done ? (f / rec_every) : ((f + 1u) / rec_every - 1u);
            if (r >= n_rec) r = n_rec - 1u;
            RollMeta *m = &recs[(size_t)tid * n_rec + r];
            fill_meta(m, &k, done ? (int32_t)k.race.race_timer : -1);
            m->boost = (int32_t)(f + 1u); /* steps applied from parent */
            if (done) break;
        }
    }
}

/* Re-simulate selected (child, step-count) pairs into a staging buffer. */
__global__ __launch_bounds__(MKW_SEARCH_BLOCK, 4) void k_materialize(
    const MkwKart *arch, const uint32_t *sel, uint32_t branch, const uint32_t *pads,
    uint32_t horizon, const uint32_t *job_tid, const uint32_t *job_steps, uint32_t n_jobs,
    const MkwCourse *c, MkwKart *stage) {
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_jobs) return;
    uint32_t tid = job_tid[j];
    MkwKart k;
    kart_copy(&k, &arch[sel[tid / branch]]);
    for (uint32_t f = 0; f < job_steps[j]; f++)
        mkw_dev::mkw_step_kart(&k, c, act_to_pad(pads[(size_t)tid * horizon + f]));
    kart_copy(&stage[j], &k);
}

__global__ void k_scatter(const MkwKart *stage, const uint32_t *slots, uint32_t n, MkwKart *arch) {
    uint32_t j = blockIdx.x;
    if (j >= n) return;
    const uint32_t *s = (const uint32_t *)&stage[j];
    uint32_t *d = (uint32_t *)&arch[slots[j]];
    for (uint32_t i = threadIdx.x; i < (uint32_t)(sizeof(MkwKart) / 4u); i += blockDim.x) d[i] = s[i];
}

/* Full-tape single-thread GPU replay exporting all 48 words per frame. */
__global__ void k_replay(const MkwCourse *c, const MkwParam *param, const uint32_t *tape,
                         uint32_t n, uint32_t *words, int32_t *finish_out) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    MkwKart k;
    mkw_dev::mkw_init_kart(&k, c, param);
    MkwPadIn z = {0, 0, 0, 0};
    for (uint32_t i = 0; i < MKW_INTRO_STEPS; i++) mkw_dev::mkw_step_kart(&k, c, z);
    int32_t finish = -1;
    for (uint32_t f = 0; f < n; f++) {
        mkw_dev::mkw_step_kart(&k, c, act_to_pad(tape[f]));
        if (finish < 0 && k.race.stage >= MKW_STAGE_DONE) finish = (int32_t)k.race.race_timer;
        mkw_dev::mkw_export_raw(&k, words + (size_t)f * MKW_NF);
    }
    *finish_out = finish;
}

/* ------------------------------------------------------------------------- */
/* Host side                                                                 */
/* ------------------------------------------------------------------------- */
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    MkwVec3 *d_pos; MkwVec3 *d_nrm; MkwKclPrism *d_prisms; MkwKclPrismFast *d_fast; uint8_t *d_oct;
} DeviceKcl;

static void upload_kcl(const MkwKcl *hk, DeviceKcl *dk, MkwKcl *out) {
    memset(dk, 0, sizeof(*dk));
    *out = *hk;
    out->pos = NULL; out->nrm = NULL; out->prisms = NULL; out->prisms_fast = NULL; out->octree = NULL;
    if (hk->pos && hk->num_pos) {
        size_t b = (size_t)hk->num_pos * sizeof(MkwVec3);
        CUDA_CHECK(cudaMalloc(&dk->d_pos, b));
        CUDA_CHECK(cudaMemcpy(dk->d_pos, hk->pos, b, cudaMemcpyHostToDevice));
        out->pos = dk->d_pos;
    }
    if (hk->nrm && hk->num_nrm) {
        size_t b = (size_t)hk->num_nrm * sizeof(MkwVec3);
        CUDA_CHECK(cudaMalloc(&dk->d_nrm, b));
        CUDA_CHECK(cudaMemcpy(dk->d_nrm, hk->nrm, b, cudaMemcpyHostToDevice));
        out->nrm = dk->d_nrm;
    }
    if (hk->prisms && hk->num_prisms) {
        size_t b = (size_t)(hk->num_prisms + 1) * sizeof(MkwKclPrism);
        CUDA_CHECK(cudaMalloc(&dk->d_prisms, b));
        CUDA_CHECK(cudaMemcpy(dk->d_prisms, hk->prisms, b, cudaMemcpyHostToDevice));
        out->prisms = dk->d_prisms;
    }
    if (hk->prisms_fast && hk->num_prisms) {
        size_t b = (size_t)(hk->num_prisms + 1) * sizeof(MkwKclPrismFast);
        CUDA_CHECK(cudaMalloc(&dk->d_fast, b));
        CUDA_CHECK(cudaMemcpy(dk->d_fast, hk->prisms_fast, b, cudaMemcpyHostToDevice));
        out->prisms_fast = dk->d_fast;
    }
    if (hk->octree && hk->octree_size) {
        CUDA_CHECK(cudaMalloc(&dk->d_oct, hk->octree_size));
        CUDA_CHECK(cudaMemcpy(dk->d_oct, hk->octree, hk->octree_size, cudaMemcpyHostToDevice));
        out->octree = dk->d_oct;
    }
}

static void free_kcl(DeviceKcl *dk) {
    cudaFree(dk->d_pos); cudaFree(dk->d_nrm); cudaFree(dk->d_prisms); cudaFree(dk->d_fast); cudaFree(dk->d_oct);
}

struct Opts {
    std::string mode = "beam";
    std::string course = "old_obake_sfc";
    std::string disc = "./data/files"; /* MKW_DISC_DIR env var or --disc */
    uint32_t driver = 22, vehicle = 23, drift = 0;
    uint32_t beam = 1024, branch = 64, horizon = 180, stride = 30;
    uint32_t max_frames = 7200, polish_iters = 300, seed = 1;
    uint32_t iters = 200, archive_max = 65536, explore_parents = 1024;
    uint32_t swarm_max = 10000, polish_cands = 65536;
    uint32_t passes = 1;
    uint32_t batch = 16384;   /* --mode polish: GPU threads per LNS iteration */
    float shroom_val = 0.025f;
    std::string out_tape, out_swarm, warm_tape;
};

static MkwCourse g_course; /* large; keep off the stack */

struct Ctx {
    Opts o;
    MkwParam param;
    MkwCourse *d_course = nullptr;
    MkwParam *d_param = nullptr;
    DeviceKcl kcl, obj_kcls[32];
    uint32_t n_obj = 0;
    /* stats */
    double gpu_steps = 0.0, gpu_ms = 0.0;   /* all timed kernels */
    double roll_steps = 0.0, roll_ms = 0.0; /* wide rollout kernels only (beam/explore/polish) */
    double t_start = 0.0;
    /* swarm */
    FILE *swarm_f = nullptr;
    uint32_t swarm_records = 0, swarm_trajs = 0;
};

static void timed_add(Ctx &cx, cudaEvent_t a, cudaEvent_t b, double steps, bool rollout = true) {
    float ms = 0.0f;
    CUDA_CHECK(cudaEventSynchronize(b));
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    cx.gpu_ms += ms;
    cx.gpu_steps += steps;
    if (rollout) { cx.roll_ms += ms; cx.roll_steps += steps; }
}
static double mfps(const Ctx &cx) { return cx.roll_ms > 0 ? cx.roll_steps / (cx.roll_ms * 1e3) : 0.0; }
static double mfps_all(const Ctx &cx) { return cx.gpu_ms > 0 ? cx.gpu_steps / (cx.gpu_ms * 1e3) : 0.0; }

static void swarm_write(Ctx &cx, const std::vector<SwarmRec> &recs, uint32_t n_traj, uint32_t slots) {
    if (!cx.swarm_f) return;
    for (uint32_t t = 0; t < n_traj; t++) {
        for (uint32_t s = 0; s < slots; s++) {
            const SwarmRec &r = recs[(size_t)t * slots + s];
            if (r.frame == 0xFFFFFFFFu) continue;
            fwrite(&r, sizeof(SwarmRec), 1, cx.swarm_f);
            cx.swarm_records++;
        }
    }
    cx.swarm_trajs += n_traj;
}

/* ---- CPU replay helpers ---- */
static void cpu_init(const Ctx &cx, MkwKart *k) {
    mkw_init_kart(k, &g_course, &cx.param);
    MkwPadIn z = {0, 0, 0, 0};
    for (uint32_t i = 0; i < MKW_INTRO_STEPS; i++) mkw_step_kart(k, &g_course, z);
}

static void fmt_time(int32_t finish, char *buf, size_t n) {
    if (finish < (int32_t)MKW_RACE_START) { snprintf(buf, n, "DNF"); return; }
    /* frame-quantized: 59.94 Hz -> 1001/60 ms per frame */
    long ms = (long)((double)(finish - (int32_t)MKW_RACE_START) * 1001.0 / 60.0 + 0.5);
    snprintf(buf, n, "%ld'%02ld\"%03ld", ms / 60000, (ms / 1000) % 60, ms % 1000);
}

/* Optimal countdown: hold A from frame s..239 (and onward); pick the latest-start
 * window landing in the 70-frame bucket (0.94 < charge <= 0.95, no burnout). */
static std::vector<uint32_t> find_start_boost(const Ctx &cx, MkwKart *root_out) {
    int best_s = -1; float best_charge = 0.0f; float best_speed = -1.0f;
    for (int s = 0; s < 240; s++) {
        MkwKart k;
        cpu_init(cx, &k);
        float charge = 0.0f; int16_t idx = 0; float sp260 = 0.0f;
        for (uint32_t f = 0; f < 260; f++) {
            MkwPadIn p = act_to_pad(mk_act((int)f >= s ? BTN_A : 0u, 7, 7));
            mkw_step_kart(&k, &g_course, p);
            if (f == 239) { charge = k.st.start_boost_charge; idx = k.st.start_boost_idx; }
        }
        sp260 = k.move.speed;
        if (idx == 5 && !mkw_bit_on(&k.st, MK_ST_BURNOUT) && sp260 > best_speed) {
            best_s = s; best_charge = charge; best_speed = sp260;
        }
    }
    if (best_s < 0) { fprintf(stderr, "FATAL: no 70-frame start boost window found\n"); exit(1); }
    std::vector<uint32_t> pads(240);
    for (int f = 0; f < 240; f++) pads[f] = mk_act(f >= best_s ? BTN_A : 0u, 7, 7);
    MkwKart k;
    cpu_init(cx, &k);
    for (int f = 0; f < 240; f++) mkw_step_kart(&k, &g_course, act_to_pad(pads[f]));
    *root_out = k;
    printf("[start] hold A frames %d..239 (%d f): start_boost_charge=%.6f (bucket 0.94-0.95 -> 70f MT) "
           "burnout=0 speed@260=%.4f\n", best_s, 240 - best_s, best_charge, best_speed);
    return pads;
}

typedef struct {
    int32_t finish;     /* -1 if not finished within tape */
    float comp;         /* race_completion after last pad */
    float x, y, z;
} TapeResult;

static TapeResult cpu_run_tape(const Ctx &cx, const std::vector<uint32_t> &tape,
                               std::vector<MkwKart> *ckpts, uint32_t ck_every) {
    MkwKart k;
    cpu_init(cx, &k);
    TapeResult r; r.finish = -1;
    if (ckpts) ckpts->clear();
    for (uint32_t f = 0; f < tape.size(); f++) {
        if (ckpts && f >= MKW_RACE_START && ((f - MKW_RACE_START) % ck_every) == 0u) ckpts->push_back(k);
        mkw_step_kart(&k, &g_course, act_to_pad(tape[f]));
        if (r.finish < 0 && k.race.stage >= MKW_STAGE_DONE) r.finish = (int32_t)k.race.race_timer;
    }
    r.comp = k.race.race_completion; r.x = k.dyn.pos.x; r.y = k.dyn.pos.y; r.z = k.dyn.pos.z;
    return r;
}

/* Mandatory 0-ULP CPU verification: full 48-word compare GPU replay vs CPU replay,
 * plus finish frame and end position vs the search's GPU-reported state. */
static bool verify_tape(Ctx &cx, const std::vector<uint32_t> &tape, int32_t gpu_search_finish,
                        const float *gpu_search_pos, const char *tag) {
    uint32_t n = (uint32_t)tape.size();
    std::vector<uint32_t> cpu_w((size_t)n * MKW_NF), gpu_w((size_t)n * MKW_NF);
    MkwKart k;
    cpu_init(cx, &k);
    int32_t cpu_finish = -1;
    for (uint32_t f = 0; f < n; f++) {
        mkw_step_kart(&k, &g_course, act_to_pad(tape[f]));
        if (cpu_finish < 0 && k.race.stage >= MKW_STAGE_DONE) cpu_finish = (int32_t)k.race.race_timer;
        mkw_export_raw(&k, &cpu_w[(size_t)f * MKW_NF]);
    }
    uint32_t *d_tape, *d_w; int32_t *d_fin;
    CUDA_CHECK(cudaMalloc(&d_tape, (size_t)n * 4));
    CUDA_CHECK(cudaMalloc(&d_w, (size_t)n * MKW_NF * 4));
    CUDA_CHECK(cudaMalloc(&d_fin, 4));
    CUDA_CHECK(cudaMemcpy(d_tape, tape.data(), (size_t)n * 4, cudaMemcpyHostToDevice));
    k_replay<<<1, 1>>>(cx.d_course, cx.d_param, d_tape, n, d_w, d_fin);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    int32_t gpu_finish = -1;
    CUDA_CHECK(cudaMemcpy(gpu_w.data(), d_w, (size_t)n * MKW_NF * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&gpu_finish, d_fin, 4, cudaMemcpyDeviceToHost));
    cudaFree(d_tape); cudaFree(d_w); cudaFree(d_fin);

    uint64_t mism = 0; float max_pos_err = 0.0f; int first_f = -1, first_w = -1;
    for (uint32_t f = 0; f < n; f++) {
        for (int w = 0; w < MKW_NF; w++) {
            uint32_t a = cpu_w[(size_t)f * MKW_NF + w], b = gpu_w[(size_t)f * MKW_NF + w];
            if (a != b) {
                mism++;
                if (first_f < 0) { first_f = (int)f; first_w = w; }
                if (w >= MKW_F_POS_X && w <= MKW_F_POS_Z) {
                    float e = fabsf(mkw_u2f(a) - mkw_u2f(b));
                    if (!(e <= max_pos_err)) max_pos_err = isfinite(e) ? e : INFINITY;
                }
            }
        }
    }
    bool search_ok = true;
    if (gpu_search_finish != -2 && gpu_search_finish != cpu_finish) search_ok = false;
    if (gpu_search_pos) {
        if (mkw_f2u(gpu_search_pos[0]) != mkw_f2u(k.dyn.pos.x) ||
            mkw_f2u(gpu_search_pos[1]) != mkw_f2u(k.dyn.pos.y) ||
            mkw_f2u(gpu_search_pos[2]) != mkw_f2u(k.dyn.pos.z)) search_ok = false;
    }
    bool pass = mism == 0 && gpu_finish == cpu_finish && max_pos_err == 0.0f && search_ok;
    char tbuf[32];
    fmt_time(cpu_finish, tbuf, sizeof(tbuf));
    if (pass) {
        printf("CPU_VERIFY: PASS (0 ULP exact) [%s] frames=%u words=%llu mismatched_words=0 "
               "max_pos_err=0 cpu_finish_frame=%d gpu_finish_frame=%d search_finish_frame=%d "
               "finish_frame=%d official_time=%s\n",
               tag, n, (unsigned long long)n * MKW_NF, cpu_finish, gpu_finish, gpu_search_finish,
               cpu_finish, tbuf);
    } else {
        printf("CPU_VERIFY: FAIL [%s] frames=%u mismatched_words=%llu first=(f=%d,w=%d) "
               "max_pos_err=%g cpu_finish=%d gpu_replay_finish=%d search_finish=%d search_state_match=%d\n",
               tag, n, (unsigned long long)mism, first_f, first_w, (double)max_pos_err,
               cpu_finish, gpu_finish, gpu_search_finish, (int)search_ok);
    }
    return pass;
}

/* ---- Coarse-to-fine local window polish ---- */
static void write_outputs(Ctx &cx, const std::vector<uint32_t> &tape, int32_t finish,
                          bool verified, const char *extra_json);

/* Beam mode: best 0-ULP-verified finishing tape written to --out so far. Any
 * intermediate result that beats it is verified and written out immediately. */
struct KeepBest {
    int32_t finish = -1;
    std::vector<uint32_t> tape;
};
static void keep_offer(Ctx &cx, KeepBest *keep, const std::vector<uint32_t> &tape, int32_t finish,
                       const char *stage) {
    if (!keep || finish < 0 || (keep->finish >= 0 && finish >= keep->finish)) return;
    if (!verify_tape(cx, tape, finish, nullptr, stage)) return;
    printf("[keep] %s beats kept %d -> %d: writing --out immediately\n", stage, keep->finish, finish);
    keep->finish = finish;
    keep->tape = tape;
    char ex[96];
    snprintf(ex, sizeof(ex), "\"stage\":\"%s-intermediate\"", stage);
    write_outputs(cx, tape, finish, true, ex);
    fflush(stdout);
}

static void polish(Ctx &cx, std::vector<uint32_t> &tape, int32_t &finish, KeepBest *keep = nullptr) {
    const Opts &o = cx.o;
    if (o.polish_iters == 0) return;
    const uint32_t CK = 60;
    const uint32_t WS[5] = {120, 60, 24, 12, 4};
    const uint32_t GS[5] = {16, 16, 4, 4, 1};
    const uint32_t WMAX = 120;
    uint32_t N = o.polish_cands;

    std::vector<MkwKart> ck;
    TapeResult base = cpu_run_tape(cx, tape, &ck, CK);
    finish = base.finish;
    float base_comp = base.comp;
    bool finished = finish >= 0;

    MkwKart *d_ck; uint32_t *d_tape, *d_mut; RollMeta *d_meta;
    size_t max_ck = tape.size() / CK + 4;
    CUDA_CHECK(cudaMalloc(&d_ck, max_ck * sizeof(MkwKart)));
    CUDA_CHECK(cudaMalloc(&d_tape, tape.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_mut, (size_t)N * WMAX * 4));
    CUDA_CHECK(cudaMalloc(&d_meta, (size_t)N * sizeof(RollMeta)));
    auto upload = [&]() {
        CUDA_CHECK(cudaMemcpy(d_ck, ck.data(), ck.size() * sizeof(MkwKart), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tape, tape.data(), tape.size() * 4, cudaMemcpyHostToDevice));
    };
    upload();
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    std::mt19937 hr(o.seed ^ 0x5A5A1234u);
    std::vector<RollMeta> meta(N);
    std::vector<uint32_t> mut(WMAX);
    uint32_t accepted = 0;
    int32_t start_finish = finish;
    float start_comp = base_comp;
    double t0w = now_sec();

    for (uint32_t it = 0; it < o.polish_iters; it++) {
        uint32_t lvl = (uint32_t)((uint64_t)it * 5u / o.polish_iters);
        uint32_t L = (uint32_t)tape.size();
        uint32_t W = WS[lvl], g = GS[lvl];
        if (L < MKW_RACE_START + W + 2) continue;
        uint32_t t0 = MKW_RACE_START + (uint32_t)(hr() % (L - W - MKW_RACE_START));
        uint32_t ci = (t0 - MKW_RACE_START) / CK;
        if (ci >= ck.size()) ci = (uint32_t)ck.size() - 1u;
        uint32_t c0 = MKW_RACE_START + ci * CK;
        uint32_t e = std::min(t0 + W + 240u, L);

        CUDA_CHECK(cudaEventRecord(e0));
        k_polish<<<(N + MKW_SEARCH_BLOCK - 1) / MKW_SEARCH_BLOCK, MKW_SEARCH_BLOCK>>>(
            d_ck + ci, c0, t0, W, g, e, d_tape, N, o.seed, it, cx.d_course, d_meta, d_mut);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(e1));
        timed_add(cx, e0, e1, (double)N * (double)(e - c0));
        CUDA_CHECK(cudaMemcpy(meta.data(), d_meta, (size_t)N * sizeof(RollMeta), cudaMemcpyDeviceToHost));

        const RollMeta &b0 = meta[0];
        /* rank candidates that beat the unmutated baseline at frame e */
        std::vector<uint32_t> cand;
        for (uint32_t i = 1; i < N; i++) {
            const RollMeta &m = meta[i];
            if (m.nan) continue;
            bool better;
            if (m.finish >= 0) better = (b0.finish < 0) || (m.finish < b0.finish);
            else better = (b0.finish < 0) && (m.comp > b0.comp);
            if (better) cand.push_back(i);
        }
        std::sort(cand.begin(), cand.end(), [&](uint32_t a, uint32_t b) {
            const RollMeta &x = meta[a], &y = meta[b];
            int32_t fx = x.finish >= 0 ? x.finish : INT32_MAX, fy = y.finish >= 0 ? y.finish : INT32_MAX;
            if (fx != fy) return fx < fy;
            if (x.comp != y.comp) return x.comp > y.comp;
            return a < b;
        });
        if (cand.size() > 8) cand.resize(8);
        /* CPU full-race check from the cached checkpoint for the top candidates */
        for (uint32_t ci2 = 0; ci2 < cand.size(); ci2++) {
            uint32_t tid = cand[ci2];
            CUDA_CHECK(cudaMemcpy(mut.data(), d_mut + (size_t)tid * W, W * 4, cudaMemcpyDeviceToHost));
            std::vector<uint32_t> nt = tape;
            for (uint32_t f = 0; f < W; f++) nt[t0 + f] = mut[f];
            MkwKart k = ck[ci];
            int32_t nf = -1;
            uint32_t f = c0;
            for (; f < L; f++) {
                mkw_step_kart(&k, &g_course, act_to_pad(nt[f]));
                if (k.race.stage >= MKW_STAGE_DONE) { nf = (int32_t)k.race.race_timer; break; }
            }
            bool ok;
            if (finished) ok = nf >= 0 && nf < finish;
            else ok = nf >= 0 || k.race.race_completion > base_comp;
            if (ok) {
                if (nf >= 0) nt.resize((size_t)nf);
                tape.swap(nt);
                TapeResult r = cpu_run_tape(cx, tape, &ck, CK);
                finish = r.finish; base_comp = r.comp; finished = finish >= 0;
                upload();
                accepted++;
                char tb[32]; fmt_time(finish, tb, sizeof(tb));
                printf("[polish] it=%u W=%u g=%u t0=%u ACCEPT -> finish=%d (%s) comp=%.5f\n",
                       it, W, g, t0, finish, finish >= 0 ? tb : "DNF", (double)base_comp);
                keep_offer(cx, keep, tape, finish, "beam-polish");
                fflush(stdout);
                break;
            }
        }
        if ((it + 1) % 20 == 0 || it + 1 == o.polish_iters) {
            printf("[polish] it=%u/%u W=%u accepted=%u finish=%d comp=%.5f Mfps=%.1f wall=%.1fs\n",
                   it + 1, o.polish_iters, W, accepted, finish, (double)base_comp, mfps(cx),
                   now_sec() - t0w);
        }
    }
    printf("[polish] done: %u accepted, finish %d -> %d (%+d frames), comp %.5f -> %.5f\n",
           accepted, start_finish, finish,
           (start_finish >= 0 && finish >= 0) ? finish - start_finish : 0,
           (double)start_comp, (double)base_comp);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_ck); cudaFree(d_tape); cudaFree(d_mut); cudaFree(d_meta);
}

static void write_outputs(Ctx &cx, const std::vector<uint32_t> &tape, int32_t finish,
                          bool verified, const char *extra_json) {
    const Opts &o = cx.o;
    if (o.out_tape.empty()) return;
    char tb[32];
    fmt_time(finish, tb, sizeof(tb));
    FILE *f = fopen(o.out_tape.c_str(), "w");
    if (!f) { perror(o.out_tape.c_str()); return; }
    fprintf(f, "# course=%s driver=%u vehicle=%u drift=%u frames=%zu finish_frame=%d time=%s\n",
            o.course.c_str(), o.driver, o.vehicle, o.drift, tape.size(), finish, tb);
    fprintf(f, "# intro_zero_steps=%u pad=gcn_raw(_pad=0) frame=race_timer_before_step race_start=%u cpu_verify=%s\n",
            MKW_INTRO_STEPS, MKW_RACE_START, verified ? "PASS_0ULP" : "FAIL");
    for (uint32_t i = 0; i < tape.size(); i++) {
        MkwPadIn p = act_to_pad(tape[i]);
        fprintf(f, "%u %04x %d %d\n", i, p.button, (int)p.stick_x, (int)p.stick_y);
    }
    fclose(f);
    std::string jp = o.out_tape + ".json";
    FILE *j = fopen(jp.c_str(), "w");
    if (j) {
        std::string tj; /* M'SS"mmm contains a double quote: escape for JSON */
        for (const char *p = tb; *p; p++) { if (*p == '"' || *p == '\\') tj += '\\'; tj += *p; }
        fprintf(j, "{\"mode\":\"%s\",\"course\":\"%s\",\"driver\":%u,\"vehicle\":%u,\"drift\":%u,"
                   "\"frames\":%zu,\"finish_frame\":%d,\"time\":\"%s\",\"cpu_verify\":%s,"
                   "\"rollout_steps\":%.0f,\"rollout_ms\":%.1f,\"rollout_mfps\":%.2f,"
                   "\"gpu_steps\":%.0f,\"gpu_ms\":%.1f,\"mfps_all\":%.2f,\"wall_s\":%.2f,"
                   "\"swarm_records\":%u%s%s}\n",
                o.mode.c_str(), o.course.c_str(), o.driver, o.vehicle, o.drift, tape.size(), finish,
                tj.c_str(), verified ? "true" : "false", cx.roll_steps, cx.roll_ms, mfps(cx),
                cx.gpu_steps, cx.gpu_ms, mfps_all(cx),
                now_sec() - cx.t_start, cx.swarm_records, extra_json ? "," : "", extra_json ? extra_json : "");
        fclose(j);
    }
    printf("[out] tape=%s (%zu frames) summary=%s\n", o.out_tape.c_str(), tape.size(), jp.c_str());
}

/* ------------------------------------------------------------------------- */
/* Beam mode                                                                 */
/* ------------------------------------------------------------------------- */
/* Finished: pure race time (1e9 - finish). Unfinished: 1e4 x (race_completion +
 * mushroom value) + 0.1 x speed. Lap-aware mushroom value: only as many mushrooms
 * as laps still to come after the current one (min(items, laps - lap)) are worth
 * full shroom_val; surplus hoarded mushrooms are worth 0.15 x shroom_val. So at
 * the end of lap 1, 2 mushrooms (one each for laps 2 and 3) beat hoarding 3, and
 * at the end of lap 2, 1 mushroom beats hoarding 2 or 3. */
static uint32_t g_target_laps = 3;
static double beam_score(const RollMeta &m, float shroom_val) {
    if (m.nan) return -1e30;
    if (m.finish >= 0) return 1e9 - (double)m.finish;
    int32_t items = std::max(m.items, 0);
    int32_t lap = std::max(m.lap, 1);
    int32_t eff = std::min(items, std::max(0, (int32_t)g_target_laps - lap));
    double sv = (double)shroom_val;
    return 1e4 * ((double)m.comp + sv * (double)eff + 0.15 * sv * (double)(items - eff)) +
           (double)m.speed * 0.1;
}

static uint64_t bin_key(const RollMeta &m, uint32_t bucket) {
    int64_t bx = (int64_t)floorf(m.x / 150.0f), by = (int64_t)floorf(m.y / 150.0f),
            bz = (int64_t)floorf(m.z / 150.0f);
    return ((uint64_t)(bx & 0xFFFF)) | ((uint64_t)(by & 0xFFFF) << 16) |
           ((uint64_t)(bz & 0xFFFF) << 32) | ((uint64_t)bucket << 48);
}

/* Per-pass result of the beam search. */
struct BeamOut {
    std::vector<uint32_t> tape;
    int32_t finish = -1, search_finish = -1;
    uint64_t nan_total = 0;
    bool ok = false;
};

/* One beam pass. `warm` (may be empty) is a full tape whose first 240 pads are
 * `countdown`; slot 0 replays it verbatim so the pass never regresses past it. */
static int run_beam_pass(Ctx &cx, const std::vector<uint32_t> &countdown, const MkwKart &root,
                         const std::vector<uint32_t> &warm, uint32_t S, uint32_t pass, BeamOut &out,
                         KeepBest *keep) {
    const Opts &o = cx.o;
    uint32_t B = o.beam, K = o.branch, H = o.horizon;
    uint32_t N = B * K;
    if (S > H) { fprintf(stderr, "stride must be <= horizon\n"); return 1; }
    if ((uint64_t)B * K > 0x7FFFFFFFull) { fprintf(stderr, "beam*branch too large\n"); return 1; }

    /* warm-start upload: tape + prefix-max race_completion for progress alignment */
    WarmCtx wc; memset(&wc, 0, sizeof(wc));
    uint32_t *d_warm = nullptr; float *d_wcmax = nullptr;
    bool warm_on = !warm.empty();
    if (warm_on) {
        std::vector<float> wcmax(warm.size() + 1);
        MkwKart k;
        cpu_init(cx, &k);
        float cm = k.race.race_completion;
        wcmax[0] = cm;
        for (size_t f = 0; f < warm.size(); f++) {
            mkw_step_kart(&k, &g_course, act_to_pad(warm[f]));
            if (k.race.race_completion > cm) cm = k.race.race_completion;
            wcmax[f + 1] = cm;
        }
        CUDA_CHECK(cudaMalloc(&d_warm, warm.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_wcmax, wcmax.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_warm, warm.data(), warm.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wcmax, wcmax.data(), wcmax.size() * sizeof(float), cudaMemcpyHostToDevice));
        wc.tape = d_warm; wc.wcmax = d_wcmax; wc.len = (int32_t)warm.size();
        wc.exact = 1u;
        wc.n_warm = std::max(1u, K * 35u / 100u);
        printf("[beam] pass %u: warm-start %zu frames, %u/%u branches per parent follow+mutate it, "
               "slot 0 = verbatim baseline\n", pass, warm.size(), wc.n_warm > 0 ? wc.n_warm - 1u : 0u, K);
    }

    MkwKart *d_par, *d_next; MacroGen *d_pgen, *d_ngen, *d_cgen;
    RollMeta *d_meta, *d_cmeta; uint32_t *d_cpads, *d_sel, *d_hpads; SwarmRec *d_swarm = nullptr;
    CUDA_CHECK(cudaMalloc(&d_par, (size_t)B * sizeof(MkwKart)));
    CUDA_CHECK(cudaMalloc(&d_next, (size_t)B * sizeof(MkwKart)));
    CUDA_CHECK(cudaMalloc(&d_pgen, (size_t)B * sizeof(MacroGen)));
    CUDA_CHECK(cudaMalloc(&d_ngen, (size_t)B * sizeof(MacroGen)));
    CUDA_CHECK(cudaMalloc(&d_cgen, (size_t)N * sizeof(MacroGen)));
    CUDA_CHECK(cudaMalloc(&d_meta, (size_t)N * sizeof(RollMeta)));
    CUDA_CHECK(cudaMalloc(&d_cmeta, (size_t)B * sizeof(RollMeta)));
    CUDA_CHECK(cudaMalloc(&d_cpads, (size_t)N * S * 4));
    CUDA_CHECK(cudaMalloc(&d_sel, (size_t)B * 4));
    CUDA_CHECK(cudaMalloc(&d_hpads, (size_t)B * S * 4));

    uint32_t est_windows = (o.max_frames > MKW_RACE_START ? o.max_frames - MKW_RACE_START : S) / S + 1;
    uint32_t sw_per = cx.swarm_f ? std::max(1u, o.swarm_max / est_windows) : 0u;
    sw_per = std::min(sw_per, N);
    uint32_t sw_slots = H / 4u;
    if (sw_per) CUDA_CHECK(cudaMalloc(&d_swarm, (size_t)sw_per * sw_slots * sizeof(SwarmRec)));
    std::vector<SwarmRec> h_swarm((size_t)sw_per * sw_slots);

    /* beam starts as B copies of the post-countdown root, each with a fresh plan */
    std::vector<MkwKart> roots(B, root);
    CUDA_CHECK(cudaMemcpy(d_par, roots.data(), (size_t)B * sizeof(MkwKart), cudaMemcpyHostToDevice));
    roots.clear(); roots.shrink_to_fit();
    std::vector<MacroGen> gens(B);
    for (uint32_t i = 0; i < B; i++) {
        uint32_t r = seed_mix(o.seed, 0xFFFFu, i, 7);
        uint32_t fl = gen_rand_flags(&r);
        gen_reset(&gens[i], r, seed_mix(o.seed, 0xFFFEu, i, 9), fl);
    }
    CUDA_CHECK(cudaMemcpy(d_pgen, gens.data(), (size_t)B * sizeof(MacroGen), cudaMemcpyHostToDevice));

    struct Hist { std::vector<uint32_t> parent; std::vector<uint32_t> pads; };
    std::vector<Hist> hist;
    std::vector<RollMeta> meta(N), cmeta(B);
    std::vector<uint32_t> sel; sel.reserve(B);
    std::vector<std::pair<double, uint32_t>> order(N);
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));

    uint32_t frame = MKW_RACE_START;
    int32_t final_slot = -1, final_finish = -1;
    uint32_t window = 0;
    uint64_t nan_total = 0;
    while (true) {
        uint32_t base = cx.swarm_trajs;
        bool do_sw = sw_per > 0 && cx.swarm_trajs + sw_per <= o.swarm_max;
        if (do_sw) CUDA_CHECK(cudaMemset(d_swarm, 0xFF, (size_t)sw_per * sw_slots * sizeof(SwarmRec)));
        CUDA_CHECK(cudaEventRecord(e0));
        k_beam_rollout<<<(N + MKW_SEARCH_BLOCK - 1) / MKW_SEARCH_BLOCK, MKW_SEARCH_BLOCK>>>(
            d_par, d_pgen, N, K, H, S, o.seed, window, frame, wc, cx.d_course, d_meta, d_cpads, d_cgen,
            do_sw ? sw_per : 0u, do_sw ? N / sw_per : 1u, base, do_sw ? d_swarm : nullptr);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(e1));
        timed_add(cx, e0, e1, (double)N * (double)H);
        CUDA_CHECK(cudaMemcpy(meta.data(), d_meta, (size_t)N * sizeof(RollMeta), cudaMemcpyDeviceToHost));
        if (do_sw) {
            CUDA_CHECK(cudaMemcpy(h_swarm.data(), d_swarm, h_swarm.size() * sizeof(SwarmRec), cudaMemcpyDeviceToHost));
            swarm_write(cx, h_swarm, sw_per, sw_slots);
        }

        /* ---- item-stratified, bin-deduplicated beam selection ---- */
        for (uint32_t i = 0; i < N; i++) {
            order[i].first = beam_score(meta[i], o.shroom_val);
            order[i].second = i;
            nan_total += meta[i].nan;
        }
        std::sort(order.begin(), order.end(), [](const std::pair<double, uint32_t> &a,
                                                 const std::pair<double, uint32_t> &b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        sel.clear();
        std::vector<uint8_t> taken(N, 0);
        std::unordered_map<uint64_t, uint32_t> bins;
        uint32_t quota = std::max(1u, B / 4u), bucket_n[4] = {0, 0, 0, 0};
        if (warm_on) {
            /* tid 0 = verbatim warm baseline, pinned to slot 0 (never regress) */
            uint32_t bk = (uint32_t)std::min(std::max(meta[0].items, 0), 3);
            taken[0] = 1; bins[bin_key(meta[0], bk)]++; bucket_n[bk]++;
            sel.push_back(0);
        }
        for (int sp = 0; sp < 3 && sel.size() < B; sp++) {
            for (uint32_t r = 0; r < N && sel.size() < B; r++) {
                uint32_t i = order[r].second;
                if (taken[i] || meta[i].nan) continue;
                uint32_t bk = (uint32_t)std::min(std::max(meta[i].items, 0), 3);
                uint64_t key = bin_key(meta[i], bk);
                if (sp == 0) {
                    if (bucket_n[bk] >= quota || bins[key] >= 2u) continue;
                } else if (sp == 1) {
                    if (bins[key] >= 4u) continue;
                }
                taken[i] = 1; bins[key]++; bucket_n[bk]++;
                sel.push_back(i);
            }
        }
        std::sort(sel.begin() + (warm_on && !sel.empty() ? 1 : 0), sel.end(), [&](uint32_t a, uint32_t b) {
            double sa = beam_score(meta[a], o.shroom_val), sb = beam_score(meta[b], o.shroom_val);
            if (sa != sb) return sa > sb;
            return a < b;
        });
        uint32_t nb = (uint32_t)sel.size();
        if (nb == 0) { fprintf(stderr, "FATAL: beam collapsed (all NaN)\n"); return 1; }

        CUDA_CHECK(cudaMemcpy(d_sel, sel.data(), (size_t)nb * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaEventRecord(e0));
        k_beam_commit<<<(nb + MKW_SEARCH_BLOCK - 1) / MKW_SEARCH_BLOCK, MKW_SEARCH_BLOCK>>>(
            d_par, d_sel, nb, K, S, d_cpads, d_cgen, cx.d_course, d_next, d_ngen, d_hpads, d_cmeta);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(e1));
        timed_add(cx, e0, e1, (double)nb * (double)S, false);
        Hist h;
        h.parent.resize(nb); h.pads.resize((size_t)nb * S);
        for (uint32_t i = 0; i < nb; i++) h.parent[i] = sel[i] / K;
        CUDA_CHECK(cudaMemcpy(h.pads.data(), d_hpads, (size_t)nb * S * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cmeta.data(), d_cmeta, (size_t)nb * sizeof(RollMeta), cudaMemcpyDeviceToHost));
        hist.push_back(std::move(h));

        /* pad unused beam slots (if any) with copies of slot 0 */
        if (nb < B) {
            for (uint32_t i = nb; i < B; i++) {
                CUDA_CHECK(cudaMemcpy(d_next + i, d_next, sizeof(MkwKart), cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpy(d_ngen + i, d_ngen, sizeof(MacroGen), cudaMemcpyDeviceToDevice));
            }
            Hist &hh = hist.back();
            hh.parent.resize(B, hh.parent[0]);
            hh.pads.resize((size_t)B * S);
            for (uint32_t i = nb; i < B; i++)
                memcpy(&hh.pads[(size_t)i * S], &hh.pads[0], S * 4);
            for (uint32_t i = nb; i < B; i++) cmeta[i] = cmeta[0];
        }
        std::swap(d_par, d_next);
        std::swap(d_pgen, d_ngen);
        frame += S;
        window++;

        for (uint32_t i = 0; i < B; i++) {
            if (cmeta[i].finish >= 0 && (final_finish < 0 || cmeta[i].finish < final_finish)) {
                final_finish = cmeta[i].finish; final_slot = (int32_t)i;
            }
        }
        const RollMeta &best = meta[order[0].second];
        if (window % 10 == 0 || final_slot >= 0) {
            printf("[beam] w=%u frame=%u best: lap=%d kcp=%d comp=%.4f speed=%.2f items=%d finish=%d "
                   "| beam0 comp=%.4f lap=%d | buckets=%u/%u/%u/%u | Mfps=%.1f wall=%.1fs\n",
                   window, frame, best.lap, best.kcp, (double)best.comp, (double)best.speed, best.items,
                   best.finish, (double)cmeta[0].comp, cmeta[0].lap, bucket_n[0], bucket_n[1],
                   bucket_n[2], bucket_n[3], mfps(cx), now_sec() - cx.t_start);
            fflush(stdout);
        }
        if (final_slot >= 0) break;
        if (frame >= o.max_frames) { final_slot = 0; break; }
    }

    /* backtrack committed pads */
    std::vector<uint32_t> tape;
    {
        std::vector<uint32_t> rev;
        uint32_t s = (uint32_t)final_slot;
        for (int w = (int)hist.size() - 1; w >= 0; w--) {
            for (int f = (int)S - 1; f >= 0; f--) rev.push_back(hist[w].pads[(size_t)s * S + f]);
            s = hist[w].parent[s];
        }
        tape = countdown;
        tape.insert(tape.end(), rev.rbegin(), rev.rend());
    }
    const RollMeta &fm = cmeta[final_slot];
    float gpos[3] = {fm.x, fm.y, fm.z};
    char tb[32]; fmt_time(final_finish, tb, sizeof(tb));
    printf("[beam] pass %u search done: stride=%u windows=%u finish_frame=%d (%s) nan_rollouts=%llu "
           "rollout_steps=%.3e gpu_ms=%.1f Mfps=%.2f wall=%.1fs\n", pass, S, window, final_finish, tb,
           (unsigned long long)nan_total, cx.gpu_steps, cx.gpu_ms, mfps(cx), now_sec() - cx.t_start);

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_par); cudaFree(d_next); cudaFree(d_pgen); cudaFree(d_ngen); cudaFree(d_cgen);
    cudaFree(d_meta); cudaFree(d_cmeta); cudaFree(d_cpads); cudaFree(d_sel); cudaFree(d_hpads);
    if (d_swarm) cudaFree(d_swarm);
    if (d_warm) cudaFree(d_warm);
    if (d_wcmax) cudaFree(d_wcmax);

    /* 0-ULP check of the raw search output (full committed length, against GPU beam state) */
    bool ok = verify_tape(cx, tape, final_finish, gpos, "beam-search");
    if (final_finish >= 0) tape.resize((size_t)final_finish);
    /* intermediate win: write --out now so a stopped run never loses it */
    if (ok) keep_offer(cx, keep, tape, final_finish, "beam-search");

    int32_t finish = final_finish;
    polish(cx, tape, finish, keep);
    bool ok2 = verify_tape(cx, tape, -2, nullptr, "final");
    out.tape.swap(tape);
    out.finish = finish;
    out.search_finish = final_finish;
    out.nan_total = nan_total;
    out.ok = ok && ok2;
    return 0;
}

/* Multi-pass driver: pass p uses stride/(p+1) (24 -> 12 -> 8) and warm-starts
 * from the previous pass's winning tape (or --warm-tape for pass 0). The kept
 * tape never gets slower: a pass that fails to beat its warm tape keeps it. */
static int run_beam(Ctx &cx, const std::vector<uint32_t> &countdown0, const MkwKart &root0,
                    const std::vector<uint32_t> &warm0) {
    Opts &o = cx.o;
    const uint32_t seed0 = o.seed;
    std::vector<uint32_t> warm = warm0;
    int32_t warm_finish = -1;
    bool warm_ok = false;
    if (!warm.empty()) {
        warm_finish = cpu_run_tape(cx, warm, nullptr, 1).finish;
        if (warm_finish >= 0 && warm.size() > (size_t)warm_finish) warm.resize((size_t)warm_finish);
        warm_ok = verify_tape(cx, warm, -2, nullptr, "warm-start");
    }
    BeamOut best;
    best.tape = warm; best.finish = warm_finish; best.ok = warm_ok;
    uint64_t nan_all = 0;
    int32_t first_search = -1;
    int rc = 0;
    for (uint32_t pass = 0; pass < o.passes; pass++) {
        uint32_t S = std::max(1u, o.stride / (pass + 1u));
        std::vector<uint32_t> countdown = countdown0;
        MkwKart root = root0;
        if (!warm.empty() && warm.size() >= MKW_RACE_START) {
            countdown.assign(warm.begin(), warm.begin() + MKW_RACE_START);
            cpu_init(cx, &root);
            for (uint32_t f = 0; f < MKW_RACE_START; f++) mkw_step_kart(&root, &g_course, act_to_pad(warm[f]));
        }
        o.seed = seed0 + pass * 1000003u;
        BeamOut po;
        KeepBest keep;
        if (best.ok && best.finish >= 0) { keep.finish = best.finish; keep.tape = best.tape; }
        rc = run_beam_pass(cx, countdown, root, warm, S, pass, po, &keep);
        o.seed = seed0;
        if (rc != 0) return rc;
        nan_all += po.nan_total;
        if (first_search < 0) first_search = po.search_finish;
        /* an intermediate verified win (already on --out) can beat the pass's final tape */
        if (keep.finish >= 0 && (!po.ok || po.finish < 0 || keep.finish < po.finish)) {
            po.tape = keep.tape; po.finish = keep.finish; po.ok = true;
        }
        bool better = po.ok && po.finish >= 0 && (best.finish < 0 || po.finish < best.finish);
        bool first_unfinished = best.tape.empty();
        char tb[32], tw[32];
        fmt_time(po.finish, tb, sizeof(tb));
        fmt_time(best.finish, tw, sizeof(tw));
        printf("[pass] %u/%u stride=%u -> finish=%d (%s) verify=%s | kept-before=%d (%s) -> %s\n",
               pass + 1, o.passes, S, po.finish, tb, po.ok ? "PASS" : "FAIL", best.finish, tw,
               better ? "IMPROVED" : (first_unfinished ? "FIRST" : "KEEP-PREVIOUS"));
        if (better || first_unfinished) best = po;
        char ex[320];
        snprintf(ex, sizeof(ex), "\"search_finish_frame\":%d,\"beam\":%u,\"branch\":%u,\"horizon\":%u,"
                 "\"stride\":%u,\"passes_done\":%u,\"passes\":%u,\"warm_finish_frame\":%d,"
                 "\"shroom_val\":%.4f,\"nan_rollouts\":%llu", first_search, o.beam, o.branch, o.horizon,
                 S, pass + 1, o.passes, warm_finish, (double)o.shroom_val, (unsigned long long)nan_all);
        write_outputs(cx, best.tape, best.finish, best.ok, ex);
        fflush(stdout);
        warm = best.tape;
    }
    return best.ok ? 0 : 3;
}

/* ------------------------------------------------------------------------- */
/* Go-Explore mode                                                           */
/* ------------------------------------------------------------------------- */
struct Cell {
    uint64_t key;
    int32_t node;
    int32_t frame;
    float comp;
    int32_t lap, kcp, items;
    float y;
    uint32_t visits;
    bool frontier;
    bool ultra;   /* ultra-shortcut signature: >=2 KCP jump in 30f, or lap>=2 in <1200 race frames */
};
#define ULTRA_LAP_FRAMES 1200
#define ULTRA_WEIGHT     100.0
struct Node {
    int32_t parent;
    std::vector<uint32_t> pads;
};

static uint64_t cell_key(const RollMeta &m) {
    int64_t bx = (int64_t)floorf(m.x / 400.0f), by = (int64_t)floorf(m.y / 200.0f),
            bz = (int64_t)floorf(m.z / 400.0f);
    return ((uint64_t)(bx & 0xFFFF)) | ((uint64_t)(by & 0xFFF) << 16) | ((uint64_t)(bz & 0xFFFF) << 28) |
           ((uint64_t)((uint32_t)m.kcp & 0xFF) << 44) | ((uint64_t)((uint32_t)m.lap & 0xFF) << 52);
}

static std::vector<uint32_t> lineage(const std::vector<Node> &nodes, int32_t n) {
    std::vector<int32_t> chain;
    for (int32_t i = n; i >= 0; i = nodes[i].parent) chain.push_back(i);
    std::vector<uint32_t> t;
    for (auto it = chain.rbegin(); it != chain.rend(); ++it)
        t.insert(t.end(), nodes[*it].pads.begin(), nodes[*it].pads.end());
    return t;
}

static int run_goexplore(Ctx &cx, const std::vector<uint32_t> &countdown, const MkwKart &root) {
    const Opts &o = cx.o;
    uint32_t P = o.explore_parents, K = o.branch, H = o.horizon, REC = 30;
    if (H < REC) REC = H;
    uint32_t N = P * K, NR = H / REC, AMAX = o.archive_max;
    const uint32_t JOB_MAX = 16384;

    MkwKart *d_arch, *d_stage; uint32_t *d_sel, *d_pads, *d_jt, *d_js, *d_slots; RollMeta *d_recs;
    SwarmRec *d_swarm = nullptr;
    CUDA_CHECK(cudaMalloc(&d_arch, (size_t)AMAX * sizeof(MkwKart)));
    CUDA_CHECK(cudaMalloc(&d_stage, (size_t)JOB_MAX * sizeof(MkwKart)));
    CUDA_CHECK(cudaMalloc(&d_sel, (size_t)P * 4));
    CUDA_CHECK(cudaMalloc(&d_pads, (size_t)N * H * 4));
    CUDA_CHECK(cudaMalloc(&d_recs, (size_t)N * NR * sizeof(RollMeta)));
    CUDA_CHECK(cudaMalloc(&d_jt, JOB_MAX * 4));
    CUDA_CHECK(cudaMalloc(&d_js, JOB_MAX * 4));
    CUDA_CHECK(cudaMalloc(&d_slots, JOB_MAX * 4));
    uint32_t sw_per = cx.swarm_f ? std::min(N, std::max(1u, o.swarm_max / std::max(1u, o.iters))) : 0u;
    uint32_t sw_slots = H / 4u;
    if (sw_per) CUDA_CHECK(cudaMalloc(&d_swarm, (size_t)sw_per * sw_slots * sizeof(SwarmRec)));
    std::vector<SwarmRec> h_swarm((size_t)sw_per * sw_slots);

    std::vector<Node> nodes;
    nodes.push_back(Node{-1, countdown});
    std::vector<Cell> cells;
    std::unordered_map<uint64_t, uint32_t> cmap;
    RollMeta rm;
    fill_meta(&rm, &root, -1);
    Cell c0{cell_key(rm), 0, (int32_t)root.race.race_timer, rm.comp, rm.lap, rm.kcp, rm.items, rm.y, 0, false, false};
    /* key checkpoints per lap (current_kcp runs 0..last_kcp; spawn sits at lap 0, kcp=last) */
    const int32_t nk = std::max(1, (int32_t)(int8_t)root.race.extra_i[2] + 1);
    cells.push_back(c0);
    cmap[c0.key] = 0;
    CUDA_CHECK(cudaMemcpy(d_arch, &root, sizeof(MkwKart), cudaMemcpyHostToDevice));

    std::mt19937_64 hr(o.seed * 0x9E3779B97F4A7C15ull + 1);
    std::vector<RollMeta> recs((size_t)N * NR);
    std::vector<uint32_t> pads((size_t)N * H);
    std::vector<uint32_t> sel(P);
    std::vector<int32_t> sel_node(P);
    std::vector<int32_t> sel_lap(P), sel_kcp(P);
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));

    int32_t best_finish = -1; uint32_t best_steps = 0; int32_t best_fin_node = -1;
    float best_fin_pos[3] = {0, 0, 0};
    uint64_t nan_total = 0;
    uint32_t total_new = 0, total_repl = 0;

    for (uint32_t it = 0; it < o.iters; it++) {
        /* ---- weighted selection ---- */
        float ymin = FLT_MAX, ymax = -FLT_MAX, cmin = FLT_MAX, cmax = -FLT_MAX;
        for (const Cell &c : cells) {
            ymin = std::min(ymin, c.y); ymax = std::max(ymax, c.y);
            cmin = std::min(cmin, c.comp); cmax = std::max(cmax, c.comp);
        }
        std::vector<double> cum(cells.size());
        double acc = 0.0;
        for (size_t i = 0; i < cells.size(); i++) {
            const Cell &c = cells[i];
            double w = 1.0 / sqrt((double)c.visits + 1.0);
            if (c.frontier) w *= 10.0;
            if (c.ultra) w *= ULTRA_WEIGHT;
            w *= 1.0 + 2.0 * (double)((c.y - ymin) / (ymax - ymin + 1.0f));
            if (c.items > 0) w *= 2.0;
            double pr = (double)((c.comp - cmin) / (cmax - cmin + 1e-6f));
            w *= 1.0 + 9.0 * pr * pr * pr;   /* progress pressure toward the lap frontier */
            acc += w;
            cum[i] = acc;
        }
        std::uniform_real_distribution<double> U(0.0, acc);
        for (uint32_t p = 0; p < P; p++) {
            uint32_t ci = (uint32_t)(std::lower_bound(cum.begin(), cum.end(), U(hr)) - cum.begin());
            if (ci >= cells.size()) ci = (uint32_t)cells.size() - 1u;
            sel[p] = ci; sel_node[p] = cells[ci].node;
            sel_lap[p] = cells[ci].lap; sel_kcp[p] = cells[ci].kcp;
            cells[ci].visits++;
        }
        CUDA_CHECK(cudaMemcpy(d_sel, sel.data(), (size_t)P * 4, cudaMemcpyHostToDevice));

        uint32_t base = cx.swarm_trajs;
        bool do_sw = sw_per > 0 && cx.swarm_trajs + sw_per <= o.swarm_max;
        if (do_sw) CUDA_CHECK(cudaMemset(d_swarm, 0xFF, (size_t)sw_per * sw_slots * sizeof(SwarmRec)));
        CUDA_CHECK(cudaEventRecord(e0));
        k_explore_rollout<<<(N + MKW_SEARCH_BLOCK - 1) / MKW_SEARCH_BLOCK, MKW_SEARCH_BLOCK>>>(
            d_arch, d_sel, N, K, H, REC, o.seed, it, cx.d_course, d_pads, d_recs,
            do_sw ? sw_per : 0u, do_sw ? N / sw_per : 1u, base, do_sw ? d_swarm : nullptr);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(e1));
        timed_add(cx, e0, e1, (double)N * (double)H);
        CUDA_CHECK(cudaMemcpy(recs.data(), d_recs, recs.size() * sizeof(RollMeta), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(pads.data(), d_pads, pads.size() * 4, cudaMemcpyDeviceToHost));
        if (do_sw) {
            CUDA_CHECK(cudaMemcpy(h_swarm.data(), d_swarm, h_swarm.size() * sizeof(SwarmRec), cudaMemcpyDeviceToHost));
            swarm_write(cx, h_swarm, sw_per, sw_slots);
        }

        /* ---- archive update ---- */
        struct Pend { uint32_t tid, steps; RollMeta m; bool ultra; };
        std::unordered_map<uint64_t, Pend> pend;
        uint32_t it_nan = 0, it_ultra = 0;
        for (uint32_t tid = 0; tid < N; tid++) {
            /* ultra-shortcut signature, sticky along the rollout: a >=2 key-checkpoint
             * jump between consecutive 30f records (or from the parent cell) */
            int32_t prev_lin = sel_lap[tid / K] * nk + sel_kcp[tid / K];
            bool ultra = false;
            for (uint32_t r = 0; r < NR; r++) {
                const RollMeta &m = recs[(size_t)tid * NR + r];
                if (m.stage == 0xFFFFFFFFu) continue;
                if (m.nan) { it_nan++; continue; }
                int32_t lin = m.lap * nk + m.kcp;
                if (lin - prev_lin >= 2) ultra = true;
                prev_lin = lin;
                bool rec_ultra = ultra || (m.lap >= 2 && (int32_t)m.frame < (int32_t)MKW_RACE_START + ULTRA_LAP_FRAMES);
                if (m.finish >= 0) {
                    if (best_finish < 0 || m.finish < best_finish) {
                        best_finish = m.finish; best_steps = (uint32_t)m.boost;
                        best_fin_pos[0] = m.x; best_fin_pos[1] = m.y; best_fin_pos[2] = m.z;
                        /* store lineage immediately (pads buffer is overwritten next iter) */
                        Node nd; nd.parent = sel_node[tid / K];
                        nd.pads.assign(pads.begin() + (size_t)tid * H, pads.begin() + (size_t)tid * H + best_steps);
                        nodes.push_back(std::move(nd));
                        best_fin_node = (int32_t)nodes.size() - 1;
                    }
                    break;
                }
                uint64_t key = cell_key(m);
                auto ex = cmap.find(key);
                if (ex != cmap.end()) {
                    const Cell &c = cells[ex->second];
                    if (!((int32_t)m.frame < c.frame || ((int32_t)m.frame == c.frame && m.comp > c.comp))) continue;
                } else if (cells.size() + pend.size() >= AMAX) {
                    continue;
                }
                auto pe = pend.find(key);
                if (pe == pend.end() || m.frame < pe->second.m.frame ||
                    (m.frame == pe->second.m.frame && m.comp > pe->second.m.comp)) {
                    pend[key] = Pend{tid, (uint32_t)m.boost, m, rec_ultra};
                }
            }
        }
        nan_total += it_nan;

        std::vector<uint32_t> jt, js, jslot;
        std::vector<std::pair<uint64_t, Pend>> plist(pend.begin(), pend.end());
        std::sort(plist.begin(), plist.end(), [](const std::pair<uint64_t, Pend> &a,
                                                 const std::pair<uint64_t, Pend> &b) {
            if (a.second.m.comp != b.second.m.comp) return a.second.m.comp > b.second.m.comp;
            return a.first < b.first;
        });
        if (plist.size() > JOB_MAX) plist.resize(JOB_MAX);
        uint32_t it_new = 0, it_repl = 0;
        for (auto &kv : plist) {
            const Pend &pd = kv.second;
            uint32_t ptid = pd.tid / K;
            Node nd; nd.parent = sel_node[ptid];
            nd.pads.assign(pads.begin() + (size_t)pd.tid * H, pads.begin() + (size_t)pd.tid * H + pd.steps);
            nodes.push_back(std::move(nd));
            int32_t node = (int32_t)nodes.size() - 1;
            bool frontier = (pd.m.lap > sel_lap[ptid]) || (pd.m.lap == sel_lap[ptid] && pd.m.kcp != sel_kcp[ptid]);
            Cell c{kv.first, node, (int32_t)pd.m.frame, pd.m.comp, pd.m.lap, pd.m.kcp, pd.m.items, pd.m.y, 0, frontier, pd.ultra};
            if (pd.ultra) it_ultra++;
            auto ex = cmap.find(kv.first);
            uint32_t slot;
            if (ex != cmap.end()) {
                slot = ex->second;
                c.visits = cells[slot].visits;
                c.ultra = c.ultra || cells[slot].ultra;
                cells[slot] = c;
                it_repl++;
            } else {
                slot = (uint32_t)cells.size();
                cells.push_back(c);
                cmap[kv.first] = slot;
                it_new++;
            }
            jt.push_back(pd.tid); js.push_back(pd.steps); jslot.push_back(slot);
        }
        uint32_t nj = (uint32_t)jt.size();
        if (nj) {
            CUDA_CHECK(cudaMemcpy(d_jt, jt.data(), nj * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_js, js.data(), nj * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_slots, jslot.data(), nj * 4, cudaMemcpyHostToDevice));
            k_materialize<<<(nj + MKW_SEARCH_BLOCK - 1) / MKW_SEARCH_BLOCK, MKW_SEARCH_BLOCK>>>(
                d_arch, d_sel, K, d_pads, H, d_jt, d_js, nj, cx.d_course, d_stage);
            CUDA_CHECK(cudaGetLastError());
            k_scatter<<<nj, 256>>>(d_stage, d_slots, nj, d_arch);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        total_new += it_new; total_repl += it_repl;

        int32_t mlap = 0; float mcomp = -1e9f; float my = -1e9f;
        for (const Cell &c : cells) { mlap = std::max(mlap, c.lap); mcomp = std::max(mcomp, c.comp); my = std::max(my, c.y); }
        uint32_t n_ultra = 0;
        for (const Cell &c : cells) n_ultra += c.ultra ? 1u : 0u;
        printf("[goexplore] it=%u archive=%zu (+%u new, %u improved, %u ultra-sig) ultra_cells=%u nodes=%zu "
               "max_lap=%d max_comp=%.4f max_y=%.1f nan=%u best_finish=%d Mfps=%.1f wall=%.1fs\n",
               it + 1, cells.size(), it_new, it_repl, it_ultra, n_ultra, nodes.size(), mlap, (double)mcomp,
               (double)my, it_nan, best_finish, mfps(cx), now_sec() - cx.t_start);
        fflush(stdout);
    }

    printf("[goexplore] done: iters=%u archive=%zu new=%u improved=%u nan_total=%llu rollout_steps=%.3e "
           "gpu_ms=%.1f Mfps=%.2f best_finish=%d\n", o.iters, cells.size(), total_new, total_repl,
           (unsigned long long)nan_total, cx.gpu_steps, cx.gpu_ms, mfps(cx), best_finish);

    std::vector<uint32_t> tape;
    bool ok, ok2 = true;
    int32_t finish = best_finish;
    if (best_finish >= 0) {
        tape = lineage(nodes, best_fin_node);
        ok = verify_tape(cx, tape, best_finish, best_fin_pos, "goexplore-search");
        polish(cx, tape, finish);
        ok2 = verify_tape(cx, tape, -2, nullptr, "final");
    } else {
        /* no finish yet: emit the best-progress cell's tape (still 0-ULP verified) */
        uint32_t bi = 0;
        for (uint32_t i = 1; i < cells.size(); i++)
            if (cells[i].comp > cells[bi].comp || (cells[i].comp == cells[bi].comp && cells[i].frame < cells[bi].frame)) bi = i;
        tape = lineage(nodes, cells[bi].node);
        /* fetch the archive kart's GPU position for the search-state check */
        MkwKart hk;
        CUDA_CHECK(cudaMemcpy(&hk, d_arch + bi, sizeof(MkwKart), cudaMemcpyDeviceToHost));
        float gp[3] = {hk.dyn.pos.x, hk.dyn.pos.y, hk.dyn.pos.z};
        printf("[goexplore] no 3-lap finish in %u iters; best cell comp=%.4f lap=%d frame=%d (partial tape)\n",
               o.iters, (double)cells[bi].comp, cells[bi].lap, cells[bi].frame);
        ok = verify_tape(cx, tape, -1, gp, "goexplore-best-partial");
    }
    char ex[256];
    snprintf(ex, sizeof(ex), "\"archive\":%zu,\"nodes\":%zu,\"iters\":%u,\"nan_rollouts\":%llu,\"search_finish_frame\":%d",
             cells.size(), nodes.size(), o.iters, (unsigned long long)nan_total, best_finish);
    write_outputs(cx, tape, finish, ok && ok2, ex);

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_arch); cudaFree(d_stage); cudaFree(d_sel); cudaFree(d_pads); cudaFree(d_recs);
    cudaFree(d_jt); cudaFree(d_js); cudaFree(d_slots);
    if (d_swarm) cudaFree(d_swarm);
    return (ok && ok2) ? 0 : 3;
}

/* ------------------------------------------------------------------------- */
/* Polish mode: GPU Large-Neighborhood Search over a finishing tape            */
/* ------------------------------------------------------------------------- */
/* Every candidate starts from an exact CPU checkpoint of the current best tape
 * at its window start t0, plays a mutated window [t0, t0+W), then replays the
 * best tape time-shifted by delta (best[af + delta]) until it finishes (lap 4,
 * stage 4) or provably cannot beat best_finish (race_timer reaches it, or it
 * falls > abort_comp laps behind best 180 frames after the window). The
 * objective is the exact 3-lap finish frame. */
#define LNS_SPLICE  0x80000000u   /* out.op flag: Stage A cross-lap splice */
#define LNS_MAXG    16u           /* max LNS windows (thread groups) per launch */
#define LNS_OP_STICK  0x01u
#define LNS_OP_EDGE   0x02u
#define LNS_OP_SHROOM 0x04u
#define LNS_OP_PULSE  0x08u
#define LNS_OP_MACRO  0x10u
#define LNS_OP_BLOCK  0x20u

typedef struct {
    const MkwKart *ckpt;   /* ckpt[f - ck_base] = state before pad f, f in [ck_base, F] */
    uint32_t ck_base;
    const uint32_t *best;  /* best tape, length F */
    const float *bcmax;    /* prefix-max race_completion after pad f, length F */
    int32_t F;             /* best finish frame (== tape length) */
    uint32_t lb[5];        /* lap start pad index: lb[1]=race start, lb[2], lb[3], lb[4]=F */
    uint32_t splice;       /* 0 = LNS window, 1 = Stage A cross-lap splice */
    uint32_t ngroups;      /* windows per launch; thread group g uses gt0/gW/giter[g] */
    uint32_t gt0[LNS_MAXG], gW[LNS_MAXG], giter[LNS_MAXG];  /* LNS window (splice: per-thread) */
    uint32_t wcap;         /* window buffer stride (words per thread) */
    uint32_t seed, n;      /* n = threads per group */
    uint32_t src_lap, dst_lap;  /* splice: copy lap src_lap's inputs over lap dst_lap */
    float abort_comp;
    SwarmRec *swarm;
    uint32_t swarm_n, swarm_stride, swarm_slots, swarm_base;
} LnsJob;

typedef struct {
    int32_t  finish;   /* race_timer at finish (< F), -1 otherwise */
    int32_t  delta;    /* post-window best-tape shift */
    uint32_t t0, W;
    uint32_t steps;    /* simulated steps (for Mfps) */
    uint32_t op;       /* op mask | LNS_SPLICE */
    float    comp;
    int32_t  p0, p1;   /* op params (logging) */
} LnsOut;

typedef struct {
    uint32_t ops;
    uint32_t s_lo, s_hi; int32_t s_d; uint32_t s_ramp;      /* stick-x offset / ramp */
    uint32_t e_lo, e_hi; uint32_t e_mask; int32_t e_sh;     /* R/L/D-Up edge time shift */
    uint32_t m_lo, m_hi; uint32_t m_at, m_len; uint32_t m_rm; /* shroom insert / remove */
    uint32_t u_at, u_len, u_btn;                             /* pulse insert */
    uint32_t b_lo, b_hi, b_op, b_arg;                        /* block mutate_apply */
    uint32_t g_lo;                                           /* fresh macro from g_lo */
    int32_t  woff; uint32_t bridge;                          /* splice source + bridge */
} LnsPlan;

static inline MK_HD int32_t clampi(int32_t v, int32_t lo, int32_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

/* Window base action: best tape, or (splice) the source lap blended in over `bridge` frames. */
static __device__ __forceinline__ uint32_t lns_base(const LnsJob &j, const LnsPlan &p, uint32_t t0, int32_t af) {
    uint32_t o = j.best[clampi(af, 0, j.F - 1)];
    if (p.woff == 0 && p.bridge == 0) return o;
    uint32_t s = j.best[clampi(af + p.woff, 0, j.F - 1)];
    uint32_t d = (uint32_t)af - t0;
    if (d >= p.bridge) return s;
    /* bridge: buttons switch at the midpoint, stick x/y interpolate linearly */
    uint32_t btn = (2u * d < p.bridge) ? act_btn(o) : act_btn(s);
    int32_t ox = (int32_t)act_ix(o), sx = (int32_t)act_ix(s);
    int32_t oy = (int32_t)act_iy(o), sy = (int32_t)act_iy(s);
    int32_t ix = ox + ((sx - ox) * (int32_t)(d + 1u)) / (int32_t)(p.bridge + 1u);
    int32_t iy = oy + ((sy - oy) * (int32_t)(d + 1u)) / (int32_t)(p.bridge + 1u);
    return mk_act(btn, (uint32_t)ix, (uint32_t)iy);
}

static __device__ uint32_t lns_window_action(const LnsJob &j, const LnsPlan &p, uint32_t t0, uint32_t af,
                                             MacroGen *g, const MkwKart *k) {
    if ((p.ops & LNS_OP_MACRO) && af >= p.g_lo) {
        return gen_hooks(g, macro_next(g, GEN_BEAM, k), k);
    }
    uint32_t a = lns_base(j, p, t0, (int32_t)af);
    uint32_t btn = act_btn(a), ix = act_ix(a), iy = act_iy(a);
    if ((p.ops & LNS_OP_EDGE) && af >= p.e_lo && af < p.e_hi) {
        uint32_t s = lns_base(j, p, t0, (int32_t)af + p.e_sh);
        btn = (btn & ~p.e_mask) | (act_btn(s) & p.e_mask);
    }
    if ((p.ops & LNS_OP_STICK) && af >= p.s_lo && af < p.s_hi) {
        int32_t d = p.s_d;
        if (p.s_ramp) {
            uint32_t len = p.s_hi - p.s_lo;
            d = (p.s_d * (int32_t)(af - p.s_lo + 1u)) / (int32_t)len;
        }
        ix = (uint32_t)clampi((int32_t)ix + d, 0, 14);
    }
    if (p.ops & LNS_OP_SHROOM) {
        if (p.m_rm) {
            if (af >= p.m_lo && af < p.m_hi) btn &= ~BTN_L;
        } else if (af >= p.m_at && af < p.m_at + p.m_len) {
            btn |= BTN_A | BTN_L;
        }
    }
    if ((p.ops & LNS_OP_PULSE) && af >= p.u_at && af < p.u_at + p.u_len) {
        btn = (btn & ~0x000Fu) | p.u_btn;
    }
    a = mk_act(btn, ix, iy);
    if ((p.ops & LNS_OP_BLOCK) && af >= p.b_lo && af < p.b_hi) {
        uint32_t prev = af > 0 ? j.best[clampi((int32_t)af - 1, 0, j.F - 1)] : 0u;
        a = mutate_apply(p.b_op, p.b_arg, a, prev);
    }
    return a;
}

/* First pad index whose prefix-max completion reaches comp. */
static __device__ __forceinline__ int32_t lns_align(const float *bcmax, int32_t F, float comp) {
    int32_t lo = 0, hi = F;
    while (lo < hi) {
        int32_t mid = (lo + hi) >> 1;
        if (bcmax[mid] < comp) lo = mid + 1; else hi = mid;
    }
    return lo;
}

__global__ __launch_bounds__(MKW_SEARCH_BLOCK, 4) void k_lns(LnsJob j, const MkwCourse *c, LnsOut *out,
                                                            uint32_t *win) {
    uint32_t gtid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gtid >= j.n * j.ngroups) return;
    /* LNS: ngroups independent windows per launch (occupancy); group g has its own
     * (t0, W, iter) and its local thread 0 replays the best tape verbatim */
    uint32_t grp = gtid / j.n, tid = gtid % j.n;
    uint32_t rng = seed_mix(j.seed, j.giter[grp], tid, 0x1A5Au);
    LnsPlan p; memset(&p, 0, sizeof(p));
    uint32_t t0 = j.gt0[grp], W = j.gW[grp];
    out += (size_t)grp * j.n;
    win += (size_t)grp * j.n * j.wcap;
    int32_t delta = 0;
    uint32_t dmode = 0;           /* 0 = fixed delta, 1 = completion-aligned + jitter */
    int32_t djit = 0;

    if (j.splice) {
        /* Stage A: lap dst's inputs replaced by lap src's, shifted by `off` frames,
         * entered at T = lb[dst] + start over a `bridge`-frame blend */
        int32_t start = (int32_t)rnd_range(&rng, 0, 180) - 120;      /* [-120, +60] */
        int32_t off = (int32_t)rnd_range(&rng, 0, 120) - 60;         /* [-60, +60] */
        uint32_t bridge = tid == 0 ? 0u : rnd_range(&rng, 0, 5) * 20u; /* {0,20..100}... */
        if (bridge == 0u && (rnd(&rng) & 1u)) bridge = 120u;
        int32_t T = (int32_t)j.lb[j.dst_lap] + start;
        T = clampi(T, (int32_t)j.ck_base, j.F - 2);
        p.woff = (int32_t)j.lb[j.src_lap] - (int32_t)j.lb[j.dst_lap] + off;
        p.bridge = bridge;
        int32_t src_end = (int32_t)j.lb[j.src_lap + 1u];
        int32_t wl = src_end - (T + p.woff);   /* until the source lap's inputs run out */
        wl = clampi(wl, 1, (int32_t)j.wcap);
        if (T + wl > j.F - 1) wl = j.F - 1 - T;
        if (wl < 1) wl = 1;
        t0 = (uint32_t)T; W = (uint32_t)wl;
        dmode = 1; djit = (int32_t)rnd_range(&rng, 0, 4) - 2;
        p.ops = 0;
        out[tid].p0 = off; out[tid].p1 = (int32_t)bridge;
    } else if (tid != 0) {
        uint32_t nops = 1u + (rnd(&rng) % 100u < 30u ? 1u : 0u) + (rnd(&rng) % 100u < 10u ? 1u : 0u);
        for (uint32_t q = 0; q < nops; q++) {
            uint32_t r = rnd(&rng) % 100u;
            uint32_t lo = t0 + rnd_range(&rng, 0, W - 1u);
            uint32_t span = W - (lo - t0);
            if (r < 26u) {                      /* stick-x offset or ramp */
                p.ops |= LNS_OP_STICK;
                int32_t d = (int32_t)rnd_range(&rng, 1, 6);
                p.s_d = (rnd(&rng) & 1u) ? d : -d;
                p.s_ramp = rnd(&rng) & 1u;
                p.s_lo = lo; p.s_hi = lo + rnd_range(&rng, 1, span);
            } else if (r < 50u) {               /* R / L / D-Up edge time shift */
                p.ops |= LNS_OP_EDGE;
                uint32_t m = rnd(&rng) % 6u;
                p.e_mask = m < 3u ? BTN_R : (m < 4u ? BTN_L : (m < 5u ? DP_UP : (BTN_R | DP_UP)));
                int32_t d = (int32_t)rnd_range(&rng, 1, 20);
                p.e_sh = (rnd(&rng) & 1u) ? d : -d;
                p.e_lo = lo; p.e_hi = lo + rnd_range(&rng, 1, span);
            } else if (r < 60u) {               /* mushroom: insert a press, or remove presses */
                p.ops |= LNS_OP_SHROOM;
                p.m_rm = (rnd(&rng) % 4u) == 0u;
                p.m_at = lo; p.m_len = rnd_range(&rng, 1, 2);
                p.m_lo = lo; p.m_hi = lo + rnd_range(&rng, 1, span);
            } else if (r < 70u) {               /* wheelie / trick / hop-gap pulse */
                p.ops |= LNS_OP_PULSE;
                uint32_t v = rnd(&rng) % 4u;
                p.u_btn = v == 0u ? (BTN_A | DP_UP) : v == 1u ? (BTN_A | BTN_R) :
                          v == 2u ? (BTN_A | BTN_R | BTN_L | DP_UP) : (BTN_A | dpad_set(rnd_range(&rng, 1, 4)));
                p.u_at = lo; p.u_len = rnd_range(&rng, 1, 3);
            } else if (r < 85u) {               /* fresh WR-tech macro from lo to window end */
                p.ops |= LNS_OP_MACRO;
                p.g_lo = lo;
            } else {                            /* random block mutation (v2 polish ops) */
                p.ops |= LNS_OP_BLOCK;
                p.b_op = rnd(&rng) % 9u;
                p.b_arg = rnd(&rng);
                if (p.b_op == 8u) {
                    MacroGen gg; gen_reset(&gg, rnd(&rng) | 1u, rnd(&rng) | 1u, 0u);
                    macro_new(&gg, GEN_BEAM, nullptr);
                    p.b_arg = gg.act1;
                }
                p.b_lo = lo; p.b_hi = lo + rnd_range(&rng, 1, span < 48u ? span : 48u);
            }
        }
        uint32_t dr = rnd(&rng) % 100u;
        if (dr < 30u) { dmode = 0; delta = 0; }
        else if (dr < 80u) { dmode = 1; djit = (int32_t)rnd_range(&rng, 0, 6) - 3; }
        else { dmode = 0; delta = (int32_t)rnd_range(&rng, 0, 96) - 48; }
        out[tid].p0 = (int32_t)p.ops; out[tid].p1 = 0;
    }

    MkwKart k;
    kart_copy(&k, &j.ckpt[t0 - j.ck_base]);
    MacroGen g;
    {
        uint32_t gr = rnd(&rng) | 1u;
        uint32_t fl = gen_rand_flags(&gr);
        gen_reset(&g, gr, rnd(&rng) | 1u, fl);
        g.prev = j.best[clampi((int32_t)p.g_lo - 1, 0, j.F - 1)];
    }
    if (tid == 0 && !j.splice) { out[tid].p0 = 0; out[tid].p1 = 0; }
    uint32_t *mw = win + (size_t)tid * j.wcap;

    int32_t sw = -1;
    if (j.swarm && grp == 0u && (tid % j.swarm_stride) == 0u && tid / j.swarm_stride < j.swarm_n)
        sw = (int32_t)(tid / j.swarm_stride);

    int32_t finish = -1;
    uint32_t steps = 0;
    /* thread 0 (LNS) replays the best tape verbatim and may reach F itself (sanity) */
    int32_t limit = (tid == 0 && !j.splice) ? j.F + 1 : j.F;
    uint32_t wend = t0 + W;
    for (uint32_t af = t0; (int32_t)af < limit + 64; af++) {
        uint32_t a;
        if (af < wend) {
            a = (tid == 0 && !j.splice) ? j.best[af] : lns_window_action(j, p, t0, af, &g, &k);
            mw[af - t0] = a;
        } else {
            if (af == wend && dmode == 1u) {
                int32_t ia = lns_align(j.bcmax, j.F, k.race.race_completion);
                delta = ia - (int32_t)af + djit;
            }
            a = j.best[clampi((int32_t)af + delta, 0, j.F - 1)];
        }
        mkw_dev::mkw_step_kart(&k, c, act_to_pad(a));
        steps++;
        int32_t rt = (int32_t)k.race.race_timer;
        if (k.race.stage >= MKW_STAGE_DONE) { finish = rt; break; }
        if (rt >= limit - 1) break;   /* cannot finish strictly before F any more */
        float comp = k.race.race_completion;
        if (!isfinite(comp)) break;
        if (af >= wend + 180u && (int32_t)af < j.F && comp < j.bcmax[af] - j.abort_comp) break;
        if (sw >= 0 && (steps & 3u) == 0u && (steps >> 2) - 1u < j.swarm_slots) {
            SwarmRec *r = &j.swarm[(size_t)sw * j.swarm_slots + ((steps >> 2) - 1u)];
            r->frame = k.race.race_timer; r->kart_id = j.swarm_base + (uint32_t)sw;
            r->x = k.dyn.pos.x; r->y = k.dyn.pos.y; r->z = k.dyn.pos.z;
            r->comp = comp; r->lap = (uint32_t)k.race.current_lap;
        }
    }
    LnsOut &o = out[tid];
    o.finish = finish; o.delta = delta; o.t0 = t0; o.W = W; o.steps = steps;
    o.op = p.ops | (j.splice ? LNS_SPLICE : 0u);
    o.comp = k.race.race_completion;
}

/* Lap starts (pad index): lb[1] = race start, lb[n] = first pad after which current_lap >= n,
 * lb[laps+1] = finish. Returns false if the tape does not finish. */
struct LapInfo { uint32_t lb[5]; int32_t finish; };
static void fmt_split(int32_t frames, char *buf, size_t n) {
    long ms = (long)((double)frames * 1001.0 / 60.0 + 0.5);
    snprintf(buf, n, "%ld'%02ld\"%03ld", ms / 60000, (ms / 1000) % 60, ms % 1000);
}

static int run_polish(Ctx &cx, const std::vector<uint32_t> &warm0) {
    const Opts &o = cx.o;
    std::vector<uint32_t> best = warm0;
    const uint32_t laps = g_target_laps;
    if (laps != 3u) { fprintf(stderr, "polish: expects a 3-lap course (lap_count=%u)\n", laps); return 2; }
    uint32_t B = std::max(32u, std::min(o.batch, 65536u));
    const uint32_t WCAP = 420u;
    const uint32_t WS[5] = {420, 240, 120, 60, 24};
    const float ABORT_COMP = 0.08f;

    std::vector<MkwKart> ck;          /* ck[f - 240] = state before pad f */
    std::vector<float> bcmax, speed;  /* per pad f: prefix-max completion / speed after pad f */
    std::vector<int32_t> items;
    LapInfo li;
    auto rebuild = [&](void) -> bool {
        MkwKart k;
        cpu_init(cx, &k);
        ck.clear(); bcmax.assign(best.size(), 0.0f); speed.assign(best.size(), 0.0f);
        items.assign(best.size(), 0);
        memset(&li, 0, sizeof(li));
        li.finish = -1; li.lb[1] = MKW_RACE_START;
        float cm = -1e30f;
        for (uint32_t f = 0; f < best.size(); f++) {
            if (f >= MKW_RACE_START) ck.push_back(k);
            mkw_step_kart(&k, &g_course, act_to_pad(best[f]));
            if (k.race.race_completion > cm) cm = k.race.race_completion;
            bcmax[f] = cm; speed[f] = k.move.speed; items[f] = k.race.item_count;
            for (uint32_t l = 2; l <= laps; l++)
                if (li.lb[l] == 0 && k.race.current_lap >= (int32_t)l) li.lb[l] = f + 1u;
            if (k.race.stage >= MKW_STAGE_DONE) { li.finish = (int32_t)k.race.race_timer; break; }
        }
        if (li.finish < 0) return false;
        best.resize((size_t)li.finish);
        ck.push_back(k);
        li.lb[laps + 1] = (uint32_t)li.finish;
        return li.lb[2] > 0 && li.lb[3] > 0;
    };
    if (!rebuild()) { fprintf(stderr, "polish: warm tape does not finish 3 laps\n"); return 2; }
    int32_t F = li.finish;
    auto lap_len = [&](uint32_t l) { return (int32_t)li.lb[l + 1] - (int32_t)li.lb[l]; };
    auto splits = [&](char *buf, size_t n) {
        char a[48], b[48], c2[48];
        fmt_split(lap_len(1), a, sizeof(a)); fmt_split(lap_len(2), b, sizeof(b)); fmt_split(lap_len(3), c2, sizeof(c2));
        snprintf(buf, n, "L1=%s (%df) L2=%s (%df) L3=%s (%df)", a, lap_len(1), b, lap_len(2), c2, lap_len(3));
    };
    char tb[32], sb[256];
    fmt_time(F, tb, sizeof(tb)); splits(sb, sizeof(sb));
    printf("[polish] warm tape %s: finish_frame=%d (%s) %s\n", o.warm_tape.c_str(), F, tb, sb);
    if (!verify_tape(cx, best, F, nullptr, "warm-start")) {
        fprintf(stderr, "polish: warm tape failed 0-ULP CPU/GPU verify; refusing to search on it\n");
        return 3;
    }
    const int32_t F0 = F;
    bool wrote = false;

    /* device buffers */
    size_t ck_cap = ck.size() + 8;
    MkwKart *d_ck; uint32_t *d_best, *d_win; float *d_bcmax; LnsOut *d_out; SwarmRec *d_swarm = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ck, ck_cap * sizeof(MkwKart)));
    CUDA_CHECK(cudaMalloc(&d_best, (size_t)F0 * 4));
    CUDA_CHECK(cudaMalloc(&d_bcmax, (size_t)F0 * sizeof(float)));
    /* G windows per launch so small --batch values still fill the GPU (~64K threads) */
    const uint32_t G = std::max(1u, std::min(std::min(LNS_MAXG, 65536u / B), std::max(1u, o.iters)));
    const size_t NT = (size_t)B * G;
    CUDA_CHECK(cudaMalloc(&d_win, NT * WCAP * 4));
    CUDA_CHECK(cudaMalloc(&d_out, NT * sizeof(LnsOut)));
    const uint32_t SW_N = 32;
    uint32_t sw_slots = (uint32_t)F0 / 4u + 2u;
    if (cx.swarm_f) CUDA_CHECK(cudaMalloc(&d_swarm, (size_t)SW_N * sw_slots * sizeof(SwarmRec)));
    std::vector<SwarmRec> h_swarm(cx.swarm_f ? (size_t)SW_N * sw_slots : 0);
    printf("[polish] batch=%u threads/window x %u windows/launch = %zu threads; window_cap=%u VRAM: "
           "ckpts=%.1f MB win=%.1f MB (sizeof(MkwKart)=%zu)\n", B, G, NT, WCAP,
           ck_cap * sizeof(MkwKart) / 1e6, (double)NT * WCAP * 4 / 1e6, sizeof(MkwKart));
    auto upload = [&]() {
        CUDA_CHECK(cudaMemcpy(d_ck, ck.data(), ck.size() * sizeof(MkwKart), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_best, best.data(), best.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bcmax, bcmax.data(), best.size() * sizeof(float), cudaMemcpyHostToDevice));
    };
    upload();

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    std::vector<LnsOut> out(NT);
    std::vector<uint32_t> wbuf;
    uint32_t cur_wcap = WCAP;   /* window slot stride of the last launch */
    std::mt19937 hr(o.seed ^ 0xC0FFEE11u);
    uint32_t accepted = 0, verify_fail = 0, sanity_fail = 0;
    double t_wall0 = now_sec();

    auto make_job = [&](uint32_t n, uint32_t ngroups) {
        LnsJob j; memset(&j, 0, sizeof(j));
        j.ckpt = d_ck; j.ck_base = MKW_RACE_START; j.best = d_best; j.bcmax = d_bcmax; j.F = F;
        for (int l = 0; l < 5; l++) j.lb[l] = li.lb[l];
        j.wcap = WCAP; j.seed = o.seed; j.n = n; j.ngroups = ngroups; j.abort_comp = ABORT_COMP;
        return j;
    };
    /* Reconstruct, CPU-check, 0-ULP verify, accept. Returns true on acceptance. */
    auto try_accept = [&](uint32_t tid, const char *stage, uint32_t it) -> bool {
        const LnsOut m = out[tid];
        wbuf.resize(m.W);
        CUDA_CHECK(cudaMemcpy(wbuf.data(), d_win + (size_t)tid * cur_wcap, m.W * 4, cudaMemcpyDeviceToHost));
        std::vector<uint32_t> nt(best.begin(), best.begin() + m.t0);
        for (uint32_t f = 0; f < m.W; f++) nt.push_back(wbuf[f]);
        for (int32_t af = (int32_t)(m.t0 + m.W); af < m.finish; af++)
            nt.push_back(best[clampi(af + m.delta, 0, F - 1)]);
        nt.resize((size_t)m.finish);
        /* fast CPU check from the exact checkpoint */
        MkwKart k = ck[m.t0 - MKW_RACE_START];
        int32_t nf = -1;
        for (uint32_t f = m.t0; f < nt.size(); f++) {
            mkw_step_kart(&k, &g_course, act_to_pad(nt[f]));
            if (k.race.stage >= MKW_STAGE_DONE) { nf = (int32_t)k.race.race_timer; break; }
        }
        if (nf != m.finish) {
            printf("[polish] %s it=%u tid=%u: CPU finish %d != GPU %d (rejected)\n", stage, it, tid, nf, m.finish);
            verify_fail++;
            return false;
        }
        if (!verify_tape(cx, nt, m.finish, nullptr, stage)) { verify_fail++; return false; }
        int32_t oldF = F;
        best.swap(nt);
        if (!rebuild() || li.finish != m.finish) {
            fprintf(stderr, "polish: rebuild mismatch (%d vs %d)\n", li.finish, m.finish);
            exit(4);
        }
        F = li.finish;
        upload();
        accepted++;
        char t1[32], s1[256];
        fmt_time(F, t1, sizeof(t1)); splits(s1, sizeof(s1));
        printf("[polish] iter=%u t0=%u W=%u delta=%d NEW BEST finish_frame=%d (%s) -%df (-%.3fs) %s "
               "Mfps=%.1f | stage=%s op=0x%x total=-%df wall=%.1fs\n", it, m.t0, m.W, m.delta, F, t1, oldF - F,
               (oldF - F) * 1001.0 / 60000.0, s1, mfps(cx), stage, m.op, F0 - F, now_sec() - cx.t_start);
        char ex[384];
        snprintf(ex, sizeof(ex), "\"warm_finish_frame\":%d,\"batch\":%u,\"iters\":%u,\"accepted\":%u,"
                 "\"lap_frames\":[%d,%d,%d],\"stage\":\"%s\"", F0, B, o.iters, accepted,
                 lap_len(1), lap_len(2), lap_len(3), stage);
        write_outputs(cx, best, F, true, ex);
        wrote = true;
        fflush(stdout);
        return true;
    };
    auto launch = [&](const LnsJob &j) {
        uint32_t n = j.n * j.ngroups;
        CUDA_CHECK(cudaEventRecord(e0));
        k_lns<<<(n + MKW_SEARCH_BLOCK - 1) / MKW_SEARCH_BLOCK, MKW_SEARCH_BLOCK>>>(j, cx.d_course, d_out, d_win);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        CUDA_CHECK(cudaMemcpy(out.data(), d_out, (size_t)n * sizeof(LnsOut), cudaMemcpyDeviceToHost));
        double steps = 0;
        for (uint32_t i = 0; i < n; i++) steps += out[i].steps;
        timed_add(cx, e0, e1, steps);
        if (j.swarm) {
            CUDA_CHECK(cudaMemcpy(h_swarm.data(), d_swarm, h_swarm.size() * sizeof(SwarmRec), cudaMemcpyDeviceToHost));
            swarm_write(cx, h_swarm, SW_N, sw_slots);
        }
    };
    auto improvers = [&](uint32_t n) {
        std::vector<uint32_t> c;
        for (uint32_t i = 0; i < n; i++) if (out[i].finish >= 0 && out[i].finish < F) c.push_back(i);
        std::sort(c.begin(), c.end(), [&](uint32_t a, uint32_t b) {
            if (out[a].finish != out[b].finish) return out[a].finish < out[b].finish;
            return a < b;
        });
        return c;
    };
    auto set_swarm = [&](LnsJob &j, uint32_t n) {
        if (!cx.swarm_f || cx.swarm_trajs + SW_N > o.swarm_max) return;
        CUDA_CHECK(cudaMemset(d_swarm, 0xFF, h_swarm.size() * sizeof(SwarmRec)));
        j.swarm = d_swarm; j.swarm_n = SW_N; j.swarm_stride = std::max(1u, n / SW_N);
        j.swarm_slots = sw_slots; j.swarm_base = cx.swarm_trajs;
    };

    /* ---- Stage A: self-fastest-lap cross-lap seeding ---- */
    {
        uint32_t fast = 1;
        for (uint32_t l = 2; l <= laps; l++) if (lap_len(l) < lap_len(fast)) fast = l;
        uint32_t rounds = 0;
        for (uint32_t dst = 1; dst <= laps; dst++) {
            if (dst == fast || lap_len(dst) <= lap_len(fast)) continue;
            /* the whole source lap (+ entry slack) must fit one thread's window slot:
             * trade threads for window length inside the same buffer */
            uint32_t need = (uint32_t)lap_len(fast) + 200u;
            uint32_t nA = (uint32_t)std::min<size_t>(32768u, NT * WCAP / need);
            nA = std::max(32u, nA & ~31u);
            for (uint32_t r = 0; r < 2u; r++) {
                LnsJob j = make_job(nA, 1);
                j.giter[0] = 0x5A000000u + rounds;
                j.splice = 1; j.src_lap = fast; j.dst_lap = dst; j.wcap = need;
                cur_wcap = need;
                launch(j);
                std::vector<uint32_t> c = improvers(nA);
                char s1[48], s2[48];
                fmt_split(lap_len(fast), s1, sizeof(s1)); fmt_split(lap_len(dst), s2, sizeof(s2));
                printf("[stageA] splice fastest L%u (%s) inputs over L%u (%s) round=%u threads=%u: improvers=%zu "
                       "best_cand=%d (best %d) Mfps=%.1f\n", fast, s1, dst, s2, r, nA, c.size(),
                       c.empty() ? -1 : out[c[0]].finish, F, mfps(cx));
                bool acc = false;
                for (uint32_t ci = 0; ci < c.size() && ci < 4; ci++)
                    if ((acc = try_accept(c[ci], "stageA-splice", rounds))) break;
                rounds++;
                fflush(stdout);
                if (acc) break;
            }
            cur_wcap = WCAP;
        }
        if (rounds == 0) printf("[stageA] no lap slower than the fastest lap; skipped\n");
    }

    /* ---- Stage B: multi-scale time-shifted LNS window polish ---- */
    auto pick_window = [&](uint32_t it, uint32_t *t0_out, uint32_t *w_out) {
        uint32_t W = WS[it % 5u];
        int32_t lo = (int32_t)MKW_RACE_START, hi = F - 30;
        uint32_t pick = hr() % 100u;
        int32_t t0;
        if (pick < 35u) {                         /* uniform */
            t0 = lo + (int32_t)(hr() % (uint32_t)(hi - lo));
        } else if (pick < 60u) {                  /* slowest lap */
            uint32_t sl = 1;
            for (uint32_t l = 2; l <= laps; l++) if (lap_len(l) > lap_len(sl)) sl = l;
            int32_t a = std::max(lo, (int32_t)li.lb[sl] - (int32_t)W / 2);
            int32_t b = std::min(hi, (int32_t)li.lb[sl + 1]);
            t0 = a + (int32_t)(hr() % (uint32_t)std::max(1, b - a));
        } else if (pick < 85u) {                  /* low-speed / high-curvature sectors */
            float vmax = 0.0f;
            for (int32_t f = lo; f < hi; f++) vmax = std::max(vmax, speed[f]);
            double tot = 0;
            std::vector<double> cw((size_t)(hi - lo));
            for (int32_t f = lo; f < hi; f++) {
                int32_t sx = (int32_t)act_ix(best[f]) - 7;
                double w = (double)(vmax - speed[f]) + 0.5 * std::abs(sx) + 0.1;
                tot += w; cw[f - lo] = tot;
            }
            double r = std::uniform_real_distribution<double>(0.0, tot)(hr);
            int32_t idx = (int32_t)(std::lower_bound(cw.begin(), cw.end(), r) - cw.begin());
            t0 = lo + idx - (int32_t)W / 3;
        } else {                                  /* mushroom-eligible: holding items */
            std::vector<int32_t> el;
            for (int32_t f = lo; f < hi; f++) if (items[f] > 0) el.push_back(f);
            t0 = el.empty() ? lo + (int32_t)(hr() % (uint32_t)(hi - lo)) : el[hr() % el.size()];
        }
        t0 = clampi(t0, lo, hi - 1);
        *t0_out = (uint32_t)t0;
        *w_out = std::max<uint32_t>(2u, std::min<uint32_t>(W, (uint32_t)(F - 1 - t0)));
    };
    uint32_t launches = 0;
    for (uint32_t it = 0; it < o.iters; it += G) {
        uint32_t ng = std::min(G, o.iters - it);
        LnsJob j = make_job(B, ng);
        for (uint32_t g = 0; g < ng; g++) {
            pick_window(it + g, &j.gt0[g], &j.gW[g]);
            j.giter[g] = it + g;
        }
        cur_wcap = WCAP;
        set_swarm(j, B);
        launch(j);
        launches++;
        for (uint32_t g = 0; g < ng; g++) {
            if (out[(size_t)g * B].finish != F) {
                sanity_fail++;
                printf("[polish] WARNING iter=%u t0=%u: thread-0 verbatim replay finished %d != best %d\n",
                       it + g, j.gt0[g], out[(size_t)g * B].finish, F);
            }
        }
        std::vector<uint32_t> c = improvers(B * ng);
        for (uint32_t ci = 0; ci < c.size() && ci < 4; ci++)
            if (try_accept(c[ci], "polish", it + c[ci] / B)) break;
        double avg = 0; for (size_t i = 0; i < (size_t)B * ng; i++) avg += out[i].steps; avg /= (double)B * ng;
        fmt_time(F, tb, sizeof(tb));
        printf("[polish] launch=%u iters=%u-%u/%u windows W=", launches, it + 1, it + ng, o.iters);
        for (uint32_t g = 0; g < ng; g++) printf("%s%u@%u", g ? "," : "", j.gW[g], j.gt0[g]);
        printf(" improvers=%zu best=%d (%s) total -%df accepted=%u avg_steps/thread=%.0f Mfps=%.1f wall=%.1fs\n",
               c.size(), F, tb, F0 - F, accepted, avg, mfps(cx), now_sec() - t_wall0);
        fflush(stdout);
    }

    fmt_time(F, tb, sizeof(tb)); splits(sb, sizeof(sb));
    char t0b[32]; fmt_time(F0, t0b, sizeof(t0b));
    printf("[polish] done: %u accepted, finish %d (%s) -> %d (%s) = -%df (-%.3fs) %s | verify_fail=%u "
           "sanity_fail=%u Mfps=%.1f\n", accepted, F0, t0b, F, tb, F0 - F, (F0 - F) * 1001.0 / 60000.0, sb,
           verify_fail, sanity_fail, mfps(cx));
    bool ok = verify_tape(cx, best, F, nullptr, "final");
    if (!wrote) {
        char ex[256];
        snprintf(ex, sizeof(ex), "\"warm_finish_frame\":%d,\"batch\":%u,\"iters\":%u,\"accepted\":0", F0, B, o.iters);
        write_outputs(cx, best, F, ok, ex);
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_ck); cudaFree(d_best); cudaFree(d_bcmax); cudaFree(d_win); cudaFree(d_out);
    if (d_swarm) cudaFree(d_swarm);
    return ok ? 0 : 3;
}

/* ------------------------------------------------------------------------- */
static void usage(void) {
    printf("usage: mkw_search --mode beam|goexplore|polish|verify [--course SZS] [--disc DIR] [--driver N] [--vehicle N]\n"
           "\n"
           "  --disc DIR        disc DATA/files (env MKW_DISC_DIR, default ./data/files)\n"
           "  --course SZS      course archive name (default old_obake_sfc = SNES Ghost Valley 2)\n"
           "  --mode beam       item-stratified receding-horizon beam search + local polish\n"
           "  --mode goexplore  archive-based Go-Explore shortcut discovery + local polish\n"
           "  --mode polish     GPU large-neighborhood search on --warm-tape (required): Stage A splices the\n"
           "                    fastest lap's inputs over slower laps; Stage B mutates windows W in\n"
           "                    {420,240,120,60,24} (stick offsets/ramps, R/L/D-Up edge shifts, mushroom\n"
           "                    insert/remove, pulses, fresh WR-tech macros), then replays the best tape\n"
           "                    shifted by delta to lap 4. Objective: exact 3-lap finish_frame; every\n"
           "                    improvement is 0-ULP CPU-verified and written to --out immediately.\n"
           "                    [--batch N threads/window, default 16384, max 65536] [--iters N windows]\n"
           "                    [--seed N] [--out PATH] [--swarm-out PATH]\n"
           "  --mode verify     0-ULP CPU vs GPU replay of --warm-tape (all 48 words), then exit.\n"
           "  --out / --swarm-out are aliases of --out-tape / --out-swarm.\n"
           "\n"
           "  [--drift 0|1] [--beam N] [--branch K] [--horizon F] [--stride S] [--max-frames M]\n"
           "  [--polish-iters P] [--polish-cands C] [--seed U] [--iters I] [--archive-max N]\n"
           "  [--explore-parents N] [--swarm-max N] [--out-tape PATH] [--out-swarm PATH]\n"
           "  [--warm-tape PATH] [--passes M] [--shroom-val F]\n"
           "\n"
           "  --warm-tape PATH  beam: warm-start from an existing .txt tape (\"i btn x y\" lines, as\n"
           "                    written by --out-tape). Slot 0 replays it verbatim (never regresses);\n"
           "                    35%% of branches follow it aligned by race_completion with time-shift,\n"
           "                    stick, drift-timing, shroom-move and wheelie-pulse mutations.\n"
           "  --passes M        beam: run M passes (default 1); pass p uses stride/(p+1) and warm-starts\n"
           "                    from the best tape so far. Kept time is monotonically non-increasing.\n"
           "  --shroom-val F    beam: unfinished-score value of one unused mushroom, in laps of\n"
           "                    race_completion (default 0.025). Finished branches score 1e9-finish.\n");
}

/* Load a .txt tape ("i btn x y", '#' comments). Raw s8 sticks map back to the
 * first (ix,iy) cell of the exact PAD table that produces them. */
static bool load_tape_txt(const char *path, std::vector<uint32_t> &out) {
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); return false; }
    out.clear();
    char line[256];
    uint32_t lineno = 0;
    while (fgets(line, sizeof(line), f)) {
        lineno++;
        const char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '#' || *p == '\n' || *p == '\r' || *p == 0) continue;
        unsigned idx = 0, btn = 0; int sx = 0, sy = 0;
        if (sscanf(p, "%u %x %d %d", &idx, &btn, &sx, &sy) != 4 || idx != out.size()) {
            fprintf(stderr, "FATAL: %s:%u: bad tape line (expected frame %zu)\n", path, lineno, out.size());
            fclose(f);
            return false;
        }
        int fx = -1, fy = -1;
        for (int ix = 0; ix < 15 && fx < 0; ix++)
            for (int iy = 0; iy < 15; iy++) {
                MkwPadIn pp = act_to_pad(mk_act(0u, (uint32_t)ix, (uint32_t)iy));
                if (pp.stick_x == sx && pp.stick_y == sy) { fx = ix; fy = iy; break; }
            }
        if (fx < 0) {
            fprintf(stderr, "FATAL: %s:%u: stick (%d,%d) not in the GC PAD table\n", path, lineno, sx, sy);
            fclose(f);
            return false;
        }
        out.push_back(mk_act(btn & 0xFFFFu, (uint32_t)fx, (uint32_t)fy));
    }
    fclose(f);
    return true;
}

int main(int argc, char **argv) {
    Ctx cx;
    Opts &o = cx.o;
    if (getenv("MKW_DISC_DIR") && *getenv("MKW_DISC_DIR")) o.disc = getenv("MKW_DISC_DIR");
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        bool has = i + 1 < argc;
#define ARG_S(name, field) else if (!strcmp(a, name) && has) { field = argv[++i]; }
#define ARG_U(name, field) else if (!strcmp(a, name) && has) { field = (uint32_t)strtoul(argv[++i], NULL, 0); }
        if (!strcmp(a, "-h") || !strcmp(a, "--help")) { usage(); return 0; }
        ARG_S("--mode", o.mode) ARG_S("--course", o.course) ARG_S("--disc", o.disc)
        ARG_U("--driver", o.driver) ARG_U("--vehicle", o.vehicle) ARG_U("--drift", o.drift)
        ARG_U("--beam", o.beam) ARG_U("--branch", o.branch) ARG_U("--horizon", o.horizon)
        ARG_U("--stride", o.stride) ARG_U("--max-frames", o.max_frames)
        ARG_U("--polish-iters", o.polish_iters) ARG_U("--polish-cands", o.polish_cands)
        ARG_U("--seed", o.seed) ARG_U("--iters", o.iters) ARG_U("--archive-max", o.archive_max)
        ARG_U("--explore-parents", o.explore_parents) ARG_U("--swarm-max", o.swarm_max)
        ARG_S("--out-tape", o.out_tape) ARG_S("--out-swarm", o.out_swarm)
        ARG_S("--out", o.out_tape) ARG_S("--swarm-out", o.out_swarm) ARG_U("--batch", o.batch)
        ARG_S("--warm-tape", o.warm_tape) ARG_U("--passes", o.passes)
        else if (!strcmp(a, "--shroom-val") && has) { o.shroom_val = strtof(argv[++i], NULL); }
        else { fprintf(stderr, "unknown/incomplete arg: %s\n", a); usage(); return 2; }
#undef ARG_S
#undef ARG_U
    }
    if (o.mode != "beam" && o.mode != "goexplore" && o.mode != "polish" && o.mode != "verify") {
        usage();
        return 2;
    }
    if (o.beam == 0 || o.branch == 0 || o.horizon < 4 || o.stride == 0 || o.polish_cands == 0 ||
        o.archive_max == 0 || o.explore_parents == 0 || o.passes == 0 || !std::isfinite(o.shroom_val)) {
        fprintf(stderr, "invalid sizes\n");
        return 2;
    }
    std::vector<uint32_t> warm;
    if (!o.warm_tape.empty()) {
        if (o.mode == "goexplore") { fprintf(stderr, "--warm-tape is not supported in goexplore mode\n"); return 2; }
        if (!load_tape_txt(o.warm_tape.c_str(), warm)) return 2;
        if (warm.size() < MKW_RACE_START + 1u) {
            fprintf(stderr, "FATAL: warm tape %s has %zu frames (< %u)\n", o.warm_tape.c_str(), warm.size(),
                    MKW_RACE_START + 1u);
            return 2;
        }
    } else if (o.mode == "polish" || o.mode == "verify") {
        fprintf(stderr, "--mode %s requires --warm-tape PATH\n", o.mode.c_str());
        return 2;
    }
    cx.t_start = now_sec();

    {
        struct stat st;
        std::string rc_dir = o.disc + "/Race/Course";
        if (stat(rc_dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) {
            fprintf(stderr, "error: disc directory not found or has no Race/Course/: %s\n"
                            "  set MKW_DISC_DIR=<dir> or pass --disc <dir> (DATA/files from your own RMCE01 disc). See README.md.\n",
                    o.disc.c_str());
            return 1;
        }
    }

    std::string szs = o.course;
    if (szs.find('/') == std::string::npos) szs = "Race/Course/" + szs;
    if (szs.size() < 4 || szs.compare(szs.size() - 4, 4, ".szs") != 0) szs += ".szs";
    if (mkw_load_course(&g_course, o.disc.c_str(), szs.c_str()) != 0) {
        fprintf(stderr, "FATAL: failed to load %s\n", szs.c_str());
        return 1;
    }
    if (mkw_load_param(&cx.param, o.disc.c_str(), o.driver, o.vehicle, o.drift) != 0) {
        fprintf(stderr, "FATAL: mkw_load_param(%u,%u,%u) failed\n", o.driver, o.vehicle, o.drift);
        return 1;
    }

    g_target_laps = g_course.lap_count > 0 ? g_course.lap_count : 3u;

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    /* Per-thread stack is reserved for every resident thread slot on the device
     * (188 SMs x 1536 = 289K slots): 32 KB -> 9.2 GB. The deepest kernel (k_lns)
     * needs 10,336 B (cuobjdump --dump-resource-usage), so polish/verify use
     * 12 KB (~3.5 GB); beam/goexplore keep their proven 32 KB. */
    size_t stack_b = (o.mode == "polish" || o.mode == "verify") ? 12288u : 32768u;
    CUDA_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, stack_b));
    printf("[gpu] %s sm_%d%d SMs=%d | course=%s laps=%u ckpts=%u driver=%u vehicle=%u drift=%u "
           "sizeof(MkwKart)=%zu\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           szs.c_str(), g_course.lap_count, g_course.num_ckpts, o.driver, o.vehicle, o.drift,
           sizeof(MkwKart));

    /* upload course + param */
    MkwCourse *tmp = (MkwCourse *)malloc(sizeof(MkwCourse));
    *tmp = g_course;
    upload_kcl(&g_course.kcl, &cx.kcl, &tmp->kcl);
    cx.n_obj = std::min<uint32_t>(g_course.num_obj_kcls, 32u);
    tmp->num_obj_kcls = cx.n_obj;
    for (uint32_t i = 0; i < 32u; i++) {
        if (i < cx.n_obj) upload_kcl(&g_course.obj_kcls[i], &cx.obj_kcls[i], &tmp->obj_kcls[i]);
        else { memset(&tmp->obj_kcls[i], 0, sizeof(MkwKcl)); memset(&cx.obj_kcls[i], 0, sizeof(DeviceKcl)); }
    }
    CUDA_CHECK(cudaMalloc(&cx.d_course, sizeof(MkwCourse)));
    CUDA_CHECK(cudaMemcpy(cx.d_course, tmp, sizeof(MkwCourse), cudaMemcpyHostToDevice));
    free(tmp);
    CUDA_CHECK(cudaMalloc(&cx.d_param, sizeof(MkwParam)));
    CUDA_CHECK(cudaMemcpy(cx.d_param, &cx.param, sizeof(MkwParam), cudaMemcpyHostToDevice));

    uint32_t magic = 0x4D4B5357u, zero = 0;
    if (!o.out_swarm.empty()) {
        cx.swarm_f = fopen(o.out_swarm.c_str(), "wb");
        if (!cx.swarm_f) { perror(o.out_swarm.c_str()); return 1; }
        fwrite(&magic, 4, 1, cx.swarm_f);
        fwrite(&zero, 4, 1, cx.swarm_f);
    }

    int rc;
    if (o.mode == "verify") {
        TapeResult r = cpu_run_tape(cx, warm, nullptr, 1);
        if (r.finish >= 0 && warm.size() > (size_t)r.finish) warm.resize((size_t)r.finish);
        rc = verify_tape(cx, warm, -2, nullptr, "warm-start") ? 0 : 3;
    } else if (o.mode == "polish") {
        rc = run_polish(cx, warm);
    } else {
        MkwKart root;
        std::vector<uint32_t> countdown = find_start_boost(cx, &root);
        rc = (o.mode == "beam") ? run_beam(cx, countdown, root, warm) : run_goexplore(cx, countdown, root);
    }

    if (cx.swarm_f) {
        fseek(cx.swarm_f, 4, SEEK_SET);
        fwrite(&cx.swarm_records, 4, 1, cx.swarm_f);
        fclose(cx.swarm_f);
        printf("[out] swarm=%s records=%u trajectories=%u (%zu B/record)\n", o.out_swarm.c_str(),
               cx.swarm_records, cx.swarm_trajs, sizeof(SwarmRec));
    }
    printf("[done] rc=%d rollout: steps=%.3e ms=%.1f Mfps=%.2f | all kernels: steps=%.3e ms=%.1f "
           "Mfps=%.2f | wall=%.1fs\n", rc, cx.roll_steps, cx.roll_ms, mfps(cx), cx.gpu_steps,
           cx.gpu_ms, mfps_all(cx), now_sec() - cx.t_start);

    free_kcl(&cx.kcl);
    for (uint32_t i = 0; i < cx.n_obj; i++) free_kcl(&cx.obj_kcls[i]);
    cudaFree(cx.d_course); cudaFree(cx.d_param);
    mkw_free_course(&g_course);
    return rc;
}

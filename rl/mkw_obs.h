/* Raw race fields used by the shared observation encoder. */
#pragma once
#include "mkw_env.h"
#include <math.h>
#include <string.h>

static inline float mkwo_f(const MkwRaw *r, int f) {
    union {
        uint32_t u;
        float x;
    } v;
    v.u = r->w[f];
    return isfinite(v.x) ? v.x : 0.0f;
}
static inline int mkwo_hi(const MkwRaw *r, int f) { return (int16_t)(r->w[f] >> 16); }
static inline int mkwo_lo(const MkwRaw *r, int f) { return (int16_t)(r->w[f] & 0xFFFFu); }
static inline float mkwo_clip(float x, float lo, float hi) {
    return x < lo ? lo : x > hi ? hi : x;
}

#define MKW_OBS_DIM 66
/* Checkpoint features are populated by mkw_ego_scrub66. */
static inline void mkw_obs_vector(const MkwRaw *r,
                                  float *o) {
    float px = mkwo_f(r, MKW_F_POS_X), py = mkwo_f(r, MKW_F_POS_Y),
          pz = mkwo_f(r, MKW_F_POS_Z);
    float vx = mkwo_f(r, MKW_F_VEL_X), vy = mkwo_f(r, MKW_F_VEL_Y),
          vz = mkwo_f(r, MKW_F_VEL_Z);
    float dx = mkwo_f(r, MKW_F_DIR_X), dy = mkwo_f(r, MKW_F_DIR_Y),
          dz = mkwo_f(r, MKW_F_DIR_Z);
    float hn = sqrtf(dx * dx + dz * dz), sn, cs;
    uint32_t s0 = r->w[MKW_F_STATE0], s1 = r->w[MKW_F_STATE1];
    uint32_t btn = r->w[MKW_F_INPUT_WORD] >> 16;
    int stage = (int)r->w[MKW_F_STAGE], timer = (int)r->w[MKW_F_RACE_TIMER];
    int cp = mkwo_lo(r, MKW_F_CHECKPOINT_WORD);
    int nck = 1;
    int i = 0;
    /* heading from KartMove's facing direction: sin/cos of yaw about +y,
     * forward = (sn, cs) in world xz */
    if (hn > 1e-6f) {
        sn = dx / hn;
        cs = dz / hn;
    } else {
        sn = 0;
        cs = 1;
    }
    memset(o, 0, sizeof(float) * MKW_OBS_DIM);
    o[i++] = px / 10000.0f;                              /* 0 */
    o[i++] = py / 1000.0f;                               /* 1 */
    o[i++] = pz / 10000.0f;                              /* 2 */
    o[i++] = vx / 100.0f;                                /* 3 */
    o[i++] = vy / 100.0f;                                /* 4 */
    o[i++] = vz / 100.0f;                                /* 5 */
    o[i++] = (vx * sn + vz * cs) / 100.0f;               /* 6 forward vel */
    o[i++] = (vx * cs - vz * sn) / 100.0f;               /* 7 lateral vel */
    o[i++] = mkwo_f(r, MKW_F_SPEED) / 100.0f;           /* 8 */
    o[i++] = sn;                                         /* 9 */
    o[i++] = cs;                                         /* 10 */
    o[i++] = dy;                                         /* 11 */
    o[i++] = mkwo_f(r, MKW_F_ROT_X);                     /* 12 */
    o[i++] = mkwo_f(r, MKW_F_ROT_Y);                     /* 13 */
    o[i++] = mkwo_f(r, MKW_F_ROT_Z);                     /* 14 */
    o[i++] = mkwo_f(r, MKW_F_ROT_W);                     /* 15 */
    o[i++] = (float)((s0 >> 18) & 1u);                   /* 16 grounded */
    o[i++] = mkwo_clip((float)r->w[MKW_F_AIRTIME] / 60.0f, 0, 5); /* 17 */
    o[i++] = stage == 1 ? 1.0f : 0.0f;                   /* 18 countdown */
    o[i++] = stage >= 2 ? 1.0f : 0.0f;                   /* 19 racing */
    o[i++] = mkwo_clip(timer / 3600.0f, 0, 10);          /* 20 */
    o[i++] = stage == 1 ? mkwo_clip((240 - timer) / 240.0f, 0, 1) : 0; /* 21 */
    o[i++] = (float)mkwo_hi(r, MKW_F_LAP_WORD) / 3.0f;   /* 22 */
    o[i++] = mkwo_clip(mkwo_f(r, MKW_F_RACE_COMPLETION) - 1.0f, -1, 3); /* 23 */
    o[i++] = (float)cp / (float)nck;                     /* 24 */
    i += 4;
    i += 4;
    o[i++] = (float)mkwo_hi(r, MKW_F_DRIFT_WORD) / 3.0f; /* 33 drift state */
    o[i++] = (float)mkwo_lo(r, MKW_F_DRIFT_WORD) / 300.0f; /* 34 mt charge */
    o[i++] = (float)mkwo_hi(r, MKW_F_SMT_WORD) / 300.0f; /* 35 smt charge */
    o[i++] = (float)mkwo_lo(r, MKW_F_SMT_WORD) / 60.0f;  /* 36 mt boost */
    o[i++] = (float)(int32_t)r->w[MKW_F_HOP_STICK_X];    /* 37 */
    o[i++] = mkwo_clip((float)(int32_t)r->w[MKW_F_HOP_FRAME] / 10.0f, -5, 5); /* 38 */
    o[i++] = mkwo_f(r, MKW_F_OUTSIDE_DRIFT_ANGLE) / 45.0f; /* 39 */
    o[i++] = (float)mkwo_hi(r, MKW_F_BOOST_MT_WORD) / 60.0f;       /* 40 */
    o[i++] = (float)mkwo_lo(r, MKW_F_BOOST_MT_WORD) / 60.0f;       /* 41 */
    o[i++] = (float)mkwo_hi(r, MKW_F_BOOST_MUSHROOM_WORD) / 60.0f; /* 42 */
    o[i++] = (float)mkwo_lo(r, MKW_F_BOOST_MUSHROOM_WORD) / 60.0f; /* 43 */
    o[i++] = (float)mkwo_hi(r, MKW_F_BOOST_TRICK_WORD) / 60.0f;    /* 44 */
    o[i++] = (float)mkwo_lo(r, MKW_F_BOOST_TRICK_WORD) / 60.0f;    /* 45 */
    o[i++] = (float)((r->w[MKW_F_BOOST_TYPES_WORD] >> 16) & 0x3Fu) / 63.0f; /* 46 */
    o[i++] = mkwo_f(r, MKW_F_KCL_SPEED_FACTOR);          /* 47 */
    o[i++] = mkwo_f(r, MKW_F_SPEED_RATIO_CAPPED);        /* 48 */
    o[i++] = mkwo_f(r, MKW_F_SOFT_SPEED_LIMIT) / 100.0f; /* 49 */
    o[i++] = mkwo_clip(mkwo_f(r, MKW_F_START_BOOST_CHARGE), -2, 2); /* 50 */
    o[i++] = (float)((s0 >> 3) & 1u);                    /* 51 manual drift */
    o[i++] = (float)((s0 >> 19) & 1u);                   /* 52 hop */
    o[i++] = (float)((s0 >> 20) & 1u);                   /* 53 boost */
    o[i++] = (float)((s0 >> 26) & 1u);                   /* 54 mushroom boost */
    o[i++] = (float)((s0 >> 6) & 1u);                    /* 55 wall collision */
    o[i++] = (float)((s1 >> 20) & 1u);                   /* 56 mt boost */
    o[i++] = (float)((s1 >> 6) & 1u);                    /* 57 in trick */
    o[i++] = (float)(btn & 1u);                          /* 58 accel held */
    o[i++] = (float)((btn >> 1) & 1u);                   /* 59 brake held */
    o[i++] = (float)((btn >> 2) & 1u);                   /* 60 item held */
    o[i++] = (float)((btn >> 3) & 1u);                   /* 61 drift held */
    o[i++] = mkwo_f(r, MKW_F_STICK_X);                   /* 62 */
    o[i++] = (float)((r->w[MKW_F_RMP_FLAGS] >> 2) & 1u); /* 63 wrong way */
    o[i++] = mkwo_clip((float)(int32_t)r->w[MKW_F_ITEM_COUNT] / 3.0f, -1, 2); /* 64 */
    o[i++] = mkwo_clip((float)(int32_t)r->w[MKW_F_ITEM_ID] / 20.0f, -1, 2);   /* 65 */
}

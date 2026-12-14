/* Shared Grand Prix observation.
 * Layout (MKW_GP12_OBS_DIM = 290):
 *   0..247   exact ego_obs=1 vector (mkw_ego_obs_write)
 *   248..271 4 nearest opponents x 6 (yaw-only ego frame, sorted by 3D dist)
 *            [right/2000, fwd/2000, vright/100, vfwd/100, 1/(1+d/1000),
 *             (opp_comp - my_comp)*10]   (right and vright flip when mirrored)
 *   272..275 standing: (rank-1)/11, rank==1, lead gap*5, ahead gap*10
 *   276..284 held item: 7-way class one-hot, count/3, trailing
 *   285..289 draft charge/120, invuln, shrunk/stunned, incoming threat,
 *            nearest forward KMP item box proximity
 *
 * Every input is something live Dolphin can read from RAM (MemoryWatcher)
 * or derive per frame from it: opponent position / horizontal velocity /
 * race completion / position byte, the item slot (809BEE20 14 8C/90), and
 * the KMP item-box table from the disc. The draft charge is NOT the
 * simulator's internal slipstream counter: both sides run
 * mkw_gp12_draft_step() once per frame on the same kart records. */
#pragma once
#include <stdint.h>

#include "mkw_ego_obs.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MKW_GP12_PLAYERS     12
#define MKW_GP12_EXTRA_DIM   42
#define MKW_GP12_OBS_DIM     (MKW_EGO_OBS_DIM + MKW_GP12_EXTRA_DIM) /* 290 */
#define MKW_GP12_MAX_BOXES   64
#define MKW_GP12_NEAREST     4
#define MKW_GP12_DRAFT_FULL  120
#define MKW_GP12_ITEM_NONE   20

/* One racer as both sides see it (all floats so ctypes can pass flat arrays;
 * every integer field is exactly representable). */
enum {
    MKW_GK_POS_X = 0, MKW_GK_POS_Y, MKW_GK_POS_Z,
    MKW_GK_VEL_X, MKW_GK_VEL_Z,
    MKW_GK_COMP,        /* race completion (laps + fraction) */
    MKW_GK_RANK,        /* 1..12 */
    MKW_GK_ITEM_ID,     /* MKWii item slot id, 20 = none */
    MKW_GK_ITEM_COUNT,
    MKW_GK_ROULETTE,    /* 1 while the item roulette spins */
    MKW_GK_TRAILING,
    MKW_GK_INVULN,      /* star / mega / bullet active */
    MKW_GK_STUNNED,     /* lightning shrink or hit stun */
    MKW_GK_THREAT,      /* distance to the nearest incoming shell, 0 = none */
    MKW_GK_VALID,       /* 0 = absent racer (ignored) */
    MKW_GK_SPEED,       /* KartMove speed (draft gate) */
    MKW_GK_N = 16
};

typedef struct {
    float f[MKW_GK_N];
} MkwGp12Kart;

typedef struct {
    int n;
    float x[MKW_GP12_MAX_BOXES], y[MKW_GP12_MAX_BOXES], z[MKW_GP12_MAX_BOXES];
} MkwGp12Boxes;

/* Kart record from a full raw word vector (MKW_NF words) plus the
 * race-layer flags that are not part of the 48 raw words. */
void mkw_gp12_kart_from_raw(const uint32_t* raw_w, int rank, int roulette, int trailing,
                            int invuln, int stunned, float threat_dist, MkwGp12Kart* out);

/* 7-way item class of an MKWii item id (0 none .. 6 other). */
int mkw_gp12_item_class(int item_id, int roulette);

/* One frame of the shared draft (slipstream) charge counter for racer
 * `self` among `all[0..n)`: +1 while another racer is 300..2400 units ahead
 * inside a 0.94 cone and heading the same way (0.85), self speed > 50 and
 * the race is live (stage >= 2); fires (resets to 0) at 120; else decays 2. */
int mkw_gp12_draft_step(int charge, const uint32_t* self_raw, const MkwGp12Kart* all, int n,
                        int self_idx);

/* The 42 extra floats. self_raw supplies the ego frame (pos, dir, vel);
 * opps are the other racers (any order, invalid ones skipped). */
void mkw_gp12_fill_extra42(const uint32_t* self_raw, const MkwGp12Kart* self,
                           const MkwGp12Kart* opps, int n_opps, const MkwGp12Boxes* boxes,
                           int mirrored, int draft_charge, float* out42);

/* Full 290-float observation: mkw_ego_obs_write + mkw_gp12_fill_extra42. */
void mkw_gp12_obs_write(const uint32_t* self_raw, const MkwEgoCourse* ec, const KclRayEgo* kr,
                        int mirrored, int has_prev, const int prev_act[4],
                        const MkwGp12Kart* self, const MkwGp12Kart* opps, int n_opps,
                        const MkwGp12Boxes* boxes, int draft_charge, float* out290);

/* Left/right mirror of a 290-float observation (involution). */
void mkw_gp12_mirror290(float* obs290);

#ifdef __cplusplus
}
#endif

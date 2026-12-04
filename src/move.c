#include "mkw_sim.h"
#include <float.h>
#include <string.h>

/* KartState + KartMove + KartMoveBike + KartBoost + KartJump + KartBurnout.
 * Clean-room C11 / CUDA (MK_HD) port of Kinoko's exact physics.
 * Reference: Kinoko game/kart/KartState, KartBoost, KartBurnout, KartJump, KartMove */

#define MKW_DEG2RAD  0.017453292f
#define MKW_RAD2DEG  57.2957795f
#define MKW_DEG2FIDX 0.7111111111111111f
#define MKW_FIDX2RAD 0.02454369260617026f

/* KartMove::eFlags bit indices (stored in k->move.extra_i[0]) */
enum {
    MV_FL_RESPAWNED         = 0,
    MV_FL_DRIFT_RESET       = 1,
    MV_FL_SSMT_CHARGED      = 2,
    MV_FL_LAUNCH_BOOST      = 4,
    MV_FL_SSMT_LEEWAY       = 5,
    MV_FL_TRICKABLE_SURFACE = 6,
    MV_FL_WALL_BOUNCE       = 8,
    MV_FL_HAS_LANDING_DIR   = 15,
    MV_FL_BOOST_RAMP_EN     = 16,
};

/* KartMove::DrivingDirection */
enum {
    DRV_FORWARDS = 0,
    DRV_BRAKING  = 1,
    DRV_WAIT_BWD = 2,
    DRV_BACKWARDS = 3,
};

/* KartMove::DriftState */
enum {
    DRIFT_NONE         = 0,
    DRIFT_CHARGING_MT  = 1,
    DRIFT_CHARGED_MT   = 2,
    DRIFT_CHARGING_SMT = 2,
    DRIFT_CHARGED_SMT  = 3,
};

/* KartBoost::Type */
enum {
    BOOST_TYPE_MT    = 0,
    BOOST_TYPE_MUSH  = 1,
    BOOST_TYPE_TRICK = 2,
};

/* TrickType */
enum {
    TRICK_STUNT_BASIC = 0,
    TRICK_FLIP_Y_L    = 3,
    TRICK_FLIP_Y_R    = 4,
    TRICK_KART_Z      = 5,
    TRICK_BIKE_NOSE   = 1,
    TRICK_BIKE_TAIL   = 2,
    TRICK_BIKE_SIDE   = 6,
};

/* SurfaceVariant */
enum {
    SURF_DOUBLE_FLIP = 0,
    SURF_SINGLE_FLIP = 1,
    SURF_STUNT       = 2,
};

/* ---- Small MK_HD math / flag helpers ---- */

static inline MK_HD float fclampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline MK_HD float fmax2(float a, float b) { return a > b ? a : b; }
static inline MK_HD float fmin2(float a, float b) { return a < b ? a : b; }
static inline MK_HD float fabsf_hd(float x) { return x < 0.0f ? -x : x; }
static inline MK_HD int imax2(int a, int b) { return a > b ? a : b; }
static inline MK_HD int imin2(int a, int b) { return a < b ? a : b; }

MK_HD float mkw_sin_fidx(float fidx);

static inline MK_HD float sin_fidx(float fidx) {
    return mkw_sin_fidx(fidx);
}

static inline MK_HD MkwVec3 v3_perp_in_plane(MkwVec3 v, MkwVec3 n, bool normalise) {
    if (fabsf_hd(mkw_v3_dot(v, n)) == 1.0f) {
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

static inline MK_HD MkwVec3 v3_rot_axis(MkwVec3 v, MkwVec3 axis, float rad) {
    MkwMat34 m;
    mkw_m34_from_qt(&m, mkw_q_from_axis_angle(axis, rad), (MkwVec3){0.0f, 0.0f, 0.0f});
    return mkw_m34_mul_vec(&m, v);
}

static inline MK_HD bool mv_fl_on(const MkwKart *k, int bit) {
    return (k->move.extra_i[0] & (1 << bit)) != 0;
}
static inline MK_HD void mv_fl_set(MkwKart *k, int bit) {
    k->move.extra_i[0] |= (1 << bit);
}
static inline MK_HD void mv_fl_clr(MkwKart *k, int bit) {
    k->move.extra_i[0] &= ~(1 << bit);
}
static inline MK_HD void mv_fl_chg(MkwKart *k, int bit, bool v) {
    if (v) mv_fl_set(k, bit); else mv_fl_clr(k, bit);
}

static inline MK_HD MkwVec3 dyn_body_fwd(const MkwKart *k) {
    return mkw_q_rotate(k->dyn.main_rot, (MkwVec3){0.0f, 0.0f, 1.0f});
}

static inline MK_HD MkwVec3 dyn_body_up(const MkwKart *k) {
    return mkw_q_rotate(k->dyn.main_rot, (MkwVec3){0.0f, 1.0f, 0.0f});
}

static inline MK_HD MkwVec3 phys_body_fwd(const MkwKart *k) {
    return k->phys.z_axis;
}

static inline MK_HD MkwVec3 phys_body_up(const MkwKart *k) {
    return k->phys.y_axis;
}

static inline MK_HD bool st_is_drifting(const MkwState *s) {
    return mkw_bit_on(s, MK_ST_DRIFT_MANUAL) || mkw_bit_on(s, MK_ST_DRIFT_AUTO);
}

static inline MK_HD void phys_compose_extra_rot(MkwKart *k, MkwQuat r) {
    k->phys.inst_extra_rot = mkw_q_mul(k->phys.inst_extra_rot, r);
}

static inline MK_HD void phys_compose_stunt_rot(MkwKart *k, MkwQuat r) {
    k->phys.special_rot = mkw_q_mul(k->phys.special_rot, r);
}

static inline MK_HD void phys_compose_decaying_stunt_rot(MkwKart *k, MkwQuat r) {
    MkwQuat q = {k->move.cannon_entry_pos.x, k->move.cannon_entry_pos.y,
                 k->move.cannon_entry_pos.z, k->move.cannon_entry_ofs_len};
    q = mkw_q_mul(q, r);
    k->move.cannon_entry_pos = (MkwVec3){q.x, q.y, q.z};
    k->move.cannon_entry_ofs_len = q.w;
}

static inline MK_HD MkwQuat quat_from_rpy_rad(float r, float p, float y) {
    float cy = mkw_cosf(y * 0.5f);
    float cp = mkw_cosf(p * 0.5f);
    float cr = mkw_cosf(r * 0.5f);
    float sy = mkw_sinf(y * 0.5f);
    float sp = mkw_sinf(p * 0.5f);
    float sr = mkw_sinf(r * 0.5f);
    return (MkwQuat){
        cy * cp * sr - sy * sp * cr,
        cy * sp * cr + sy * cp * sr,
        sy * cp * cr - cy * sp * sr,
        cy * cp * cr + sy * sp * sr
    };
}

static MK_HD MkwQuat q_from_vecs_hd(MkwVec3 from, MkwVec3 to) {
    float t0 = (mkw_v3_dot(from, to) + 1.0f) * 2.0f;
    if (t0 < 0.0f) t0 = 0.0f;
    t0 = mkw_sqrtf(t0);
    if (t0 <= FLT_EPSILON) return mkw_q_ident();
    float inv = 1.0f / t0;
    MkwVec3 c = mkw_v3_cross(from, to);
    return (MkwQuat){c.x * inv, c.y * inv, c.z * inv, t0 * 0.5f};
}

#define MK_ST_ZIPPER_INVIS_WALL  44
#define MK_ST_ZIPPER_BOOST       45
#define MK_ST_ZIPPER_STICK       46
#define MK_ST_ZIPPER_TRICK       47
#define MK_ST_HALFPIPE_MIDAIR    87
#define MK_ST_ACTION_MID_ZIPPER  103
#define MK_ST_END_HALFPIPE       107
#define SURF_END_HALFPIPE_MASK   (1u << 16)

static MK_HD void move_set_offroad_invincibility(MkwKart *k, int16_t timer);
static MK_HD void boost_activate(MkwKart *k, int type, int16_t frames);

/* ============================================================================
 * KartState (Kinoko KartState.cc)
 * ============================================================================ */

static MK_HD void gcn_stick_quantize(int8_t raw_sx, int8_t raw_sy, float *out_sx, float *out_sy) {
    /* PADClampCircle2: deadzone 15, radius 62 (0x801ae73c) */
    int x = (int)raw_sx;
    int y = (int)raw_sy;
    if (x > -15 && x < 15) x = 0; else x = (x > 0) ? (x - 15) : (x + 15);
    if (y > -15 && y < 15) y = 0; else y = (y > 0) ? (y - 15) : (y + 15);

    int r2 = x * x + y * y;
    if (r2 > 62 * 62) {
        int d = (int)mkw_sqrtf((float)r2);
        if (d > 0) {
            x = (x * 62) / d;
            y = (y * 62) / d;
        }
    }

    /* KPadGCController::calcInner: scale = 0x3de739ce (~7.0f / 62.0f) */
    const float scale = mkw_u2f(0x3de739ceu);
    uint8_t bx = (uint8_t)(int)((float)(62 + x) * scale);
    uint8_t by = (uint8_t)(int)((float)(62 + y) * scale);
    *out_sx = ((float)bx - 7.0f) / 7.0f;
    *out_sy = ((float)by - 7.0f) / 7.0f;
}

MK_HD void mkw_state_init(MkwKart *k) {
    memset(&k->st, 0, sizeof(k->st));
    k->st.top = (MkwVec3){0.0f, 1.0f, 0.0f};
    k->st.boost_ramp_type = -1;
    k->st.jump_pad_type = -1;
    if (k->param.auto_drift) {
        mkw_bit_set(&k->st, MK_ST_AUTO_DRIFT);
    }
}

static MK_HD void state_reset_flags(MkwKart *k) {
    static const int clr_bits[] = {
        MK_ST_ACCELERATE, MK_ST_BRAKE, MK_ST_DRIFT_INPUT, MK_ST_HOP_START,
        MK_ST_ACCELERATE_START, MK_ST_STICK_LEFT,
        MK_ST_STICK_RIGHT, 86,
        MK_ST_COLLIDING_OFFROAD, 94, 95,
    };
    for (int i = 0; i < (int)(sizeof(clr_bits) / sizeof(clr_bits[0])); i++) {
        mkw_bit_clr(&k->st, clr_bits[i]);
    }
    k->st.stick_x = 0.0f;
    k->st.stick_y = 0.0f;
}

static MK_HD void boost_activate(MkwKart *k, int type, int16_t frames);
static MK_HD void burnout_start(MkwKart *k);
static MK_HD void move_land_trick(MkwKart *k);
static MK_HD void jump_end(MkwKart *k);
static MK_HD void hp_end(MkwKart *k, bool boost);

static MK_HD void state_calc_start_boost(MkwKart *k) {
    const float DELTA_ONE = 0.02f;
    const float DELTA_TWO = 0.002f;
    const float FALLOFF   = 0.96f;

    if (mkw_bit_on(&k->st, MK_ST_CHARGE_START_BOOST)) {
        k->st.start_boost_charge += DELTA_ONE - (DELTA_ONE - DELTA_TWO) * k->st.start_boost_charge;
    } else {
        k->st.start_boost_charge *= FALLOFF;
    }
    k->st.start_boost_charge = fclampf(k->st.start_boost_charge, 0.0f, 1.0f);
}

static MK_HD void state_calc_handle_start_boost(MkwKart *k) {
    static const float SB_RANGES[6] = {0.85f, 0.88f, 0.905f, 0.925f, 0.94f, 0.95f};
    static const int16_t SB_FRAMES[6] = {0, 10, 20, 30, 45, 70};

    /* Trigger only on the exact first frame of Race (countdown timer == 0) */
    if (k->race.stage != 2 || k->race.race_timer != 240) {
        return;
    }

    if (mkw_bit_on(&k->st, MK_ST_ACCELERATE)) {
        float c = k->st.start_boost_charge;
        if (c > SB_RANGES[5]) {
            k->st.start_boost_idx = -1;
        } else if (c > SB_RANGES[0]) {
            for (int i = 1; i < 6; i++) {
                if (c > SB_RANGES[i - 1] && c <= SB_RANGES[i]) {
                    k->st.start_boost_idx = (int16_t)i;
                    break;
                }
            }
        }
    }

    if (k->st.start_boost_idx != 0) {
        if (k->st.start_boost_idx < 0) {
            burnout_start(k);
        } else {
            boost_activate(k, BOOST_TYPE_MT, SB_FRAMES[k->st.start_boost_idx]);
        }
    }
    mkw_bit_clr(&k->st, MK_ST_CHARGE_START_BOOST);
}

static MK_HD void state_calc_input(MkwKart *k, MkwPadIn pad) {
    if (k->race.stage == 0 || (k->race.stage == 1 && k->race.race_timer == 0) || k->race.stage >= 4) {
        pad.button = 0;
        pad.stick_x = 0;
        pad.stick_y = 0;
    }

    k->st.prev_buttons = k->st.buttons;
    k->st.prev_raw_buttons = k->st.raw_buttons;
    k->st.raw_buttons = pad.button;
    k->st.raw_stick_x = pad.stick_x;
    k->st.raw_stick_y = pad.stick_y;

    uint16_t b = 0;
    if (pad.button & 0x0100u) b |= 0x0001u; /* A -> Accel */
    if (pad.button & 0x0220u) b |= 0x0002u; /* B or R -> Brake */
    if (pad.button & 0x0040u) b |= 0x0004u; /* L -> Item */
    uint16_t new_br = (pad.button & ~k->st.prev_raw_buttons) & 0x0220u;
    if ((b & 0x0001u) && (b & 0x0002u) && ((k->st.prev_buttons & 0x0008u) || new_br)) {
        b |= 0x0008u; /* Drift: A held and (continuing drift or newly pressed B/R) */
    }
    if (pad.button & 0x0410u) b |= 0x0020u; /* X or Z -> Look back */
    k->st.buttons = b;

    /* GCN D-pad -> trick_input: 1=Up, 2=Down, 3=Left, 4=Right.
     * The game's trick input is a press edge, not a held level: every trick in the
     * 56 RKG ghosts lasts exactly 1 frame, and live Dolphin does not restart a bike
     * wheelie while D-Up stays held (lc_beam.txt T=2750, gv2 T=1567, yf T=615). */
    uint16_t dpad_new = (uint16_t)(pad.button & ~k->st.prev_raw_buttons);
    uint16_t trick = 0;
    if (dpad_new & 0x0008u) trick = 1;
    else if (dpad_new & 0x0004u) trick = 2;
    else if (dpad_new & 0x0001u) trick = 3;
    else if (dpad_new & 0x0002u) trick = 4;
    k->st.trick_input = trick;

    float sx = 0.0f, sy = 0.0f;
    if (pad._pad == 1) {
        if (!(k->race.stage == 0 || (k->race.stage == 1 && k->race.race_timer == 0) || k->race.stage >= 4)) {
            sx = ((float)(uint8_t)pad.stick_x - 7.0f) / 7.0f;
            sy = ((float)(uint8_t)pad.stick_y - 7.0f) / 7.0f;
        }
    } else {
        gcn_stick_quantize(pad.stick_x, pad.stick_y, &sx, &sy);
    }
    k->race.prev_pad_sx = (int8_t)((sx >= 0.0f) ? (sx * 7.0f + 0.5f) : (sx * 7.0f - 0.5f));

    bool accel = (b & 0x0001u) != 0;
    bool prev_accel = (k->st.prev_buttons & 0x0001u) != 0;
    bool brake = (b & 0x0002u) != 0;
    bool drift = (b & 0x0008u) != 0;
    bool prev_drift = (k->st.prev_buttons & 0x0008u) != 0;

    if (k->race.stage >= 2) {
        if (!mkw_bit_on(&k->st, MK_ST_IN_ACTION) &&
            !mkw_bit_on(&k->st, MK_ST_BEFORE_RESPAWN) &&
            !mkw_bit_on(&k->st, MK_ST_CANNON_START) &&
            !mkw_bit_on(&k->st, MK_ST_IN_CANNON) &&
            !mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER)) {
            k->st.stick_x = sx;
            k->st.stick_y = sy;

            if (!mkw_bit_on(&k->st, MK_ST_REJECT_ROAD_TRIGGER)) {
                if (sx < 0.0f) mkw_bit_set(&k->st, MK_ST_STICK_LEFT);
                else if (sx > 0.0f) mkw_bit_set(&k->st, MK_ST_STICK_RIGHT);
            }

            if (!mkw_bit_on(&k->st, MK_ST_BURNOUT)) {
                mkw_bit_chg(&k->st, MK_ST_ACCELERATE, accel);
                mkw_bit_chg(&k->st, MK_ST_ACCELERATE_START, accel && !prev_accel);
                mkw_bit_chg(&k->st, MK_ST_BRAKE, brake);

                if (!mkw_bit_on(&k->st, MK_ST_AUTO_DRIFT)) {
                    mkw_bit_chg(&k->st, MK_ST_DRIFT_INPUT, drift);
                    mkw_bit_chg(&k->st, MK_ST_HOP_START, drift && !prev_drift);
                }
            }
        }
        state_calc_handle_start_boost(k);
    } else if (k->race.stage == 1) {
        k->st.stick_x = sx;
        k->st.stick_y = sy;
        mkw_bit_chg(&k->st, MK_ST_CHARGE_START_BOOST, accel);
        state_calc_start_boost(k);
    }
}

MK_HD void mkw_state_calc(MkwKart *k, MkwPadIn pad) {
    state_reset_flags(k);
    if (k->st.extra_i[0] > 0) k->st.extra_i[0]--;
    if (mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND)) {
        mkw_bit_set(&k->st, 61);
        if (!mkw_bit_on(&k->st, MK_ST_JUMP_PAD)) {
            mkw_bit_clr(&k->st, 43); /* JumpPadMushroomCollision */
        }
        if (mkw_bit_on(&k->st, MK_ST_IN_A_TRICK) && k->move.trick_cooldown == 0) {
            move_land_trick(k);
            k->dyn.force_upright = 1;
            jump_end(k);
        }
    } else {
        /* live Dolphin drops bit 61 once InATrick is up (gv2 T=687/1878/3020, lc T=4362) */
        mkw_bit_chg(&k->st, 61, k->st.airtime <= 5 && !mkw_bit_on(&k->st, MK_ST_IN_A_TRICK));
    }
    if (mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER)) {
        if ((k->col.surface_flags & SURF_END_HALFPIPE_MASK) ||
            mkw_bit_on(&k->st, MK_ST_END_HALFPIPE) ||
            (mkw_bit_on(&k->st, MK_ST_VEHICLE_BODY_FLOOR_COL) && !mkw_bit_on(&k->st, MK_ST_HALFPIPE_MIDAIR)) ||
            mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND)) {
            hp_end(k, true);
        }
    }
    state_calc_input(k, pad);
}

/* ============================================================================
 * KartBoost (Kinoko KartBoost.cc)
 * ============================================================================ */

static MK_HD void boost_init(MkwKart *k) {
    k->move.boost_mt_timer = 0;
    k->move.boost_mush_timer = 0;
    k->move.boost_trick_timer = 0;
    k->move.boost_types = 0;
    k->move.boost_active[0] = 0;
    k->move.boost_active[1] = 0;
    k->move.boost_active[2] = 0;
    k->move.boost_multiplier = 1.0f;
    k->move.boost_accel = 1.0f;
    k->move.boost_speed_limit = -1.0f;
}

static MK_HD bool boost_activate_raw(MkwKart *k, int type, int16_t frames) {
    int16_t *timers[3] = {
        &k->move.boost_mt_timer,
        &k->move.boost_mush_timer,
        &k->move.boost_trick_timer,
    };
    if (!k->move.boost_active[type] || *timers[type] < frames) {
        *timers[type] = frames;
        k->move.boost_active[type] = 1;
        return true;
    }
    return false;
}

static MK_HD void boost_activate(MkwKart *k, int type, int16_t frames) {
    if (boost_activate_raw(k, type, frames)) {
        mkw_bit_set(&k->st, MK_ST_BOOST);
    }
}

static MK_HD bool boost_calc(MkwKart *k) {
    static const float MULTS[3]  = {0.2f, 0.4f, 0.3f};
    static const float ACCELS[3] = {3.0f, 7.0f, 6.0f};
    static const float LIMITS[3] = {-1.0f, 115.0f, -1.0f};
    static const uint16_t MASKS[3] = {0x0001u, 0x0004u, 0x0010u};

    int16_t *timers[3] = {
        &k->move.boost_mt_timer,
        &k->move.boost_mush_timer,
        &k->move.boost_trick_timer,
    };

    k->move.boost_multiplier = 1.0f;
    k->move.boost_accel = 1.0f;
    k->move.boost_speed_limit = -1.0f;
    k->move.boost_types = 0;

    for (int i = 0; i < 3; i++) {
        if (!k->move.boost_active[i]) continue;
        k->move.boost_multiplier = 1.0f + MULTS[i];
        k->move.boost_accel = ACCELS[i];
        k->move.boost_speed_limit = LIMITS[i];
        if (--(*timers[i]) <= 0) {
            *timers[i] = 0;
            k->move.boost_active[i] = 0;
        } else {
            k->move.boost_types |= MASKS[i];
        }
    }

    return k->move.boost_multiplier > 1.0f || k->move.boost_speed_limit > 0.0f;
}

/* ============================================================================
 * KartBurnout (Kinoko KartBurnout.cc)
 * ============================================================================ */

static MK_HD void burnout_start(MkwKart *k) {
    mkw_bit_set(&k->st, MK_ST_BURNOUT);
    k->move.burnout_timer = 0;
    k->move.extra_i[1] = 0;
    k->move.extra_f[11] = 1.0f;
}

static MK_HD void burnout_calc(MkwKart *k) {
    if (!mkw_bit_on(&k->st, MK_ST_BURNOUT)) return;

    uint16_t phase = (uint16_t)(k->move.extra_i[1] + 800u);
    k->move.extra_i[1] = (int32_t)phase;

    float s = sin_fidx((float)phase * (1.0f / 256.0f));
    if ((float)k->move.burnout_timer > 30.0f) {
        k->move.extra_f[11] *= 0.97f;
    }

    float yaw = MKW_DEG2RAD * (40.0f * s) * k->move.extra_f[11];
    phys_compose_stunt_rot(k, quat_from_rpy_rad(0.0f, yaw, 0.0f));

    if (++k->move.burnout_timer >= 120) {
        mkw_bit_clr(&k->st, MK_ST_BURNOUT);
    }
}

/* ============================================================================
 * KartJump & KartJumpBike (Kinoko KartJump.cc)
 * ============================================================================ */

static MK_HD MkwQuat jump_current_rot(const MkwKart *k) {
    float angle = k->st.extra_f[0];
    float sign = (float)k->move.extra_i[9];
    uint8_t type = k->move.trick_type;

    if (k->param.is_bike) {
        if (type == TRICK_BIKE_NOSE || type == TRICK_BIKE_TAIL) {
            return quat_from_rpy_rad(-(angle * MKW_DEG2RAD) * sign, 0.0f, 0.0f);
        } else if (type == TRICK_FLIP_Y_L || type == TRICK_FLIP_Y_R) {
            return quat_from_rpy_rad(0.0f, angle * MKW_DEG2RAD * sign, 0.0f);
        } else if (type == TRICK_BIKE_SIDE) {
            float s = sin_fidx(angle * MKW_DEG2FIDX);
            return quat_from_rpy_rad(s * -0.34906584f, (s * sign) * -1.0471976f,
                                     (s * sign) * 0.34906584f);
        }
    } else {
        if (type == TRICK_KART_Z) {
            return quat_from_rpy_rad(0.0f, 0.0f, -(angle * MKW_DEG2RAD) * sign);
        } else if (type == TRICK_FLIP_Y_L || type == TRICK_FLIP_Y_R) {
            return quat_from_rpy_rad(0.0f, angle * MKW_DEG2RAD * sign, 0.0f);
        }
    }
    return mkw_q_ident();
}

static MK_HD void jump_setup_props(MkwKart *k) {
    static const float PROPS[3][4] = {
        {11.0f, 1.5f, 0.9f, 0.0018f},
        {14.0f, 1.5f, 0.9f, 0.0006f},
        {7.5f,  2.5f, 0.93f, 0.05f},
    };
    static const float FINALS[3] = {360.0f, 720.0f, 180.0f};

    int idx = -1;
    int variant = k->move.extra_i[8];
    if (variant == SURF_SINGLE_FLIP) idx = 0;
    else if (variant == SURF_STUNT) idx = 1;
    else if (k->move.trick_type == TRICK_BIKE_SIDE) idx = 2;

    if (idx >= 0) {
        k->st.extra_f[2] = PROPS[idx][0]; /* angleDelta */
        k->st.extra_f[5] = PROPS[idx][1]; /* angleDeltaMin */
        k->st.extra_f[6] = PROPS[idx][2]; /* angleDeltaFactorMin */
        k->st.extra_f[4] = PROPS[idx][3]; /* angleDeltaFactorDec */
        k->st.extra_f[1] = FINALS[idx];   /* finalAngle */
    }
    k->st.extra_f[0] = 0.0f; /* angle */
    k->st.extra_f[3] = 1.0f; /* angleDeltaFactor */
}

static MK_HD void jump_calc_rot(MkwKart *k) {
    k->st.extra_f[2] *= k->st.extra_f[3];
    k->st.extra_f[2] = fmax2(k->st.extra_f[2], k->st.extra_f[5]);
    k->st.extra_f[3] -= k->st.extra_f[4];
    k->st.extra_f[3] = fmax2(k->st.extra_f[3], k->st.extra_f[6]);
    k->st.extra_f[0] += k->st.extra_f[2];
    k->st.extra_f[0] = fmin2(k->st.extra_f[0], k->st.extra_f[1]);
    phys_compose_stunt_rot(k, jump_current_rot(k));
}

static MK_HD bool jump_some_flag_check(const MkwKart *k) {
    return mkw_bit_on(&k->st, MK_ST_IN_ACTION) ||
           mkw_bit_on(&k->st, MK_ST_TRICK_START) ||
           mkw_bit_on(&k->st, MK_ST_IN_A_TRICK) ||
           mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER);
}

static MK_HD void jump_calc_input(MkwKart *k) {
    uint16_t trick = k->st.trick_input;
    if (!jump_some_flag_check(k) && trick != 0) {
        k->move.extra_i[6] = (int32_t)trick;
        k->move.extra_i[7] = 14;
    }

    uint32_t airtime = k->st.airtime;
    if (airtime == 0 || k->move.extra_i[7] < 1 || airtime > 10 ||
        (!mkw_bit_on(&k->st, MK_ST_TRICKABLE) && k->st.boost_ramp_type < 0) ||
        jump_some_flag_check(k)) {
        k->move.extra_i[7] = imax2(0, k->move.extra_i[7] - 1);
    } else {
        if (airtime > 2) {
            mkw_bit_set(&k->st, MK_ST_TRICK_START);
        }
        if (mkw_bit_on(&k->st, MK_ST_RAMP_BOOST)) {
            mv_fl_set(k, MV_FL_BOOST_RAMP_EN);
        }
    }

    if (mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND) && !(k->col.surface_flags & 0x10u)) {
        mv_fl_clr(k, MV_FL_BOOST_RAMP_EN);
    }
}

static MK_HD void jump_calc(MkwKart *k) {
    if (k->move.trick_cooldown > 0) k->move.trick_cooldown--;
    if (mkw_bit_on(&k->st, MK_ST_TRICK_ROT)) {
        jump_calc_rot(k);
    }
    jump_calc_input(k);
}

static MK_HD void jump_end(MkwKart *k) {
    if (mkw_bit_on(&k->st, MK_ST_TRICK_ROT)) {
        phys_compose_decaying_stunt_rot(k, jump_current_rot(k));
    }
    mkw_bit_clr(&k->st, MK_ST_IN_A_TRICK);
    mkw_bit_clr(&k->st, MK_ST_TRICK_ROT);
    mv_fl_clr(k, MV_FL_BOOST_RAMP_EN);
}

static MK_HD void jump_set_angle(MkwKart *k, MkwVec3 left) {
    static const float TARGET_ANGLES[3][3] = {
        {40.0f, 45.0f, 45.0f},
        {36.0f, 42.0f, 42.0f},
        {32.0f, 39.0f, 39.0f},
    };
    static const float ROT_ANGLES[3][3] = {
        {15.0f, 20.0f, 20.0f},
        {13.0f, 18.0f, 18.0f},
        {11.0f, 16.0f, 16.0f},
    };

    float ydot = k->move.vel1_dir.y;
    MkwVec3 ycross = mkw_v3_cross(k->move.vel1_dir, (MkwVec3){0.0f, 1.0f, 0.0f});
    float pitch = fabsf_hd(mkw_atan2f(mkw_v3_len(ycross), ydot));
    float angle = 90.0f - (pitch * MKW_RAD2DEG);
    uint32_t wc = k->param.stats.weight_class;
    if (wc > 2) wc = 2;
    int var = k->move.extra_i[8];
    if (var < 0 || var > 2) var = 0;

    float target = TARGET_ANGLES[wc][var];
    if (mkw_bit_on(&k->st, MK_ST_JUMP_PAD) || angle > target) return;

    float rot_angle = ROT_ANGLES[wc][var];
    if (angle + rot_angle > target) rot_angle = target - angle;

    MkwMat34 next_dir_m;
    mkw_m34_from_qt(&next_dir_m, mkw_q_from_axis_angle(left, -rot_angle * MKW_DEG2RAD), (MkwVec3){0.0f, 0.0f, 0.0f});
    k->move.dir = mkw_m34_mul_pos(&next_dir_m, k->move.dir);
    k->move.vel1_dir = k->move.dir;
}

static MK_HD void move_cancel_wheelie(MkwKart *k);

static MK_HD void jump_try_start(MkwKart *k, MkwVec3 left) {
    if (!mkw_bit_on(&k->st, MK_ST_TRICK_START)) return;

    if (k->move.speed_ratio_capped > 0.5f) {
        int32_t brt = k->st.boost_ramp_type;
        int var = (brt == 0) ? SURF_STUNT : ((brt == 1) ? SURF_SINGLE_FLIP : SURF_DOUBLE_FLIP);
        k->move.extra_i[8] = var;

        int next_trick = k->move.extra_i[6];
        if (k->param.is_bike) {
            if (var == SURF_DOUBLE_FLIP) {
                if (next_trick >= 3) {
                    k->move.trick_type = TRICK_BIKE_SIDE;
                    k->move.extra_i[9] = (next_trick == 4) ? -1 : 1;
                    jump_setup_props(k);
                    k->st.extra_f[1] = 180.0f;
                    mkw_bit_set(&k->st, MK_ST_TRICK_ROT);
                }
            } else {
                k->move.trick_type = (uint8_t)next_trick;
                k->move.extra_i[9] = (next_trick == 4 || next_trick == 2) ? -1 : 1;
                jump_setup_props(k);
                mkw_bit_set(&k->st, MK_ST_TRICK_ROT);
            }
        } else {
            if (var == SURF_DOUBLE_FLIP) {
                k->move.trick_type = TRICK_STUNT_BASIC;
            } else {
                if (next_trick < 3) {
                    k->move.trick_type = TRICK_KART_Z;
                    k->move.extra_i[9] = (next_trick == 1) ? -1 : 1;
                } else {
                    k->move.trick_type = (uint8_t)next_trick;
                    k->move.extra_i[9] = (next_trick == 4) ? -1 : 1;
                }
                jump_setup_props(k);
                mkw_bit_set(&k->st, MK_ST_TRICK_ROT);
            }
        }

        jump_set_angle(k, left);
        mkw_bit_set(&k->st, MK_ST_IN_A_TRICK);
        k->move.trick_cooldown = 5;
        if (k->param.is_bike) move_cancel_wheelie(k);
    }

    mkw_bit_clr(&k->st, MK_ST_TRICK_START);
}

/* ============================================================================
 * KartHalfPipe (Kinoko KartHalfPipe.cc)
 *
 * State packed into unused extra slots (no mkw_types.h changes):
 *   k->dyn.extra_i[0..2] : m_prevPos (x, y, z) via mkw_f2u/mkw_u2f
 *   k->dyn.extra_i[3..6] : m_rot (x, y, z, w)
 *   k->dyn.extra_i[7]    : m_nextSign
 *   k->phys.extra_i[0..3]: m_stuntRot (x, y, z, w)
 *   k->phys.extra_i[4]   : m_stuntManager.angle
 *   k->phys.extra_i[5]   : m_stuntManager.angleDelta
 *   k->phys.extra_i[6]   : m_stuntManager.angleDeltaFactor
 *   k->phys.extra_i[7]   : m_rotSign
 *   k->move.extra_i[12]  : zipper_boost_timer (lo16) | zipper_boost_max (hi16)
 *   k->move.extra_i[13]  : m_attemptedTrickTimer
 *   k->move.extra_i[14]  : m_timer (lo16) | m_nextTimer (hi16)
 *   k->move.extra_i[15]  : m_stunt (byte0) | m_trick (byte1) | m_touchingZipper (bit16)
 * ============================================================================ */

enum {
    HP_STUNT_NONE      = -1,
    HP_STUNT_BACKFLIP  = 0,
    HP_STUNT_FRONTFLIP = 1,
    HP_STUNT_SIDE360   = 2,
    HP_STUNT_BACKSIDE  = 3,
    HP_STUNT_FRONTSIDE = 4,
    HP_STUNT_SIDE720   = 5,
};

typedef struct {
    float angle_delta;
    float angle_delta_min;
    float angle_delta_factor_min;
    float angle_delta_factor_decr;
    float final_angle_scalar;
    float final_angle;
} HpStuntProps;

static MK_HD HpStuntProps hp_get_stunt_props(int idx) {
    static const HpStuntProps PROPS[6] = {
        { 6.0f, 2.5f, 0.955f, 0.01f, 0.7f, 360.0f},
        { 7.0f, 3.0f, 0.955f, 0.01f, 0.7f, 360.0f},
        { 7.0f, 3.0f, 0.950f, 0.01f, 0.7f, 360.0f},
        {12.0f, 2.5f, 0.955f, 0.01f, 0.0f, 360.0f},
        { 4.0f, 4.0f, 0.980f, 0.01f, 0.0f, 360.0f},
        { 9.0f, 3.0f, 0.920f, 0.01f, 0.8f, 720.0f},
    };
    return PROPS[idx];
}

static inline MK_HD int hp_get_stunt(const MkwKart *k) {
    return (int)(int8_t)(k->move.extra_i[15] & 0xFF);
}
static inline MK_HD void hp_set_stunt(MkwKart *k, int stunt) {
    k->move.extra_i[15] = (k->move.extra_i[15] & ~0xFF) | (stunt & 0xFF);
}
static inline MK_HD uint16_t hp_get_trick(const MkwKart *k) {
    return (uint16_t)((k->move.extra_i[15] >> 8) & 0xFF);
}
static inline MK_HD void hp_set_trick(MkwKart *k, uint16_t trick) {
    k->move.extra_i[15] = (k->move.extra_i[15] & ~0xFF00) | (((int32_t)trick & 0xFF) << 8);
}
static inline MK_HD bool hp_get_touching(const MkwKart *k) {
    return (k->move.extra_i[15] & (1 << 16)) != 0;
}
static inline MK_HD void hp_set_touching(MkwKart *k, bool v) {
    if (v) k->move.extra_i[15] |= (1 << 16);
    else   k->move.extra_i[15] &= ~(1 << 16);
}
static inline MK_HD uint32_t hp_get_prev_airtime(const MkwKart *k) {
    return (uint32_t)((k->move.extra_i[15] >> 17) & 0x3FFF);
}
static inline MK_HD void hp_set_prev_airtime(MkwKart *k, uint32_t at) {
    if (at > 0x3FFFu) at = 0x3FFFu;
    k->move.extra_i[15] = (k->move.extra_i[15] & ~(0x3FFF << 17)) | ((int32_t)at << 17);
}
static inline MK_HD int16_t hp_get_timer(const MkwKart *k) {
    return (int16_t)(k->move.extra_i[14] & 0xFFFF);
}
static inline MK_HD void hp_set_timer(MkwKart *k, int16_t t) {
    k->move.extra_i[14] = (k->move.extra_i[14] & ~0xFFFF) | ((int32_t)t & 0xFFFF);
}
static inline MK_HD int16_t hp_get_next_timer(const MkwKart *k) {
    return (int16_t)((k->move.extra_i[14] >> 16) & 0xFFFF);
}
static inline MK_HD void hp_set_next_timer(MkwKart *k, int16_t t) {
    k->move.extra_i[14] = (k->move.extra_i[14] & 0xFFFF) | (((int32_t)t & 0xFFFF) << 16);
}
static inline MK_HD int16_t hp_get_zb_timer(const MkwKart *k) {
    return (int16_t)(k->move.extra_i[12] & 0xFFFF);
}
static inline MK_HD void hp_set_zb_timer(MkwKart *k, int16_t t) {
    k->move.extra_i[12] = (k->move.extra_i[12] & ~0xFFFF) | ((int32_t)t & 0xFFFF);
}
static inline MK_HD int16_t hp_get_zb_max(const MkwKart *k) {
    return (int16_t)((k->move.extra_i[12] >> 16) & 0xFFFF);
}
static inline MK_HD void hp_set_zb_max(MkwKart *k, int16_t m) {
    k->move.extra_i[12] = (k->move.extra_i[12] & 0xFFFF) | (((int32_t)m & 0xFFFF) << 16);
}

static inline MK_HD MkwVec3 hp_get_prev_pos(const MkwKart *k) {
    return (MkwVec3){
        mkw_u2f((uint32_t)k->dyn.extra_i[0]),
        mkw_u2f((uint32_t)k->dyn.extra_i[1]),
        mkw_u2f((uint32_t)k->dyn.extra_i[2])
    };
}
static inline MK_HD void hp_set_prev_pos(MkwKart *k, MkwVec3 p) {
    k->dyn.extra_i[0] = (int32_t)mkw_f2u(p.x);
    k->dyn.extra_i[1] = (int32_t)mkw_f2u(p.y);
    k->dyn.extra_i[2] = (int32_t)mkw_f2u(p.z);
}
static inline MK_HD MkwQuat hp_get_rot(const MkwKart *k) {
    return (MkwQuat){
        mkw_u2f((uint32_t)k->dyn.extra_i[3]),
        mkw_u2f((uint32_t)k->dyn.extra_i[4]),
        mkw_u2f((uint32_t)k->dyn.extra_i[5]),
        mkw_u2f((uint32_t)k->dyn.extra_i[6])
    };
}
static inline MK_HD void hp_set_rot(MkwKart *k, MkwQuat q) {
    k->dyn.extra_i[3] = (int32_t)mkw_f2u(q.x);
    k->dyn.extra_i[4] = (int32_t)mkw_f2u(q.y);
    k->dyn.extra_i[5] = (int32_t)mkw_f2u(q.z);
    k->dyn.extra_i[6] = (int32_t)mkw_f2u(q.w);
}
static inline MK_HD MkwQuat hp_get_stunt_rot(const MkwKart *k) {
    return (MkwQuat){
        mkw_u2f((uint32_t)k->phys.extra_i[0]),
        mkw_u2f((uint32_t)k->phys.extra_i[1]),
        mkw_u2f((uint32_t)k->phys.extra_i[2]),
        mkw_u2f((uint32_t)k->phys.extra_i[3])
    };
}
static inline MK_HD void hp_set_stunt_rot(MkwKart *k, MkwQuat q) {
    k->phys.extra_i[0] = (int32_t)mkw_f2u(q.x);
    k->phys.extra_i[1] = (int32_t)mkw_f2u(q.y);
    k->phys.extra_i[2] = (int32_t)mkw_f2u(q.z);
    k->phys.extra_i[3] = (int32_t)mkw_f2u(q.w);
}

static MK_HD void hp_reset(MkwKart *k) {
    hp_set_stunt(k, HP_STUNT_NONE);
    hp_set_touching(k, false);
    hp_set_timer(k, 0);
    hp_set_next_timer(k, 0);
    hp_set_trick(k, 0);
    hp_set_prev_pos(k, (MkwVec3){0.0f, 0.0f, 0.0f});
    hp_set_rot(k, mkw_q_ident());
    hp_set_stunt_rot(k, mkw_q_ident());
    hp_set_zb_timer(k, 0);
    hp_set_zb_max(k, 0);
    hp_set_prev_airtime(k, 0);
}

static MK_HD void move_activate_zipper_boost(MkwKart *k) {
    if (mkw_bit_on(&k->st, MK_ST_BEFORE_RESPAWN) || mkw_bit_on(&k->st, MK_ST_IN_ACTION)) {
        return;
    }
    int16_t dur = mkw_bit_on(&k->st, MK_ST_ZIPPER_TRICK) ? 100 : 50;
    boost_activate(k, BOOST_TYPE_TRICK, dur);
    move_set_offroad_invincibility(k, dur);
    hp_set_zb_timer(k, 0);
    hp_set_zb_max(k, dur);
    mkw_bit_set(&k->st, MK_ST_ZIPPER_BOOST);
}

static MK_HD void move_calc_zipper_boost(MkwKart *k) {
    if (!mkw_bit_on(&k->st, MK_ST_ZIPPER_BOOST)) return;
    mkw_bit_set(&k->st, MK_ST_ACCELERATE);
    int16_t t = hp_get_zb_timer(k);
    if (!mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER)) {
        t++;
        if (t >= hp_get_zb_max(k)) {
            t = 0;
            mkw_bit_clr(&k->st, MK_ST_ZIPPER_BOOST);
        }
        hp_set_zb_timer(k, t);
    }
    if (t < 10) {
        k->dyn.ang_vel0.y = 0.0f;
    }
}

static MK_HD float move_calc_slerp_rate(float scale, MkwQuat from, MkwQuat to) {
    float dot_norm = fclampf(from.x * to.x + from.y * to.y + from.z * to.z + from.w * to.w, -1.0f, 1.0f);
    float ac = mkw_acosf(dot_norm);
    return (ac > 0.0f) ? fmin2(0.1f, scale / ac) : 0.1f;
}

static MK_HD bool move_calc_zipper_collision(const MkwKart *k, const MkwCourse *c,
                                             float radius, float scale,
                                             MkwVec3 *out_pos, MkwVec3 *out_up_local,
                                             MkwVec3 prev_pos, MkwColInfo *out_info,
                                             uint32_t mask) {
    MkwVec3 up_local = mkw_q_rotate(k->dyn.main_rot, (MkwVec3){0.0f, 1.0f, 0.0f});
    MkwVec3 pos = mkw_v3_add(k->dyn.pos, mkw_v3_scale(up_local, -scale));
    *out_up_local = up_local;
    *out_pos = pos;
    MkwVec3 push;
    mkw_kcl_check_sphere_full_push(&c->kcl, pos, prev_pos, radius, mask, &push, out_info);
    return (out_info->surface_flags != 0u || out_info->hit_floor ||
            out_info->hit_wall || out_info->hit_wall3);
}

static MK_HD void hp_activate_trick(MkwKart *k, int32_t duration, uint16_t trick) {
    if (duration < 51 || trick == 0) {
        hp_set_stunt(k, HP_STUNT_NONE);
    } else {
        float rot_sign = mkw_u2f((uint32_t)k->dyn.extra_i[7]);
        bool thresh = (duration > 70);
        int stunt = HP_STUNT_NONE;
        if (trick == 1) {
            stunt = thresh ? HP_STUNT_BACKSIDE : HP_STUNT_BACKFLIP;
        } else if (trick == 2) {
            stunt = thresh ? HP_STUNT_FRONTSIDE : HP_STUNT_FRONTFLIP;
        } else if (trick == 3 || trick == 4) {
            stunt = thresh ? HP_STUNT_SIDE720 : HP_STUNT_SIDE360;
            rot_sign = (trick == 3) ? 1.0f : -1.0f;
        }
        hp_set_stunt(k, stunt);
        k->phys.extra_i[7] = (int32_t)mkw_f2u(rot_sign);

        HpStuntProps p = hp_get_stunt_props(stunt);
        k->phys.extra_i[4] = (int32_t)mkw_f2u(0.0f);           /* angle */
        k->phys.extra_i[5] = (int32_t)mkw_f2u(p.angle_delta);  /* angleDelta */
        k->phys.extra_i[6] = (int32_t)mkw_f2u(1.0f);           /* angleDeltaFactor */

        mkw_bit_set(&k->st, MK_ST_ZIPPER_TRICK);
    }
    hp_set_stunt_rot(k, mkw_q_ident());
}

static MK_HD void hp_calc_trick(MkwKart *k) {
    uint16_t trick = k->st.trick_input;
    if (trick != 0) {
        hp_set_next_timer(k, 10);
        hp_set_trick(k, trick);
    }
    int16_t nt = hp_get_next_timer(k);
    if (mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER)) {
        if (!mkw_bit_on(&k->st, MK_ST_ZIPPER_TRICK) && nt > 0 &&
            k->st.airtime > 3 && k->st.airtime < 10) {
            hp_activate_trick(k, k->move.extra_i[13], hp_get_trick(k));
        }
    }
    hp_set_next_timer(k, (int16_t)imax2(0, (int32_t)nt - 1));
}

static MK_HD void hp_calc_rot(MkwKart *k) {
    int stunt = hp_get_stunt(k);
    if (stunt < 0 || stunt >= 6) return;

    HpStuntProps p = hp_get_stunt_props(stunt);
    float angle = mkw_u2f((uint32_t)k->phys.extra_i[4]);
    float delta = mkw_u2f((uint32_t)k->phys.extra_i[5]);
    float factor = mkw_u2f((uint32_t)k->phys.extra_i[6]);
    if (p.final_angle * p.final_angle_scalar < angle) {
        delta = fmax2(p.angle_delta_min, delta * factor);
        factor = fmax2(p.angle_delta_factor_min, factor - p.angle_delta_factor_decr);
    }
    angle = fmin2(p.final_angle, angle + delta);
    k->phys.extra_i[4] = (int32_t)mkw_f2u(angle);
    k->phys.extra_i[5] = (int32_t)mkw_f2u(delta);
    k->phys.extra_i[6] = (int32_t)mkw_f2u(factor);

    float rot_sign = mkw_u2f((uint32_t)k->phys.extra_i[7]);
    float rad = rot_sign * (MKW_DEG2RAD * angle);
    MkwQuat sr = mkw_q_ident();
    if (stunt == HP_STUNT_SIDE360 || stunt == HP_STUNT_SIDE720) {
        sr = quat_from_rpy_rad(0.0f, rad, 0.0f);
    } else if (stunt == HP_STUNT_BACKSIDE) {
        MkwQuat rpy = quat_from_rpy_rad(0.0f, MKW_DEG2RAD * (0.25f * -rot_sign * angle), 0.0f);
        MkwVec3 axis = mkw_q_rotate(rpy, (MkwVec3){0.0f, 0.0f, 1.0f});
        sr = mkw_q_from_axis_angle(axis, rad);
    } else if (stunt == HP_STUNT_FRONTSIDE) {
        MkwQuat rpy = quat_from_rpy_rad(0.0f, 0.0f, MKW_DEG2RAD * (0.2f * -rot_sign * angle));
        MkwVec3 axis = mkw_q_rotate(rpy, (MkwVec3){0.0f, 1.0f, 0.0f});
        sr = mkw_q_from_axis_angle(axis, rad);
    } else if (stunt == HP_STUNT_FRONTFLIP) {
        sr = quat_from_rpy_rad(rot_sign * rad, 0.0f, 0.0f);
    } else if (stunt == HP_STUNT_BACKFLIP) {
        sr = quat_from_rpy_rad(-rot_sign * rad, 0.0f, 0.0f);
    }
    hp_set_stunt_rot(k, sr);
    phys_compose_stunt_rot(k, sr);
}

static MK_HD void hp_calc_landing(MkwKart *k, const MkwCourse *c, bool not_airborne) {
    uint32_t mask = 0x90002000u; /* ANY_INVISIBLE_WALL */
    bool over_zipper = mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER);
    if (!over_zipper) {
        if (not_airborne && k->dyn.vel.y < 0.0f) {
            mask = 0u;
        } else {
            mask = (1u << 28); /* HalfpipeInvisibleWall */
        }
    }

    mkw_bit_clr(&k->st, MK_ST_HALFPIPE_MIDAIR);

    MkwVec3 prev_pos = hp_get_prev_pos(k);
    prev_pos.y += 200.0f;

    MkwColInfo col_info, col_info2;
    MkwVec3 pos, up_local;
    bool has_floor = move_calc_zipper_collision(
        k, c, 150.0f, k->param.bsp.initial_y_pos, &pos, &up_local, prev_pos, &col_info, 0x20E80DFFu);

    if (has_floor) {
        prev_pos = (MkwVec3){1e30f, 1e30f, 1e30f};
    }

    if (over_zipper) {
        if (!move_calc_zipper_collision(
                k, c, 50.0f, k->param.bsp.initial_y_pos, &pos, &up_local, prev_pos, &col_info2, mask)) {
            mask |= 0xC010B000u; /* DRIVER_WALL */
        }
    }

    if (move_calc_zipper_collision(
            k, c, 100.0f, k->param.bsp.initial_y_pos, &pos, &up_local, prev_pos, &col_info2, mask)) {
        if ((col_info2.surface_flags & 0xEFFFFFFFu) == 0u) {
            mkw_bit_set(&k->st, MK_ST_HALFPIPE_MIDAIR);
        }

        MkwVec3 up = k->move.up;
        k->move.up = mkw_v3_add(up, mkw_v3_scale(mkw_v3_sub(col_info2.wall_nrm, up), 0.2f));
        k->move.smoothed_up = k->move.up;

        float y_scale = k->param.bsp.initial_y_pos;
        MkwVec3 new_pos = mkw_v3_add(pos, col_info2.tangent_off);
        new_pos = mkw_v3_add(new_pos, mkw_v3_scale(col_info2.wall_nrm, -100.0f));
        new_pos = mkw_v3_add(new_pos, mkw_v3_scale(up_local, y_scale));
        new_pos.y += k->move.hop_pos_y;

        k->dyn.pos = new_pos;
        k->move.dir = v3_perp_in_plane(k->move.dir, k->move.up, true);
        k->move.vel1_dir = k->move.dir;

        if (over_zipper) {
            mkw_bit_set(&k->st, MK_ST_ZIPPER_STICK);
        }

        hp_set_prev_pos(k, new_pos);
    } else {
        if (over_zipper) {
            mkw_bit_clr(&k->st, MK_ST_ZIPPER_STICK);
        }
    }

    if (!has_floor || mkw_bit_on(&k->st, MK_ST_HALFPIPE_MIDAIR) || k->st.airtime <= 5) {
        return;
    }

    if (col_info.floor_nrm.y <= 0.707f) {
        return;
    }

    if (mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER)) {
        mkw_bit_clr(&k->st, MK_ST_ZIPPER_STICK);
    }
}

static MK_HD void hp_end(MkwKart *k, bool boost) {
    bool over_zipper = mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER);
    uint32_t eff_airtime = (k->st.airtime > 0) ? k->st.airtime : hp_get_prev_airtime(k);
    if (over_zipper && eff_airtime > 5 && boost) {
        move_activate_zipper_boost(k);
    }
    if (mkw_bit_on(&k->st, MK_ST_ZIPPER_TRICK)) {
        phys_compose_decaying_stunt_rot(k, hp_get_stunt_rot(k));
    }
    if (over_zipper) {
        k->move.dir = mkw_q_rotate(k->dyn.main_rot, (MkwVec3){0.0f, 0.0f, 1.0f});
        k->move.vel1_dir = k->move.dir;
    }
    mkw_bit_clr(&k->st, MK_ST_OVER_ZIPPER);
    mkw_bit_clr(&k->st, MK_ST_ZIPPER_TRICK);
    mkw_bit_clr(&k->st, MK_ST_ZIPPER_STICK);
    mkw_bit_clr(&k->st, MK_ST_HALFPIPE_MIDAIR);
    hp_set_stunt(k, HP_STUNT_NONE);
}

static MK_HD void hp_calc(MkwKart *k, const MkwCourse *c) {
    if (k->st.airtime > 15 && mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER)) {
        hp_set_timer(k, 3);
    }

    int16_t timer = hp_get_timer(k);
    bool is_landing = mkw_bit_on(&k->st, MK_ST_HALFPIPE_RAMP) && timer <= 0;

    hp_calc_trick(k);

    if (!mkw_bit_on(&k->st, MK_ST_IN_ACTION) && !(k->col.surface_flags & SURF_END_HALFPIPE_MASK)) {
        if (hp_get_touching(k) && mkw_bit_on(&k->st, MK_ST_AIR_START)) {
            k->dyn.ext_vel = (MkwVec3){0.0f, 0.0f, 0.0f};
            mkw_bit_set(&k->st, MK_ST_OVER_ZIPPER);

            MkwVec3 up_xz = k->move.up;
            up_xz.y = 0.0f;
            up_xz = mkw_v3_norm(up_xz, NULL);
            MkwVec3 up = v3_perp_in_plane(k->move.dir, up_xz, true);

            MkwVec3 local_64 = mkw_v3_cross(up, v3_perp_in_plane(phys_body_up(k), up, true));
            float next_sign = (local_64.y > 0.0f) ? 1.0f : -1.0f;
            k->dyn.extra_i[7] = (int32_t)mkw_f2u(next_sign);

            MkwVec3 vel_norm = mkw_v3_norm(k->dyn.vel, NULL);
            MkwQuat inv_rot = {-k->dyn.main_rot.x, -k->dyn.main_rot.y, -k->dyn.main_rot.z, k->dyn.main_rot.w};
            MkwVec3 rot_v = mkw_q_rotate(inv_rot, vel_norm);
            hp_set_rot(k, q_from_vecs_hd(rot_v, (MkwVec3){0.0f, 0.0f, 1.0f}));
            hp_set_prev_pos(k, k->move.last_pos);

            hp_calc_landing(k, c, false);

            float scaled_dir = fmin2(65.0f, k->move.dir.y * k->move.speed);
            k->move.extra_i[13] = imax2(0, (int32_t)(scaled_dir * 2.0f / 1.3f - 1.0f));
        } else if (mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER)) {
            k->dyn.gravity = -1.3f;

            MkwVec3 side = mkw_q_rotate(k->dyn.main_rot, (MkwVec3){0.0f, 0.0f, 1.0f});
            MkwVec3 vel_norm = mkw_v3_norm(k->dyn.vel, NULL);

            MkwQuat side_rot = q_from_vecs_hd(side, vel_norm);
            side_rot = mkw_q_mul(mkw_q_mul(side_rot, k->dyn.main_rot), hp_get_rot(k));

            float t = move_calc_slerp_rate(MKW_DEG2RAD * 360.0f, k->dyn.main_rot, side_rot);
            MkwQuat slerp = mkw_q_slerp(k->dyn.main_rot, side_rot, t);
            k->dyn.full_rot = slerp;
            k->dyn.main_rot = slerp;

            k->move.extra_i[13]--;

            hp_calc_rot(k);
            hp_calc_landing(k, c, false);
        } else if (mkw_bit_on(&k->st, MK_ST_HALFPIPE_RAMP)) {
            hp_calc_landing(k, c, true);
        } else {
            mkw_bit_clr(&k->st, MK_ST_HALFPIPE_MIDAIR);
        }
    }

    hp_set_timer(k, (int16_t)imax2(0, (int32_t)timer - 1));
    hp_set_touching(k, is_landing);
    hp_set_prev_airtime(k, k->st.airtime);
}

/* ============================================================================
 * KartMove & KartMoveBike (Kinoko KartMove.cc)
 * ============================================================================ */

static MK_HD void move_get_drifting_params(const MkwKart *k, float *hop_vel_y,
                                           float *stab_factor, float *boost_rot_factor) {
    uint32_t dt = k->param.stats.drift_type_veh;
    *hop_vel_y = 10.0f;
    *stab_factor = (dt == 2) ? 0.22f : 0.5f;
    *boost_rot_factor = (dt == 0) ? 1.0f : 0.2f;
}

typedef struct {
    float shallow;
    float inc_race;
    float cap_race;
    float drift_sx;
    float max_drift;
    float min_drift;
    float inc_cd;
    float cap_cd;
    float inc_ssmt;
    float cap_ssmt;
    float decay;
    uint16_t max_wheelie;
} BikeTurnParams;

static MK_HD BikeTurnParams move_get_bike_turn_params(const MkwKart *k) {
    if (k->param.stats.drift_type_veh == 2) {
        return (BikeTurnParams){1.0f, 0.1f, 1.0f, 0.05f, 1.5f, 0.7f, 0.08f, 0.6f, 0.15f, 1.3f, 0.9f, 180};
    }
    return (BikeTurnParams){0.8f, 0.08f, 1.0f, 0.1f, 1.2f, 0.8f, 0.08f, 0.6f, 0.15f, 1.6f, 0.9f, 180};
}

MK_HD void mkw_move_init(MkwKart *k) {
    memset(&k->move, 0, sizeof(k->move));
    k->move.base_speed = k->param.stats.speed;
    k->move.soft_speed_limit = k->param.stats.speed;
    k->move.hard_speed_limit = 120.0f;
    k->move.kcl_speed_factor = 1.0f;
    k->move.kcl_rot_factor = 1.0f;
    k->move.kcl_wheel_speed_factor = 1.0f;
    k->move.kcl_wheel_rot_factor = 1.0f;
    k->move.up = (MkwVec3){0.0f, 1.0f, 0.0f};
    k->move.smoothed_up = (MkwVec3){0.0f, 1.0f, 0.0f};
    k->move.dir = (MkwVec3){0.0f, 0.0f, 1.0f};
    k->move.last_dir = (MkwVec3){0.0f, 0.0f, 1.0f};
    k->move.vel1_dir = (MkwVec3){0.0f, 0.0f, 1.0f};
    k->move.landing_dir = (MkwVec3){0.0f, 0.0f, 1.0f};
    k->move.outside_drift_last_dir = (MkwVec3){0.0f, 0.0f, 1.0f};
    k->move.hop_up = (MkwVec3){0.0f, 1.0f, 0.0f};
    k->move.hop_dir = (MkwVec3){0.0f, 0.0f, 1.0f};
    k->move.extra_f[3] = 0.0f;
    k->move.extra_f[4] = 0.0f;
    k->move.extra_f[5] = 1.0f;
    k->move.extra_f[9] = 1.0f;
    k->move.extra_f[15] = k->param.stats.speed;
    k->move.cannon_entry_ofs_len = 1.0f;
    boost_init(k);
    hp_reset(k);

    if (k->param.is_bike) {
        BikeTurnParams bp = move_get_bike_turn_params(k);
        if (k->race.stage >= 2) {
            k->move.lean_rot_inc = bp.inc_race;
            k->move.lean_rot_cap = bp.cap_race;
        } else {
            k->move.lean_rot_inc = bp.inc_cd;
            k->move.lean_rot_cap = bp.cap_cd;
        }
    }
}

static MK_HD bool move_can_start_drift(const MkwKart *k) {
    return k->move.speed >= 0.55f * k->move.base_speed;
}

static MK_HD int32_t move_get_applied_hop_stick_x(const MkwKart *k) {
    return move_can_start_drift(k) ? k->move.hop_stick_x : 0;
}

static MK_HD bool move_can_hop(const MkwKart *k) {
    if (!mkw_bit_on(&k->st, MK_ST_HOP_START) || !mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND)) {
        return false;
    }
    if (mkw_bit_on(&k->st, MK_ST_IN_ACTION)) return false;
    return true;
}

static MK_HD bool move_can_wheelie(const MkwKart *k) {
    return k->move.speed_ratio_capped >= 0.3f && k->move.speed >= 0.0f;
}

static MK_HD float move_wheelie_soft_limit_bonus(const MkwKart *k) {
    return (k->param.is_bike && mkw_bit_on(&k->st, MK_ST_WHEELIE)) ? 0.15f : 0.0f;
}

static MK_HD float move_wheelie_rot_factor(const MkwKart *k) {
    return mkw_bit_on(&k->st, MK_ST_WHEELIE) ? 0.2f : 1.0f;
}

static MK_HD void move_start_wheelie(MkwKart *k) {
    mkw_bit_set(&k->st, MK_ST_WHEELIE);
    k->move.wheelie_frames = 0;
    k->move.max_wheelie_rot = 0.07f;
    k->move.wheelie_cooldown = 20;
    k->move.extra_f[10] = 0.0f;
    k->move.extra_i[3] = 0;
}

static MK_HD void move_cancel_wheelie(MkwKart *k) {
    mkw_bit_clr(&k->st, MK_ST_WHEELIE);
    k->move.extra_f[10] = 0.0f;
    k->move.extra_i[3] = 0;
}

static MK_HD void move_on_hop(MkwKart *k) {
    if (k->param.is_bike && !mkw_bit_on(&k->st, MK_ST_AUTO_DRIFT)) {
        move_cancel_wheelie(k);
    }
}

static MK_HD void move_set_offroad_invincibility(MkwKart *k, int16_t timer) {
    if (timer > k->move.offroad_invinc) {
        k->move.offroad_invinc = timer;
    }
    mkw_bit_set(&k->st, MK_ST_BOOST_OFFROAD_INVINC);
}

static MK_HD void move_land_trick(MkwKart *k) {
    static const int16_t KART_DUR[3] = {40, 70, 85};
    static const int16_t BIKE_DUR[3] = {45, 80, 95};

    if (mkw_bit_on(&k->st, MK_ST_BEFORE_RESPAWN) || mkw_bit_on(&k->st, MK_ST_IN_ACTION)) {
        return;
    }
    int var = k->move.extra_i[8];
    if (var < 0 || var > 2) var = 0;
    int16_t dur = k->param.is_bike ? BIKE_DUR[var] : KART_DUR[var];
    boost_activate(k, BOOST_TYPE_TRICK, dur);
}

static MK_HD void move_calc_ssmt_start(MkwKart *k) {
    if (fabsf_hd(k->move.speed) >= 10.0f ||
        mkw_bit_on(&k->st, MK_ST_BOOST) ||
        mkw_bit_on(&k->st, MK_ST_RAMP_BOOST) ||
        !mkw_bit_on(&k->st, MK_ST_ACCELERATE) ||
        !mkw_bit_on(&k->st, MK_ST_BRAKE)) {
        mkw_bit_clr(&k->st, MK_ST_CHARGING_SSMT);
        return;
    }
    mkw_bit_set(&k->st, MK_ST_CHARGING_SSMT);
    mkw_bit_clr(&k->st, MK_ST_HOP_START);
    mkw_bit_clr(&k->st, MK_ST_DRIFT_INPUT);
}

static MK_HD void move_calc_airtime_top(MkwKart *k) {
    if (mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER) || !mkw_bit_on(&k->st, MK_ST_AIRTIME_OVER_20)) {
        return;
    }
    MkwVec3 ey = {0.0f, 1.0f, 0.0f};
    if (k->move.smoothed_up.y <= 0.99f) {
        MkwVec3 diff = mkw_v3_sub(ey, k->move.smoothed_up);
        k->move.smoothed_up = mkw_v3_norm(mkw_v3_add(k->move.smoothed_up, mkw_v3_scale(diff, 0.03f)), NULL);
    } else {
        k->move.smoothed_up = ey;
    }
    if (k->move.up.y <= 0.99f) {
        MkwVec3 diff = mkw_v3_sub(ey, k->move.up);
        k->move.up = mkw_v3_norm(mkw_v3_add(k->move.up, mkw_v3_scale(diff, 0.03f)), NULL);
    } else {
        k->move.up = ey;
    }
}

static MK_HD void move_calc_top(MkwKart *k) {
    float stab = 0.1f;
    mv_fl_clr(k, MV_FL_HAS_LANDING_DIR);
    MkwVec3 input_top = k->st.top;

    if (mkw_bit_on(&k->st, MK_ST_GROUND_START) && k->move.extra_i[5] >= 3) {
        if (k->move.extra_i[5] > 5 && k->race.stage == 2 &&
            !mkw_bit_on(&k->st, MK_ST_WHEELIE) && !mkw_bit_on(&k->st, MK_ST_SLIPDRIFT_CHARGE) &&
            (k->param.is_bike || mkw_bit_on(&k->st, MK_ST_ALL_WHEELS_COL) ||
             mkw_bit_on(&k->st, MK_ST_WALL_COLLISION))) {
            mkw_bit_set(&k->st, 95);
            if (k->dyn.vel.y > 10.0f || (k->move.extra_i[5] > 20 && k->dyn.vel.y < -10.0f)) {
                mkw_bit_set(&k->st, 94);
            }
        }
        k->move.smoothed_up = input_top;
        k->move.up = input_top;
        k->move.landing_dir = v3_perp_in_plane(k->move.dir, k->move.smoothed_up, true);
        MkwVec3 dd = mkw_v3_proj(k->move.landing_dir, k->move.landing_dir);
        k->move.extra_f[0] = dd.x;
        k->move.extra_f[1] = dd.y;
        k->move.extra_f[2] = dd.z;
        mv_fl_set(k, MV_FL_HAS_LANDING_DIR);
    } else if (mkw_bit_on(&k->st, MK_ST_HOP) && k->move.hop_pos_y > 0.0f) {
        float hvy, sf, brf;
        move_get_drifting_params(k, &hvy, &sf, &brf);
        stab = sf;
    } else if (mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND)) {
        if ((mv_fl_on(k, MV_FL_TRICKABLE_SURFACE) || k->st.trickable_timer > 0) &&
            mkw_v3_dot(input_top, k->move.dir) > 0.0f && k->move.speed > 50.0f &&
            (k->col.surface_flags & 0x1000u)) {
            input_top = k->move.up;
        } else {
            k->move.up = input_top;
        }

        float scalar = 0.8f;
        if (mkw_bit_on(&k->st, MK_ST_HALFPIPE_RAMP) ||
            (!mkw_bit_on(&k->st, MK_ST_BOOST) &&
             !mkw_bit_on(&k->st, MK_ST_RAMP_BOOST) &&
             !mkw_bit_on(&k->st, MK_ST_WHEELIE) &&
             !mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER) &&
             (!mkw_bit_on(&k->st, MK_ST_ZIPPER_BOOST) || hp_get_zb_timer(k) > 15))) {
            float top_dot_z = 0.8f - 6.0f * fabsf_hd(mkw_v3_dot(input_top, k->phys.z_axis));
            scalar = fclampf(top_dot_z, 0.3f, 0.8f);
        }

        MkwVec3 diff = mkw_v3_sub(input_top, k->move.smoothed_up);
        k->move.smoothed_up = mkw_v3_norm(mkw_v3_add(k->move.smoothed_up, mkw_v3_scale(diff, scalar)), NULL);

        float body_dot_front = mkw_v3_dot(phys_body_fwd(k), k->move.smoothed_up);
        if (body_dot_front < -0.1f) {
            stab += fmin2(0.2f, fabsf_hd(body_dot_front) * 0.5f);
        }
        if (k->col.surface_flags & 0x10u) {
            stab = 0.4f;
        }
    } else {
        move_calc_airtime_top(k);
    }

    k->dyn.stabilization_factor = stab;
    k->move.extra_i[11] = k->move.extra_i[5];
    k->move.extra_i[5] = mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER) ? 0 : (int32_t)k->st.airtime;
    mv_fl_chg(k, MV_FL_TRICKABLE_SURFACE, (k->col.surface_flags & 0x800u) != 0);
}

static MK_HD void move_try_end_jump_pad(MkwKart *k) {
    if (mkw_bit_on(&k->st, 70)) { /* JumpPadMushroomTrigger */
        if (mkw_bit_on(&k->st, MK_ST_GROUND_START)) {
            mkw_bit_clr(&k->st, 70);
            mkw_bit_clr(&k->st, 84);
            mkw_bit_clr(&k->st, 55);
        }
        if (mkw_bit_on(&k->st, 55)) { /* JumpPadMushroomVelYInc */
            k->dyn.ext_vel.y += 20.0f;
            float target_vy = (k->move.extra_f[13] > 90.0f) ? 65.0f : 53.0f;
            if (target_vy < k->dyn.ext_vel.y) {
                k->dyn.ext_vel.y = target_vy;
                mkw_bit_clr(&k->st, 55);
            }
        }
    }
    if (mkw_bit_on(&k->st, MK_ST_GROUND_START) && !mkw_bit_on(&k->st, 70)) {
        k->move.extra_f[12] = 0.0f;
        mkw_bit_clr(&k->st, MK_ST_JUMP_PAD);
    }
}

static MK_HD void move_calc_special_floor(MkwKart *k) {
    static const float JP_PROPS[8][3] = {
        {50.0f, 50.0f, 35.0f},
        {50.0f, 50.0f, 47.0f},
        {59.0f, 59.0f, 30.0f},
        {73.0f, 73.0f, 45.0f},
        {73.0f, 73.0f, 53.0f},
        {56.0f, 56.0f, 50.0f},
        {55.0f, 55.0f, 35.0f},
        {56.0f, 56.0f, 50.0f},
    };
    if (k->race.stage < 2) return;
    int32_t pad = k->st.extra_i[1];
    if (pad & 1) {
        if (!mkw_bit_on(&k->st, MK_ST_BEFORE_RESPAWN) && !mkw_bit_on(&k->st, MK_ST_IN_ACTION)) {
            boost_activate(k, BOOST_TYPE_MUSH, 60);
            move_set_offroad_invincibility(k, 60);
        }
    }
    if ((pad & 2) || (k->col.surface_flags & 0x10u)) {
        if (!mkw_bit_on(&k->st, MK_ST_BEFORE_RESPAWN) && !mkw_bit_on(&k->st, MK_ST_IN_ACTION)) {
            mkw_bit_set(&k->st, MK_ST_RAMP_BOOST);
            k->move.ramp_boost_timer = 60;
            move_set_offroad_invincibility(k, 60);
        }
    }
    if ((pad & 4) || k->st.jump_pad_type >= 0) {
        int32_t jv = k->st.jump_pad_type;
        if (jv >= 0 && jv < 8 &&
            !mkw_bit_on(&k->st, MK_ST_BEFORE_RESPAWN) &&
            !mkw_bit_on(&k->st, MK_ST_IN_ACTION) &&
            !mkw_bit_on(&k->st, MK_ST_HALFPIPE_RAMP)) {
            mkw_bit_set(&k->st, MK_ST_JUMP_PAD);
            float min_s = JP_PROPS[jv][0];
            float max_s = JP_PROPS[jv][1];
            float vel_y = JP_PROPS[jv][2];
            if (jv == 3 || jv == 4) {
                if (k->move.extra_f[14] > 1.3f || k->move.extra_f[15] > 110.0f) {
                    min_s = 100.0f;
                    max_s = 100.0f;
                    vel_y = (jv == 3) ? 70.0f : 65.0f;
                }
                mkw_bit_set(&k->st, 84); /* JumpPadFixedSpeed */
            }
            if (jv == 4) {
                mkw_bit_set(&k->st, 70); /* JumpPadMushroomTrigger */
                mkw_bit_set(&k->st, 55); /* JumpPadMushroomVelYInc */
                mkw_bit_set(&k->st, 43); /* JumpPadMushroomCollision */
            } else {
                k->dyn.ext_vel.y = vel_y;
                k->dyn.total_force.y = 0.0f;
                if (jv != 3) {
                    MkwVec3 d = k->move.dir;
                    d.y = 0.0f;
                    d = mkw_v3_norm(d, NULL);
                    k->move.speed *= mkw_v3_dot(k->move.dir, d);
                    k->move.dir = d;
                    k->move.vel1_dir = d;
                    mkw_bit_set(&k->st, 86); /* JumpPadDisableYsusForce */
                }
            }
            k->move.extra_f[12] = min_s;
            k->move.extra_f[13] = max_s;
            k->move.speed = fmax2(k->move.speed, min_s);
        }
        k->st.jump_pad_type = -1;
    }
    k->st.extra_i[1] = 0;
}

static MK_HD void move_calc_auto_drift(MkwKart *k) {
    if (!mkw_bit_on(&k->st, MK_ST_AUTO_DRIFT)) return;

    if (move_can_start_drift(k) &&
        !mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER) &&
        !mkw_bit_on(&k->st, MK_ST_REJECT_ROAD_TRIGGER) &&
        !mkw_bit_on(&k->st, MK_ST_WHEELIE) &&
        fabsf_hd(k->st.stick_x) > 0.85f) {
        if (k->move.auto_drift_timer < 12) k->move.auto_drift_timer++;
    } else {
        k->move.auto_drift_timer = 0;
    }

    if (k->move.auto_drift_timer >= 12) {
        mkw_bit_set(&k->st, MK_ST_DRIFT_AUTO);
        if (mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND)) {
            if (k->st.stick_x < 0.0f) {
                k->move.hop_stick_x = 1;
                k->move.extra_f[8] -= 30.0f * k->param.stats.drift_auto;
            } else {
                k->move.hop_stick_x = -1;
                k->move.extra_f[8] += 30.0f * k->param.stats.drift_auto;
            }
        }
        float half_t = 0.5f * k->param.stats.drift_outside_target;
        k->move.extra_f[8] = fclampf(k->move.extra_f[8], -half_t, half_t);
    } else {
        mkw_bit_clr(&k->st, MK_ST_DRIFT_AUTO);
        k->move.hop_stick_x = 0;
        float decr = k->param.stats.drift_outside_decr;
        if (k->move.extra_f[8] > 0.0f) {
            k->move.extra_f[8] = fmax2(0.0f, k->move.extra_f[8] - decr);
        } else {
            k->move.extra_f[8] = fmin2(0.0f, k->move.extra_f[8] + decr);
        }
    }

    phys_compose_extra_rot(k, mkw_q_from_axis_angle(k->move.up, -k->move.extra_f[8] * MKW_DEG2RAD));
}

static MK_HD void move_calc_dirs(MkwKart *k) {
    MkwVec3 right = mkw_q_rotate(k->dyn.main_rot, (MkwVec3){1.0f, 0.0f, 0.0f});
    MkwVec3 local_88 = mkw_v3_norm(mkw_v3_cross(right, k->move.smoothed_up), NULL);
    mv_fl_set(k, MV_FL_LAUNCH_BOOST);

    if (!mkw_bit_on(&k->st, MK_ST_IN_A_TRICK) &&
        !mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER) &&
        (((mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND) ||
           !mkw_bit_on(&k->st, MK_ST_RAMP_BOOST) ||
           !mv_fl_on(k, MV_FL_BOOST_RAMP_EN)) &&
          !mkw_bit_on(&k->st, MK_ST_JUMP_PAD) &&
          k->st.airtime <= 5) ||
         mkw_bit_on(&k->st, 43) || mkw_bit_on(&k->st, 75))) {
        MkwVec3 local_94 = mkw_bit_on(&k->st, MK_ST_HOP) ? k->move.hop_dir : local_88;
        float angle_deg = k->move.extra_f[8] + k->move.outside_drift_angle + k->move.extra_f[6];
        MkwVec3 local_b8 = v3_rot_axis(local_94, k->move.smoothed_up, MKW_DEG2RAD * angle_deg);
        local_b8 = v3_perp_in_plane(local_b8, k->move.smoothed_up, true);

        MkwVec3 dir_diff = mkw_v3_sub(local_b8, k->move.dir);
        if (mkw_v3_sqlen(dir_diff) <= FLT_EPSILON) {
            k->move.dir = local_b8;
            k->move.extra_f[0] = 0.0f;
            k->move.extra_f[1] = 0.0f;
            k->move.extra_f[2] = 0.0f;
        } else {
            MkwVec3 orig_cross = mkw_v3_cross(k->move.dir, local_b8);
            MkwVec3 cur_dd = {k->move.extra_f[0], k->move.extra_f[1], k->move.extra_f[2]};
            cur_dd = mkw_v3_add(cur_dd, mkw_v3_scale(dir_diff, k->move.kcl_rot_factor));
            k->move.dir = mkw_v3_norm(mkw_v3_add(k->move.dir, cur_dd), NULL);
            cur_dd = mkw_v3_scale(cur_dd, 0.1f);
            k->move.extra_f[0] = cur_dd.x;
            k->move.extra_f[1] = cur_dd.y;
            k->move.extra_f[2] = cur_dd.z;
            MkwVec3 new_cross = mkw_v3_cross(k->move.dir, local_b8);
            if (mkw_v3_dot(orig_cross, new_cross) < 0.0f) {
                k->move.dir = local_b8;
                k->move.extra_f[0] = 0.0f;
                k->move.extra_f[1] = 0.0f;
                k->move.extra_f[2] = 0.0f;
            }
        }

        k->move.vel1_dir = v3_perp_in_plane(k->move.dir, k->move.smoothed_up, true);
        mv_fl_clr(k, MV_FL_LAUNCH_BOOST);
    } else {
        k->move.vel1_dir = k->move.dir;
    }

    if (!mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER)) {
        jump_try_start(k, mkw_v3_cross(k->move.smoothed_up, k->move.dir));
    }

    MkwVec3 next_dir = mkw_v3_cross(k->move.up, local_88);
    MkwVec3 sf = mkw_v3_norm(mkw_v3_cross(next_dir, k->move.up), NULL);
    k->move.extra_f[3] = sf.x;
    k->move.extra_f[4] = sf.y;
    k->move.extra_f[5] = sf.z;

    if (mv_fl_on(k, MV_FL_HAS_LANDING_DIR)) {
        float dot = mkw_v3_dot(k->move.dir, k->move.landing_dir);
        MkwVec3 cross = mkw_v3_cross(k->move.dir, k->move.landing_dir);
        float angle = fabsf_hd(mkw_atan2f(mkw_v3_len(cross), dot));
        float sign = (mkw_v3_dot(cross, k->move.smoothed_up) < 0.0f) ? -1.0f : 1.0f;
        k->move.extra_f[6] += (angle * MKW_RAD2DEG) * sign;
    }

    if (k->move.extra_f[6] <= 0.0f) {
        if (k->move.extra_f[6] < 0.0f) {
            k->move.extra_f[6] = fmin2(0.0f, k->move.extra_f[6] + 2.0f);
        }
    } else {
        k->move.extra_f[6] = fmax2(0.0f, k->move.extra_f[6] - 2.0f);
    }
}

static MK_HD void move_calc_sticky_road(MkwKart *k, const MkwCourse *c) {
    if (mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER)) {
        mkw_bit_clr(&k->st, MK_ST_STICKY_ROAD);
        return;
    }
    if ((!mkw_bit_on(&k->st, MK_ST_STICKY_ROAD) && !(k->col.surface_flags & 0x800u)) ||
        fabsf_hd(k->move.speed) <= 20.0f || !c || c->kcl.num_prisms == 0) {
        return;
    }

    MkwVec3 pos = k->dyn.pos;
    MkwVec3 vel = mkw_v3_add(k->dyn.moving_obj_vel, mkw_v3_scale(k->move.vel1_dir, k->move.speed));
    MkwVec3 prev_inf = {1e9f, 1e9f, 1e9f};
    /* StickyRoad = 22, MovingWater = 11 in KCL mask */
    uint32_t sticky_mask = (1u << 22) | (1u << 11);
    bool sticky = false;

    for (int i = 0; i < 3; i++) {
        MkwVec3 np = mkw_v3_add(pos, vel);
        MkwColInfo info;
        MkwVec3 push = {0.0f, 0.0f, 0.0f};
        mkw_kcl_check_sphere_full_push(&c->kcl, np, prev_inf, 200.0f, sticky_mask, &push, &info);
        if (info.hit_floor) {
            k->move.vel1_dir = v3_perp_in_plane(k->move.vel1_dir, info.floor_nrm, true);
            k->dyn.moving_obj_vel = mkw_v3_rej(k->dyn.moving_obj_vel, info.floor_nrm);
            k->dyn.moving_road_vel = mkw_v3_rej(k->dyn.moving_road_vel, info.floor_nrm);
            if (mkw_bit_on(&k->st, 73)) { /* MovingWaterStickyRoad */
                k->move.up = info.floor_nrm;
                k->move.smoothed_up = info.floor_nrm;
            }
            sticky = true;
            break;
        }
        vel = mkw_v3_scale(vel, 0.5f);
        pos = mkw_v3_add(pos, mkw_v3_scale(k->phys.y_axis, -200.0f));
    }

    if (!sticky) {
        mkw_bit_clr(&k->st, MK_ST_STICKY_ROAD);
    }
}

static MK_HD void move_calc_rising_water(MkwKart *k, const MkwCourse *c) {
    if (!c) return;
    if (c->ktpt_pos.x != -11366.80078125f ||
        c->ktpt_pos.y != 13872.0f ||
        c->ktpt_pos.z != -4190.0f) {
        return;
    }
    float psea_y = 0.0f;
    for (uint32_t i = 0; i < c->num_gobjs; i++) {
        if (c->gobjs[i].id == 0x2u) {
            psea_y = c->gobjs[i].pos.y;
        }
    }

    const float f_tau = 6.2831855f;
    const float ang_freq = f_tau / 1200.0f;
    const float pos_offset = 9590.399f;
    const float amplitude = 140.0f;

    float init_pos_y = (psea_y + 6.75f * 96.0f) + 1.0f;
    uint32_t psea_frame = (k->race.player_frame > 0) ? ((k->race.player_frame - 1u) % 1202u) : 0u;
    float sin_val = mkw_sinf(ang_freq * (float)psea_frame);
    float water_y = (init_pos_y + amplitude * sin_val) + pos_offset;

    float pos = k->wheels[0].tire_pos.y;
    uint16_t count = k->param.tire_count;
    if (count > 4) count = 4;
    for (uint16_t i = 0; i < count; i++) {
        float tmp = k->wheels[i].susp_top;
        if (i == 0 || tmp < pos) {
            pos = tmp;
        }
    }

    float dist = -(pos - water_y);
    if (dist > 0.0f && !mkw_bit_on(&k->st, MK_ST_BOOST_OFFROAD_INVINC)) {
        float speed_scale = fmin2(1.0f, dist / 100.0f);
        k->move.kcl_speed_factor = 1.0f - (1.0f - k->param.stats.kcl_speed[3]) * speed_scale;
    }
}

static MK_HD void move_calc_offroad(MkwKart *k, const MkwCourse *c) {
    if (mkw_bit_on(&k->st, MK_ST_BOOST_OFFROAD_INVINC)) {
        k->move.kcl_speed_factor = 1.0f;
        k->move.kcl_rot_factor = k->param.stats.kcl_rot[0];
        move_calc_rising_water(k, c);
        return;
    }

    bool any_wheel = mkw_bit_on(&k->st, MK_ST_ANY_WHEEL_COL);
    if (any_wheel) {
        k->move.kcl_speed_factor = k->move.kcl_wheel_speed_factor;
        k->move.floor_collision_count = k->move.floor_collision_count != 0 ? k->move.floor_collision_count : 1;
        k->move.kcl_rot_factor = k->move.kcl_wheel_rot_factor / (float)k->move.floor_collision_count;
    }

    if (mkw_bit_on(&k->st, MK_ST_VEHICLE_BODY_FLOOR_COL)) {
        if (any_wheel) {
            if (k->col.col_speed_factor < k->move.kcl_wheel_speed_factor) {
                k->move.kcl_speed_factor = k->col.col_speed_factor;
            }
            k->move.kcl_rot_factor = (k->move.kcl_wheel_rot_factor + k->col.col_rot_factor) /
                                     (float)(k->move.floor_collision_count + 1);
        } else {
            k->move.kcl_speed_factor = k->col.col_speed_factor;
            k->move.kcl_rot_factor = k->col.col_rot_factor;
        }
    }
    move_calc_rising_water(k, c);
}

static MK_HD void move_calc_turn(MkwKart *k) {
    k->move.extra_f[7] = 0.0f;
    k->move.raw_turn = 0.0f;

    if (mkw_bit_on(&k->st, MK_ST_IN_ACTION) ||
        mkw_bit_on(&k->st, MK_ST_CANNON_START) ||
        mkw_bit_on(&k->st, MK_ST_IN_CANNON) ||
        mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER) ||
        mkw_bit_on(&k->st, MK_ST_BEFORE_RESPAWN)) {
        return;
    }

    if (!mkw_bit_on(&k->st, MK_ST_HOP) || k->move.hop_stick_x == 0) {
        k->move.raw_turn = -k->st.stick_x;
        if (mkw_bit_on(&k->st, 43)) { /* JumpPadMushroomCollision */
            k->move.raw_turn *= 0.35f;
        } else if (mkw_bit_on(&k->st, MK_ST_AIRTIME_OVER_20)) {
            k->move.raw_turn *= 0.01f;
        }
    } else {
        k->move.raw_turn = (float)k->move.hop_stick_x;
    }

    float react = st_is_drifting(&k->st) ? k->param.stats.drift_reactivity
                                         : k->param.stats.handling_reactivity;
    k->move.weighted_turn = fclampf(k->move.raw_turn * react + k->move.weighted_turn * (1.0f - react),
                                    -1.0f, 1.0f);
    k->move.extra_f[7] = k->move.weighted_turn;

    if (!st_is_drifting(&k->st)) return;

    float rt = (k->move.weighted_turn + (float)k->move.hop_stick_x) * 0.5f;
    rt = rt * 0.8f + 0.2f * (float)k->move.hop_stick_x;
    k->move.extra_f[7] = fclampf(rt, -1.0f, 1.0f);
}

static MK_HD bool move_calc_pre_drift(MkwKart *k) {
    if (!mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND) &&
        !mkw_bit_on(&k->st, MK_ST_HOP) &&
        !mkw_bit_on(&k->st, MK_ST_DRIFT_MANUAL)) {
        if (mkw_bit_on(&k->st, MK_ST_STICK_LEFT) || mkw_bit_on(&k->st, MK_ST_STICK_RIGHT)) {
            if (!mkw_bit_on(&k->st, MK_ST_DRIFT_INPUT)) {
                mkw_bit_clr(&k->st, MK_ST_SLIPDRIFT_CHARGE);
            } else if (!mkw_bit_on(&k->st, MK_ST_SLIPDRIFT_CHARGE)) {
                if (k->move.hop_stick_x == 0) {
                    if (mkw_bit_on(&k->st, MK_ST_STICK_RIGHT)) k->move.hop_stick_x = -1;
                    else if (mkw_bit_on(&k->st, MK_ST_STICK_LEFT)) k->move.hop_stick_x = 1;
                    mkw_bit_set(&k->st, MK_ST_SLIPDRIFT_CHARGE);
                    move_on_hop(k);
                }
            }
        }
    }

    if (mkw_bit_on(&k->st, MK_ST_HOP)) {
        if (k->move.hop_stick_x == 0) {
            if (mkw_bit_on(&k->st, MK_ST_STICK_RIGHT)) k->move.hop_stick_x = -1;
            else if (mkw_bit_on(&k->st, MK_ST_STICK_LEFT)) k->move.hop_stick_x = 1;
        }
        if (k->move.hop_frame < 3) k->move.hop_frame++;
    } else if (mkw_bit_on(&k->st, MK_ST_SLIPDRIFT_CHARGE)) {
        k->move.hop_frame = 0;
    }

    return mkw_bit_on(&k->st, MK_ST_HOP) || mkw_bit_on(&k->st, MK_ST_SLIPDRIFT_CHARGE);
}

static MK_HD void move_reset_drift_manual(MkwKart *k) {
    k->move.hop_stick_x = 0;
    k->move.hop_frame = 0;
    mkw_bit_clr(&k->st, MK_ST_HOP);
    mkw_bit_clr(&k->st, MK_ST_DRIFT_MANUAL);
    k->move.drift_state = DRIFT_NONE;
    k->move.smt_charge = 0;
    k->move.mt_charge = 0;
}

static MK_HD void move_hop(MkwKart *k) {
    mkw_bit_set(&k->st, MK_ST_HOP);
    mkw_bit_clr(&k->st, MK_ST_DRIFT_MANUAL);
    move_on_hop(k);

    k->move.hop_up = dyn_body_up(k);
    k->move.hop_dir = dyn_body_fwd(k);
    k->move.drift_state = DRIFT_NONE;
    k->move.smt_charge = 0;
    k->move.mt_charge = 0;
    k->move.hop_stick_x = 0;
    k->move.hop_frame = 0;
    k->move.hop_pos_y = 0.0f;
    k->move.hop_gravity = k->dyn.gravity;

    float hvy, sf, brf;
    move_get_drifting_params(k, &hvy, &sf, &brf);
    k->move.hop_vel_y = hvy;
    k->move.outside_drift_bonus = 0.0f;

    k->dyn.ext_vel.y = hvy;
    k->dyn.total_force.y = 0.0f;
}

static MK_HD void move_start_manual_drift(MkwKart *k) {
    if (k->param.stats.drift_type_veh != 2) {
        float drift_angle = 0.0f;
        if (mkw_bit_on(&k->st, MK_ST_HOP)) {
            MkwVec3 rot_z = dyn_body_fwd(k);
            float rej_len = 0.0f;
            MkwVec3 rot_rej = mkw_v3_norm(mkw_v3_rej(rot_z, k->move.hop_up), &rej_len);
            if (rej_len != 0.0f) {
                MkwVec3 hop_cross = mkw_v3_cross(k->move.hop_dir, rot_rej);
                drift_angle = mkw_atan2f(mkw_v3_len(hop_cross), mkw_v3_dot(k->move.hop_dir, rot_rej)) *
                              MKW_RAD2DEG;
            }
        }
        k->move.outside_drift_angle += drift_angle * (float)(-k->move.hop_stick_x);
        k->move.outside_drift_angle = fclampf(k->move.outside_drift_angle, -60.0f, 60.0f);
    }

    mkw_bit_clr(&k->st, MK_ST_HOP);
    mkw_bit_clr(&k->st, MK_ST_SLIPDRIFT_CHARGE);

    if (!mkw_bit_on(&k->st, MK_ST_DRIFT_INPUT)) return;
    if (move_get_applied_hop_stick_x(k) == 0) return;

    mkw_bit_set(&k->st, MK_ST_DRIFT_MANUAL);
    mkw_bit_set(&k->st, 95);
    mkw_bit_clr(&k->st, MK_ST_HOP);
    k->move.drift_state = DRIFT_CHARGING_MT;
    k->move.outside_drift_bonus =
        0.5f * (k->move.speed_ratio_capped * k->param.stats.drift_manual);
}

static MK_HD void move_release_mt(MkwKart *k) {
    if (k->move.drift_state < DRIFT_CHARGED_MT || mkw_bit_on(&k->st, MK_ST_BRAKE)) {
        k->move.drift_state = DRIFT_NONE;
        return;
    }

    uint16_t mt_len = (uint16_t)k->param.stats.mini_turbo;
    int is_smt = (!k->param.is_bike && k->move.drift_state == DRIFT_CHARGED_SMT);
    if (is_smt) {
        mt_len = (uint16_t)(mt_len * 3);
    }

    if (!mkw_bit_on(&k->st, MK_ST_BEFORE_RESPAWN) && !mkw_bit_on(&k->st, MK_ST_IN_ACTION)) {
        boost_activate(k, BOOST_TYPE_MT, (int16_t)mt_len);
        /* live Dolphin sets mtBoost + bit 52 on every MT release (bike MT included),
         * not only SMTs (lc_beam.txt T=833: Flame Runner MT -> smt_word 0x1f, state1 bit 52) */
        k->move.mt_boost_timer = (int16_t)mt_len;
        mkw_bit_set(&k->st, 52);
    }
    k->move.drift_state = DRIFT_NONE;
}

static MK_HD void move_calc_mt_charge(MkwKart *k) {
    float sx = k->st.stick_x;

    if (k->param.is_bike) {
        if (k->move.drift_state != DRIFT_CHARGING_MT) return;
        k->move.mt_charge += 2;
        if (-0.4f <= sx) {
            if (0.4f < sx && k->move.hop_stick_x == -1) k->move.mt_charge += 3;
        } else if (k->move.hop_stick_x != -1) {
            k->move.mt_charge += 3;
        }
        if (k->move.mt_charge > 270) {
            k->move.mt_charge = 270;
            k->move.drift_state = DRIFT_CHARGED_MT;
        }
        return;
    }

    if (k->move.drift_state == DRIFT_CHARGED_SMT) return;

    if (k->move.drift_state == DRIFT_CHARGING_MT) {
        k->move.mt_charge += 2;
        if (-0.4f <= sx) {
            if (0.4f < sx && k->move.hop_stick_x == -1) k->move.mt_charge += 3;
        } else if (k->move.hop_stick_x != -1) {
            k->move.mt_charge += 3;
        }
        if (k->move.mt_charge > 270) {
            k->move.mt_charge = 270;
            k->move.drift_state = DRIFT_CHARGING_SMT;
        }
    }

    if (k->move.drift_state != DRIFT_CHARGING_SMT) return;

    k->move.smt_charge += 2;
    if (-0.4f <= sx) {
        if (0.4f < sx && k->move.hop_stick_x == -1) k->move.smt_charge += 3;
    } else if (k->move.hop_stick_x != -1) {
        k->move.smt_charge += 3;
    }
    if (k->move.smt_charge > 300) {
        k->move.smt_charge = 300;
        k->move.drift_state = DRIFT_CHARGED_SMT;
    }
}

static MK_HD void move_control_outside_drift_angle(MkwKart *k) {
    if (k->st.airtime > 5) return;

    if (k->param.stats.drift_type_veh != 2) {
        float target = k->param.stats.drift_outside_target;
        float tightness = k->param.stats.drift_manual;
        if (k->move.hop_stick_x == -1) {
            if (k->move.outside_drift_angle > target) {
                k->move.outside_drift_angle = fmax2(k->move.outside_drift_angle - 2.0f, target);
            } else if (k->move.outside_drift_angle < target) {
                k->move.outside_drift_angle = fmin2(k->move.outside_drift_angle + 150.0f * tightness, target);
            }
        } else if (k->move.hop_stick_x == 1) {
            float neg_target = -target;
            if (neg_target > k->move.outside_drift_angle) {
                k->move.outside_drift_angle = fmin2(k->move.outside_drift_angle + 2.0f, neg_target);
            } else if (neg_target < k->move.outside_drift_angle) {
                k->move.outside_drift_angle = fmax2(k->move.outside_drift_angle - 150.0f * tightness, neg_target);
            }
        }
    }

    move_calc_mt_charge(k);
}

static MK_HD void move_calc_manual_drift(MkwKart *k) {
    bool is_hopping = move_calc_pre_drift(k);

    if (!mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER)) {
        MkwVec3 rot_z = dyn_body_fwd(k);
        if (!mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND) &&
            k->param.stats.drift_type_veh != 2 &&
            !mkw_bit_on(&k->st, 43) && /* JumpPadMushroomCollision */
            (mkw_bit_on(&k->st, MK_ST_DRIFT_MANUAL) || mkw_bit_on(&k->st, MK_ST_SLIPDRIFT_CHARGE)) &&
            mv_fl_on(k, MV_FL_LAUNCH_BOOST)) {
            MkwVec3 up = dyn_body_up(k);
            float rej_len = 0.0f;
            MkwVec3 drift_rej = mkw_v3_norm(mkw_v3_rej(k->move.outside_drift_last_dir, up), &rej_len);
            if (rej_len != 0.0f) {
                float mag = mkw_v3_len(mkw_v3_cross(drift_rej, rot_z));
                float angle = mkw_atan2f(mag, mkw_v3_dot(drift_rej, rot_z));
                float sign = ((rot_z.z * (rot_z.x - drift_rej.x)) -
                              (rot_z.x * (rot_z.z - drift_rej.z)) > 0.0f) ? -1.0f : 1.0f;
                k->move.outside_drift_angle += angle * MKW_RAD2DEG * sign;
            }
        }
        k->move.outside_drift_last_dir = rot_z;
    }

    if (((!mkw_bit_on(&k->st, MK_ST_HOP) || k->move.hop_frame < 3) &&
         !mkw_bit_on(&k->st, MK_ST_SLIPDRIFT_CHARGE)) ||
        mkw_bit_on(&k->st, MK_ST_IN_ACTION) ||
        !mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND)) {
        if (move_can_hop(k)) {
            move_hop(k);
            is_hopping = true;
        }
    } else {
        move_start_manual_drift(k);
        is_hopping = false;
    }

    mv_fl_clr(k, MV_FL_DRIFT_RESET);

    if (!mkw_bit_on(&k->st, MK_ST_DRIFT_MANUAL)) {
        if (!is_hopping && mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND)) {
            move_reset_drift_manual(k);
            float decr = k->param.stats.drift_outside_decr;
            if (k->move.outside_drift_angle > 0.0f) {
                k->move.outside_drift_angle = fmax2(0.0f, k->move.outside_drift_angle - decr);
            } else if (k->move.outside_drift_angle < 0.0f) {
                k->move.outside_drift_angle = fmin2(0.0f, k->move.outside_drift_angle + decr);
            }
        }
    } else {
        bool can_drift = k->move.speed > 0.55f * k->move.base_speed;
        if (!mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER) &&
            (!mkw_bit_on(&k->st, MK_ST_DRIFT_INPUT) ||
             !mkw_bit_on(&k->st, MK_ST_ACCELERATE) ||
             mkw_bit_on(&k->st, MK_ST_IN_ACTION) ||
             mkw_bit_on(&k->st, MK_ST_REJECT_ROAD_TRIGGER) ||
             mkw_bit_on(&k->st, MK_ST_WALL3_COLLISION) ||
             mkw_bit_on(&k->st, MK_ST_WALL_COLLISION) ||
             !can_drift)) {
            if (can_drift) move_release_mt(k);
            move_reset_drift_manual(k);
            mv_fl_set(k, MV_FL_DRIFT_RESET);
        } else {
            move_control_outside_drift_angle(k);
        }
    }
}

static MK_HD void move_try_start_wheelie(MkwKart *k) {
    bool dpad_up = (k->st.trick_input == 1);
    bool dpad_down = (k->st.trick_input == 2);

    if (!mkw_bit_on(&k->st, MK_ST_WHEELIE)) {
        if (dpad_up && mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND)) {
            if (mkw_bit_on(&k->st, MK_ST_DRIFT_MANUAL) ||
                mkw_bit_on(&k->st, MK_ST_WALL_COLLISION) ||
                mkw_bit_on(&k->st, MK_ST_WALL3_COLLISION) ||
                mkw_bit_on(&k->st, MK_ST_HOP) ||
                mkw_bit_on(&k->st, MK_ST_DRIFT_AUTO) ||
                mkw_bit_on(&k->st, MK_ST_IN_ACTION) ||
                k->move.wheelie_cooldown > 0) {
                return;
            }
            move_start_wheelie(k);
        }
    } else if (dpad_down && k->move.wheelie_cooldown <= 0) {
        move_cancel_wheelie(k);
        k->move.wheelie_cooldown = 20;
    }
}

static MK_HD void move_calc_wheelie(MkwKart *k) {
    if (!k->param.is_bike) return;

    BikeTurnParams bp = move_get_bike_turn_params(k);
    move_try_start_wheelie(k);
    if (k->move.wheelie_cooldown > 0) k->move.wheelie_cooldown--;

    if (mkw_bit_on(&k->st, MK_ST_WHEELIE)) {
        bool cancel_auto = false;
        if (!mkw_bit_on(&k->st, MK_ST_AUTO_DRIFT) || fabsf_hd(k->st.stick_x) <= 0.85f) {
            k->move.extra_i[3] = 0;
        } else if (++k->move.extra_i[3] > 15) {
            cancel_auto = true;
        }

        k->move.wheelie_frames++;
        if (bp.max_wheelie < k->move.wheelie_frames || cancel_auto ||
            (!move_can_wheelie(k) && 15 <= k->move.wheelie_frames)) {
            move_cancel_wheelie(k);
        } else {
            k->move.wheelie_rot += 0.01f;
            k->dyn.ang_vel0.x *= 0.9f;
        }
    } else if (0.0f < k->move.wheelie_rot) {
        k->move.extra_f[10] -= 0.001f;
        k->move.extra_f[10] = fmax2(-0.03f, k->move.extra_f[10]);
        k->move.wheelie_rot += k->move.extra_f[10];
    }

    k->move.wheelie_rot = fclampf(k->move.wheelie_rot, 0.0f, k->move.max_wheelie_rot);

    float vel1_y = k->move.vel1_dir.y;
    if (k->move.wheelie_rot > 0.0f) {
        if (vel1_y <= 0.5f || k->move.wheelie_frames < 15) {
            k->dyn.ang_vel2.x -= k->move.wheelie_rot * (1.0f - fabsf_hd(vel1_y));
        } else {
            move_cancel_wheelie(k);
        }
        mkw_bit_set(&k->st, MK_ST_WHEELIE_ROT);
    } else {
        mkw_bit_clr(&k->st, MK_ST_WHEELIE_ROT);
    }
}

static MK_HD void move_calc_disable_backwards_accel(MkwKart *k) {
    if (!mkw_bit_on(&k->st, MK_ST_DISABLE_BACKWARDS_ACCEL)) return;
    if (--k->move.extra_i[2] < 0 ||
        (!mv_fl_on(k, MV_FL_SSMT_LEEWAY) && !mkw_bit_on(&k->st, MK_ST_BRAKE))) {
        mkw_bit_clr(&k->st, MK_ST_DISABLE_BACKWARDS_ACCEL);
        k->move.extra_i[2] = 0;
    }
}

static MK_HD void move_calc_ssmt(MkwKart *k) {
    move_calc_disable_backwards_accel(k);

    if (mkw_bit_on(&k->st, MK_ST_CHARGING_SSMT)) {
        if (++k->move.ssmt_charge > 75) {
            k->move.ssmt_charge = 75;
            mv_fl_set(k, MV_FL_SSMT_CHARGED);
            k->move.ssmt_leeway = 0;
        }
        return;
    }

    k->move.ssmt_charge = 0;
    if (!mv_fl_on(k, MV_FL_SSMT_CHARGED)) return;

    if (mv_fl_on(k, MV_FL_SSMT_LEEWAY)) {
        if (--k->move.ssmt_leeway < 0) {
            k->move.ssmt_leeway = 0;
            mv_fl_clr(k, MV_FL_SSMT_CHARGED);
            mv_fl_clr(k, MV_FL_SSMT_LEEWAY);
            k->move.extra_i[2] = 20;
            mkw_bit_set(&k->st, MK_ST_DISABLE_BACKWARDS_ACCEL);
        } else if (!mkw_bit_on(&k->st, MK_ST_ACCELERATE) && !mkw_bit_on(&k->st, MK_ST_BRAKE)) {
            boost_activate(k, BOOST_TYPE_MT, 30);
            k->move.ssmt_leeway = 0;
            mv_fl_clr(k, MV_FL_SSMT_CHARGED);
            mv_fl_clr(k, MV_FL_SSMT_LEEWAY);
        }
    } else {
        if (mkw_bit_on(&k->st, MK_ST_ACCELERATE) && !mkw_bit_on(&k->st, MK_ST_BRAKE)) {
            boost_activate(k, BOOST_TYPE_MT, 30);
            k->move.ssmt_leeway = 0;
            mv_fl_clr(k, MV_FL_SSMT_CHARGED);
            mv_fl_clr(k, MV_FL_SSMT_LEEWAY);
        } else {
            k->move.ssmt_leeway = 1;
            mv_fl_set(k, MV_FL_SSMT_LEEWAY);
            mkw_bit_set(&k->st, MK_ST_DISABLE_BACKWARDS_ACCEL);
            k->move.extra_i[2] = 1;
        }
    }
}

static MK_HD void move_calc_boost(MkwKart *k) {
    if (boost_calc(k)) {
        mkw_bit_set(&k->st, MK_ST_ACCELERATE);
    } else {
        mkw_bit_clr(&k->st, MK_ST_BOOST);
    }

    if (mkw_bit_on(&k->st, MK_ST_RAMP_BOOST)) {
        mkw_bit_set(&k->st, MK_ST_ACCELERATE);
        if (--k->move.ramp_boost_timer < 1) {
            k->move.ramp_boost_timer = 0;
            mkw_bit_clr(&k->st, MK_ST_RAMP_BOOST);
        }
    }
    if (mkw_bit_on(&k->st, 52)) {
        if (--k->move.mt_boost_timer <= 0) {
            k->move.mt_boost_timer = 0;
            mkw_bit_clr(&k->st, 52);
        }
    }
}

static MK_HD void move_calc_mushroom_boost(MkwKart *k) {
    if (!mkw_bit_on(&k->st, MK_ST_MUSHROOM_BOOST)) return;
    if (--k->move.extra_i[4] <= 0) {
        k->move.extra_i[4] = 0;
        mkw_bit_clr(&k->st, MK_ST_MUSHROOM_BOOST);
    }
}

static MK_HD void move_calc_offroad_invincibility(MkwKart *k) {
    if (!mkw_bit_on(&k->st, MK_ST_BOOST_OFFROAD_INVINC)) return;
    if (--k->move.offroad_invinc <= 0) {
        k->move.offroad_invinc = 0;
        mkw_bit_clr(&k->st, MK_ST_BOOST_OFFROAD_INVINC);
    }
}

static MK_HD float move_calc_vehicle_accel(const MkwKart *k) {
    float ratio = k->move.speed / k->move.soft_speed_limit;
    if (ratio < 0.0f) return 1.0f;

    const float *as = NULL;
    const float *ts = NULL;
    int nt = 0;
    if (st_is_drifting(&k->st)) {
        as = k->param.stats.accel_drift_a;
        ts = k->param.stats.accel_drift_t;
        nt = 1;
    } else {
        as = k->param.stats.accel_std_a;
        ts = k->param.stats.accel_std_t;
        nt = 3;
    }

    float t_curr = 0.0f;
    for (int i = 0; i < nt; i++) {
        if (ratio < ts[i]) {
            return as[i] + ((as[i + 1] - as[i]) / (ts[i] - t_curr)) * (ratio - t_curr);
        }
        t_curr = ts[i];
    }
    return as[nt];
}

static MK_HD void move_calc_vehicle_speed(MkwKart *k) {
    if (k->race.stage >= 2) {
        float sf = k->move.speed_fix;
        if (mkw_bit_on(&k->st, MK_ST_IN_ACTION) ||
            ((mkw_bit_on(&k->st, MK_ST_WALL_COL_START) || k->st.wall_bonk_timer == 0 ||
              fabsf_hd(sf) >= 3.0f) &&
             !mkw_bit_on(&k->st, MK_ST_DRIFT_MANUAL))) {
            k->move.speed += sf;
        }
    }

    if (k->move.speed < -20.0f) k->move.speed += 0.5f;

    bool water = false;
    if (mkw_bit_on(&k->st, MK_ST_MOVING_WATER_VERTICAL) ||
        (mkw_bit_on(&k->st, MK_ST_MOVING_WATER_DECAY_SPEED) &&
         !mkw_bit_on(&k->st, MK_ST_MUSHROOM_BOOST) &&
         fabsf_hd(k->move.speed) > 5.0f)) {
        water = true;
        k->move.speed *= k->pull_path.road_speed_decay;
    }

    k->move.accel = 0.0f;
    k->move.extra_f[9] = 1.0f;

    if (mkw_bit_on(&k->st, MK_ST_IN_ACTION)) return;

    if ((mkw_bit_on(&k->st, MK_ST_SOFT_WALL_PUSH) &&
         mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND) &&
         !mkw_bit_on(&k->st, MK_ST_ANY_WHEEL_COL)) ||
        !mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND) ||
        mkw_bit_on(&k->st, MK_ST_DISABLE_ACCEL) ||
        mkw_bit_on(&k->st, MK_ST_CHARGING_SSMT)) {
        if (mkw_bit_on(&k->st, MK_ST_RAMP_BOOST) && k->st.airtime < 4) {
            k->move.accel = 7.0f;
        } else {
            if (mkw_bit_on(&k->st, MK_ST_JUMP_PAD) && !mkw_bit_on(&k->st, MK_ST_ACCELERATE)) {
                k->move.extra_f[9] = 0.99f;
            } else if (mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER) || k->st.airtime > 5) {
                k->move.extra_f[9] = 0.999f;
            }
            k->move.speed *= k->move.extra_f[9];
        }
    } else if (!mkw_bit_on(&k->st, MK_ST_BOOST)) {
        if (!mkw_bit_on(&k->st, MK_ST_JUMP_PAD) && !mkw_bit_on(&k->st, MK_ST_RAMP_BOOST)) {
            if (mkw_bit_on(&k->st, MK_ST_ACCELERATE)) {
                k->move.accel = mkw_bit_on(&k->st, MK_ST_HALFPIPE_RAMP)
                                ? 5.0f
                                : move_calc_vehicle_accel(k);
            } else {
                if (!mkw_bit_on(&k->st, MK_ST_BRAKE) ||
                    mkw_bit_on(&k->st, MK_ST_DISABLE_BACKWARDS_ACCEL) ||
                    mkw_bit_on(&k->st, MK_ST_SOFT_WALL_PUSH)) {
                    k->move.speed *= (k->move.speed > 0.0f) ? 0.98f : 0.95f;
                } else if (k->move.driving_dir == DRV_BRAKING) {
                    k->move.accel = -1.5f;
                } else if (k->move.driving_dir == DRV_WAIT_BWD) {
                    if (++k->move.backwards_allow > 15) {
                        k->move.driving_dir = DRV_BACKWARDS;
                    }
                } else if (k->move.driving_dir == DRV_BACKWARDS) {
                    k->move.accel = -2.0f;
                }
            }

            if (!mkw_bit_on(&k->st, MK_ST_BOOST) &&
                !mkw_bit_on(&k->st, MK_ST_DRIFT_MANUAL) &&
                !mkw_bit_on(&k->st, MK_ST_AUTO_DRIFT)) {
                float x = 1.0f - fabsf_hd(k->move.weighted_turn) * k->move.speed_ratio_capped;
                float ts = k->param.stats.turning_speed;
                k->move.speed *= ts + (1.0f - ts) * x;
            }
        } else {
            k->move.accel = water ? move_calc_vehicle_accel(k) : 7.0f;
        }
    } else {
        k->move.accel = water ? move_calc_vehicle_accel(k) : k->move.boost_accel;
    }
}

static MK_HD void move_calc_deceleration(MkwKart *k) {
    float vel = 0.0f;
    float init_vel = 1.0f - k->move.smoothed_up.y;
    if (fabsf_hd(k->move.speed) < 30.0f && k->move.smoothed_up.y > 0.0f && init_vel > 0.0f) {
        init_vel = fmin2(init_vel * 2.0f, 2.0f);
        vel += init_vel;
        vel *= fclampf(-phys_body_fwd(k).y, -0.5f, 0.5f);
    }
    k->move.speed += vel;
}

static inline MK_HD MkwVec3 move_q_rotate_inv(MkwQuat q, MkwVec3 v) {
    return mkw_q_rotate((MkwQuat){-q.x, -q.y, -q.z, q.w}, v);
}

static inline MK_HD void move_apply_wrench_scaled(MkwKart *k, MkwVec3 p, MkwVec3 f, float scale) {
    k->dyn.total_force = mkw_v3_add(k->dyn.total_force, f);
    MkwVec3 inv_force = move_q_rotate_inv(k->dyn.full_rot, f);
    MkwVec3 rel_pos = mkw_v3_sub(p, k->dyn.pos);
    MkwVec3 inv_pos = move_q_rotate_inv(k->dyn.full_rot, rel_pos);
    MkwVec3 torque = mkw_v3_scale(mkw_v3_cross(inv_pos, inv_force), scale);
    k->dyn.total_torque = mkw_v3_add(k->dyn.total_torque, torque);
}

static MK_HD float move_calc_wall_col_speed_factor(MkwKart *k, float *out_f1) {
    if (!mkw_bit_on(&k->st, MK_ST_WALL_COLLISION) && !mkw_bit_on(&k->st, MK_ST_WALL3_COLLISION)) {
        return 1.0f;
    }
    if (k->param.is_bike) move_cancel_wheelie(k);
    if (mkw_bit_on(&k->st, 44) || mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER)) return 1.0f;

    MkwVec3 wn = k->col.wall_nrm;
    if (wn.y > 0.0f) {
        wn.y = 0.0f;
        wn = mkw_v3_norm(wn, NULL);
    }
    float dot = mkw_v3_dot(k->move.last_dir, wn);
    if (dot < 0.0f) {
        *out_f1 = fmax2(0.0f, dot + 1.0f);
        float mult = mkw_bit_on(&k->st, MK_ST_WALL_COLLISION) ? 0.4f : 0.7f;
        return fmin2(1.0f, (*out_f1) * mult);
    }
    return 1.0f;
}

static MK_HD void move_calc_wall_col_start(MkwKart *k, float p2) {
    mv_fl_clr(k, MV_FL_WALL_BOUNCE);
    if (!mkw_bit_on(&k->st, MK_ST_WALL_COL_START)) return;

    k->move.outside_drift_angle = 0.0f;
    if (!mkw_bit_on(&k->st, MK_ST_IN_ACTION)) {
        MkwVec3 fwd = phys_body_fwd(k);
        k->move.dir = fwd;
        k->move.vel1_dir = fwd;
        k->move.landing_dir = fwd;
        k->move.extra_f[3] = fwd.x;
        k->move.extra_f[4] = fwd.y;
        k->move.extra_f[5] = fwd.z;
    }

    if (!mkw_bit_on(&k->st, 44) && !mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER) && p2 < 0.9f) {
        float speed_diff = k->move.last_speed - k->move.speed;
        uint16_t wattr = k->col.wall_kcl_attr;
        uint32_t wtype = (wattr == 0xFFFFu) ? 0xFFFFu : (wattr & 0x1Fu);
        uint32_t wvar = (wattr == 0xFFFFu) ? 0u : ((wattr >> 5) & 0x7u);

        if (speed_diff > 30.0f) {
            mv_fl_set(k, MV_FL_WALL_BOUNCE);
            MkwVec3 up = phys_body_up(k);
            MkwVec3 new_pos = mkw_v3_add(k->col.rel_pos, k->dyn.pos);
            float dot = -mkw_v3_dot(up, k->col.rel_pos) * 0.5f;
            MkwVec3 scaled_up = mkw_v3_scale(up, dot);
            new_pos = mkw_v3_sub(new_pos, scaled_up);

            speed_diff = fmin2(60.0f, speed_diff);
            MkwVec3 scaled_wn = mkw_v3_scale(k->col.wall_nrm, speed_diff);
            MkwVec3 proj = mkw_v3_proj(scaled_wn, k->move.vel1_dir);
            MkwVec3 rej = mkw_v3_sub(scaled_wn, proj);
            proj = mkw_v3_scale(proj, 0.3f);
            rej = mkw_v3_scale(rej, 0.9f);

            if (mkw_bit_on(&k->st, MK_ST_BOOST)) {
                proj = (MkwVec3){0.0f, 0.0f, 0.0f};
                rej = (MkwVec3){0.0f, 0.0f, 0.0f};
            }
            if (mkw_v3_dot(phys_body_fwd(k), k->col.wall_nrm) > 0.0f) {
                proj = (MkwVec3){0.0f, 0.0f, 0.0f};
            }
            rej = mkw_v3_scale(rej, 0.9f);

            MkwVec3 proj_rej_sum = mkw_v3_add(proj, rej);
            float bump_dev = 0.0f;
            if (!mv_fl_on(k, MV_FL_DRIFT_RESET) && mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND)) {
                bump_dev = k->param.stats.bump_dev_level;
            }
            move_apply_wrench_scaled(k, new_pos, proj_rej_sum, bump_dev);
        } else if (wtype == 30u && wvar == 2u) {
            k->dyn.total_force = mkw_v3_add(k->dyn.total_force, mkw_v3_scale(k->col.wall_nrm, 15.0f));
            k->col.extra_f[0] = 0.01f;
        }

        if (wtype == 30u && wvar == 0u) {
            k->dyn.total_force = mkw_v3_add(k->dyn.total_force, mkw_v3_scale(k->col.wall_nrm, 15.0f));
            k->col.extra_f[0] = 0.01f;
        }
    }
}

static MK_HD void move_calc_acceleration(MkwKart *k) {
    k->move.last_speed = k->move.speed;

    if (!mkw_bit_on(&k->st, MK_ST_IN_ACTION)) {
        k->dyn.kill_ext_vel = mkw_bit_on(&k->st, MK_ST_RESPAWN_KILL_Y) ? 1 : 0;
    }

    if (mkw_bit_on(&k->st, MK_ST_BURNOUT)) {
        k->move.speed = 0.0f;
    } else {
        if (k->move.accel < 0.0f) {
            if (k->move.speed < -20.0f) {
                k->move.accel = 0.0f;
            } else if (k->move.speed + k->move.accel <= -20.0f) {
                k->move.accel = -20.0f - k->move.speed;
            }
        }
        k->move.speed += k->move.accel;
    }

    if (mkw_bit_on(&k->st, MK_ST_BEFORE_RESPAWN)) {
        k->move.speed *= 0.95f;
    } else if (mkw_bit_on(&k->st, MK_ST_CHARGING_SSMT)) {
        k->move.speed *= 0.8f;
    } else if (k->move.driving_dir == DRV_BRAKING && k->move.speed < 0.0f) {
        k->move.speed = 0.0f;
        k->move.driving_dir = DRV_WAIT_BWD;
        k->move.backwards_allow = 0;
    }

    float speed_limit = mkw_bit_on(&k->st, MK_ST_JUMP_PAD) ? k->move.extra_f[13] : k->move.base_speed;
    float boost_mult = k->move.boost_multiplier;
    float boost_lim = k->move.boost_speed_limit;
    k->move.extra_f[14] = boost_mult;

    float scale_mult = 1.0f;
    float wheelie_bonus = boost_mult + move_wheelie_soft_limit_bonus(k);
    speed_limit *= mkw_bit_on(&k->st, 84) ? 1.0f : (scale_mult * (wheelie_bonus * k->move.kcl_speed_factor));

    float boost_spd = boost_lim * k->move.kcl_speed_factor;
    if (!mkw_bit_on(&k->st, MK_ST_JUMP_PAD) && boost_spd > 0.0f && boost_spd > speed_limit) {
        speed_limit = boost_spd;
    }
    k->move.extra_f[15] = boost_lim * k->move.kcl_speed_factor;

    if (mkw_bit_on(&k->st, MK_ST_RAMP_BOOST)) {
        speed_limit = fmax2(speed_limit, 100.0f);
    }

    k->move.last_dir = mkw_v3_scale(k->move.dir, (k->move.speed > 0.0f) ? 1.0f : -1.0f);

    float local_c8 = 1.0f;
    speed_limit *= move_calc_wall_col_speed_factor(k, &local_c8);

    if (k->move.soft_speed_limit <= speed_limit) {
        k->move.soft_speed_limit = speed_limit;
    } else if (!mkw_bit_on(&k->st, MK_ST_WALL_COLLISION) && !mkw_bit_on(&k->st, MK_ST_WALL3_COLLISION)) {
        k->move.soft_speed_limit = fmax2(k->move.soft_speed_limit - 3.0f, speed_limit);
    } else {
        k->move.soft_speed_limit = speed_limit;
    }

    k->move.soft_speed_limit = fmin2(k->move.hard_speed_limit, k->move.soft_speed_limit);
    k->move.speed = fclampf(k->move.speed, -k->move.soft_speed_limit, k->move.soft_speed_limit);

    if (mkw_bit_on(&k->st, MK_ST_JUMP_PAD)) {
        k->move.speed = fmax2(k->move.speed, k->move.extra_f[12]);
    }

    move_calc_wall_col_start(k, local_c8);

    k->move.speed_ratio = fabsf_hd(k->move.speed / k->move.base_speed);
    k->move.speed_ratio_capped = fmin2(1.0f, k->move.speed_ratio);

    MkwVec3 cross_vec = mkw_v3_cross(k->move.smoothed_up, k->move.dir);
    if (k->move.speed < 0.0f) cross_vec = mkw_v3_scale(cross_vec, -1.0f);

    float rot_scalar = 0.5f;
    if (k->col.surface_flags & 0x10u) rot_scalar = 4.0f;
    else if (!mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND)) rot_scalar = 0.2f;

    k->move.vel1_dir = v3_rot_axis(k->move.vel1_dir, cross_vec, MKW_DEG2RAD * rot_scalar);

    if (!mkw_bit_on(&k->st, MK_ST_IN_ACTION) &&
        !mkw_bit_on(&k->st, MK_ST_DISABLE_BACKWARDS_ACCEL) &&
        !mkw_bit_on(&k->st, MK_ST_ACCELERATE) &&
        mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND) &&
        k->race.stage >= 2) {
        move_calc_deceleration(k);
    }

    MkwVec3 next_spd = mkw_v3_scale(k->move.vel1_dir, k->move.speed);
    float max_y = mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER) ? 65.0f : 90.0f;
    next_spd.y = fmin2(next_spd.y, max_y);
    k->dyn.int_vel = mkw_v3_add(k->dyn.int_vel, next_spd);

    if (mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND) &&
        !mkw_bit_on(&k->st, MK_ST_DRIFT_MANUAL) &&
        !mkw_bit_on(&k->st, MK_ST_HOP)) {
        if (mkw_bit_on(&k->st, MK_ST_BRAKE)) {
            if (k->move.driving_dir == DRV_FORWARDS) {
                k->move.driving_dir = (k->move.speed > 5.0f) ? DRV_BRAKING : DRV_BACKWARDS;
            }
        } else if (k->move.speed >= 0.0f) {
            k->move.driving_dir = DRV_FORWARDS;
        }
    } else {
        k->move.driving_dir = DRV_FORWARDS;
    }
}

static MK_HD void move_calc_standstill_boost_rot(MkwKart *k) {
    float next = 0.0f;
    float scalar = 1.0f;

    if (mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND)) {
        if (k->race.stage == 1) {
            next = 0.015f * -k->st.start_boost_charge;
        } else if (!mkw_bit_on(&k->st, MK_ST_CHARGING_SSMT)) {
            if (!mkw_bit_on(&k->st, MK_ST_JUMP_PAD) &&
                !mkw_bit_on(&k->st, MK_ST_RAMP_BOOST) &&
                !mkw_bit_on(&k->st, MK_ST_SOFT_WALL_UNLOCK_ROT)) {
                float diff = fclampf(k->move.last_speed - k->move.speed, -3.0f, 3.0f);
                if (mkw_bit_on(&k->st, MK_ST_MUSHROOM_BOOST)) {
                    next = (diff * 0.15f) * 0.25f;
                    if (mkw_bit_on(&k->st, MK_ST_WHEELIE)) next *= 0.5f;
                } else {
                    next = (diff * 0.15f) * 0.08f;
                }
                float hvy, sf, brf;
                move_get_drifting_params(k, &hvy, &sf, &brf);
                scalar = brf;
            }
        } else {
            next = 0.015f * (-(float)k->move.ssmt_charge / 75.0f);
        }
    }

    if (mv_fl_on(k, MV_FL_WALL_BOUNCE)) {
        k->move.stand_still_boost_rot = k->param.is_bike ? next * 3.0f : next * 10.0f;
    } else {
        k->move.stand_still_boost_rot += scalar * (next - k->move.stand_still_boost_rot);
    }
}

static MK_HD void move_calc_dive(MkwKart *k) {
    k->move.dive_rot *= 0.96f;

    if (mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND) ||
        mkw_bit_on(&k->st, MK_ST_CANNON_START) ||
        mkw_bit_on(&k->st, MK_ST_IN_CANNON) ||
        mkw_bit_on(&k->st, MK_ST_IN_ACTION) ||
        mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER)) {
        return;
    }

    float sy = (k->race.stage < 2) ? 0.0f : k->st.stick_y;
    if (mkw_bit_on(&k->st, MK_ST_IN_A_TRICK) && k->move.trick_type == TRICK_BIKE_SIDE) {
        sy = fmin2(1.0f, sy + 0.4f);
    }

    uint32_t airtime = k->st.airtime;
    if (airtime > 50) {
        if (fabsf_hd(sy) < 0.1f) {
            k->move.dive_rot += 0.05f * (-0.025f - k->move.dive_rot);
        }
    } else {
        sy *= ((float)airtime / 50.0f);
    }

    k->move.dive_rot = fclampf(k->move.dive_rot + sy * 0.005f, -0.8f, 0.8f);
    k->dyn.ang_vel2.x += k->move.dive_rot;

    if (airtime < 50) return;

    MkwVec3 top_r = dyn_body_up(k);
    MkwVec3 fwd_r = dyn_body_fwd(k);
    float angle = fabsf_hd(mkw_atan2f(mkw_v3_len(mkw_v3_cross(k->move.up, top_r)),
                                      mkw_v3_dot(k->move.up, top_r)));
    float fv1 = angle * MKW_RAD2DEG - 20.0f;
    if (fv1 <= 0.0f) return;

    float mult = fmin2(1.0f, fv1 / 20.0f);
    if (fwd_r.y > 0.0f) k->dyn.gravity *= (1.0f - 0.2f * mult);
    else k->dyn.gravity *= (0.2f * mult + 1.0f);
}

static MK_HD void move_calc_vehicle_rotation_kart(MkwKart *k, float turn) {
    float tilt_mag = 0.0f;

    if (!mkw_bit_on(&k->st, MK_ST_IN_ACTION) &&
        !mkw_bit_on(&k->st, MK_ST_SOFT_WALL_UNLOCK_ROT) &&
        mkw_bit_on(&k->st, MK_ST_ANY_WHEEL_COL)) {
        MkwVec3 front = v3_perp_in_plane(k->phys.z_axis, k->move.up, true);
        MkwVec3 front_spd = v3_perp_in_plane(mkw_v3_rej(k->dyn.vel, front), k->move.up, false);
        if (mkw_v3_sqlen(front_spd) > FLT_EPSILON) {
            tilt_mag = mkw_v3_len(front_spd);
            if (front.z * front_spd.x - front.x * front_spd.z > 0.0f) {
                tilt_mag = -tilt_mag;
            }
            tilt_mag = fclampf(tilt_mag, -1.0f, 1.0f);
        }
    } else if (!mkw_bit_on(&k->st, MK_ST_HOP) || k->move.hop_pos_y <= 0.0f) {
        k->dyn.ang_vel0.z *= 0.98f;
    }

    float lean = tilt_mag * k->param.stats.tilt * fabsf_hd(k->move.weighted_turn);
    move_calc_standstill_boost_rot(k);

    k->dyn.ang_vel0.x += k->move.stand_still_boost_rot;
    k->dyn.ang_vel0.z += lean;
    k->dyn.ang_vel2.y += turn;
    move_calc_dive(k);
}

static MK_HD void move_calc_vehicle_rotation_bike(MkwKart *k, float turn) {
    BikeTurnParams bp = move_get_bike_turn_params(k);
    float inc = bp.inc_race;
    float cap = bp.cap_race;

    if (mkw_bit_on(&k->st, MK_ST_CHARGING_SSMT)) {
        inc = bp.inc_ssmt;
        cap = bp.cap_ssmt;
    } else if (k->race.stage < 2 || fabsf_hd(k->move.speed) < 5.0f) {
        inc = bp.inc_cd;
        cap = bp.cap_cd;
    }

    k->move.lean_rot_cap += 0.3f * (cap - k->move.lean_rot_cap);
    k->move.lean_rot_inc += 0.3f * (inc - k->move.lean_rot_inc);

    float sx = k->st.stick_x;
    float ext_vel_x = 0.0f;
    float lmin = -k->move.lean_rot_cap;
    float lmax = k->move.lean_rot_cap;

    if (mkw_bit_on(&k->st, MK_ST_BEFORE_RESPAWN) ||
        mkw_bit_on(&k->st, MK_ST_IN_ACTION) ||
        mkw_bit_on(&k->st, MK_ST_WHEELIE) ||
        mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER) ||
        mkw_bit_on(&k->st, MK_ST_REJECT_ROAD_TRIGGER) ||
        mkw_bit_on(&k->st, MK_ST_AIRTIME_OVER_20) ||
        mkw_bit_on(&k->st, MK_ST_SOFT_WALL_UNLOCK_ROT) ||
        mkw_bit_on(&k->st, MK_ST_SOFT_WALL_PUSH) ||
        mkw_bit_on(&k->st, MK_ST_HWG) ||
        mkw_bit_on(&k->st, MK_ST_CANNON_START) ||
        mkw_bit_on(&k->st, MK_ST_IN_CANNON)) {
        k->move.lean_rot *= bp.decay;
    } else if (!st_is_drifting(&k->st)) {
        if (sx <= 0.2f) {
            if (sx >= -0.2f) {
                k->move.lean_rot *= bp.decay;
            } else {
                k->move.lean_rot -= k->move.lean_rot_inc;
                ext_vel_x = bp.shallow;
            }
        } else {
            k->move.lean_rot += k->move.lean_rot_inc;
            ext_vel_x = -bp.shallow;
        }
    } else {
        lmax = bp.max_drift;
        lmin = bp.min_drift;
        if (k->move.hop_stick_x == 1) {
            lmin = -bp.max_drift;
            lmax = -bp.min_drift;
        }
        if (k->move.hop_stick_x == -1) {
            if (sx == 0.0f) k->move.lean_rot += (0.5f - k->move.lean_rot) * 0.05f;
            else {
                k->move.lean_rot += bp.drift_sx * sx;
                ext_vel_x = -bp.shallow * sx;
            }
        } else {
            if (sx == 0.0f) k->move.lean_rot += (-0.5f - k->move.lean_rot) * 0.05f;
            else {
                k->move.lean_rot += bp.drift_sx * sx;
                ext_vel_x = -bp.shallow * sx;
            }
        }
    }

    bool capped = false;
    if (lmin <= k->move.lean_rot) {
        if (lmax < k->move.lean_rot) {
            k->move.lean_rot = lmax;
            capped = true;
        }
    } else {
        k->move.lean_rot = lmin;
        capped = true;
    }

    if (!capped) {
        k->dyn.ext_vel = mkw_v3_add(k->dyn.ext_vel, mkw_v3_scale(k->phys.x_axis, ext_vel_x));
    }

    float lr_scalar = st_is_drifting(&k->st) ? 0.065f : 0.05f;
    move_calc_standstill_boost_rot(k);

    k->dyn.ang_vel2.x += k->move.stand_still_boost_rot;
    k->dyn.ang_vel2.y += turn * move_wheelie_rot_factor(k);
    k->dyn.ang_vel2.z += k->move.lean_rot * lr_scalar;

    move_calc_dive(k);

    MkwVec3 top = k->move.up;
    if (!mkw_bit_on(&k->st, MK_ST_REJECT_ROAD) &&
        !mkw_bit_on(&k->st, MK_ST_HALFPIPE_RAMP) &&
        !mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER)) {
        float sc = (k->move.speed >= 0.0f) ? fmin2(1.0f, k->move.speed_ratio_capped * 2.0f) : 0.0f;
        top = mkw_v3_add(mkw_v3_scale(k->move.up, sc),
                         (MkwVec3){0.0f, 1.0f - sc, 0.0f});
        if (mkw_v3_sqlen(top) > FLT_EPSILON) top = mkw_v3_norm(top, NULL);
    }
    k->dyn.top = top;
}

static MK_HD void move_calc_rotation(MkwKart *k) {
    bool drifting = st_is_drifting(&k->st) && !mkw_bit_on(&k->st, 43);
    bool auto_drift = mkw_bit_on(&k->st, MK_ST_AUTO_DRIFT);
    float turn;

    if (drifting) {
        turn = auto_drift ? k->param.stats.drift_auto : k->param.stats.drift_manual;
    } else {
        turn = auto_drift ? k->param.stats.handling_auto : k->param.stats.handling_manual;
    }

    if (drifting && k->param.stats.drift_type_veh != 2) {
        k->move.outside_drift_bonus *= 0.99f;
        turn += k->move.outside_drift_bonus;
    }

    bool forwards = !(mkw_bit_on(&k->st, MK_ST_BRAKE) && k->move.speed <= 0.0f);
    turn *= k->move.extra_f[7];

    if (mkw_bit_on(&k->st, MK_ST_CHARGING_SSMT)) {
        turn = k->move.extra_f[7] * 0.04f;
    } else {
        if (mkw_bit_on(&k->st, MK_ST_HOP) && k->move.hop_pos_y > 0.0f) {
            turn *= 1.4f;
        }
        if (!drifting) {
            bool no_turn = false;
            if (!mkw_bit_on(&k->st, MK_ST_WALL_COLLISION) &&
                !mkw_bit_on(&k->st, MK_ST_WALL3_COLLISION) &&
                fabsf_hd(k->move.speed) < 1.0f) {
                if (!(mkw_bit_on(&k->st, MK_ST_HOP) && k->move.hop_pos_y > 0.0f)) {
                    turn = 0.0f;
                    no_turn = true;
                }
            }
            if (forwards && !no_turn) {
                if (k->move.speed >= 20.0f) {
                    turn *= 0.5f;
                    if (k->move.speed < 70.0f) {
                        turn += (1.0f - (k->move.speed - 20.0f) / 50.0f) * turn;
                    }
                } else {
                    turn = (turn * 0.4f) + (k->move.speed / 20.0f) * (turn * 0.6f);
                }
            }
        }
        if (!forwards) turn = -turn;

        if (mkw_bit_on(&k->st, MK_ST_ZIPPER_BOOST) && !mkw_bit_on(&k->st, MK_ST_DRIFT_MANUAL)) {
            turn *= 2.0f;
        }

        float sx = fabsf_hd(k->st.stick_x);
        if (auto_drift && sx > 0.3f) {
            float stick_sc = (sx - 0.3f) / 0.7f;
            float mult = drifting ? 0.2f : 0.5f;
            turn += stick_sc * (turn * mult * k->move.speed_ratio_capped);
        }
    }

    if (!mkw_bit_on(&k->st, MK_ST_IN_ACTION) && !mkw_bit_on(&k->st, MK_ST_ZIPPER_TRICK)) {
        if (!mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND)) {
            if (mkw_bit_on(&k->st, MK_ST_RAMP_BOOST) && mv_fl_on(k, MV_FL_BOOST_RAMP_EN)) {
                turn = 0.0f;
            } else if (!mkw_bit_on(&k->st, 43)) { /* JumpPadMushroomCollision */
                uint32_t at = k->st.airtime;
                if (at >= 70) turn = 0.0f;
                else if (at >= 30) turn = fmax2(0.0f, turn * (1.0f - (float)(at - 30) * 0.025f));
            }
        }
        MkwVec3 fwd = dyn_body_fwd(k);
        float ang = fabsf_hd(mkw_atan2f(mkw_v3_len(mkw_v3_cross(fwd, k->move.dir)),
                                        mkw_v3_dot(fwd, k->move.dir))) * MKW_RAD2DEG;
        if (ang > 60.0f) {
            turn *= fmax2(0.0f, 1.0f - (ang - 60.0f) / 40.0f);
        }
    }

    if (k->param.is_bike) move_calc_vehicle_rotation_bike(k, turn);
    else move_calc_vehicle_rotation_kart(k, turn);
}

static MK_HD void move_calc_hop_physics(MkwKart *k) {
    k->move.hop_vel_y = k->move.hop_vel_y * 0.998f + k->move.hop_gravity;
    k->move.hop_pos_y += k->move.hop_vel_y;
    if (k->move.hop_pos_y < 0.0f) {
        k->move.hop_pos_y = 0.0f;
        k->move.hop_vel_y = 0.0f;
    }
}

static MK_HD void move_get_cannon_pos_rot(const MkwKart *k, const MkwCourse *c,
                                          MkwVec3 *out_pos, MkwVec3 *out_dir) {
    int idx = k->move.extra_i[10];
    if (idx < 0 || (uint32_t)idx >= c->num_cnpts) idx = 0;
    const MkwCnpt *cnpt = &c->cnpts[idx];
    float rx = cnpt->rot_deg.x * MKW_DEG2RAD;
    float ry = cnpt->rot_deg.y * MKW_DEG2RAD;
    float rz = cnpt->rot_deg.z * MKW_DEG2RAD;
    float sx = mkw_sinf(rx), sy = mkw_sinf(ry), sz = mkw_sinf(rz);
    float cx = mkw_cosf(rx), cy = mkw_cosf(ry), cz = mkw_cosf(rz);
    MkwVec3 fwd = {
        (cx * cz) * sy + sx * sz,
        (cx * sz) * sy - sx * cz,
        cx * cy
    };
    MkwVec3 dist = mkw_v3_sub(k->dyn.pos, cnpt->pos);
    dist.y = 0.0f;
    MkwVec3 right = mkw_v3_cross((MkwVec3){0.0f, 1.0f, 0.0f}, fwd);
    *out_pos = mkw_v3_add(cnpt->pos, mkw_v3_scale(right, mkw_v3_dot(right, dist)));
    *out_dir = fwd;
}

static MK_HD void move_exit_cannon(MkwKart *k) {
    if (!mkw_bit_on(&k->st, MK_ST_IN_CANNON)) return;
    mkw_bit_clr(&k->st, MK_ST_IN_CANNON);
    mkw_bit_clr(&k->st, MK_ST_SKIP_WHEEL_CALC);
    mkw_bit_set(&k->st, 102); /* AfterCannon */
    MkwVec3 ofs = {k->race.extra_f[5], k->race.extra_f[6], k->race.extra_f[7]};
    k->dyn.int_vel = mkw_v3_scale(ofs, k->move.speed);
}

static MK_HD void move_enter_cannon(MkwKart *k, const MkwCourse *c) {
    if (!c || c->num_cnpts == 0) {
        mkw_bit_clr(&k->st, MK_ST_CANNON_START);
        return;
    }
    int best_idx = (int)k->st.cannon_point_id;
    if (best_idx < 0 || (uint32_t)best_idx >= c->num_cnpts) {
        best_idx = 0;
        for (uint32_t i = 0; i < c->num_cnpts; i++) {
            if (c->cnpts[i].id == k->st.cannon_point_id) { best_idx = (int)i; break; }
        }
    }
    k->move.extra_i[10] = best_idx;

    k->phys.special_rot = mkw_q_ident();
    k->phys.decaying_extra_rot = mkw_q_ident();
    k->move.cannon_entry_pos = (MkwVec3){0.0f, 0.0f, 0.0f};
    k->move.cannon_entry_ofs_len = 1.0f;
    boost_init(k);
    hp_reset(k);
    mkw_bit_clr(&k->st, MK_ST_BOOST);
    k->move.extra_f[12] = 0.0f;
    mkw_bit_clr(&k->st, MK_ST_JUMP_PAD);
    k->move.ramp_boost_timer = 0;
    mkw_bit_clr(&k->st, MK_ST_RAMP_BOOST);
    k->move.ssmt_charge = 0;
    k->move.ssmt_leeway = 0;
    mkw_bit_clr(&k->st, MK_ST_CHARGING_SSMT);
    mv_fl_clr(k, MV_FL_SSMT_CHARGED);
    mv_fl_clr(k, MV_FL_SSMT_LEEWAY);
    k->move.offroad_invinc = 0;
    mkw_bit_clr(&k->st, MK_ST_BOOST_OFFROAD_INVINC);
    k->st.extra_i[1] = 0;
    k->st.jump_pad_type = -1;
    k->col.surface_flags = 0;
    mkw_bit_clr(&k->st, MK_ST_ZIPPER_BOOST);
    hp_set_zb_timer(k, 0);
    if (mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER)) {
        mkw_bit_set(&k->st, MK_ST_ACTION_MID_ZIPPER);
    }
    hp_end(k, false);

    k->dyn.ext_vel = (MkwVec3){0.0f, 0.0f, 0.0f};
    k->dyn.int_vel = (MkwVec3){0.0f, 0.0f, 0.0f};
    k->dyn.ang_vel0 = (MkwVec3){0.0f, 0.0f, 0.0f};
    k->dyn.ang_vel1 = (MkwVec3){0.0f, 0.0f, 0.0f};
    k->dyn.ang_vel2 = (MkwVec3){0.0f, 0.0f, 0.0f};
    k->dyn.total_force = (MkwVec3){0.0f, 0.0f, 0.0f};
    k->dyn.total_torque = (MkwVec3){0.0f, 0.0f, 0.0f};

    move_reset_drift_manual(k);
    mkw_bit_clr(&k->st, MK_ST_DRIFT_AUTO);
    mkw_bit_clr(&k->st, MK_ST_SLIPDRIFT_CHARGE);
    if (k->param.is_bike) move_cancel_wheelie(k);

    k->move.extra_f[9] = 1.0f; /* m_speedDragMultiplier */
    k->move.outside_drift_angle = 0.0f;
    k->move.extra_f[6] = 0.0f; /* m_landingAngle */
    k->move.extra_f[8] = 0.0f; /* m_autoDriftAngle */
    k->move.extra_f[0] = 0.0f; /* m_dirDiff */
    k->move.extra_f[1] = 0.0f;
    k->move.extra_f[2] = 0.0f;
    k->move.extra_f[7] = 0.0f; /* m_realTurn */
    k->move.extra_f[10] = 0.0f; /* m_weightedTurn */
    k->move.outside_drift_bonus = 0.0f;
    k->move.kcl_speed_factor = 1.0f;
    k->move.kcl_rot_factor = 1.0f;
    k->move.kcl_wheel_speed_factor = 1.0f;
    k->move.kcl_wheel_rot_factor = 1.0f;
    k->move.last_speed = 0.0f;
    k->move.hop_pos_y = 0.0f;
    k->move.lean_rot = 0.0f;
    k->move.lean_rot_cap = 0.0f;
    k->move.lean_rot_inc = 0.0f;
    k->move.wheelie_rot = 0.0f;
    k->move.max_wheelie_rot = 0.0f;
    k->move.wheelie_frames = 0;
    k->move.wheelie_cooldown = 0;
    k->move.extra_i[3] = 0;
    k->move.dive_rot = 0.0f;
    k->move.stand_still_boost_rot = 0.0f;
    k->move.hop_stick_x = 0;
    k->move.hop_frame = 0;
    k->move.extra_i[5] = 0;

    if (mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND)) {
        mkw_bit_set(&k->st, MK_ST_AIR_START);
    }
    mkw_bit_clr(&k->st, MK_ST_TOUCHING_GROUND);
    mkw_bit_clr(&k->st, MK_ST_ANY_WHEEL_COL);
    mkw_bit_clr(&k->st, MK_ST_ALL_WHEELS_COL);
    mkw_bit_clr(&k->st, MK_ST_VEHICLE_BODY_FLOOR_COL);
    mkw_bit_clr(&k->st, MK_ST_GROUND_START);
    k->st.airtime++;

    mkw_bit_clr(&k->st, MK_ST_HOP);
    mkw_bit_clr(&k->st, MK_ST_CANNON_START);
    mkw_bit_set(&k->st, MK_ST_IN_CANNON);
    mkw_bit_set(&k->st, MK_ST_SKIP_WHEEL_CALC);

    MkwVec3 cpos, cdir;
    move_get_cannon_pos_rot(k, c, &cpos, &cdir);
    MkwVec3 ofs = mkw_v3_sub(cpos, k->dyn.pos);
    float ofs_len = 0.0f;
    ofs = mkw_v3_norm(ofs, &ofs_len);
    ofs = mkw_v3_norm(ofs, NULL);

    k->race.extra_f[2] = k->dyn.pos.x;           /* m_cannonEntryPos */
    k->race.extra_f[3] = k->dyn.pos.y;
    k->race.extra_f[4] = k->dyn.pos.z;
    k->race.extra_f[5] = ofs.x;                  /* m_cannonEntryOfs */
    k->race.extra_f[6] = ofs.y;
    k->race.extra_f[7] = ofs.z;
    k->st.extra_f[7] = ofs_len;                  /* m_cannonEntryOfsLength */
    k->move.dir = ofs;
    k->move.vel1_dir = ofs;
    MkwVec3 orth = v3_perp_in_plane((MkwVec3){0.0f, 1.0f, 0.0f}, ofs, true);
    k->phys.extra_f[2] = orth.x;                 /* m_cannonOrthog */
    k->phys.extra_f[3] = orth.y;
    k->phys.extra_f[4] = orth.z;
    k->phys.extra_f[5] = 0.0f;                   /* m_cannonProgress */
    k->phys.extra_f[6] = 0.0f;
    k->phys.extra_f[7] = 0.0f;
}

static MK_HD void move_calc_cannon(MkwKart *k, const MkwCourse *c) {
    static const float CP[3][4] = {
        {500.0f,    0.0f, 6000.0f, -1.0f},
        {500.0f, 5000.0f, 6000.0f, -1.0f},
        {120.0f, 2000.0f, 1000.0f, 45.0f},
    };
    MkwVec3 cpos, cdir;
    move_get_cannon_pos_rot(k, c, &cpos, &cdir);
    MkwVec3 entry_pos = {k->race.extra_f[2], k->race.extra_f[3], k->race.extra_f[4]};
    MkwVec3 entry_ofs = {k->race.extra_f[5], k->race.extra_f[6], k->race.extra_f[7]};
    MkwVec3 orthog    = {k->phys.extra_f[2], k->phys.extra_f[3], k->phys.extra_f[4]};
    MkwVec3 progress  = {k->phys.extra_f[5], k->phys.extra_f[6], k->phys.extra_f[7]};

    MkwVec3 fwd_xz = mkw_v3_sub(mkw_v3_sub(cpos, entry_pos), progress);
    float fwd_len = 0.0f;
    MkwVec3 fwd = mkw_v3_norm(fwd_xz, &fwd_len);
    fwd_xz.y = 0.0f;
    fwd_xz = mkw_v3_norm(fwd_xz, NULL);
    MkwVec3 l94 = entry_ofs;
    l94.y = 0.0f;
    l94 = mkw_v3_norm(l94, NULL);

    k->move.speed_ratio_capped = 1.0f;
    k->move.speed_ratio = 1.5f;

    MkwVec3 ey = {0.0f, 1.0f, 0.0f};
    MkwVec3 bx = mkw_v3_norm(mkw_v3_cross(ey, fwd), NULL);
    MkwVec3 up = mkw_v3_norm(mkw_v3_cross(fwd, bx), NULL);
    k->move.smoothed_up = up;
    k->move.up = up;

    if (fwd_len < 30.0f || mkw_v3_dot(l94, fwd_xz) <= 0.0f) {
        move_exit_cannon(k);
        return;
    }

    k->move.extra_f[3] = fwd.x;
    k->move.extra_f[4] = fwd.y;
    k->move.extra_f[5] = fwd.z;
    k->move.speed = k->move.base_speed;

    int idx = k->move.extra_i[10];
    if (idx < 0 || (uint32_t)idx >= c->num_cnpts) idx = 0;
    int pidx = c->cnpts[idx].param_idx;
    if (pidx < 0) pidx = 0;
    if (pidx > 2) pidx = 2;

    float c_spd = CP[pidx][0];
    float c_hgt = CP[pidx][1];
    float c_dec = CP[pidx][2];
    float c_end = CP[pidx][3];

    float new_spd = c_spd;
    if (fwd_len < c_dec) {
        float factor = fmax2(0.0f, fwd_len / c_dec);
        new_spd = (c_end <= 0.0f) ? k->move.base_speed : c_end;
        new_spd += factor * (c_spd - new_spd);
        if (c_end > 0.0f) k->move.speed = fmin2(new_spd, k->move.speed);
    }

    progress = mkw_v3_add(progress, mkw_v3_scale(entry_ofs, new_spd));
    k->phys.extra_f[5] = progress.x;
    k->phys.extra_f[6] = progress.y;
    k->phys.extra_f[7] = progress.z;

    MkwVec3 new_pos = {0.0f, 0.0f, 0.0f};
    if (c_hgt > 0.0f && k->st.extra_f[7] > FLT_EPSILON) {
        float f9 = sin_fidx((1.0f - (fwd_len / k->st.extra_f[7])) * 180.0f * MKW_DEG2FIDX);
        new_pos = mkw_v3_scale(orthog, f9 * c_hgt);
    }

    k->dyn.pos = mkw_v3_add(mkw_v3_add(entry_pos, progress), new_pos);
    k->move.dir = entry_ofs;
    k->move.vel1_dir = entry_ofs;

    /* calcRotCannon */
    MkwVec3 l48 = mkw_v3_norm(fwd, NULL);
    MkwVec3 l54 = phys_body_fwd(k);
    MkwVec3 l60 = mkw_v3_add(l54, mkw_v3_scale(mkw_v3_sub(l48, l54), 0.3f));
    l54 = mkw_v3_norm(l54, NULL);
    l60 = mkw_v3_norm(l60, NULL);
    MkwQuat l80 = q_from_vecs_hd(l54, l60);
    l80 = mkw_q_norm(mkw_q_mul(l80, k->dyn.full_rot));
    MkwQuat lB8 = q_from_vecs_hd(mkw_q_rotate(l80, ey), k->move.smoothed_up);
    MkwQuat nrot = mkw_q_slerp(l80, mkw_q_mul(lB8, l80), 0.3f);
    k->dyn.full_rot = nrot;
    k->dyn.main_rot = nrot;
    k->dyn.ext_vel = (MkwVec3){0.0f, 0.0f, 0.0f};
}

MK_HD void mkw_move_calc(MkwKart *k, const MkwCourse *c) {
    k->dyn.gravity = -1.3f;
    k->dyn.ang_vel0_y_factor = 0.9f;
    k->dyn.int_vel = (MkwVec3){0.0f, 0.0f, 0.0f};
    k->phys.special_rot = mkw_q_ident();

    if (mkw_bit_on(&k->st, MK_ST_IN_RESPAWN)) return;

    if (mkw_bit_on(&k->st, MK_ST_CANNON_START)) {
        if (mkw_bit_on(&k->st, MK_ST_IN_CANNON)) {
            mkw_bit_clr(&k->st, MK_ST_CANNON_START);
        } else {
            move_enter_cannon(k, c);
        }
    }

    move_calc_hop_physics(k);

    burnout_calc(k);
    move_calc_ssmt_start(k);
    hp_calc(k, c);
    move_calc_top(k);
    move_try_end_jump_pad(k);
    move_calc_special_floor(k);
    jump_calc(k);

    if (mkw_bit_on(&k->st, MK_ST_MUSHROOM_BOOST) && k->move.boost_active[1] &&
        k->move.boost_mush_timer == 90 && k->move.extra_i[4] < 90) {
        k->move.extra_i[4] = 90;
        mkw_bit_set(&k->st, MK_ST_BOOST_OFFROAD_INVINC);
    }

    move_calc_auto_drift(k);
    move_calc_dirs(k);
    move_calc_sticky_road(k, c);
    move_calc_offroad(k, c);
    move_calc_turn(k);

    if (!mkw_bit_on(&k->st, MK_ST_AUTO_DRIFT)) {
        move_calc_manual_drift(k);
    }

    move_calc_wheelie(k);
    move_calc_ssmt(k);
    move_calc_boost(k);
    move_calc_mushroom_boost(k);
    move_calc_zipper_boost(k);

    if (mkw_bit_on(&k->st, MK_ST_IN_CANNON)) {
        move_calc_cannon(k, c);
    }

    move_calc_offroad_invincibility(k);
    move_calc_vehicle_speed(k);
    move_calc_acceleration(k);
    move_calc_rotation(k);

    /* KartSub::tryEndHWG() runs after move()->calc() and before dynamics()->setTop() */
    if (mkw_bit_on(&k->st, MK_ST_SOFT_WALL_UNLOCK_ROT)) {
        if (fabsf_hd(k->move.speed) > 15.0f ||
            mkw_bit_on(&k->st, MK_ST_AIRTIME_OVER_20) ||
            mkw_bit_on(&k->st, MK_ST_ALL_WHEELS_COL)) {
            mkw_bit_clr(&k->st, MK_ST_SOFT_WALL_UNLOCK_ROT);
        } else if (mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND)) {
            if (fabsf_hd(k->phys.x_axis.y) > 0.8f) {
                mkw_bit_clr(&k->st, MK_ST_SOFT_WALL_UNLOCK_ROT);
            }
        }
    }
    if (mkw_bit_on(&k->st, MK_ST_HWG) && !mkw_bit_on(&k->st, MK_ST_SOFT_WALL_PUSH)) {
        if ((!mkw_bit_on(&k->st, MK_ST_WALL_COLLISION) &&
             !mkw_bit_on(&k->st, MK_ST_WALL3_COLLISION)) ||
            mkw_bit_on(&k->st, MK_ST_ALL_WHEELS_COL)) {
            mkw_bit_clr(&k->st, MK_ST_HWG);
        }
    }
    if (!mkw_bit_on(&k->st, MK_ST_IN_ACTION)) {
        k->dyn.force_upright = !mkw_bit_on(&k->st, MK_ST_SOFT_WALL_UNLOCK_ROT) ? 1 : 0;
    }

    if (!k->param.is_bike) {
        k->dyn.top = k->move.up;
    }

    if (mkw_bit_on(&k->st, MK_ST_IN_CANNON)) {
        k->dyn.int_vel = (MkwVec3){0.0f, 0.0f, 0.0f};
        k->dyn.ang_vel2 = (MkwVec3){0.0f, 0.0f, 0.0f};
    }

    if (k->race.stage < 2) {
        k->dyn.int_vel = (MkwVec3){0.0f, 0.0f, 0.0f};
        if (k->param.is_bike) {
            k->dyn.ext_vel = mkw_v3_rej(k->dyn.ext_vel, k->move.smoothed_up);
        } else {
            k->dyn.ext_vel.x = 0.0f;
            k->dyn.ext_vel.z = 0.0f;
        }
    }

    MkwQuat dsr = {k->move.cannon_entry_pos.x, k->move.cannon_entry_pos.y,
                   k->move.cannon_entry_pos.z, k->move.cannon_entry_ofs_len};
    k->phys.special_rot = mkw_q_mul(k->phys.special_rot, dsr);
    dsr = mkw_q_slerp(dsr, mkw_q_ident(), 0.1f);
    {
        float *qp[2] = {&k->phys.special_rot.x, &dsr.x};
        for (int qi = 0; qi < 2; qi++) {
            for (int c_i = 0; c_i < 4; c_i++) {
                uint32_t u = mkw_f2u(qp[qi][c_i]);
                if ((u & 0x7FFFFFFFu) < 0x00800000u) qp[qi][c_i] = mkw_u2f(u & 0x80000000u);
            }
        }
    }
    k->move.cannon_entry_pos = (MkwVec3){dsr.x, dsr.y, dsr.z};
    k->move.cannon_entry_ofs_len = dsr.w;
    if (k->st.airtime >= 22 && !mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND) && !mkw_bit_on(&k->st, MK_ST_IN_A_TRICK)) {
        mkw_bit_set(&k->st, 34);
    } else {
        mkw_bit_clr(&k->st, 34);
    }
}

#include "mkw_sim.h"
#include <math.h>
#include <string.h>

extern MK_HD void mkw_kcl_check_sphere_full_push_cached(const MkwKcl *kcl, MkwVec3 pos, MkwVec3 prev_pos,
                                                         float radius, uint32_t type_mask,
                                                         MkwVec3 cache_pos, float cache_radius,
                                                         MkwVec3 *out_push, MkwColInfo *out_info,
                                                         float *out_perp);

/* KartCollide + CollisionGroup + KartSub pass1 collision orchestration.
 * Reference: Kinoko game/kart/KartCollide, CollisionGroup, KartSub, KartState */

/* KColType enum values (0..31) from KCollisionTypes.hh */
enum {
    KCL_ROAD = 0,
    KCL_SLIPPERY_ROAD = 1,
    KCL_WEAK_OFFROAD = 2,
    KCL_OFFROAD = 3,
    KCL_HEAVY_OFFROAD = 4,
    KCL_SLIPPERY_ROAD2 = 5,
    KCL_BOOST_PAD = 6,
    KCL_BOOST_RAMP = 7,
    KCL_JUMP_PAD = 8,
    KCL_ITEM_ROAD = 9,
    KCL_SOLID_OOB = 10,
    KCL_MOVING_WATER = 11,
    KCL_WALL = 12,
    KCL_INVISIBLE_WALL = 13,
    KCL_ITEM_WALL = 14,
    KCL_WALL2 = 15,
    KCL_FALL_BOUNDARY = 16,
    KCL_CANNON_TRIGGER = 17,
    KCL_FORCE_RECALC_ROUTE = 18,
    KCL_HALFPIPE_RAMP = 19,
    KCL_PLAYER_WALL = 20,
    KCL_MOVING_ROAD = 21,
    KCL_STICKY_ROAD = 22,
    KCL_ROAD2 = 23,
    KCL_SOUND_TRIGGER = 24,
    KCL_WEAK_WALL = 25,
    KCL_EFFECT_TRIGGER = 26,
    KCL_ITEM_STATE_MODIFIER = 27,
    KCL_HALFPIPE_INVIS_WALL = 28,
    KCL_ROTATING_ROAD = 29,
    KCL_SPECIAL_WALL = 30,
    KCL_INVISIBLE_WALL2 = 31
};

#define KCL_BIT(t) (1u << (uint32_t)(t))

/* Exact KCLMask constants from KCollisionTypes.hh */
#define KCL_MASK_DIRECTIONAL           0x05070000u
#define KCL_MASK_FLOOR                 0x20E80FFFu
#define KCL_MASK_WALL                  0xD010F000u
#define KCL_MASK_DRIVER_WALL           0xC010B000u
#define KCL_MASK_DRIVER_WALL_NO_INVIS  0xC0109000u
#define KCL_MASK_DRIVER_WALL_NO_INVIS2 0x4010B000u
#define KCL_MASK_INVISIBLE_WALL        0x80002000u
#define KCL_MASK_ANY_INVISIBLE_WALL    0x90002000u
#define KCL_MASK_VISIBLE_WALL          0x4010D000u
#define KCL_MASK_VEHICLE_INTERACTABLE  0xEFFFBDFFu
#define KCL_MASK_VEHICLE_COLLIDABLE    0xEAF8BDFFu
#define KCL_MASK_NON_DIRECTIONAL       0xE0F8BDFFu
#define KCL_MASK_BODY_COLLIDABLE       0xEAFABDFFu
#define KCL_MASK_BODY_WALLS_ONLY       0x4A109000u

/* KCL 16-bit attribute bitfields */
#define KCL_ATTR_TRICKABLE   (1u << 13)
#define KCL_ATTR_REJECT_ROAD (1u << 14)
#define KCL_ATTR_SOFT_WALL   (1u << 15)

/* KartCollide::eSurfaceFlags bits */
enum {
    SURF_WALL          = 1u << 0,
    SURF_SOLID_OOB     = 1u << 1,
    SURF_OBJECT_WALL   = 1u << 2,
    SURF_OBJECT_WALL3  = 1u << 3,
    SURF_BOOST_RAMP    = 1u << 4,
    SURF_OFFROAD       = 1u << 6,
    SURF_TRICKABLE     = 1u << 11,
    SURF_NOT_TRICKABLE = 1u << 12,
    SURF_END_HALFPIPE  = 1u << 16
};

/* Status bits not yet enumerated in mkw_types.h (from Kinoko Status.hh) */
#define COL_ST_ZIPPER_STICK      46
#define COL_ST_ACTION_MID_ZIPPER 103
#define COL_ST_END_HALFPIPE      107

/* MkwCollide persistent extra_f[] / extra_i[] slot mapping:
 * extra_f[0]: m_floorMomentScalar (init 0.8f)
 * extra_f[1]: m_smoothedBack
 * extra_f[2]: m_sumSoftwallBottomHeight
 * extra_f[3]: m_sumFloorBottomHeight
 * extra_f[4]: m_colPerpendicularity
 * extra_f[5]: colData.colPerpendicularity
 * extra_f[6]: sinkDepth
 * extra_f[7]: targetSinkDepth
 * (k->dyn.extra_f[0..2]: body cd.movement; k->dyn.extra_f[3..5]: wheel noBounceWallNrm sum)
 *
 * extra_i[0]: m_solidOobTimer
 * extra_i[1]: m_shrinkTimer
 * extra_i[2]: m_numSoftWallCollisions
 * extra_i[3]: m_numFloorOnlyCollisions
 * extra_i[4]: m_sideCollisionTimer
 * extra_i[5]: side wall flags (bit0=bWallAtLeftCloser, bit1=bWallAtRightCloser)
 * extra_i[6]: saved BodyColData flags for post_susp (b_floor, b_wall, b_wall3, b_soft_wall, b_invis_only, b_trickable)
 * extra_i[7]: hitbox_last_pos_valid (0 before first pose, 1 after)
 */

#define COL_EPS 1.1920929e-7f

typedef struct {
    MkwVec3 tangent_off;
    MkwVec3 floor_nrm;
    MkwVec3 wall_nrm;
    MkwVec3 wall3_nrm;
    MkwVec3 soft_wall_nrm;
    MkwVec3 vel;
    MkwVec3 rel_pos;
    MkwVec3 movement;
    MkwVec3 road_vel;
    float   speed_factor;
    float   rot_factor;
    float   col_perpendicularity;
    uint32_t closest_floor_mask;
    uint16_t closest_floor_attr;
    uint16_t closest_wall_attr;
    int32_t  intensity;
    bool     b_floor;
    bool     b_wall;
    bool     b_wall3;
    bool     b_soft_wall;
    bool     b_invisible_wall;
    bool     b_invisible_wall_only;
    bool     b_trickable;
    bool     b_has_road_vel;
    bool     b_wall_at_left_closer;
    bool     b_wall_at_right_closer;
    bool     b_moving_water_momentum;
    bool     b_moving_water_decay_speed;
    bool     b_moving_water_sticky_road;
    bool     b_moving_water_disable_accel;
    bool     b_moving_water_vertical;
    bool     b_has_boost_ramp;
    int16_t  boost_ramp_variant;
} BodyColData;

static inline MK_HD float col_absf(float x) {
    return x < 0.0f ? -x : x;
}

static inline MK_HD float col_minf(float a, float b) {
    return a < b ? a : b;
}

static inline MK_HD float col_maxf(float a, float b) {
    return a > b ? a : b;
}

static inline MK_HD MkwVec3 col_v3_min(MkwVec3 a, MkwVec3 b) {
    return (MkwVec3){col_minf(a.x, b.x), col_minf(a.y, b.y), col_minf(a.z, b.z)};
}

static inline MK_HD MkwVec3 col_v3_max(MkwVec3 a, MkwVec3 b) {
    return (MkwVec3){col_maxf(a.x, b.x), col_maxf(a.y, b.y), col_maxf(a.z, b.z)};
}

static inline MK_HD MkwVec3 col_q_rotate_inv(MkwQuat q, MkwVec3 v) {
    MkwQuat qc = {-q.x, -q.y, -q.z, q.w};
    return mkw_q_rotate(qc, v);
}

static inline MK_HD MkwMat34 col_m34_from_q(MkwQuat q) {
    MkwMat34 m;
    mkw_m34_from_qt(&m, q, (MkwVec3){0.0f, 0.0f, 0.0f});
    return m;
}

static inline MK_HD MkwMat34 col_m34_transpose33(const MkwMat34 *a) {
    MkwMat34 r;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            r.m[i][j] = a->m[j][i];
        }
        r.m[i][3] = 0.0f;
    }
    return r;
}

static inline MK_HD float col_fma(float x, float y, float z) {
    return (float)((double)x * (double)y + (double)z);
}

static inline MK_HD MkwMat34 col_m34_mul33(const MkwMat34 *a, const MkwMat34 *b) {
    MkwMat34 r;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            r.m[i][j] = col_fma(b->m[2][j], a->m[i][2],
                        col_fma(b->m[1][j], a->m[i][1], b->m[0][j] * a->m[i][0]));
        }
        r.m[i][3] = 0.0f;
    }
    return r;
}

/* KartCollide::setHitboxLastPos() + Hitbox::setLastPos() */
static MK_HD void set_hitbox_last_pos(MkwKart *k, MkwVec3 scale, const MkwMat34 *pose) {
    for (int i = 0; i < 16; ++i) {
        const MkwBspHitbox *hb = &k->param.bsp.hitboxes[i];
        if (hb->enable == 0) continue;

        float y_scale_factor = scale.y;
        MkwVec3 scaled_pos = {
            hb->pos.x * scale.x,
            hb->pos.y,
            hb->pos.z * scale.z
        };
        if (scale.y != scale.z && scale.y < 1.0f) {
            scaled_pos.y += (1.0f - scale.y) * hb->radius;
            y_scale_factor = scale.z;
        }
        scaled_pos.y *= y_scale_factor;
        k->phys.hitbox_last_pos[i] = mkw_m34_mul_pos(pose, scaled_pos);
    }
    k->col.extra_i[7] = 1;
}

/* KartCollide::activateOob() */
static MK_HD void activate_oob(MkwKart *k) {
    if (mkw_bit_on(&k->st, MK_ST_BEFORE_RESPAWN)) {
        return;
    }
    /* KartMove::initOob() + KartMoveBike::initOob() */
    for (int i = 0; i < 3; i++) {
        k->move.boost_active[i] = 0;
    }
    k->move.boost_mt_timer = 0;
    k->move.boost_mush_timer = 0;
    k->move.boost_trick_timer = 0;
    k->move.boost_types = 0;
    mkw_bit_clr(&k->st, MK_ST_BOOST);

    k->move.extra_f[12] = 0.0f;
    mkw_bit_clr(&k->st, MK_ST_JUMP_PAD);

    k->move.ramp_boost_timer = 0;
    mkw_bit_clr(&k->st, MK_ST_RAMP_BOOST);

    k->move.extra_i[5] = 0; /* m_zipperBoostTimer */
    mkw_bit_clr(&k->st, 45); /* ZipperBoost */

    k->move.ssmt_charge = 0;
    k->move.ssmt_leeway = 0;
    k->move.extra_i[1] = 0; /* m_ssmtDisableAccelTimer */
    k->move.extra_i[0] &= ~((1 << 2) | (1 << 5)); /* SsmtCharged | SsmtLeeway */

    k->move.offroad_invinc = 0;
    mkw_bit_clr(&k->st, MK_ST_BOOST_OFFROAD_INVINC);

    if (k->param.is_bike) {
        mkw_bit_clr(&k->st, MK_ST_WHEELIE);
        k->move.extra_f[10] = 0.0f;
        k->move.extra_i[3] = 0;
    }

    k->race.respawn_timer = 130;
    mkw_bit_set(&k->st, MK_ST_BEFORE_RESPAWN);
}

/* KartCollide::calcBeforeRespawnAndShrink() */
static MK_HD void calc_before_respawn_and_shrink(MkwKart *k) {
    if (k->dyn.pos.y < 0.0f) {
        activate_oob(k);
    }

    if (mkw_bit_on(&k->st, MK_ST_BEFORE_RESPAWN)) {
        if (--k->race.respawn_timer > 0) {
            return;
        }
        mkw_bit_clr(&k->st, MK_ST_BEFORE_RESPAWN);
        k->race.respawn_timer = 0;
        mkw_bit_set(&k->st, MK_ST_TRIGGER_RESPAWN);
    }

    if (k->col.extra_i[1] > 0) {
        k->col.extra_i[1]--;
    }
}

/* KartCollide::calcFallBoundary() */
static MK_HD void calc_fall_boundary(MkwKart *k, uint32_t hit_mask, uint16_t attr, bool short_boundary) {
    if ((hit_mask & KCL_BIT(KCL_FALL_BOUNDARY)) == 0) {
        return;
    }
    if (short_boundary) {
        uint16_t variant = (attr >> 5) & 7u;
        if (variant != 7u) {
            return;
        }
    }
    activate_oob(k);
}

/* KartCollide::processCannon() */
static MK_HD void process_cannon(MkwKart *k, const MkwCourse *c, MkwVec3 pos, MkwVec3 prev_pos,
                                 float radius, uint32_t hit_mask) {
    if (hit_mask & KCL_BIT(KCL_CANNON_TRIGGER)) {
        MkwVec3 push;
        MkwColInfo cinfo;
        mkw_kcl_check_sphere_full_push(&c->kcl, pos, prev_pos, radius,
                                       KCL_BIT(KCL_CANNON_TRIGGER), &push, &cinfo);
        if (cinfo.surface_flags & KCL_BIT(KCL_CANNON_TRIGGER)) {
            k->st.cannon_point_id = (cinfo.floor_attr >> 5) & 7u;
            mkw_bit_set(&k->st, MK_ST_CANNON_START);
        }
    }
}

/* KartCollide::calcTriggers() */
static MK_HD void calc_triggers(MkwKart *k, const MkwCourse *c, MkwVec3 pos, MkwVec3 prev_pos,
                                float radius, uint32_t hit_mask, uint16_t floor_attr) {
    calc_fall_boundary(k, hit_mask, floor_attr, false);
    process_cannon(k, c, pos, prev_pos, radius, hit_mask);

    if (hit_mask & KCL_BIT(KCL_EFFECT_TRIGGER)) {
        MkwVec3 push;
        MkwColInfo einfo;
        mkw_kcl_check_sphere_full_push(&c->kcl, pos, prev_pos, radius,
                                       KCL_BIT(KCL_EFFECT_TRIGGER), &push, &einfo);
        uint16_t variant = (einfo.floor_attr >> 5) & 7u;
        if (variant == 4u) {
            mkw_bit_set(&k->st, COL_ST_END_HALFPIPE);
            k->col.surface_flags |= SURF_END_HALFPIPE;
        }
    }
}

/* KartCollide::processMovingWater() */
static MK_HD void process_moving_water(MkwKart *k, BodyColData *cd, uint32_t hit_mask, uint16_t attr) {
    if ((hit_mask & KCL_BIT(KCL_MOVING_WATER)) == 0) {
        return;
    }
    mkw_bit_set(&k->st, MK_ST_STICKY_ROAD);
    uint16_t variant = (attr >> 5) & 7u;
    switch (variant) {
    case 1:
        cd->b_moving_water_momentum = true;
        cd->b_moving_water_sticky_road = true;
        cd->b_moving_water_disable_accel = true;
        break;
    case 2:
        cd->b_moving_water_decay_speed = true;
        break;
    case 3:
        cd->b_moving_water_decay_speed = true;
        cd->b_moving_water_disable_accel = true;
        cd->b_moving_water_vertical = true;
        break;
    default:
        cd->b_moving_water_momentum = true;
        break;
    }
}

/* KartCollide::processWall() */
static MK_HD bool process_wall(BodyColData *cd, const MkwColInfo *info) {
    uint32_t hit_mask = info->surface_flags;
    if ((hit_mask & KCL_MASK_DRIVER_WALL_NO_INVIS2) == 0) {
        return false;
    }

    if ((hit_mask & KCL_MASK_DRIVER_WALL_NO_INVIS) != 0) {
        cd->closest_wall_attr = info->wall_attr;
        if ((info->wall_attr & KCL_ATTR_SOFT_WALL) != 0) {
            cd->b_soft_wall = true;
        }
    }

    return true;
}

/* KartCollide::processFloor() */
static MK_HD void process_floor(MkwKart *k, const MkwCourse *c, BodyColData *cd,
                                MkwVec3 hb_world_pos, MkwVec3 hb_last_pos, float hb_radius,
                                const MkwColInfo *info) {
    if (cd->b_soft_wall) {
        k->col.extra_i[2]++; /* m_numSoftWallCollisions */
        k->col.extra_f[2] += hb_world_pos.y - hb_radius; /* m_sumSoftwallBottomHeight */
    }

    uint32_t hit_mask = info->surface_flags;
    if (!info->hit_floor && (hit_mask & KCL_MASK_FLOOR) == 0) {
        return;
    }

    uint16_t attr = info->floor_attr;
    uint16_t base_type = attr & 0x1Fu;
    uint16_t variant = (attr >> 5) & 7u;
    uint16_t intensity = (attr >> 11) & 3u;

    if ((attr & KCL_ATTR_TRICKABLE) == 0) {
        k->col.surface_flags |= SURF_NOT_TRICKABLE;
    } else {
        cd->b_trickable = true;
        k->col.surface_flags |= SURF_TRICKABLE;
    }

    if (k->param.stats.kcl_speed[base_type] < cd->speed_factor) {
        cd->speed_factor = k->param.stats.kcl_speed[base_type];
    }
    cd->intensity = (int32_t)intensity;
    cd->rot_factor += k->param.stats.kcl_rot[base_type];

    if (attr & KCL_ATTR_REJECT_ROAD) {
        mkw_bit_set(&k->st, MK_ST_REJECT_ROAD);
    }

    cd->closest_floor_mask = KCL_BIT(base_type);
    cd->closest_floor_attr = attr;

    if (hit_mask & KCL_BIT(KCL_BOOST_RAMP)) {
        uint16_t br_var = variant;
        if (base_type != KCL_BOOST_RAMP) {
            MkwVec3 bpush;
            MkwColInfo binfo;
            mkw_kcl_check_sphere_full_push(&c->kcl, hb_world_pos, hb_last_pos, hb_radius,
                                           KCL_BIT(KCL_BOOST_RAMP), &bpush, &binfo);
            if (binfo.hit_floor) br_var = (binfo.floor_attr >> 5) & 7u;
        }
        cd->b_has_boost_ramp = true;
        cd->boost_ramp_variant = (int16_t)br_var;
        k->st.extra_i[1] |= 2;
        k->col.surface_flags |= (SURF_BOOST_RAMP | SURF_TRICKABLE);
    } else {
        k->col.surface_flags |= SURF_NOT_TRICKABLE;
    }

    if (!cd->b_soft_wall) {
        k->col.extra_i[3]++; /* m_numFloorOnlyCollisions */
        k->col.extra_f[3] += hb_world_pos.y - hb_radius; /* m_sumFloorBottomHeight */
    }

    if (hit_mask & KCL_BIT(KCL_STICKY_ROAD)) {
        mkw_bit_set(&k->st, MK_ST_STICKY_ROAD);
    }

    if (hit_mask & KCL_BIT(KCL_HALFPIPE_RAMP)) {
        uint16_t hp_var = variant;
        if (base_type != KCL_HALFPIPE_RAMP) {
            MkwVec3 hpush;
            MkwColInfo hinfo;
            mkw_kcl_check_sphere_full_push(&c->kcl, hb_world_pos, hb_last_pos, hb_radius,
                                           KCL_BIT(KCL_HALFPIPE_RAMP), &hpush, &hinfo);
            if (hinfo.hit_floor) hp_var = (hinfo.floor_attr >> 5) & 7u;
        }
        mkw_bit_set(&k->st, MK_ST_HALFPIPE_RAMP);
        k->st.extra_i[3] = 2;
        if (hp_var == 1u) {
            k->st.extra_i[1] |= 1;
        }
    }

    if (hit_mask & KCL_BIT(KCL_JUMP_PAD)) {
        uint16_t jp_var = variant;
        if (base_type != KCL_JUMP_PAD) {
            MkwVec3 jpush;
            MkwColInfo jinfo;
            mkw_kcl_check_sphere_full_push(&c->kcl, hb_world_pos, hb_last_pos, hb_radius,
                                           KCL_BIT(KCL_JUMP_PAD), &jpush, &jinfo);
            if (jinfo.hit_floor) jp_var = (jinfo.floor_attr >> 5) & 7u;
        }
        if (!mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND) &&
            !mkw_bit_on(&k->st, MK_ST_JUMP_PAD) &&
            !mkw_bit_on(&k->st, 55)) {
            k->st.jump_pad_type = (int16_t)jp_var;
            k->st.extra_i[1] |= 4;
        }
        cd->b_trickable = true;
    }
}

/* KartCollide::calcSideCollision() */
static MK_HD void calc_side_collision(MkwKart *k, const MkwCourse *c, BodyColData *cd,
                                      int hb_idx, MkwVec3 hb_world_pos, float hb_radius,
                                      const MkwColInfo *info, float perpendicularity) {
    if (perpendicularity > 1.0f) {
        perpendicularity = 0.0f;
    }
    if (perpendicularity <= 0.0f) {
        return;
    }

    k->phys.extra_f[1] = col_maxf(k->phys.extra_f[1], perpendicularity);

    if (cd->b_wall_at_left_closer || cd->b_wall_at_right_closer) {
        return;
    }

    float bsp_pos_x = k->param.bsp.hitboxes[hb_idx].pos.x;
    if (col_absf(bsp_pos_x) > 10.0f) {
        if (bsp_pos_x > 0.0f) {
            cd->b_wall_at_left_closer = true;
        } else {
            cd->b_wall_at_right_closer = true;
        }
        cd->col_perpendicularity = perpendicularity;
        return;
    }

    MkwVec3 right = mkw_q_rotate(k->dyn.main_rot, (MkwVec3){1.0f, 0.0f, 0.0f});
    float tangents[2] = {0.0f, 0.0f};
    for (int i = 0; i < 2; ++i) {
        float sign = (i == 1) ? -1.0f : 1.0f;
        MkwVec3 eff_pos = mkw_v3_add(hb_world_pos, mkw_v3_scale(right, sign * hb_radius));
        MkwVec3 push;
        MkwColInfo tmp_info;
        mkw_kcl_check_sphere_full_push(&c->kcl, eff_pos, k->phys.hitbox_last_pos[hb_idx],
                                       hb_radius, KCL_MASK_DRIVER_WALL, &push, &tmp_info);
        if (tmp_info.hit_wall || tmp_info.hit_wall3 || tmp_info.surface_flags != 0) {
            /* Match MKWii 0x8056F26C / Kinoko KartCollide::calcSideCollision quirk:
             * reads colInfo->tangentOff.squaredLength(), so if both sides collide, tangents[0] == tangents[1]. */
            tangents[i] = mkw_v3_sqlen(info->tangent_off);
        }
    }

    if (tangents[0] > tangents[1]) {
        cd->b_wall_at_left_closer = true;
        cd->col_perpendicularity = perpendicularity;
    } else if (tangents[1] > tangents[0]) {
        cd->b_wall_at_right_closer = true;
        cd->col_perpendicularity = perpendicularity;
    }
}

/* ObjectBelt::calcRoadVelocity() for KCL_MOVING_ROAD (0x15) */
static MK_HD bool calc_belt_road_vel(const MkwCourse *c, uint32_t race_timer, uint16_t attr,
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
    /* ObjectEscalator (0x25e): closest escalator in range */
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

static MK_HD MkwVec3 col_crane_disp(const MkwGobj *g, uint32_t pf) {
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

static MK_HD float col_bulldozer_off_x(const MkwGobj *g, uint32_t t) {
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

/* KartCollide::processBody() */
static MK_HD void process_body(MkwKart *k, const MkwCourse *c, BodyColData *cd,
                               int hb_idx, MkwVec3 hb_world_pos, float hb_radius,
                               const MkwColInfo *info, float perpendicularity) {
    process_moving_water(k, cd, info->surface_flags, info->floor_attr);

    bool has_wall_col = process_wall(cd, info);

    process_floor(k, c, cd, hb_world_pos, k->phys.hitbox_last_pos[hb_idx], hb_radius, info);

    if (info->surface_flags & KCL_BIT(KCL_MOVING_ROAD)) {
        uint16_t mr_attr = info->floor_attr;
        if ((mr_attr & 0x1Fu) != KCL_MOVING_ROAD) {
            MkwVec3 mr_push;
            MkwColInfo mr_info;
            mkw_kcl_check_sphere_full_push(&c->kcl, hb_world_pos, k->phys.hitbox_last_pos[hb_idx],
                                           hb_radius, KCL_BIT(KCL_MOVING_ROAD), &mr_push, &mr_info);
            if (mr_info.hit_floor) mr_attr = mr_info.floor_attr;
        }
        MkwVec3 rv;
        if ((mr_attr & 0x1Fu) == KCL_MOVING_ROAD &&
            calc_belt_road_vel(c, k->race.race_timer, mr_attr, hb_world_pos, &rv)) {
            cd->b_has_road_vel = true;
            cd->road_vel = rv;
        }
    }
    if (info->hit_floor) {
        for (uint32_t gi = 0; gi < c->num_gobjs; ++gi) {
            const MkwGobj *g = &c->gobjs[gi];
            if (g->obj_kcl_idx < 0) continue;
            if (g->id != 0x1f7u && g->id != 0x1f8u && g->id != 0x1f9u && g->id != 0x1fbu && g->id != 0x1fcu) continue;
            uint32_t t = k->race.race_timer;
            uint32_t pf = k->race.player_frame;
            MkwVec3 rot_rad = {
                g->rot_deg.x * 0.017453292f,
                g->rot_deg.y * 0.017453292f,
                g->rot_deg.z * 0.017453292f
            };
            MkwMat34 tm;
            float sx = mkw_sinf(rot_rad.x), cx = mkw_cosf(rot_rad.x);
            float sy = mkw_sinf(rot_rad.y), cy = mkw_cosf(rot_rad.y);
            float sz = mkw_sinf(rot_rad.z), cz = mkw_cosf(rot_rad.z);
            float sx_sy = sx * sy, cx_sy = cx * sy;
            tm.m[0][0] = cy * cz; tm.m[0][1] = sx_sy * cz - cx * sz; tm.m[0][2] = cx_sy * cz + sx * sz; tm.m[0][3] = 0.0f;
            tm.m[1][0] = cy * sz; tm.m[1][1] = sx_sy * sz + cx * cz; tm.m[1][2] = cx_sy * sz - sx * cz; tm.m[1][3] = 0.0f;
            tm.m[2][0] = -sy;     tm.m[2][1] = sx * cy;              tm.m[2][2] = cx * cy;              tm.m[2][3] = 0.0f;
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
                disp = col_crane_disp(g, (pf > 0u) ? (pf - 1u) : 0u);
                disp_p = col_crane_disp(g, (pf > 1u) ? (pf - 2u) : 0u);
            } else if (g->id == 0x1fcu) {
                uint32_t rest_end = (uint32_t)g->settings[1] * 60u;
                uint32_t shake_end = rest_end + (uint32_t)g->settings[2] * 60u;
                uint32_t quake_end = shake_end + (uint32_t)g->settings[7] + 1u;
                if (t >= quake_end + 100u) continue;
                for (int k = 0; k < 2; ++k) {
                    uint32_t tk = (k == 0) ? t : ((t > 0u) ? (t - 1u) : 0u);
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
                    if (k == 0) disp.y = dy;
                    else disp_p.y = dy;
                }
            } else {
                disp.x = col_bulldozer_off_x(g, t);
                disp_p.x = col_bulldozer_off_x(g, (t > 0u) ? (t - 1u) : 0u);
            }
            MkwVec3 gpos = mkw_v3_add(g->pos, disp);
            MkwVec3 gcenter = mkw_v3_add(g->obj_center, disp);
            MkwVec3 d = mkw_v3_sub(hb_world_pos, gcenter);
            float max_r = g->obj_radius + hb_radius + 250.0f;
            if (mkw_v3_sqlen(d) > max_r * max_r) continue;
            float s = (g->scale.y != 0.0f) ? g->scale.y : 1.0f;
            float inv_s = 1.0f / s;
            MkwMat34 obj_mtx = tm, obj_inv_mtx;
            obj_mtx.m[0][3] = gpos.x; obj_mtx.m[1][3] = gpos.y; obj_mtx.m[2][3] = gpos.z;
            float det = obj_mtx.m[0][0] * obj_mtx.m[1][1] * obj_mtx.m[2][2]
                      + obj_mtx.m[0][1] * obj_mtx.m[1][2] * obj_mtx.m[2][0]
                      + obj_mtx.m[0][2] * obj_mtx.m[1][0] * obj_mtx.m[2][1]
                      - obj_mtx.m[2][0] * obj_mtx.m[1][1] * obj_mtx.m[0][2]
                      - obj_mtx.m[1][0] * obj_mtx.m[0][1] * obj_mtx.m[2][2]
                      - obj_mtx.m[0][0] * obj_mtx.m[2][1] * obj_mtx.m[1][2];
            if (det == 0.0f) continue;
            float inv = 1.0f / det;
            obj_inv_mtx.m[0][0] = (obj_mtx.m[1][1] * obj_mtx.m[2][2] - obj_mtx.m[2][1] * obj_mtx.m[1][2]) * inv;
            obj_inv_mtx.m[0][1] = (obj_mtx.m[0][2] * obj_mtx.m[2][1] - obj_mtx.m[2][2] * obj_mtx.m[0][1]) * inv;
            obj_inv_mtx.m[0][2] = (obj_mtx.m[0][1] * obj_mtx.m[1][2] - obj_mtx.m[1][1] * obj_mtx.m[0][2]) * inv;
            obj_inv_mtx.m[1][0] = (obj_mtx.m[1][2] * obj_mtx.m[2][0] - obj_mtx.m[2][2] * obj_mtx.m[1][0]) * inv;
            obj_inv_mtx.m[1][1] = (obj_mtx.m[0][0] * obj_mtx.m[2][2] - obj_mtx.m[2][0] * obj_mtx.m[0][2]) * inv;
            obj_inv_mtx.m[1][2] = (obj_mtx.m[0][2] * obj_mtx.m[1][0] - obj_mtx.m[1][2] * obj_mtx.m[0][0]) * inv;
            obj_inv_mtx.m[2][0] = (obj_mtx.m[1][0] * obj_mtx.m[2][1] - obj_mtx.m[2][0] * obj_mtx.m[1][1]) * inv;
            obj_inv_mtx.m[2][1] = (obj_mtx.m[0][1] * obj_mtx.m[2][0] - obj_mtx.m[2][1] * obj_mtx.m[0][0]) * inv;
            obj_inv_mtx.m[2][2] = (obj_mtx.m[0][0] * obj_mtx.m[1][1] - obj_mtx.m[1][0] * obj_mtx.m[0][1]) * inv;
            obj_inv_mtx.m[0][3] = -(obj_inv_mtx.m[0][0] * gpos.x + obj_inv_mtx.m[0][1] * gpos.y + obj_inv_mtx.m[0][2] * gpos.z);
            obj_inv_mtx.m[1][3] = -(obj_inv_mtx.m[1][0] * gpos.x + obj_inv_mtx.m[1][1] * gpos.y + obj_inv_mtx.m[1][2] * gpos.z);
            obj_inv_mtx.m[2][3] = -(obj_inv_mtx.m[2][0] * gpos.x + obj_inv_mtx.m[2][1] * gpos.y + obj_inv_mtx.m[2][2] * gpos.z);
            MkwVec3 lp = mkw_v3_scale(mkw_m34_mul_pos(&obj_inv_mtx, hb_world_pos), inv_s);
            MkwVec3 lprev = mkw_v3_scale(mkw_m34_mul_pos(&obj_inv_mtx, k->phys.hitbox_last_pos[hb_idx]), inv_s);
            MkwVec3 opush;
            MkwColInfo oinfo;
            mkw_kcl_check_sphere_full_push(&c->obj_kcls[g->obj_kcl_idx], lp, lprev,
                                           hb_radius * inv_s, KCL_MASK_FLOOR, &opush, &oinfo);
            if (!oinfo.hit_floor && g->id == 0x1fcu && g->obj_kcl_alts[0] >= 0 &&
                t >= (uint32_t)g->settings[1] * 60u) {
                mkw_kcl_check_sphere_full_push(&c->obj_kcls[g->obj_kcl_alts[0]], lp, lprev,
                                               hb_radius * inv_s, KCL_MASK_FLOOR, &opush, &oinfo);
            }
            if (!oinfo.hit_floor) continue;
            MkwVec3 gpos_p = mkw_v3_add(g->pos, disp_p);
            cd->b_has_road_vel = true;
            cd->road_vel = mkw_v3_sub(gpos, gpos_p);
        }
    }

    if (has_wall_col) {
        calc_side_collision(k, c, cd, hb_idx, hb_world_pos, hb_radius, info, perpendicularity);
    }

    process_cannon(k, c, hb_world_pos, k->phys.hitbox_last_pos[hb_idx], hb_radius,
                   info->surface_flags);
}

/* KartCollide::accumulateBodyCollision() */
static MK_HD bool accumulate_body_collision(MkwKart *k, BodyColData *cd,
                                            MkwVec3 hb_rel_pos, float hb_radius,
                                            MkwVec3 *min_off, MkwVec3 *max_off,
                                            MkwVec3 *pos_rel, int32_t *count,
                                            const MkwColInfo *info, float *out_perp) {
    uint32_t hit_mask = info->surface_flags;
    bool is_wall = info->hit_wall || info->hit_wall3 || ((hit_mask & KCL_MASK_WALL) != 0);
    bool is_floor = info->hit_floor || ((hit_mask & KCL_MASK_FLOOR) != 0);

    if (is_wall) {
        MkwVec3 w_nrm = info->wall_nrm;
        if (!is_floor && mkw_bit_on(&k->st, MK_ST_HWG) &&
            mkw_v3_dot(k->st.soft_wall_nrm, w_nrm) < 0.3f) {
            return true;
        }

        /* Per-hitbox perpendicularity disabled: cross-hitbox perp caused t01 f841 & t03 f656
         * wall-grind drift, and per-hitbox perp=0.047 at t03 f650 caused f652 divergence. */
        (void)0;

        bool skip_walls = false;
        cd->wall_nrm = mkw_v3_add(cd->wall_nrm, w_nrm);
        if (info->hit_wall3) {
            cd->wall3_nrm = mkw_v3_add(cd->wall3_nrm, info->wall3_nrm);
        }
        if (info->hit_soft_wall) {
            cd->soft_wall_nrm = mkw_v3_add(cd->soft_wall_nrm, info->soft_wall_nrm);
        }

        if (hit_mask & KCL_MASK_ANY_INVISIBLE_WALL) {
            cd->b_invisible_wall = true;
            if ((hit_mask & KCL_MASK_VISIBLE_WALL) == 0) {
                cd->b_invisible_wall_only = true;
                if (hit_mask & KCL_BIT(KCL_HALFPIPE_INVIS_WALL)) {
                    skip_walls = true;
                }
            }
        }

        if (!skip_walls) {
            if (hit_mask & KCL_BIT(KCL_WALL2)) {
                cd->b_wall3 = true;
            } else {
                cd->b_wall = true;
            }
        }
    }

    if (is_floor) {
        cd->floor_nrm = mkw_v3_add(cd->floor_nrm, info->floor_nrm);
        cd->b_floor = true;
    }

    MkwVec3 toff = info->tangent_off;
    *min_off = col_v3_min(*min_off, toff);
    *max_off = col_v3_max(*max_off, toff);
    toff = mkw_v3_norm(toff, NULL);

    *pos_rel = mkw_v3_add(*pos_rel, hb_rel_pos);
    *pos_rel = mkw_v3_add(*pos_rel, mkw_v3_scale(toff, -hb_radius));
    (*count)++;

    return false;
}

/* KartCollide::applyBodyCollision() */
static MK_HD void apply_body_collision(MkwKart *k, BodyColData *cd, MkwVec3 movement,
                                       MkwVec3 pos_rel, int32_t count) {
    k->dyn.pos = mkw_v3_add(k->dyn.pos, movement);

    if (!cd->b_floor && (cd->b_wall || cd->b_wall3)) {
        cd->movement = movement;
    }

    float avg_factor = 1.0f / (float)count;
    MkwVec3 avg_rel_pos = mkw_v3_scale(pos_rel, avg_factor);
    cd->rot_factor *= avg_factor;

    MkwVec3 scaled_ang_vel0 = mkw_v3_scale(k->dyn.ang_vel0, k->dyn.ang_vel0_factor);
    MkwVec3 local_rel_pos = col_q_rotate_inv(k->dyn.main_rot, avg_rel_pos);
    MkwVec3 rot_vel = mkw_v3_cross(scaled_ang_vel0, local_rel_pos);
    rot_vel = mkw_q_rotate(k->dyn.main_rot, rot_vel);
    rot_vel = mkw_v3_add(rot_vel, k->dyn.ext_vel);

    cd->vel = rot_vel;
    cd->rel_pos = avg_rel_pos;

    if (cd->b_floor) {
        float int_vel_y = k->dyn.int_vel.y;
        if (int_vel_y > 0.0f) {
            cd->vel.y += int_vel_y;
        }
        cd->floor_nrm = mkw_v3_norm(cd->floor_nrm, NULL);
    }
}

/* KartCollide::applyRebound() */
static MK_HD void apply_rebound(MkwKart *k, const BodyColData *cd, float rebound_scalar,
                                float rebound_vel_amt, bool lock_xz, bool add_ext_vel_y) {
    if (!cd->b_floor && !cd->b_wall && !cd->b_wall3) {
        return;
    }

    MkwVec3 col_dir = mkw_v3_norm(mkw_v3_add(cd->floor_nrm, cd->wall_nrm), NULL);
    float normal_vel = mkw_v3_dot(cd->vel, col_dir);
    if (normal_vel >= 0.0f) {
        return;
    }

    MkwMat34 rot_mat = col_m34_from_q(k->dyn.main_rot);
    MkwMat34 rot_t = col_m34_transpose33(&rot_mat);
    MkwMat34 tmp = col_m34_mul33(&rot_mat, &k->dyn.inv_inertia_tensor);
    MkwMat34 rt_mat = col_m34_mul33(&tmp, &rot_t);

    MkwVec3 rel_pos = cd->rel_pos;
    if (lock_xz) {
        rel_pos.x = 0.0f;
        rel_pos.z = 0.0f;
    }

    MkwVec3 torque = mkw_m34_mul_vec(&rt_mat, mkw_v3_cross(rel_pos, col_dir));
    float denom = 1.0f + mkw_v3_dot(col_dir, mkw_v3_cross(torque, rel_pos));
    float normal_impulse = (-normal_vel * (1.0f + rebound_vel_amt)) / denom;

    MkwVec3 tan_dir = mkw_v3_cross(mkw_v3_cross(col_dir, mkw_v3_scale(cd->vel, -1.0f)), col_dir);
    tan_dir = mkw_v3_norm(tan_dir, NULL);

    float max_tan_impulse = rebound_scalar * col_absf(normal_impulse);
    float tan_impulse = (normal_impulse * mkw_v3_dot(cd->vel, tan_dir)) / normal_vel;

    float clamped_tan = tan_impulse;
    if (max_tan_impulse < col_absf(tan_impulse)) {
        clamped_tan = (tan_impulse < 0.0f) ? -max_tan_impulse : max_tan_impulse;
    }

    MkwVec3 impulse = mkw_v3_add(mkw_v3_scale(col_dir, normal_impulse),
                                 mkw_v3_scale(tan_dir, clamped_tan));

    float impulse_y = impulse.y;
    if (!add_ext_vel_y) {
        impulse_y = 0.0f;
    } else if (cd->b_floor) {
        float vel_y = k->dyn.int_vel.y;
        if (vel_y > 0.0f) {
            vel_y += k->dyn.ext_vel.y;
            if (vel_y < 0.0f) {
                k->dyn.ext_vel.y = vel_y;
            }
        }
    }

    float prev_ext_vel_y = k->dyn.ext_vel.y;
    MkwVec3 ext_vel_add = {impulse.x, impulse_y, impulse.z};
    k->dyn.ext_vel = mkw_v3_add(k->dyn.ext_vel, ext_vel_add);

    if (prev_ext_vel_y < 0.0f && k->dyn.ext_vel.y > 0.0f && k->dyn.ext_vel.y < 10.0f) {
        k->dyn.ext_vel.y = 0.0f;
    }

    MkwVec3 world_ang_delta = mkw_m34_mul_vec(&rt_mat, mkw_v3_cross(rel_pos, impulse));
    MkwVec3 local_ang_delta = col_q_rotate_inv(k->dyn.main_rot, world_ang_delta);
    local_ang_delta.y = 0.0f;
    k->dyn.ang_vel0 = mkw_v3_add(k->dyn.ang_vel0, local_ang_delta);
}

/* KartCollide::calcRebound() */
static MK_HD void calc_rebound(MkwKart *k, const BodyColData *cd) {
    float rebound_vel_add = 0.05f;
    if (mkw_bit_on(&k->st, MK_ST_AFTER_RESPAWN) ||
        mkw_bit_on(&k->st, MK_ST_BOOST) ||
        mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER) ||
        mkw_bit_on(&k->st, 44) || /* ZipperInvisibleWall */
        mkw_bit_on(&k->st, 75) || /* NoSparkInvisibleWall */
        mkw_bit_on(&k->st, MK_ST_HALFPIPE_RAMP)) {
        rebound_vel_add = 0.0f;
    }

    bool reset_xz = (rebound_vel_add > 0.0f) &&
                    mkw_bit_on(&k->st, MK_ST_AIRTIME_OVER_20) &&
                    (k->dyn.vel.y < -50.0f);

    float rebound_scalar = mkw_bit_on(&k->st, MK_ST_IN_ACTION) ? 0.3f : 0.01f;
    apply_rebound(k, cd, rebound_scalar, rebound_vel_add, reset_xz, !mkw_bit_on(&k->st, 86));
}

/* KartCollide::applySomeFloorMoment() */
static inline MK_HD void apply_some_floor_moment(MkwKart *k, const MkwMat34 *world_inertia,
                                                 float down, float rate,
                                                 MkwVec3 rel_pos, MkwVec3 col_vel, MkwVec3 floor_nrm,
                                                 MkwVec3 forward, MkwVec3 next_dir, MkwVec3 speed,
                                                 bool apply_xz, bool apply_y, bool apply_ang) {
    float vel_dot_nrm = mkw_v3_dot(col_vel, floor_nrm);
    if (vel_dot_nrm >= 0.0f) {
        return;
    }

    MkwVec3 cross_vec = mkw_v3_cross(rel_pos, floor_nrm);
    cross_vec = mkw_m34_mul_vec(world_inertia, cross_vec);
    cross_vec = mkw_v3_cross(cross_vec, rel_pos);

    float scalar = -vel_dot_nrm / (1.0f + mkw_v3_dot(floor_nrm, cross_vec));
    MkwVec3 neg_speed = mkw_v3_scale(speed, -1.0f);
    cross_vec = mkw_v3_cross(mkw_v3_cross(floor_nrm, neg_speed), floor_nrm);

    if (COL_EPS >= mkw_v3_sqlen(cross_vec)) {
        return;
    }

    cross_vec = mkw_v3_norm(cross_vec, NULL);
    float speed_dot = col_minf(0.0f, mkw_v3_dot(speed, cross_vec));
    cross_vec = mkw_v3_scale(cross_vec, (scalar * speed_dot) / vel_dot_nrm);

    MkwVec3 proj = mkw_v3_proj(cross_vec, forward);
    MkwVec3 rej = mkw_v3_sub(cross_vec, proj);

    float proj_norm = mkw_v3_len(proj);
    float rej_norm = mkw_v3_len(rej);
    float proj_norm_c = proj_norm;
    float rej_norm_c = rej_norm;

    float max_p = down * col_absf(scalar);
    if (max_p < col_absf(proj_norm)) {
        proj_norm_c = (proj_norm < 0.0f) ? -max_p : max_p;
    }

    float max_r = rate * col_absf(scalar);
    if (col_absf(rej_norm) > max_r) {
        rej_norm_c = (rej_norm < 0.0f) ? -max_r : max_r;
    }

    if (mkw_v3_sqlen(proj) > COL_EPS) {
        proj = mkw_v3_scale(proj, proj_norm_c / proj_norm);
    }
    if (mkw_v3_sqlen(rej) > COL_EPS) {
        rej = mkw_v3_scale(rej, rej_norm_c / rej_norm);
    }

    MkwVec3 sum = mkw_v3_add(proj, rej);
    MkwVec3 sum_orig = sum;

    if (!apply_xz) {
        sum.x = 0.0f;
        sum.z = 0.0f;
    }
    if (!apply_y) {
        sum.y = 0.0f;
    }

    sum = mkw_v3_rej(sum, next_dir);
    k->dyn.ext_vel = mkw_v3_add(k->dyn.ext_vel, sum);

    if (apply_ang) {
        MkwVec3 rotation = mkw_v3_cross(rel_pos, sum_orig);
        MkwVec3 rot2 = col_q_rotate_inv(k->dyn.main_rot, mkw_m34_mul_vec(world_inertia, rotation));
        rot2.y = 0.0f;
        if (!apply_xz) {
            rot2.x = 0.0f;
        }
        k->dyn.ang_vel0 = mkw_v3_add(k->dyn.ang_vel0, rot2);
    }
}

/* KartCollide::calcLeanCollision() */
static MK_HD void calc_lean_collision(MkwKart *k, const MkwCourse *c, bool check_dir) {
    const uint32_t non_dir_mask = KCL_MASK_NON_DIRECTIONAL & (KCL_MASK_WALL | KCL_BIT(KCL_SOLID_OOB));
    const float inf = 1e30f;

    MkwVec3 prev_pos = check_dir ? k->phys.pos : (MkwVec3){inf, inf, inf};
    uint32_t type_mask = check_dir ? KCL_MASK_DIRECTIONAL : non_dir_mask;
    float radius = check_dir ? 80.0f : 100.0f;
    float scalar = -k->param.bsp.initial_y_pos * 0.3f;

    MkwVec3 scaled_pos = mkw_v3_add(k->dyn.pos, mkw_v3_scale(k->phys.y_axis, scalar));
    MkwVec3 back = mkw_q_rotate(k->dyn.main_rot, (MkwVec3){0.0f, 0.0f, 1.0f});

    k->col.extra_f[1] += (mkw_v3_dot(back, k->move.smoothed_up) - k->col.extra_f[1]) * 0.3f;

    float fc = k->phys.extra_f[0];
    float back_scalar = k->col.extra_f[1] * -fc * 1.8f;
    scaled_pos = mkw_v3_add(scaled_pos, mkw_v3_scale(back, back_scalar));

    MkwVec3 push;
    MkwColInfo info;
    mkw_kcl_check_sphere_full_push(&c->kcl, scaled_pos, prev_pos, radius, type_mask, &push, &info);

    uint32_t hit_mask = info.surface_flags;
    if (hit_mask == 0 && !info.hit_wall && !info.hit_wall3 && !info.hit_floor) {
        return;
    }

    if (check_dir) {
        calc_triggers(k, c, scaled_pos, prev_pos, radius, hit_mask, info.floor_attr);
    } else {
        if ((hit_mask & KCL_MASK_WALL) || info.hit_wall || info.hit_wall3) {
            k->col.surface_flags |= SURF_WALL;
        }
        if (hit_mask & KCL_BIT(KCL_SOLID_OOB)) {
            k->col.surface_flags |= SURF_SOLID_OOB;
        }
    }
}

/* KartCollide::calcFloorEffect() */
static MK_HD void calc_floor_effect(MkwKart *k, const MkwCourse *c) {
    k->col.extra_f[3] = 0.0f; /* m_sumFloorBottomHeight */
    k->col.surface_flags &= ~(SURF_WALL | SURF_SOLID_OOB | SURF_BOOST_RAMP |
                              SURF_OFFROAD | SURF_TRICKABLE | SURF_NOT_TRICKABLE |
                              SURF_END_HALFPIPE);
    k->col.extra_f[2] = 0.0f; /* m_sumSoftwallBottomHeight */
    k->col.extra_i[3] = 0;    /* m_numFloorOnlyCollisions */
    k->col.extra_i[2] = 0;    /* m_numSoftWallCollisions */

    calc_lean_collision(k, c, false);

    if (k->col.extra_i[0] >= 3 &&
        (k->col.surface_flags & SURF_SOLID_OOB) &&
        !(k->col.surface_flags & SURF_WALL)) {
        activate_oob(k);
    }

    calc_lean_collision(k, c, true);

    if (k->col.surface_flags & SURF_SOLID_OOB) {
        int32_t t = k->col.extra_i[0] + 1;
        k->col.extra_i[0] = (t > 3) ? 3 : t;
    } else {
        k->col.extra_i[0] = 0;
    }

    if (mkw_bit_on(&k->st, MK_ST_WALL3_COLLISION) || mkw_bit_on(&k->st, MK_ST_WALL_COLLISION)) {
        MkwVec3 push;
        MkwColInfo info;
        const float inf = 1e30f;
        mkw_kcl_check_sphere_full_push(&c->kcl, k->dyn.pos, (MkwVec3){inf, inf, inf},
                                       k->phys.bounding_radius, KCL_BIT(KCL_FALL_BOUNDARY),
                                       &push, &info);
        if (info.surface_flags & KCL_BIT(KCL_FALL_BOUNDARY)) {
            calc_fall_boundary(k, info.surface_flags, info.floor_attr, true);
        }
    }
}

/* KartCollide::calcBodyCollision() */
static MK_HD void calc_body_collision(MkwKart *k, const MkwCourse *c, BodyColData *cd,
                                      float total_scale, float sink_depth, MkwQuat rot) {
    memset(cd, 0, sizeof(*cd));
    cd->speed_factor = 1.0f;
    cd->closest_floor_attr = 0xFFFFu;
    cd->closest_wall_attr = 0xFFFFu;

    MkwVec3 pos_rel = {0.0f, 0.0f, 0.0f};
    MkwVec3 min_off = {0.0f, 0.0f, 0.0f};
    MkwVec3 max_off = {0.0f, 0.0f, 0.0f};
    int32_t count = 0;
    bool had_collision = false;

    for (int i = 0; i < 16; ++i) {
        const MkwBspHitbox *hb = &k->param.bsp.hitboxes[i];
        if (hb->enable == 0) continue;

        uint32_t flags = (hb->walls_only != 0) ? KCL_MASK_BODY_WALLS_ONLY : KCL_MASK_BODY_COLLIDABLE;
        float radius = hb->radius * total_scale;

        MkwVec3 scaled_pos = {hb->pos.x, hb->pos.y + sink_depth, hb->pos.z};
        MkwVec3 hb_rel_pos = mkw_q_rotate(rot, scaled_pos);
        MkwVec3 hb_world_pos = mkw_v3_add(hb_rel_pos, k->dyn.pos);

        k->phys.hitbox_rel_pos[i] = hb_rel_pos;
        k->phys.hitbox_pos[i] = hb_world_pos;

        MkwVec3 push;
        MkwColInfo info;
        float perp = 0.0f;
        mkw_kcl_check_sphere_full_push_cached(&c->kcl, hb_world_pos, k->phys.hitbox_last_pos[i],
                                              radius, flags, k->dyn.pos, 250.0f,
                                              &push, &info, &perp);

        bool collided = info.hit_floor || info.hit_wall || info.hit_wall3 ||
                        info.hit_soft_wall || (info.surface_flags != 0) ||
                        (mkw_v3_sqlen(info.tangent_off) > 0.0f);
        if (collided) {
            /* Kinoko sets CourseColMgr::setNoBounceWallInfo(&noBounceWallInfo) for wallsOnly
             * hitboxes and discards it, so soft-wall hits do not populate colInfo/maskOut,
             * yet checkSphereCachedFullPush still returns collided=true. */
            if (hb->walls_only != 0 && info.hit_soft_wall) {
                info.hit_soft_wall = 0;
                info.soft_wall_nrm = (MkwVec3){0.0f, 0.0f, 0.0f};
            }
            float dummy_perp = 0.0f;
            if (!accumulate_body_collision(k, cd, hb_rel_pos, radius, &min_off, &max_off,
                                           &pos_rel, &count, &info, &dummy_perp)) {
                had_collision = true;
                process_body(k, c, cd, i, hb_world_pos, radius, &info, perp);
            }
        }
    }

    if (had_collision) {
        MkwVec3 movement = mkw_v3_add(min_off, max_off);
        apply_body_collision(k, cd, movement, pos_rel, count);
    } else {
        cd->speed_factor = 1.0f;
        cd->rot_factor = 1.0f;
    }
}

/* KartSub::addFloor() */
static MK_HD void add_floor(MkwKart *k, const BodyColData *cd) {
    k->col.floor_col_count++;
    if (cd->b_has_road_vel) {
        k->col.moving_obj_col_count++;
        k->col.obj_vel = mkw_v3_add(k->col.obj_vel, cd->road_vel);
    }
    if (cd->b_moving_water_momentum || cd->b_moving_water_decay_speed) {
        k->col.moving_water_col_count++;
    }
}

/* KartState::calcCollisions() + KartSub::tryEndHWG() */
static MK_HD void update_collision_status(MkwKart *k, const BodyColData *cd, bool was_touching_ground) {
    bool was_wall_collision = mkw_bit_on(&k->st, MK_ST_WALL_COLLISION) ||
                              mkw_bit_on(&k->st, MK_ST_WALL3_COLLISION);

    mkw_bit_clr(&k->st, MK_ST_WALL3_COLLISION);
    mkw_bit_clr(&k->st, MK_ST_WALL_COLLISION);
    mkw_bit_clr(&k->st, MK_ST_VEHICLE_BODY_FLOOR_COL);
    mkw_bit_clr(&k->st, MK_ST_ANY_WHEEL_COL);
    mkw_bit_clr(&k->st, MK_ST_ALL_WHEELS_COL);
    mkw_bit_clr(&k->st, MK_ST_TOUCHING_GROUND);
    mkw_bit_clr(&k->st, MK_ST_WALL_COL_START);
    mkw_bit_clr(&k->st, MK_ST_GROUND_START);
    mkw_bit_clr(&k->st, MK_ST_AIR_START);
    mkw_bit_clr(&k->st, MK_ST_AIRTIME_OVER_20);

    if (k->st.hwg_timer > 0) {
        if (--k->st.hwg_timer == 0) {
            mkw_bit_clr(&k->st, MK_ST_SOFT_WALL_SUSP);
            mkw_bit_clr(&k->st, MK_ST_SOFT_WALL_PUSH);
        }
    }

    k->st.top = (MkwVec3){0.0f, 0.0f, 0.0f};
    bool soft_wall_collision = false;
    int32_t num_sw = k->col.extra_i[2];
    int32_t num_fl = k->col.extra_i[3];

    if (num_sw > 0) {
        if (num_fl == 0) {
            soft_wall_collision = true;
        } else {
            float avg_sw = k->col.extra_f[2] / (float)num_sw;
            float avg_fl = k->col.extra_f[3] / (float)num_fl;
            if (avg_sw - avg_fl >= 40.0f) {
                mkw_bit_clr(&k->st, MK_ST_SOFT_WALL_UNLOCK_ROT);
            } else {
                soft_wall_collision = true;
            }
        }
    }

    uint16_t wheel_collisions = 0;
    uint16_t effective_soft_wall_count = 0;
    MkwVec3 wall_nrm = {0.0f, 0.0f, 0.0f};
    bool trickable = cd->b_trickable;
    bool has_boost_ramp = cd->b_has_boost_ramp;
    int16_t boost_ramp_type = cd->boost_ramp_variant;

    uint16_t tire_count = k->param.tire_count;
    if (tire_count > 4) tire_count = 4;
    for (uint16_t i = 0; i < tire_count; ++i) {
        if (k->wheels[i].has_floor) {
            k->st.top = mkw_v3_add(k->st.top, k->wheels[i].floor_nrm);
            if (k->wheels[i].kcl_attr & KCL_ATTR_TRICKABLE) {
                trickable = true;
                k->col.surface_flags |= SURF_TRICKABLE;
            } else {
                k->col.surface_flags |= SURF_NOT_TRICKABLE;
            }
            if (k->wheels[i].col_flags & KCL_BIT(KCL_BOOST_PAD)) {
                k->st.extra_i[1] |= 1;
            }
            if (k->wheels[i].col_flags & KCL_BIT(KCL_BOOST_RAMP)) {
                k->st.extra_i[1] |= 2;
                has_boost_ramp = true;
                k->col.surface_flags |= (SURF_BOOST_RAMP | SURF_TRICKABLE);
                if ((k->wheels[i].kcl_attr & 0x1Fu) == KCL_BOOST_RAMP) {
                    boost_ramp_type = (int16_t)((k->wheels[i].kcl_attr >> 5) & 7u);
                } else if (k->col.extra_i[6] & (1 << 11)) {
                    boost_ramp_type = (int16_t)((k->col.extra_i[6] >> 8) & 7);
                }
            } else {
                k->col.surface_flags |= SURF_NOT_TRICKABLE;
            }
            if (k->wheels[i].kcl_attr & KCL_ATTR_REJECT_ROAD) {
                mkw_bit_set(&k->st, MK_ST_REJECT_ROAD);
            }
            if (k->wheels[i].col_flags & (KCL_BIT(KCL_STICKY_ROAD) | KCL_BIT(KCL_MOVING_WATER))) {
                mkw_bit_set(&k->st, MK_ST_STICKY_ROAD);
            }
            if (k->wheels[i].col_flags & KCL_BIT(KCL_HALFPIPE_RAMP)) {
                mkw_bit_set(&k->st, MK_ST_HALFPIPE_RAMP);
                k->st.extra_i[3] = 2;
                if ((k->wheels[i].kcl_attr & 0x1Fu) == KCL_HALFPIPE_RAMP &&
                    ((k->wheels[i].kcl_attr >> 5) & 7u) == 1u) {
                    k->st.extra_i[1] |= 1;
                }
            }
            if (k->wheels[i].col_flags & KCL_BIT(KCL_JUMP_PAD)) {
                if (!mkw_bit_on(&k->st, MK_ST_JUMP_PAD) && !mkw_bit_on(&k->st, 55)) {
                    if ((k->wheels[i].kcl_attr & 0x1Fu) == KCL_JUMP_PAD) {
                        k->st.jump_pad_type = (int16_t)((k->wheels[i].kcl_attr >> 5) & 7u);
                    }
                    k->st.extra_i[1] |= 4;
                }
                trickable = true;
            }
            wheel_collisions++;
        }
        if (soft_wall_collision && (k->wheels[i].has_wall & 2)) {
            effective_soft_wall_count++;
        }
    }
    if (soft_wall_collision) {
        wall_nrm.x += k->dyn.extra_f[3];
        wall_nrm.y += k->dyn.extra_f[4];
        wall_nrm.z += k->dyn.extra_f[5];
    }
    if (has_boost_ramp) {
        k->st.boost_ramp_type = boost_ramp_type;
    } else if (cd->b_floor || wheel_collisions > 0) {
        k->st.boost_ramp_type = -1;
    }

    if (wheel_collisions > 0) {
        mkw_bit_set(&k->st, MK_ST_ANY_WHEEL_COL);
        if (wheel_collisions == tire_count) {
            mkw_bit_set(&k->st, MK_ST_ALL_WHEELS_COL);
        }
    }

    if (cd->b_floor) {
        mkw_bit_set(&k->st, MK_ST_VEHICLE_BODY_FLOOR_COL);
        k->st.top = mkw_v3_add(k->st.top, cd->floor_nrm);
        if (cd->b_trickable) {
            trickable = true;
        }
    }

    bool body_soft_wall_collision = false;
    if (soft_wall_collision && cd->b_soft_wall) {
        body_soft_wall_collision = true;
        effective_soft_wall_count++;
        wall_nrm = mkw_v3_add(wall_nrm, cd->wall_nrm);
    }

    if (k->st.wall_bonk_timer > 0) {
        k->st.wall_bonk_timer--;
    }

    bool hwg = false;
    bool skip_invis_wall = cd->b_invisible_wall_only && (k->st.extra_i[3] > 0);
    if (k->st.extra_i[3] > 0) k->st.extra_i[3]--;
    if ((cd->b_wall || cd->b_wall3) && !skip_invis_wall) {
        if (cd->b_wall) {
            mkw_bit_set(&k->st, MK_ST_WALL_COLLISION);
        }
        if (cd->b_wall3) {
            mkw_bit_set(&k->st, MK_ST_WALL3_COLLISION);
        }
        if (!was_wall_collision) {
            mkw_bit_set(&k->st, MK_ST_WALL_COL_START);
        }
        k->st.wall_bonk_timer = 2;

        if (k->st.hwg_timer == 0 && cd->movement.y > 1.0f) {
            MkwVec3 mov = mkw_v3_norm(cd->movement, NULL);
            MkwVec3 wn_in = mkw_v3_norm(cd->wall_nrm, NULL);
            if (mov.y > 0.8f && wn_in.y > 0.85f &&
                (mov.x * wn_in.x + mov.z * wn_in.z < 0.0f || k->phys.extra_f[1] >= 1.0f)) {
                MkwVec3 wn = {wn_in.x, 0.0f, wn_in.z};
                float wn_len = 0.0f;
                wn = mkw_v3_norm(wn, &wn_len);
                wall_nrm = wn;
                if (wn_len < 0.05f) {
                    wall_nrm = (MkwVec3){mov.x, 0.0f, mov.z};
                }
                hwg = true;
            }
        }
    }

    if (cd->b_invisible_wall && mkw_bit_on(&k->st, MK_ST_HALFPIPE_RAMP) &&
        !(k->col.surface_flags & SURF_END_HALFPIPE)) {
        mkw_bit_set(&k->st, 44); /* ZipperInvisibleWall */
    }

    if (effective_soft_wall_count > 0 || hwg) {
        mkw_bit_set(&k->st, MK_ST_SOFT_WALL_SUSP);
        k->st.soft_wall_nrm = mkw_v3_norm(wall_nrm, NULL);
        if (effective_soft_wall_count > 0 && !mkw_bit_on(&k->st, MK_ST_HOP)) {
            mkw_bit_set(&k->st, MK_ST_SOFT_WALL_UNLOCK_ROT);
        }
        if (hwg) {
            mkw_bit_set(&k->st, MK_ST_HWG);
        }
        if (body_soft_wall_collision || hwg || k->param.is_bike) {
            mkw_bit_set(&k->st, MK_ST_SOFT_WALL_PUSH);
            k->st.hwg_timer = hwg ? 20 : 10;
        }
    }

    if (k->st.trickable_timer > 0) {
        k->st.trickable_timer--;
    }

    if (wheel_collisions < 1 && !cd->b_floor) {
        if (was_touching_ground) {
            mkw_bit_set(&k->st, MK_ST_AIR_START);
        }
        if (++k->st.airtime > 20) {
            mkw_bit_set(&k->st, MK_ST_AIRTIME_OVER_20);
        }
    } else {
        k->st.top = mkw_v3_norm(k->st.top, NULL);
        mkw_bit_set(&k->st, MK_ST_TOUCHING_GROUND);
        mkw_bit_clr(&k->st, MK_ST_AFTER_CANNON);
        if (trickable) {
            k->st.trickable_timer = 3;
        }
        mkw_bit_chg(&k->st, MK_ST_TRICKABLE, k->st.trickable_timer > 0);
        if (!was_touching_ground) {
            mkw_bit_set(&k->st, MK_ST_GROUND_START);
        }
        k->st.airtime = 0;
    }

    /* KartSub::tryEndHWG() moved to end of move_calc_rotation in move.c */
}

MK_HD void mkw_collide_init(MkwKart *k) {
    memset(&k->col, 0, sizeof(k->col));
    k->col.col_speed_factor = 1.0f;
    k->col.col_rot_factor = 1.0f;
    k->col.extra_f[0] = 0.8f; /* m_floorMomentScalar */

    MkwVec3 max_ext = {0.0f, 0.0f, 0.0f};
    for (int i = 0; i < 16; ++i) {
        const MkwBspHitbox *hb = &k->param.bsp.hitboxes[i];
        if (hb->enable == 0) continue;
        float ax = col_absf(hb->pos.x) + hb->radius;
        float ay = col_absf(hb->pos.y) + hb->radius;
        float az = col_absf(hb->pos.z) + hb->radius;
        if (ax > max_ext.x) max_ext.x = ax;
        if (ay > max_ext.y) max_ext.y = ay;
        if (az > max_ext.z) max_ext.z = az;
    }

    float max_comp = max_ext.z;
    if (max_ext.x <= max_ext.y) {
        if (max_ext.z < max_ext.y) max_comp = max_ext.y;
    } else if (max_ext.z < max_ext.x) {
        max_comp = max_ext.x;
    }

    k->phys.bounding_radius = max_comp;
    k->phys.extra_f[0] = max_ext.z * 0.5f; /* fc */
    k->phys.extra_f[1] = 0.0f; /* KartCollide::m_colPerpendicularity */
}

MK_HD void mkw_collide_set_hitbox_last_pos(MkwKart *k) {
    const MkwVec3 unit_scale = {1.0f, 1.0f, 1.0f};
    MkwMat34 pose;
    mkw_m34_from_qt(&pose, k->dyn.full_rot, k->dyn.pos);
    set_hitbox_last_pos(k, unit_scale, &pose);
}

MK_HD void mkw_collide_update_status(MkwKart *k) {
    mkw_bit_clr(&k->st, 44); /* ZipperInvisibleWall: cleared in KartState::resetFlags() before calcCollisions() */
    calc_before_respawn_and_shrink(k);

    int32_t cd_flags = k->col.extra_i[6];
    BodyColData cd;
    memset(&cd, 0, sizeof(cd));
    cd.floor_nrm = k->col.floor_nrm;
    cd.wall_nrm = k->col.wall_nrm;
    cd.wall3_nrm = k->col.wall3_nrm;
    cd.soft_wall_nrm = k->col.soft_wall_nrm;
    cd.movement = (k->col.moving_obj_col_count == 0) ? k->col.obj_vel : k->col.movement;
    cd.b_floor = (cd_flags & (1 << 0)) != 0;
    cd.b_wall = (cd_flags & (1 << 1)) != 0;
    cd.b_wall3 = (cd_flags & (1 << 2)) != 0;
    cd.b_soft_wall = (cd_flags & (1 << 3)) != 0;
    cd.b_invisible_wall_only = (cd_flags & (1 << 4)) != 0;
    cd.b_trickable = (cd_flags & (1 << 5)) != 0;
    cd.b_invisible_wall = (cd_flags & (1 << 7)) != 0;
    cd.b_has_boost_ramp = (cd_flags & (1 << 11)) != 0;
    cd.boost_ramp_variant = (int16_t)((cd_flags >> 8) & 7);

    bool was_touching_ground = mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND);
    update_collision_status(k, &cd, was_touching_ground);
}

MK_HD void mkw_collide_calc(MkwKart *k, const MkwCourse *c) {
    const MkwVec3 unit_scale = {1.0f, 1.0f, 1.0f};

    if (!k->col.extra_i[7]) {
        MkwMat34 init_pose;
        mkw_m34_from_qt(&init_pose, k->dyn.full_rot, k->dyn.pos);
        set_hitbox_last_pos(k, unit_scale, &init_pose);
    }

    k->col.movement = (k->col.obj_wall_flags != 0) ? k->col.obj_tangent_off : (MkwVec3){0.0f, 0.0f, 0.0f};
    k->col.floor_col_count = 0;
    k->col.wall_col_count = 0;
    k->col.moving_obj_col_count = 0;
    k->col.moving_water_col_count = 0;
    k->col.obj_vel = (MkwVec3){0.0f, 0.0f, 0.0f};

    /* SoftWallPush / HWG positional push */
    if (mkw_bit_on(&k->st, MK_ST_SOFT_WALL_PUSH)) {
        MkwVec3 sw_dir = k->st.soft_wall_nrm;
        float speed_factor = 5.0f;
        MkwVec3 eff_speed;
        if (mkw_bit_on(&k->st, MK_ST_HWG)) {
            speed_factor = 10.0f;
            eff_speed = sw_dir;
        } else {
            MkwVec3 n = k->move.smoothed_up;
            if (col_absf(mkw_v3_dot(sw_dir, n)) == 1.0f) {
                eff_speed = (MkwVec3){0.0f, 0.0f, 0.0f};
            } else {
                float _x = (n.z * sw_dir.x - n.x * sw_dir.z) * n.z - (n.x * sw_dir.y - n.y * sw_dir.x) * n.y;
                float _y = (n.x * sw_dir.y - n.y * sw_dir.x) * n.x - (n.y * sw_dir.z - n.z * sw_dir.y) * n.z;
                float _z = (n.y * sw_dir.z - n.z * sw_dir.y) * n.y - (n.z * sw_dir.x - n.x * sw_dir.z) * n.x;
                eff_speed = mkw_v3_norm((MkwVec3){_x, _y, _z}, NULL);
            }
            float dot_up = mkw_v3_dot(sw_dir, n);
            if (dot_up < 0.0f) {
                speed_factor += -dot_up * 10.0f;
            }
        }
        eff_speed = mkw_v3_scale(eff_speed, speed_factor);
        k->dyn.pos = mkw_v3_add(k->dyn.pos, eff_speed);
        k->col.movement = mkw_v3_add(k->col.movement, eff_speed);
    }

    /* Side wall perpendicularity bounce */
    if ((k->col.extra_i[5] & 3) != 0 || k->col.extra_i[4] > 0) {
        MkwVec3 right = mkw_q_rotate(k->dyn.main_rot, (MkwVec3){1.0f, 0.0f, 0.0f});
        if ((k->col.extra_i[5] & 3) != 0) {
            float sign = (k->col.extra_i[5] & 2) ? 1.0f : -1.0f;
            k->col.extra_f[4] = sign * k->col.extra_f[5];
            k->col.extra_i[4] = 5;
        }
        MkwVec3 bounce = mkw_v3_scale(right, 2.0f * k->col.extra_f[4]);
        bounce.y = 0.0f;
        k->dyn.pos = mkw_v3_add(k->dyn.pos, bounce);
        k->col.movement = mkw_v3_add(k->col.movement, bounce);
    }
    if (k->col.extra_i[4] > 0) {
        k->col.extra_i[4]--;
    }

    /* KartBody::calcSinkDepth() */
    k->col.extra_f[6] += (k->col.extra_f[7] - k->col.extra_f[6]) * 0.1f;

    k->col.extra_f[3] = 0.0f; /* m_sumFloorBottomHeight */
    k->col.extra_f[2] = 0.0f; /* m_sumSoftwallBottomHeight */
    k->col.extra_i[3] = 0;    /* m_numFloorOnlyCollisions */
    k->col.extra_i[2] = 0;    /* m_numSoftWallCollisions */

    BodyColData cd;
    memset(&cd, 0, sizeof(cd));
    cd.speed_factor = 1.0f;

    if (!mkw_bit_on(&k->st, MK_ST_IN_CANNON)) {
        if (!mkw_bit_on(&k->st, COL_ST_ZIPPER_STICK)) {
            MkwQuat rot = (mkw_bit_on(&k->st, COL_ST_END_HALFPIPE) || mkw_bit_on(&k->st, COL_ST_ACTION_MID_ZIPPER))
                          ? k->dyn.main_rot : k->dyn.full_rot;
            calc_body_collision(k, c, &cd, 1.0f, k->col.extra_f[6], rot);
            bool existing_wall = cd.b_wall || cd.b_wall3;
            uint32_t obj_wflags = k->col.obj_wall_flags & ((1u << 1) | (1u << 2));
            bool new_wall = obj_wflags != 0;
            if (existing_wall || new_wall) {
                if (!existing_wall) {
                    cd.wall_nrm = k->col.obj_wall_nrm;
                    if (obj_wflags & (1u << 1)) cd.b_wall = true;
                    else if (obj_wflags & (1u << 2)) cd.b_wall3 = true;
                } else if (new_wall) {
                    cd.wall_nrm = mkw_v3_add(cd.wall_nrm, k->col.obj_wall_nrm);
                    if (obj_wflags & (1u << 1)) cd.b_wall = true;
                    else if (obj_wflags & (1u << 2)) cd.b_wall3 = true;
                }
                cd.wall_nrm = mkw_v3_norm(cd.wall_nrm, NULL);
            }
            calc_rebound(k, &cd);

            k->col.extra_f[7] = 3.0f * (float)cd.intensity;
            if (cd.b_wall || cd.b_wall3) {
                k->col.movement = mkw_v3_add(k->col.movement, cd.movement);
                k->col.wall_col_count++;
            }
        }

        calc_floor_effect(k, c);

        /* KartCollide::calcFloorMomentScalar() */
        if (mkw_bit_on(&k->st, MK_ST_IN_ACTION)) {
            k->col.extra_f[0] = 0.01f;
        } else {
            k->col.extra_f[0] = col_minf(k->col.extra_f[0] + 0.01f, 0.8f);
        }

        if (cd.b_floor) {
            add_floor(k, &cd);
        }
    }

    /* Copy BodyColData into MkwCollide fields for susp + post_susp */
    k->col.tangent_off = cd.tangent_off;
    k->col.floor_nrm = cd.floor_nrm;
    k->col.wall_nrm = cd.wall_nrm;
    k->col.wall3_nrm = cd.wall3_nrm;
    k->col.soft_wall_nrm = cd.soft_wall_nrm;
    k->col.rel_pos = cd.rel_pos;
    k->col.floor_kcl_attr = cd.closest_floor_attr;
    k->col.wall_kcl_attr = cd.closest_wall_attr;
    k->col.col_speed_factor = cd.speed_factor;
    k->col.col_rot_factor = cd.rot_factor;
    k->col.extra_f[5] = cd.col_perpendicularity;
    k->col.extra_i[5] = (cd.b_wall_at_left_closer ? 1 : 0) |
                        (cd.b_wall_at_right_closer ? 2 : 0);
    bool was_touching_ground = mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND);
    k->col.extra_i[6] = (cd.b_floor ? (1 << 0) : 0) |
                        (cd.b_wall ? (1 << 1) : 0) |
                        (cd.b_wall3 ? (1 << 2) : 0) |
                        (cd.b_soft_wall ? (1 << 3) : 0) |
                        (cd.b_invisible_wall_only ? (1 << 4) : 0) |
                        (cd.b_trickable ? (1 << 5) : 0) |
                        (was_touching_ground ? (1 << 6) : 0) |
                        (cd.b_invisible_wall ? (1 << 7) : 0) |
                        (cd.b_has_boost_ramp ? ((1 << 11) | (((int32_t)cd.boost_ramp_variant & 7) << 8)) : 0);
    k->dyn.extra_f[0] = cd.movement.x;
    k->dyn.extra_f[1] = cd.movement.y;
    k->dyn.extra_f[2] = cd.movement.z;
    if (k->col.moving_obj_col_count == 0) {
        k->col.obj_vel = cd.movement;
    }
}

MK_HD void mkw_collide_post_susp(MkwKart *k) {
    const MkwVec3 unit_scale = {1.0f, 1.0f, 1.0f};
    int32_t cd_flags = k->col.extra_i[6];

    BodyColData cd;
    memset(&cd, 0, sizeof(cd));
    cd.floor_nrm = k->col.floor_nrm;
    cd.wall_nrm = k->col.wall_nrm;
    cd.wall3_nrm = k->col.wall3_nrm;
    cd.soft_wall_nrm = k->col.soft_wall_nrm;
    cd.movement = (k->col.moving_obj_col_count == 0) ? k->col.obj_vel : k->col.movement;
    cd.b_floor = (cd_flags & (1 << 0)) != 0;
    cd.b_wall = (cd_flags & (1 << 1)) != 0;
    cd.b_wall3 = (cd_flags & (1 << 2)) != 0;
    cd.b_soft_wall = (cd_flags & (1 << 3)) != 0;
    cd.b_invisible_wall_only = (cd_flags & (1 << 4)) != 0;
    cd.b_trickable = (cd_flags & (1 << 5)) != 0;
    cd.b_invisible_wall = (cd_flags & (1 << 7)) != 0;
    cd.b_has_boost_ramp = (cd_flags & (1 << 11)) != 0;
    cd.boost_ramp_variant = (int16_t)((cd_flags >> 8) & 7);

    /* Wheel overtravel floor rebound (vehicle_comp was already applied to dyn.pos in mkw_susp_calc_all) */
    if (!mkw_bit_on(&k->st, MK_ST_SKIP_WHEEL_CALC)) {
        if (!cd.b_floor) {
            MkwVec3 vehicle_comp = mkw_v3_add(k->col.max_susp_overtravel, k->col.min_susp_overtravel);
            MkwVec3 pre_comp_pos = mkw_v3_sub(k->dyn.pos, vehicle_comp);
            MkwVec3 w_rel = {0.0f, 0.0f, 0.0f};
            MkwVec3 w_vel = {0.0f, 0.0f, 0.0f};
            MkwVec3 w_nrm = {0.0f, 0.0f, 0.0f};
            int32_t w_cnt = 0;
            uint16_t tire_cnt = k->param.tire_count;
            if (tire_cnt > 4) tire_cnt = 4;
            for (uint16_t i = 0; i < tire_cnt; ++i) {
                if (k->wheels[i].has_floor && k->wheels[i].extra_f[0] != 0.0f) {
                    w_rel = mkw_v3_add(w_rel, mkw_v3_sub(k->wheels[i].col_pos, pre_comp_pos));
                    w_vel = mkw_v3_add(w_vel, (MkwVec3){0.0f, -13.0f, 0.0f});
                    w_nrm = mkw_v3_add(w_nrm, k->wheels[i].floor_nrm);
                    w_cnt++;
                }
            }
            if (w_cnt > 0) {
                float s = 1.0f / (float)w_cnt;
                cd.rel_pos = mkw_v3_scale(w_rel, s);
                cd.vel = mkw_v3_scale(w_vel, s);
                cd.floor_nrm = mkw_v3_norm(w_nrm, NULL);
                cd.b_floor = true;
                k->col.floor_nrm = cd.floor_nrm;
                k->col.rel_pos = cd.rel_pos;
                k->col.extra_i[6] |= (1 << 0);
                calc_rebound(k, &cd);
            }
        }
    }

    /* Final pose sync + save hitbox_last_pos using updated pose for next frame */
    mkw_phys_update_pose(k);
    set_hitbox_last_pos(k, unit_scale, &k->phys.pose);

    (void)apply_some_floor_moment;
}

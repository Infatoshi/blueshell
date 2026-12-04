#include "mkw_sim.h"
#include <math.h>
#include <string.h>

/* KartDynamics + KartDynamicsBike + KartPhysics.
 * Reference: Kinoko game/kart/KartDynamics, KartPhysics */

#define MKW_EPS 1.1920929e-7f

static MK_HD MkwQuat q_conjugate(MkwQuat q) {
    return (MkwQuat){-q.x, -q.y, -q.z, q.w};
}

static MK_HD MkwVec3 q_rotate_inv(MkwQuat q, MkwVec3 v) {
    return mkw_q_rotate(q_conjugate(q), v);
}

static MK_HD MkwQuat q_mult_vec(MkwQuat q, MkwVec3 v) {
    return (MkwQuat){
        (q.w * v.x + q.y * v.z) - q.z * v.y,
        (q.w * v.y + q.z * v.x) - q.x * v.z,
        (q.w * v.z + q.x * v.y) - q.y * v.x,
        -(q.x * v.x + q.y * v.y + q.z * v.z)
    };
}

static MK_HD MkwQuat q_from_vecs(MkwVec3 from, MkwVec3 to) {
    float t0 = (mkw_v3_dot(from, to) + 1.0f) * 2.0f;
    if (t0 < 0.0f) t0 = 0.0f;
    t0 = mkw_sqrtf(t0);
    if (t0 <= MKW_EPS) {
        return mkw_q_ident();
    }
    float inv = 1.0f / t0;
    MkwVec3 c = mkw_v3_cross(from, to);
    return (MkwQuat){c.x * inv, c.y * inv, c.z * inv, t0 * 0.5f};
}

static MK_HD MkwQuat q_slerp_exact(MkwQuat a, MkwQuat b, float t) {
    float d = a.w * b.w + (a.x * b.x + a.y * b.y + a.z * b.z);
    if (d > 1.0f) d = 1.0f;
    if (d < -1.0f) d = -1.0f;
    int neg = d < 0.0f;
    if (neg) d = -d;

    float ac = mkw_acosf(d);
    float s = mkw_sinf(ac);
    float w0;
    if (fabsf(s) < 0.00001f) {
        w0 = 1.0f - t;
    } else {
        float inv_s = 1.0f / s;
        float tmp0 = t * ac;
        w0 = inv_s * mkw_sinf(ac - tmp0);
        t = inv_s * mkw_sinf(tmp0);
    }
    if (neg) t = -t;

    return (MkwQuat){
        w0 * a.x + t * b.x,
        w0 * a.y + t * b.y,
        w0 * a.z + t * b.z,
        w0 * a.w + t * b.w
    };
}

static MK_HD MkwVec3 v3_norm_kinoko(MkwVec3 v) {
    float sq = mkw_v3_sqlen(v);
    if (sq > MKW_EPS) {
        float l = mkw_sqrtf(sq);
        return mkw_v3_scale(v, 1.0f / l);
    }
    return v;
}

static MK_HD float clampf_local(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static MK_HD void dyn_set_inertia(MkwDynamics *d, MkwVec3 m, MkwVec3 n) {
    const float twelfth = 1.0f / 12.0f;
    float ix = twelfth * (m.y * m.y + m.z * m.z) + (n.y * n.y + n.z * n.z);
    float iy = twelfth * (m.z * m.z + m.x * m.x) + (n.z * n.z + n.x * n.x);
    float iz = twelfth * (m.x * m.x + m.y * m.y) + (n.x * n.x + n.y * n.y);

    d->inertia = (MkwVec3){ix, iy, iz};

    float mtx[3][3] = {
        {ix, 0.0f, 0.0f},
        {0.0f, iy, 0.0f},
        {0.0f, 0.0f, iz}
    };
    float det = ((((mtx[2][1] * (mtx[0][2] * mtx[1][0])) +
                   ((mtx[2][2] * (mtx[0][0] * mtx[1][1])) +
                    (mtx[2][0] * (mtx[0][1] * mtx[1][2])))) -
                  (mtx[0][2] * (mtx[2][0] * mtx[1][1]))) -
                 (mtx[2][2] * (mtx[1][0] * mtx[0][1]))) -
                (mtx[1][2] * (mtx[0][0] * mtx[2][1]));

    memset(&d->inv_inertia_tensor, 0, sizeof(d->inv_inertia_tensor));
    if (det == 0.0f) {
        d->inv_inertia_tensor.m[0][0] = 1.0f;
        d->inv_inertia_tensor.m[1][1] = 1.0f;
        d->inv_inertia_tensor.m[2][2] = 1.0f;
    } else {
        float inv_det = 1.0f / det;
        d->inv_inertia_tensor.m[0][0] = (mtx[1][1] * mtx[2][2] - mtx[2][1] * mtx[1][2]) * inv_det;
        d->inv_inertia_tensor.m[0][1] = -(mtx[0][1] * mtx[2][2] - mtx[2][1] * mtx[0][2]) * inv_det;
        d->inv_inertia_tensor.m[0][2] = (mtx[0][1] * mtx[1][2] - mtx[1][1] * mtx[0][2]) * inv_det;
        d->inv_inertia_tensor.m[1][0] = -(mtx[1][0] * mtx[2][2] - mtx[2][0] * mtx[1][2]) * inv_det;
        d->inv_inertia_tensor.m[1][1] = (mtx[0][0] * mtx[2][2] - mtx[2][0] * mtx[0][2]) * inv_det;
        d->inv_inertia_tensor.m[1][2] = -(mtx[0][0] * mtx[1][2] - mtx[0][2] * mtx[1][0]) * inv_det;
        d->inv_inertia_tensor.m[2][0] = (mtx[1][0] * mtx[2][1] - mtx[2][0] * mtx[1][1]) * inv_det;
        d->inv_inertia_tensor.m[2][1] = -(mtx[0][0] * mtx[2][1] - mtx[2][0] * mtx[0][1]) * inv_det;
        d->inv_inertia_tensor.m[2][2] = (mtx[0][0] * mtx[1][1] - mtx[1][0] * mtx[0][1]) * inv_det;
    }

    d->inv_inertia = (MkwVec3){
        d->inv_inertia_tensor.m[0][0],
        d->inv_inertia_tensor.m[1][1],
        d->inv_inertia_tensor.m[2][2]
    };
}

static MK_HD float compute_bounding_radius(const MkwBspHitbox hitboxes[16]) {
    MkwVec3 mx = {0.0f, 0.0f, 0.0f};
    for (int i = 0; i < 16; i++) {
        if (hitboxes[i].enable == 0) continue;
        float ax = fabsf(hitboxes[i].pos.x) + hitboxes[i].radius;
        float ay = fabsf(hitboxes[i].pos.y) + hitboxes[i].radius;
        float az = fabsf(hitboxes[i].pos.z) + hitboxes[i].radius;
        if (ax > mx.x) mx.x = ax;
        if (ay > mx.y) mx.y = ay;
        if (az > mx.z) mx.z = az;
    }
    float res = mx.z;
    if (mx.x <= mx.y) {
        if (mx.z < mx.y) res = mx.y;
    } else if (mx.z < mx.x) {
        res = mx.x;
    }
    return res;
}

static MK_HD void dyn_stabilize(MkwKart *k) {
    if (k->param.is_bike) {
        MkwVec3 fwd_raw = mkw_q_rotate(k->dyn.main_rot, (MkwVec3){0.0f, 0.0f, 1.0f});
        MkwVec3 forward = mkw_v3_cross(mkw_v3_cross(k->dyn.top, fwd_raw), k->dyn.top);
        forward = v3_norm_kinoko(forward);

        MkwVec3 top_ = k->move.up;
        if (!mkw_bit_on(&k->st, MK_ST_REJECT_ROAD) &&
            !mkw_bit_on(&k->st, MK_ST_HALFPIPE_RAMP) &&
            !mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER)) {
            float scalar = (k->move.speed >= 0.0f) ? k->move.speed_ratio_capped * 2.0f : 0.0f;
            if (scalar > 1.0f) scalar = 1.0f;
            MkwVec3 ey = {0.0f, 1.0f, 0.0f};
            top_ = mkw_v3_add(mkw_v3_scale(k->move.up, scalar),
                              mkw_v3_scale(ey, 1.0f - scalar));
            top_ = v3_norm_kinoko(top_);
        }
        MkwVec3 local_4c = mkw_v3_cross(forward, mkw_v3_cross(top_, forward));
        local_4c = v3_norm_kinoko(local_4c);

        MkwVec3 top = mkw_q_rotate(k->dyn.main_rot, (MkwVec3){0.0f, 1.0f, 0.0f});
        if (fabsf(mkw_v3_dot(top, local_4c)) >= 0.9999f) {
            return;
        }
        MkwQuat q = q_from_vecs(top, local_4c);
        MkwQuat target = mkw_q_mul(q, k->dyn.main_rot);
        k->dyn.main_rot = q_slerp_exact(k->dyn.main_rot, target, k->dyn.stabilization_factor);
    } else {
        MkwVec3 top = mkw_q_rotate(k->dyn.main_rot, (MkwVec3){0.0f, 1.0f, 0.0f});
        if (fabsf(mkw_v3_dot(top, k->dyn.top)) >= 0.9999f) {
            return;
        }
        MkwQuat q = q_from_vecs(top, k->dyn.top);
        MkwQuat target = mkw_q_mul(q, k->dyn.main_rot);
        k->dyn.main_rot = q_slerp_exact(k->dyn.main_rot, target, k->dyn.stabilization_factor);
    }
}

MK_HD void mkw_dyn_init(MkwKart *k) {
    memset(&k->dyn, 0, sizeof(k->dyn));
    memset(&k->phys, 0, sizeof(k->phys));

    k->dyn.main_rot = mkw_q_ident();
    k->dyn.full_rot = mkw_q_ident();
    k->dyn.extra_rot = mkw_q_ident();
    k->dyn.special_rot = mkw_q_ident();
    k->dyn.top = (MkwVec3){0.0f, 1.0f, 0.0f};
    k->dyn.up = (MkwVec3){0.0f, 1.0f, 0.0f};
    k->dyn.gravity = -1.3f;
    k->dyn.ang_vel0_y_factor = 0.9f;
    k->dyn.ang_vel0_factor = k->param.bsp.ang_vel0_factor;
    k->dyn.stabilization_factor = 0.1f;
    k->dyn.inertia_scale = (MkwVec3){1.0f, 1.0f, 1.0f};
    k->dyn.force_upright = 1;

    dyn_set_inertia(&k->dyn, k->param.bsp.cuboids[0], k->param.bsp.cuboids[1]);

    k->phys.decaying_extra_rot = mkw_q_ident();
    k->phys.inst_extra_rot = mkw_q_ident();
    k->phys.special_rot = mkw_q_ident();
    k->phys.extra_rot = mkw_q_ident();
    k->phys.pose.m[0][0] = 1.0f;
    k->phys.pose.m[1][1] = 1.0f;
    k->phys.pose.m[2][2] = 1.0f;
    k->phys.x_axis = (MkwVec3){1.0f, 0.0f, 0.0f};
    k->phys.y_axis = (MkwVec3){0.0f, 1.0f, 0.0f};
    k->phys.z_axis = (MkwVec3){0.0f, 0.0f, 1.0f};
    k->phys.bounding_radius = compute_bounding_radius(k->param.bsp.hitboxes);
}

MK_HD void mkw_phys_update_pose(MkwKart *k) {
    mkw_m34_from_qt(&k->phys.pose, k->dyn.full_rot, k->dyn.pos);
    k->phys.x_axis = (MkwVec3){k->phys.pose.m[0][0], k->phys.pose.m[1][0], k->phys.pose.m[2][0]};
    k->phys.y_axis = (MkwVec3){k->phys.pose.m[0][1], k->phys.pose.m[1][1], k->phys.pose.m[2][1]};
    k->phys.z_axis = (MkwVec3){k->phys.pose.m[0][2], k->phys.pose.m[1][2], k->phys.pose.m[2][2]};
    k->phys.pos = k->dyn.pos;
    k->phys.vel = k->dyn.vel;

    for (int i = 0; i < 16; i++) {
        if (!k->param.bsp.hitboxes[i].enable) continue;
        MkwVec3 local_p = k->param.bsp.hitboxes[i].pos;
        MkwVec3 world_p = mkw_m34_mul_pos(&k->phys.pose, local_p);
        k->phys.hitbox_rel_pos[i] = mkw_m34_mul_vec(&k->phys.pose, local_p);
        k->phys.hitbox_pos[i] = world_p;
        k->phys.hitbox_last_pos[i] = world_p;
    }

    (void)q_rotate_inv;
}

MK_HD void mkw_dyn_calc(MkwKart *k, float dt, float max_speed, bool air) {
    (void)dt;
    const float TERMINAL_Y_VEL = 120.0f;

    k->phys.pos = k->dyn.pos;
    k->phys.vel = k->dyn.vel;
    k->dyn.top = k->move.up;

    /* Intro / countdown ext_vel rejection is already handled in race.c before mkw_dyn_calc. */

    /* KartPhysics::calc pre-step */
    k->phys.extra_rot = mkw_q_mul(k->phys.inst_extra_rot, k->phys.decaying_extra_rot);
    k->dyn.special_rot = k->phys.special_rot;
    k->dyn.extra_rot = k->phys.extra_rot;

    /* KartDynamics::calc */
    if (!k->dyn.no_gravity &&
        !mkw_bit_on(&k->st, MK_ST_IN_RESPAWN) &&
        !mkw_bit_on(&k->st, MK_ST_IN_CANNON) &&
        !mkw_bit_on(&k->st, MK_ST_CANNON_START)) {
        k->dyn.total_force.y += k->dyn.gravity;
    }

    k->dyn.accel = k->dyn.total_force;
    k->dyn.ext_vel = mkw_v3_add(k->dyn.ext_vel, k->dyn.accel);

    if (k->dyn.kill_ext_vel && k->dyn.ext_vel.y > 0.0f) {
        k->dyn.ext_vel.y = 0.0f;
    }

    k->dyn.ext_vel = mkw_v3_scale(k->dyn.ext_vel, 0.998f);
    k->dyn.ang_vel0 = mkw_v3_scale(k->dyn.ang_vel0, 0.98f);

    MkwVec3 player_back = mkw_q_rotate(k->dyn.main_rot, (MkwVec3){0.0f, 0.0f, 1.0f});
    MkwVec3 player_back_horiz = {player_back.x, 0.0f, player_back.z};
    if (mkw_v3_sqlen(player_back_horiz) > MKW_EPS) {
        player_back_horiz = v3_norm_kinoko(player_back_horiz);
        MkwVec3 speed_back = mkw_v3_proj(k->dyn.ext_vel, player_back_horiz);
        k->dyn.ext_vel = mkw_v3_sub(k->dyn.ext_vel, speed_back);

        float sq = mkw_v3_sqlen(speed_back);
        float norm = sq > MKW_EPS ? mkw_sqrtf(sq) : 0.0f;
        float sfix = norm * mkw_v3_dot(player_back, player_back_horiz);
        if (mkw_v3_dot(speed_back, player_back_horiz) < 0.0f) {
            sfix = -sfix;
        }
        k->move.speed_fix = sfix;
    }

    if (air && k->dyn.int_vel.y > TERMINAL_Y_VEL) {
        k->dyn.int_vel.y = TERMINAL_Y_VEL;
    }

    k->dyn.vel = mkw_v3_add(k->dyn.ext_vel, k->dyn.int_vel);
    k->dyn.vel = mkw_v3_add(k->dyn.vel, k->dyn.moving_obj_vel);
    k->dyn.vel = mkw_v3_add(k->dyn.vel, k->dyn.moving_road_vel);

    if (k->dyn.inertia_scale.z > 1.0f) {
        max_speed *= k->dyn.inertia_scale.z;
    }

    float vel_len = 0.0f;
    if (mkw_v3_sqlen(k->dyn.vel) > MKW_EPS) {
        vel_len = mkw_v3_len(k->dyn.vel);
        k->dyn.vel = mkw_v3_scale(k->dyn.vel, 1.0f / vel_len);
    }
    k->dyn.speed_norm = vel_len < max_speed ? vel_len : max_speed;
    k->dyn.vel = mkw_v3_scale(k->dyn.vel, k->dyn.speed_norm);
    k->dyn.pos = mkw_v3_add(k->dyn.pos, k->dyn.vel);
    k->move.last_pos = k->dyn.pos;

    if (mkw_bit_on(&k->st, MK_ST_GROUND_START) && k->move.extra_i[11] >= 2 &&
        k->race.stage == 2 && !mkw_bit_on(&k->st, MK_ST_DRIFT_AUTO) &&
        !mkw_bit_on(&k->st, MK_ST_SLIPDRIFT_CHARGE) &&
        (k->dyn.vel.y - k->phys.vel.y) > 2.0f) {
        mkw_bit_set(&k->st, 95);
    }

    MkwVec3 t1 = mkw_m34_mul_vec(&k->dyn.inv_inertia_tensor, k->dyn.total_torque);
    MkwVec3 t2 = mkw_m34_mul_vec(&k->dyn.inv_inertia_tensor, mkw_v3_add(t1, k->dyn.total_torque));
    k->dyn.ang_vel0 = mkw_v3_add(k->dyn.ang_vel0, mkw_v3_scale(mkw_v3_add(t1, t2), 0.5f));

    k->dyn.ang_vel0.x = clampf_local(k->dyn.ang_vel0.x, -0.4f, 0.4f);
    k->dyn.ang_vel0.y = clampf_local(k->dyn.ang_vel0.y, -0.4f, 0.4f) * k->dyn.ang_vel0_y_factor;
    k->dyn.ang_vel0.z = clampf_local(k->dyn.ang_vel0.z, -0.8f, 0.8f);

    if (k->dyn.force_upright && k->param.is_bike) {
        k->dyn.ang_vel0.z = 0.0f;
    }

    MkwVec3 ang_vel_sum = mkw_v3_add(
        mkw_v3_add((k->race.stage < 2 && !mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND))
                       ? (MkwVec3){0.0f, k->dyn.ang_vel2.y, k->dyn.ang_vel2.z}
                       : k->dyn.ang_vel2,
                   k->dyn.ang_vel1),
        mkw_v3_scale(k->dyn.ang_vel0, k->dyn.ang_vel0_factor));

    if (mkw_v3_sqlen(ang_vel_sum) > MKW_EPS) {
        MkwQuat dq = q_mult_vec(k->dyn.main_rot, ang_vel_sum);
        k->dyn.main_rot.x += dq.x * 0.5f;
        k->dyn.main_rot.y += dq.y * 0.5f;
        k->dyn.main_rot.z += dq.z * 0.5f;
        k->dyn.main_rot.w += dq.w * 0.5f;

        float qsq = k->dyn.main_rot.x * k->dyn.main_rot.x +
                    k->dyn.main_rot.y * k->dyn.main_rot.y +
                    k->dyn.main_rot.z * k->dyn.main_rot.z +
                    k->dyn.main_rot.w * k->dyn.main_rot.w;
        if (fabsf(qsq) > MKW_EPS) {
            k->dyn.main_rot = mkw_q_norm(k->dyn.main_rot);
        } else {
            k->dyn.main_rot = mkw_q_ident();
        }
    }

    if (k->dyn.force_upright) {
        dyn_stabilize(k);
    }

    float qsq2 = k->dyn.main_rot.x * k->dyn.main_rot.x +
                 k->dyn.main_rot.y * k->dyn.main_rot.y +
                 k->dyn.main_rot.z * k->dyn.main_rot.z +
                 k->dyn.main_rot.w * k->dyn.main_rot.w;
    if (fabsf(qsq2) > MKW_EPS) {
        k->dyn.main_rot = mkw_q_norm(k->dyn.main_rot);
    } else {
        k->dyn.main_rot = mkw_q_ident();
    }

    k->dyn.full_rot = mkw_q_mul(mkw_q_mul(k->dyn.extra_rot, k->dyn.main_rot), k->dyn.special_rot);
    k->dyn.full_rot = mkw_q_norm(k->dyn.full_rot);

    k->dyn.total_force = (MkwVec3){0.0f, 0.0f, 0.0f};
    k->dyn.total_torque = (MkwVec3){0.0f, 0.0f, 0.0f};
    k->dyn.ang_vel2 = (MkwVec3){0.0f, 0.0f, 0.0f};

    /* KartPhysics::calc post-step */
    k->phys.decaying_extra_rot = q_slerp_exact(k->phys.decaying_extra_rot, mkw_q_ident(), 0.1f);
    k->phys.inst_extra_rot = mkw_q_ident();

    /* KartReject::calcRejectRoad() (non-KCL part; sets MK_ST_REJECT_ROAD_TRIGGER & applies Y rot) */
    if (!mkw_bit_on(&k->st, MK_ST_IN_ACTION)) {
        if (mkw_bit_on(&k->st, MK_ST_REJECT_ROAD_TRIGGER)) {
            MkwVec3 u = k->move.up;
            MkwVec3 down = {
                (u.x * 1.0f) * u.y,
                -(u.x * 1.0f) * u.x - (u.z * 1.0f) * u.z,
                (u.z * 1.0f) * u.y
            };
            if (fabsf(-u.y) == 1.0f) down = (MkwVec3){0.0f, 0.0f, 0.0f};
            down = v3_norm_kinoko(down);
            float cos_a = mkw_v3_dot(down, k->move.last_dir);
            float sin_a = mkw_v3_len(mkw_v3_cross(down, k->move.last_dir));
            float angle = fabsf(mkw_atan2f(sin_a, cos_a)) * 57.2957795f;
            float min_angle = 60.0f;
            float d_var11 = 1.0f;
            if (k->move.up.y < -0.7f) {
                min_angle *= 0.5f;
                d_var11 *= 2.0f;
            }
            if (angle > min_angle) {
                float speed_ratio = fabsf(k->move.speed) / k->move.base_speed;
                float a = 0.05f * (angle - 60.0f);
                float reject_sign = (k->move.extra_i[0] & (1 << 20)) ? -1.0f : 1.0f;
                float half_yaw = (1.0f + a * speed_ratio) * d_var11 * 0.017453292f * reject_sign * 0.5f;
                MkwQuat rot = {0.0f, mkw_sinf(half_yaw), 0.0f, mkw_cosf(half_yaw)};
                MkwQuat local_78 = mkw_q_norm(mkw_q_mul(k->dyn.main_rot, rot));
                k->dyn.ang_vel0 = (MkwVec3){0.0f, 0.0f, 0.0f};
                k->dyn.full_rot = local_78;
                k->dyn.main_rot = local_78;
            }
            mkw_bit_clr(&k->st, MK_ST_HOP);
        } else if (mkw_bit_on(&k->st, MK_ST_REJECT_ROAD) &&
                   !mkw_bit_on(&k->st, 66) && /* ZipperInvisibleWall */
                   !mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER) &&
                   !mkw_bit_on(&k->st, MK_ST_HALFPIPE_RAMP)) {
            MkwVec3 up_xz = {k->move.up.x, 0.0f, k->move.up.z};
            if (mkw_v3_len(up_xz) > 0.0f && k->move.speed > 0.0f) {
                up_xz = mkw_v3_norm(up_xz, NULL);
                MkwVec3 local_88 = mkw_v3_norm(mkw_v3_rej(k->move.last_dir, up_xz), NULL);
                if (local_88.y > 0.0f) {
                    MkwVec3 up_cross = mkw_v3_cross((MkwVec3){0.0f, 1.0f, 0.0f}, local_88);
                    if (mkw_v3_dot(up_cross, k->move.up) > 0.0f) {
                        k->move.extra_i[0] &= ~(1 << 20);
                    } else {
                        k->move.extra_i[0] |= (1 << 20);
                    }
                    mkw_bit_clr(&k->st, MK_ST_HOP);
                    mkw_bit_set(&k->st, MK_ST_REJECT_ROAD_TRIGGER);
                }
            }
        }
    }

    /* KartSub::calcPass1() -> state()->resetEjection() before collision */
    mkw_bit_clr(&k->st, MK_ST_HALFPIPE_RAMP);
    mkw_bit_clr(&k->st, MK_ST_REJECT_ROAD);
}

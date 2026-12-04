#include "mkw_sim.h"
#include <math.h>
#include <string.h>

extern MK_HD float mkw_sin_fidx(float fidx);

/* KartSuspensionPhysics + WheelPhysics + KartTire.
 * Reference: Kinoko game/kart/KartSuspensionPhysics, KartTire, KartBody, KartSub */

#define MKW_DEG2RAD 0.017453292f
#define MKW_EPS     1.1920929e-7f
#define MKW_KCL_VEHICLE_COLLIDABLE 0xEAF8BDFFu

#define MK_ST_ZIPPER_INVIS_WALL_S       44
#define MK_ST_NO_SPARK_INVIS_WALL_S     75
#define MK_ST_JUMP_PAD_NO_YSUS_S        86
#define MK_ST_HALFPIPE_MIDAIR_S         87

static MK_HD float clampf_s(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static MK_HD MkwVec3 q_rotate_inv_s(MkwQuat q, MkwVec3 v) {
    MkwQuat qc = {-q.x, -q.y, -q.z, q.w};
    return mkw_q_rotate(qc, v);
}

static MK_HD void m34_make_rt(MkwMat34 *m, MkwVec3 r, MkwVec3 t) {
    float sx = mkw_sinf(r.x), sy = mkw_sinf(r.y), sz = mkw_sinf(r.z);
    float cx = mkw_cosf(r.x), cy = mkw_cosf(r.y), cz = mkw_cosf(r.z);
    float c0_c2 = cx * cz;
    float s0_s1 = sx * sy;
    float c0_s2 = cx * sz;

    m->m[0][0] = cy * cz;
    m->m[1][0] = cy * sz;
    m->m[2][0] = -sy;

    m->m[0][1] = s0_s1 * cz - c0_s2;
    m->m[1][1] = s0_s1 * sz + c0_c2;
    m->m[2][1] = sx * cy;

    m->m[0][2] = c0_c2 * sy + sx * sz;
    m->m[1][2] = c0_s2 * sy - sx * cz;
    m->m[2][2] = cx * cy;

    m->m[0][3] = t.x;
    m->m[1][3] = t.y;
    m->m[2][3] = t.z;
}

static MK_HD float fma_s(float x, float y, float z) {
    return (float)((double)x * (double)y + (double)z);
}

static MK_HD MkwMat34 m34_mul(const MkwMat34 *a, const MkwMat34 *b) {
    MkwMat34 o;
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            o.m[r][c] = fma_s(b->m[2][c], a->m[r][2],
                        fma_s(b->m[1][c], a->m[r][1], b->m[0][c] * a->m[r][0]));
        }
        o.m[r][3] = fma_s(1.0f, a->m[r][3],
                    fma_s(b->m[2][3], a->m[r][2],
                    fma_s(b->m[1][3], a->m[r][1], b->m[0][3] * a->m[r][0])));
    }
    return o;
}

static MK_HD MkwMat34 calc_world_inertia_tensor(const MkwDynamics *d) {
    MkwMat34 rot_mat;
    mkw_m34_from_qt(&rot_mat, d->main_rot, (MkwVec3){0.0f, 0.0f, 0.0f});
    MkwMat34 tmp = m34_mul(&rot_mat, &d->inv_inertia_tensor);
    MkwMat34 rot_t = rot_mat;
    rot_t.m[0][1] = rot_mat.m[1][0]; rot_t.m[1][0] = rot_mat.m[0][1];
    rot_t.m[0][2] = rot_mat.m[2][0]; rot_t.m[2][0] = rot_mat.m[0][2];
    rot_t.m[1][2] = rot_mat.m[2][1]; rot_t.m[2][1] = rot_mat.m[1][2];
    return m34_mul(&tmp, &rot_t);
}

static MK_HD MkwMat34 compute_wheel_matrix(const MkwKart *k, uint16_t wheel_idx, const MkwMat34 *body_mat) {
    /* Body == 0 (4W kart), 2 (vehicle-relative bike e.g. Quacker), 3 (3W kart): body_mat */
    if (!k->param.is_bike || k->param.stats.body == 2 || wheel_idx != 0) {
        return *body_mat;
    }

    /* Handle bike front wheel (KartBodyBike::wheelMatrix) */
    MkwMat34 handle_mat;
    MkwVec3 hrot = mkw_v3_scale(k->param.bike_handle_rot, MKW_DEG2RAD);
    m34_make_rt(&handle_mat, hrot, k->param.bike_handle_pos);
    MkwMat34 tmp = m34_mul(body_mat, &handle_mat);

    MkwMat34 y_rot;
    m34_make_rt(&y_rot, (MkwVec3){0.0f, k->dyn.extra_f[6] * MKW_DEG2RAD, 0.0f},
                (MkwVec3){0.0f, 0.0f, 0.0f});
    return m34_mul(&tmp, &y_rot);
}

static MK_HD void susp_set_initial_state(MkwKart *k, uint16_t i) {
    MkwWheelState *w = &k->wheels[i];
    const MkwBspWheel *bw = &k->param.bsp.wheels[w->extra_i[0]];

    MkwVec3 rel_pos = bw->rel_pos;
    if (w->extra_i[1]) {
        rel_pos.x = -rel_pos.x;
    }

    MkwVec3 rotated_rel = mkw_v3_add(mkw_q_rotate(k->dyn.full_rot, rel_pos), k->dyn.pos);
    MkwVec3 unit_rot = mkw_q_rotate(k->dyn.full_rot, (MkwVec3){0.0f, -1.0f, 0.0f});

    w->tire_pos = mkw_v3_add(rotated_rel, mkw_v3_scale(unit_rot, bw->max_travel));
    w->tire_last_pos = w->tire_pos;

    MkwVec3 diff = mkw_v3_sub(w->tire_pos, rotated_rel);
    w->extra_f[3] = diff.x;
    w->extra_f[4] = diff.y;
    w->extra_f[5] = diff.z;

    w->col_pos = (MkwVec3){k->dyn.pos.x, k->dyn.pos.y + 100.0f, k->dyn.pos.z};
    w->topmost_pos = rotated_rel;
    w->top_world = rotated_rel;
    w->bottom_world = w->tire_pos;
    w->susp_top = mkw_v3_add(w->tire_pos, mkw_v3_scale(unit_rot, w->extra_f[2])).y;
    w->extra_i[2] = 1;
}

static MK_HD void apply_suspension_wrench(MkwKart *k, MkwVec3 p, MkwVec3 f_linear, MkwVec3 f_rot, bool ignore_x) {
    k->dyn.total_force.y += f_linear.y;
    MkwVec3 f_body = q_rotate_inv_s(k->dyn.full_rot, f_rot);
    MkwVec3 r_body = q_rotate_inv_s(k->dyn.full_rot, mkw_v3_sub(p, k->dyn.pos));
    MkwVec3 torque = mkw_v3_cross(r_body, f_body);
    if (ignore_x) {
        torque.x = 0.0f;
    }
    torque.y = 0.0f;
    k->dyn.total_torque = mkw_v3_add(k->dyn.total_torque, torque);
}

static MK_HD MkwVec3 m34_mul_vec_ltr(const MkwMat34 *m, MkwVec3 v) {
    return (MkwVec3){
        m->m[0][0] * v.x + m->m[0][3] + m->m[0][1] * v.y + m->m[0][2] * v.z,
        m->m[1][0] * v.x + m->m[1][3] + m->m[1][1] * v.y + m->m[1][2] * v.z,
        m->m[2][0] * v.x + m->m[2][3] + m->m[2][1] * v.y + m->m[2][2] * v.z
    };
}

static MK_HD void apply_wheel_floor_moment(MkwKart *k, const MkwWheelState *w,
                                           const MkwMat34 *world_inertia,
                                           MkwVec3 rel_pos, MkwVec3 col_vel,
                                           MkwVec3 forward, MkwVec3 next_dir,
                                           MkwVec3 speed, float rate, bool should_apply_ang_vel) {
    if (!w->has_floor) return;

    float vel_dot_nrm = mkw_v3_dot(col_vel, w->floor_nrm);
    if (vel_dot_nrm >= 0.0f) return;

    MkwVec3 cross_vec = mkw_v3_cross(rel_pos, w->floor_nrm);
    cross_vec = m34_mul_vec_ltr(world_inertia, cross_vec);
    cross_vec = mkw_v3_cross(cross_vec, rel_pos);

    float scalar = -vel_dot_nrm / (1.0f + mkw_v3_dot(w->floor_nrm, cross_vec));
    MkwVec3 neg_speed = mkw_v3_scale(speed, -1.0f);
    cross_vec = mkw_v3_cross(w->floor_nrm, neg_speed);
    cross_vec = mkw_v3_cross(cross_vec, w->floor_nrm);

    if (MKW_EPS >= mkw_v3_sqlen(cross_vec)) return;

    cross_vec = mkw_v3_norm(cross_vec, NULL);
    float speed_dot = mkw_v3_dot(speed, cross_vec);
    if (speed_dot > 0.0f) speed_dot = 0.0f;
    cross_vec = mkw_v3_scale(cross_vec, (scalar * speed_dot) / vel_dot_nrm);

    MkwVec3 proj = mkw_v3_proj(cross_vec, forward);
    MkwVec3 rej = mkw_v3_sub(cross_vec, proj);

    float proj_norm = mkw_v3_len(proj);
    float rej_norm = mkw_v3_len(rej);
    float proj_norm_ = proj_norm;
    float rej_norm_ = rej_norm;

    float abs_scalar = fabsf(scalar);
    float d7 = 0.1f * abs_scalar;
    if (d7 < fabsf(proj_norm)) {
        proj_norm_ = (proj_norm < 0.0f) ? -d7 : d7;
    }

    float d5 = rate * abs_scalar;
    if (fabsf(rej_norm) > d5) {
        rej_norm_ = (rej_norm < 0.0f) ? -d5 : d5;
    }

    if (mkw_v3_sqlen(proj) > MKW_EPS) {
        proj = mkw_v3_scale(proj, 1.0f / proj_norm);
    }
    if (mkw_v3_sqlen(rej) > MKW_EPS) {
        rej = mkw_v3_scale(rej, 1.0f / rej_norm);
    }

    proj = mkw_v3_scale(proj, proj_norm_);
    rej = mkw_v3_scale(rej, rej_norm_);

    MkwVec3 sum_orig = mkw_v3_add(proj, rej);
    MkwVec3 sum = mkw_v3_rej(sum_orig, next_dir);
    k->dyn.ext_vel = mkw_v3_add(k->dyn.ext_vel, sum);

    if (should_apply_ang_vel) {
        MkwVec3 rot = mkw_v3_cross(rel_pos, sum_orig);
        MkwVec3 rot2 = q_rotate_inv_s(k->dyn.main_rot, m34_mul_vec_ltr(world_inertia, rot));
        rot2.y = 0.0f;
        k->dyn.ang_vel0 = mkw_v3_add(k->dyn.ang_vel0, rot2);
    }
}

MK_HD void mkw_susp_init(MkwKart *k) {
    memset(k->wheels, 0, sizeof(k->wheels));

    static const uint16_t bsp_idx_kart[4] = {0, 0, 1, 1};
    static const uint8_t  reflected_kart[4] = {0, 1, 0, 1};
    static const uint16_t bsp_idx_3w[3]   = {0, 1, 1};
    static const uint8_t  reflected_3w[3] = {1, 0, 1};

    uint16_t count = k->param.susp_count;
    if (count > 4) count = 4;

    k->dyn.extra_f[3] = 0.0f;
    k->dyn.extra_f[4] = 0.0f;
    k->dyn.extra_f[5] = 0.0f;
    for (uint16_t i = 0; i < count; i++) {
        MkwWheelState *w = &k->wheels[i];
        uint16_t bidx;
        uint8_t refl;
        if (k->param.is_bike) {
            bidx = (i == 0) ? 0 : 1;
            refl = 0;
        } else if (k->param.stats.body == 3) {
            bidx = bsp_idx_3w[i];
            refl = reflected_3w[i];
        } else {
            bidx = bsp_idx_kart[i];
            refl = reflected_kart[i];
        }

        const MkwBspWheel *bw = &k->param.bsp.wheels[bidx];
        w->extra_i[0] = (int32_t)bidx;
        w->extra_i[1] = (int32_t)refl;
        w->extra_i[2] = 0; /* initialized lazily on first step */
        w->max_travel = bw->max_travel;
        w->travel = bw->max_travel;
        w->prev_travel = bw->max_travel;
        w->wheel_x_rot = bw->x_rot;
        w->extra_f[0] = 0.0f; /* _74 overtravel flag (read by collide.c) */
        w->extra_f[1] = bw->wheel_radius;
        w->extra_f[2] = bw->wheel_radius; /* effective_radius */
        w->extra_f[6] = 1.0f;
        w->extra_f[7] = 0.0f;
    }
}

static MK_HD void susp_calc_rebound(MkwKart *k, MkwVec3 pre_comp_pos, uint16_t count) {
    if ((k->col.extra_i[6] & 1) != 0) {
        return;
    }

    MkwVec3 w_rel = {0.0f, 0.0f, 0.0f};
    MkwVec3 w_vel = {0.0f, 0.0f, 0.0f};
    MkwVec3 w_nrm = {0.0f, 0.0f, 0.0f};
    int32_t w_cnt = 0;
    uint16_t tire_cnt = k->param.tire_count;
    if (tire_cnt > 4) tire_cnt = 4;
    if (tire_cnt > count) tire_cnt = count;

    for (uint16_t i = 0; i < tire_cnt; ++i) {
        if (k->wheels[i].extra_f[0] != 0.0f) {
            w_rel = mkw_v3_add(w_rel, mkw_v3_sub(k->wheels[i].col_pos, pre_comp_pos));
            w_vel = mkw_v3_add(w_vel, (MkwVec3){0.0f, -13.0f, 0.0f});
            w_nrm = mkw_v3_add(w_nrm, k->wheels[i].floor_nrm);
            w_cnt++;
        }
    }
    if (w_cnt == 0) {
        return;
    }

    float s = 1.0f / (float)w_cnt;
    MkwVec3 rel_pos = mkw_v3_scale(w_rel, s);
    MkwVec3 col_vel = mkw_v3_scale(w_vel, s);
    MkwVec3 floor_nrm = mkw_v3_norm(w_nrm, NULL);

    k->col.floor_nrm = floor_nrm;
    k->col.extra_i[6] |= (1 << 0);

    float rebound_vel_amt = 0.05f;
    if ((k->race.extra_i[6] > 0 || k->race.extra_i[5] > 0) ||
        mkw_bit_on(&k->st, MK_ST_BOOST) ||
        mkw_bit_on(&k->st, MK_ST_OVER_ZIPPER) ||
        mkw_bit_on(&k->st, MK_ST_ZIPPER_INVIS_WALL_S) ||
        mkw_bit_on(&k->st, MK_ST_NO_SPARK_INVIS_WALL_S) ||
        mkw_bit_on(&k->st, MK_ST_HALFPIPE_RAMP)) {
        rebound_vel_amt = 0.0f;
    }

    bool reset_xz = (rebound_vel_amt > 0.0f) &&
                    mkw_bit_on(&k->st, MK_ST_AIRTIME_OVER_20) &&
                    (k->dyn.vel.y < -50.0f);

    float rebound_scalar = mkw_bit_on(&k->st, MK_ST_IN_ACTION) ? 0.3f : 0.01f;

    MkwVec3 col_sum = (k->col.extra_i[6] & 6) ? mkw_v3_add(floor_nrm, k->col.wall_nrm) : floor_nrm;
    MkwVec3 col_dir = mkw_v3_norm(col_sum, NULL);
    float normal_vel = mkw_v3_dot(col_vel, col_dir);
    if (normal_vel >= 0.0f) {
        return;
    }

    MkwMat34 rt_mat = calc_world_inertia_tensor(&k->dyn);

    if (reset_xz) {
        rel_pos.x = 0.0f;
        rel_pos.z = 0.0f;
    }

    MkwVec3 torque = mkw_m34_mul_vec(&rt_mat, mkw_v3_cross(rel_pos, col_dir));
    float denom = 1.0f + mkw_v3_dot(col_dir, mkw_v3_cross(torque, rel_pos));
    float normal_impulse = (-normal_vel * (1.0f + rebound_vel_amt)) / denom;

    MkwVec3 tan_dir = mkw_v3_cross(mkw_v3_cross(col_dir, mkw_v3_scale(col_vel, -1.0f)), col_dir);
    tan_dir = mkw_v3_norm(tan_dir, NULL);

    float max_tan_impulse = rebound_scalar * fabsf(normal_impulse);
    float tan_impulse = (normal_impulse * mkw_v3_dot(col_vel, tan_dir)) / normal_vel;

    float clamped_tan = tan_impulse;
    if (max_tan_impulse < fabsf(tan_impulse)) {
        clamped_tan = (tan_impulse < 0.0f) ? -max_tan_impulse : max_tan_impulse;
    }

    MkwVec3 impulse = mkw_v3_add(mkw_v3_scale(col_dir, normal_impulse),
                                 mkw_v3_scale(tan_dir, clamped_tan));

    float impulse_y = mkw_bit_on(&k->st, MK_ST_JUMP_PAD_NO_YSUS_S) ? 0.0f : impulse.y;
    float vel_y = k->dyn.int_vel.y;
    if (vel_y > 0.0f) {
        vel_y += k->dyn.ext_vel.y;
        if (vel_y < 0.0f) {
            k->dyn.ext_vel.y = vel_y;
        }
    }

    float prev_ext_vel_y = k->dyn.ext_vel.y;
    MkwVec3 ext_vel_add = {impulse.x, impulse_y, impulse.z};
    k->dyn.ext_vel = mkw_v3_add(k->dyn.ext_vel, ext_vel_add);

    if (prev_ext_vel_y < 0.0f && k->dyn.ext_vel.y > 0.0f && k->dyn.ext_vel.y < 10.0f) {
        k->dyn.ext_vel.y = 0.0f;
    }

    MkwVec3 world_ang_delta = mkw_m34_mul_vec(&rt_mat, mkw_v3_cross(rel_pos, impulse));
    MkwVec3 local_ang_delta = q_rotate_inv_s(k->dyn.main_rot, world_ang_delta);
    local_ang_delta.y = 0.0f;
    k->dyn.ang_vel0 = mkw_v3_add(k->dyn.ang_vel0, local_ang_delta);
}

MK_HD void mkw_susp_calc_all(MkwKart *k, const MkwCourse *c) {
    uint16_t count = k->param.susp_count;
    if (count > 4) count = 4;

    MkwVec3 forward = mkw_q_rotate(k->dyn.full_rot, (MkwVec3){0.0f, 0.0f, 1.0f});
    float some_scale = k->param.stats.shrink_scale > 1.0f ? k->param.stats.shrink_scale : 1.0f;
    const MkwVec3 gravity = {0.0f, -1.3f, 0.0f};
    const MkwVec3 col_vel_base = {0.0f, -13.0f, 0.0f};

    MkwMat34 body_mat;
    mkw_m34_from_qt(&body_mat, k->dyn.full_rot, k->dyn.pos);

    k->col.max_susp_overtravel = (MkwVec3){0.0f, 0.0f, 0.0f};
    k->col.min_susp_overtravel = (MkwVec3){0.0f, 0.0f, 0.0f};

    float speed_factor = 1.0f;
    float handling_factor = 0.0f;
    int floor_wheels = 0;
    bool any_overtravel = false;

    MkwVec3 bottom_dirs[4];
    MkwVec3 rel_positions[4];
    MkwVec3 col_velocities[4];
    MkwVec3 wheel_speeds[4];

    k->dyn.extra_f[3] = 0.0f;
    k->dyn.extra_f[4] = 0.0f;
    k->dyn.extra_f[5] = 0.0f;
    for (uint16_t i = 0; i < count; i++) {
        MkwWheelState *w = &k->wheels[i];
        if (!w->extra_i[2]) {
            susp_set_initial_state(k, i);
        }

        const MkwBspWheel *bw = &k->param.bsp.wheels[w->extra_i[0]];
        MkwMat34 wheel_mat = compute_wheel_matrix(k, i, &body_mat);

        float max_travel_scaled = bw->max_travel * some_scale;
        w->max_travel = max_travel_scaled;

        MkwVec3 rel_pos = bw->rel_pos;
        if (w->extra_i[1]) {
            rel_pos.x = -rel_pos.x;
        }

        float rx = bw->x_rot * MKW_DEG2RAD;
        MkwVec3 local_bottom = {0.0f, -mkw_cosf(rx), -mkw_sinf(rx)};

        MkwVec3 topmost_pos = mkw_m34_mul_pos(&wheel_mat, rel_pos);
        MkwVec3 bottom_dir = mkw_m34_mul_vec(&wheel_mat, local_bottom);
        bottom_dirs[i] = bottom_dir;

        w->prev_travel = w->travel;
        float y_down = w->travel + 5.0f * some_scale;
        w->travel = clampf_s(y_down, 0.0f, max_travel_scaled);
        w->tire_pos = mkw_v3_add(topmost_pos, mkw_v3_scale(bottom_dir, w->travel));
        w->top_world = topmost_pos;
        w->bottom_world = mkw_v3_add(topmost_pos, mkw_v3_scale(bottom_dir, max_travel_scaled));

        w->has_floor = 0;
        w->has_wall = 0;
        w->floor_nrm = (MkwVec3){0.0f, 0.0f, 0.0f};
        w->extra_i[3] = 0;
        w->extra_f[6] = 1.0f;
        w->extra_f[7] = 0.0f;
        rel_positions[i] = (MkwVec3){0.0f, 0.0f, 0.0f};
        col_velocities[i] = col_vel_base;
        (void)gravity;

        if (!mkw_bit_on(&k->st, MK_ST_SKIP_WHEEL_CALC)) {
            w->extra_f[1] = bw->wheel_radius;
            float next_radius = bw->sphere_radius;
            float scalar = w->extra_f[2] - next_radius;
            MkwVec3 center = mkw_v3_add(w->tire_pos, mkw_v3_scale(bottom_dir, scalar));
            center = mkw_v3_add(center, mkw_v3_scale(k->phys.x_axis, 0.3f * (next_radius * k->move.lean_rot)));

            MkwVec3 prev_center = mkw_bit_on(&k->st, MK_ST_SOFT_WALL_SUSP) ? k->dyn.pos : w->col_pos;

            /* Dolphin skips wheel floor collision on pf=1 (both SKM and Wario Bike freefall pf=1..2). */
            if (mkw_bit_on(&k->st, MK_ST_HALFPIPE_MIDAIR_S) ||
                mkw_bit_on(&k->st, MK_ST_IN_CANNON) ||
                k->race.player_frame == 1) {
                w->extra_f[6] = 1.0f;
                w->extra_f[7] = 0.0f;
            } else {
                MkwVec3 push = {0.0f, 0.0f, 0.0f};
                MkwColInfo info;
                mkw_kcl_check_sphere_full_push(&c->kcl, center, prev_center, next_radius,
                                               MKW_KCL_VEHICLE_COLLIDABLE, &push, &info);

                int collided = info.hit_floor;
                w->extra_i[3] = collided;
                if (info.hit_floor) {
                    MkwVec3 off = (mkw_v3_sqlen(info.tangent_off) > 0.0f) ? info.tangent_off : push;
                    w->tire_pos = mkw_v3_add(w->tire_pos, off);

                    w->has_floor = 1;
                    w->floor_nrm = info.floor_nrm;
                    w->kcl_attr = info.floor_attr;
                    uint32_t kcl_type = info.floor_attr & 0x1Fu;
                    uint16_t variant = (info.floor_attr >> 5) & 7u;
                    w->extra_f[6] = k->param.stats.kcl_speed[kcl_type];
                    w->extra_f[7] = k->param.stats.kcl_rot[kcl_type];

                    if (info.floor_attr & (1u << 14)) {
                        mkw_bit_set(&k->st, MK_ST_REJECT_ROAD);
                    }
                    if (kcl_type == 7u) {
                        k->st.boost_ramp_type = (int16_t)variant;
                    } else {
                        k->st.boost_ramp_type = -1;
                    }
                    if (kcl_type == 22u || kcl_type == 11u) {
                        mkw_bit_set(&k->st, MK_ST_STICKY_ROAD);
                    }
                    if (kcl_type == 19u) {
                        mkw_bit_set(&k->st, MK_ST_HALFPIPE_RAMP);
                    }
                    if ((info.surface_flags & (1u << 8)) &&
                        (!mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND) ||
                         !mkw_bit_on(&k->st, MK_ST_JUMP_PAD)) &&
                        !mkw_bit_on(&k->st, 55)) {
                        uint16_t jp_var = variant;
                        if (kcl_type != 8u) {
                            MkwVec3 jpush;
                            MkwColInfo jinfo;
                            mkw_kcl_check_sphere_full_push(&c->kcl, center, prev_center, next_radius,
                                                           (1u << 8), &jpush, &jinfo);
                            if (jinfo.hit_floor) {
                                jp_var = (jinfo.floor_attr >> 5) & 7u;
                            }
                        }
                        k->st.jump_pad_type = (int16_t)jp_var;
                    }
                } else {
                    w->extra_f[6] = 1.0f;
                    w->extra_f[7] = 1.0f;
                }
                if (info.hit_wall || info.hit_wall3) {
                    w->has_wall |= 1;
                }
                if (info.hit_soft_wall) {
                    w->has_wall |= 2;
                    k->col.extra_i[2]++;
                    k->col.extra_f[2] += center.y - next_radius;
                    k->dyn.extra_f[3] += info.soft_wall_nrm.x;
                    k->dyn.extra_f[4] += info.soft_wall_nrm.y;
                    k->dyn.extra_f[5] += info.soft_wall_nrm.z;
                }
                if (info.hit_floor && !info.hit_soft_wall) {
                    k->col.extra_i[3]++;
                    k->col.extra_f[3] += center.y - next_radius;
                }
                w->col_flags = info.surface_flags;

                if (info.hit_floor) {
                    uint32_t intensity = (info.floor_attr >> 11) & 0x3u;
                    float sink_depth = 3.0f * (float)intensity;
                    w->extra_f[1] = bw->wheel_radius - sink_depth;
                    if (sink_depth > k->col.extra_f[7]) {
                        k->col.extra_f[7] = sink_depth;
                    }
                }

                if (collided || info.hit_wall || info.hit_wall3 || info.hit_soft_wall) {
                    rel_positions[i] = mkw_v3_sub(center, k->dyn.pos);
                }
            }

            w->col_pos = center;
            w->topmost_pos = topmost_pos;
            w->susp_top = mkw_v3_add(w->tire_pos, mkw_v3_scale(bottom_dir, w->extra_f[2])).y;
            w->extra_f[2] += (w->extra_f[1] - w->extra_f[2]) * 0.1f;
            w->travel = mkw_v3_dot(bottom_dir, mkw_v3_sub(w->tire_pos, topmost_pos));

            if (w->travel < 0.0f) {
                w->extra_f[0] = 1.0f;
                any_overtravel = true;
                MkwVec3 susp_bottom = mkw_v3_scale(bottom_dir, w->travel);
                if (susp_bottom.x < k->col.max_susp_overtravel.x) k->col.max_susp_overtravel.x = susp_bottom.x;
                if (susp_bottom.y < k->col.max_susp_overtravel.y) k->col.max_susp_overtravel.y = susp_bottom.y;
                if (susp_bottom.z < k->col.max_susp_overtravel.z) k->col.max_susp_overtravel.z = susp_bottom.z;
                if (susp_bottom.x > k->col.min_susp_overtravel.x) k->col.min_susp_overtravel.x = susp_bottom.x;
                if (susp_bottom.y > k->col.min_susp_overtravel.y) k->col.min_susp_overtravel.y = susp_bottom.y;
                if (susp_bottom.z > k->col.min_susp_overtravel.z) k->col.min_susp_overtravel.z = susp_bottom.z;
            } else {
                w->extra_f[0] = 0.0f;
            }
        }

        if (w->extra_f[6] < speed_factor) {
            speed_factor = w->extra_f[6];
        }
        if (w->has_floor) {
            handling_factor += w->extra_f[7];
            floor_wheels++;
            k->col.floor_col_count++;
        }
    }

    if (!mkw_bit_on(&k->st, MK_ST_SKIP_WHEEL_CALC)) {
        MkwVec3 pre_comp_pos = k->dyn.pos;
        MkwVec3 vehicle_comp = mkw_v3_add(k->col.max_susp_overtravel, k->col.min_susp_overtravel);
        k->dyn.pos = mkw_v3_add(k->dyn.pos, vehicle_comp);
        susp_calc_rebound(k, pre_comp_pos, count);

        MkwMat34 world_inertia = calc_world_inertia_tensor(&k->dyn);
        bool allow_ang_vel = !mkw_bit_on(&k->st, MK_ST_LARGE_FLIP_HIT) &&
                             !mkw_bit_on(&k->st, MK_ST_WHEELIE_ROT);
        bool ignore_x = mkw_bit_on(&k->st, MK_ST_WHEELIE_ROT);
        float floor_rate = mkw_bit_on(&k->st, MK_ST_SOFT_WALL_PUSH) ? 0.01f : k->col.extra_f[0];

        for (uint16_t i = 0; i < count; i++) {
            MkwWheelState *w = &k->wheels[i];
            const MkwBspWheel *bw = &k->param.bsp.wheels[w->extra_i[0]];
            MkwVec3 bottom_dir = bottom_dirs[i];
            MkwVec3 last_pos_diff = {w->extra_f[3], w->extra_f[4], w->extra_f[5]};

            /* WheelPhysics::realign */
            MkwVec3 topmost = mkw_v3_add(w->topmost_pos, vehicle_comp);
            float scaled_max_travel = bw->max_travel * some_scale;
            float susp_travel = mkw_v3_dot(bottom_dir, mkw_v3_sub(w->tire_pos, topmost));
            w->travel = clampf_s(susp_travel, 0.0f, scaled_max_travel);
            w->tire_pos = mkw_v3_add(topmost, mkw_v3_scale(bottom_dir, w->travel));

            MkwVec3 wspd = mkw_v3_sub(w->tire_pos, w->tire_last_pos);
            wspd = mkw_v3_sub(wspd, k->dyn.int_vel);
            wspd = mkw_v3_sub(wspd, k->dyn.moving_obj_vel);
            wspd = mkw_v3_sub(wspd, k->dyn.moving_road_vel);
            MkwVec3 cd_movement = {k->dyn.extra_f[0], k->dyn.extra_f[1], k->dyn.extra_f[2]};
            wspd = mkw_v3_sub(wspd, cd_movement);
            wspd = mkw_v3_sub(wspd, k->col.movement);
            wheel_speeds[i] = wspd;
            col_velocities[i] = mkw_v3_add(col_velocities[i], wspd);

            w->tire_last_pos = w->tire_pos;
            MkwVec3 new_diff = mkw_v3_sub(w->tire_pos, topmost);
            w->extra_f[3] = new_diff.x;
            w->extra_f[4] = new_diff.y;
            w->extra_f[5] = new_diff.z;
            w->speed = mkw_v3_len(wspd);

            if (!w->has_floor) {
                continue;
            }

            /* KartSuspensionPhysics::calcSuspension */
            MkwVec3 top_diff = mkw_v3_sub(w->tire_pos, w->topmost_pos);
            float y_down = mkw_v3_dot(bottom_dir, top_diff);
            if (y_down < 0.0f) y_down = 0.0f;
            MkwVec3 spd = mkw_v3_sub(last_pos_diff, top_diff);
            float travel = w->max_travel - y_down;
            float speed_scalar = mkw_v3_dot(bottom_dir, spd);

            float spring_damp = -(bw->spring_stiffness * travel + bw->damping_factor * speed_scalar);
            MkwVec3 f_rot = mkw_v3_scale(bottom_dir, spring_damp);

            if (k->race.extra_i[6] > 0 || k->race.extra_i[5] > 0) {
                f_rot.y = clampf_s(f_rot.y, -1.0f, 1.0f);
            }

            MkwVec3 f_linear = f_rot;
            MkwVec3 rot_proj = mkw_v3_proj((MkwVec3){f_rot.x, 0.0f, f_rot.z}, w->floor_nrm);
            f_linear.y += rot_proj.y;
            if (f_linear.y > k->param.stats.max_normal_accel) {
                f_linear.y = k->param.stats.max_normal_accel;
            }

            if (k->dyn.ext_vel.y > 5.0f || mkw_bit_on(&k->st, MK_ST_JUMP_PAD_NO_YSUS_S)) {
                f_linear.y = 0.0f;
            }

            apply_suspension_wrench(k, w->topmost_pos, f_linear, f_rot, ignore_x);
            apply_wheel_floor_moment(k, w, &world_inertia, rel_positions[i], col_velocities[i],
                                     forward, k->move.dir, wheel_speeds[i], floor_rate, allow_ang_vel);
        }
    }

    if (mkw_bit_on(&k->st, MK_ST_COLLIDING_OFFROAD)) {
        speed_factor = k->param.stats.kcl_speed[3];
        handling_factor = k->param.stats.kcl_rot[3];
    }

    k->move.kcl_wheel_speed_factor = speed_factor;
    k->move.kcl_wheel_rot_factor = handling_factor;
    k->move.floor_collision_count = k->col.floor_col_count;

    (void)floor_wheels;
    mkw_bit_chg(&k->st, 51, any_overtravel);

    /* KartModel::calc() -> updates body()->m_leanAngle (stored in k->dyn.extra_f[6]) for next step */
    if (k->param.is_bike && k->param.stats.body != 2) {
        bool turn_input = mkw_bit_on(&k->st, MK_ST_STICK_LEFT) || mkw_bit_on(&k->st, MK_ST_STICK_RIGHT);
        bool is_drifting = mkw_bit_on(&k->st, MK_ST_DRIFT_MANUAL) || mkw_bit_on(&k->st, MK_ST_DRIFT_AUTO);
        bool left = false, right = false;
        if (is_drifting || (mkw_bit_on(&k->st, MK_ST_CHARGING_SSMT) && turn_input)) {
            if (k->move.hop_stick_x == 1) {
                left = true;
            } else if (k->move.hop_stick_x == -1) {
                right = true;
            } else if (!mkw_bit_on(&k->st, MK_ST_STICK_LEFT)) {
                right = true;
            } else {
                left = true;
            }
        }

        float v58 = k->dyn.extra_f[7];
        float v54 = mkw_u2f((uint32_t)k->race.extra_i[7]);
        float v5c = k->dyn.extra_f[6];
        float v2e8 = k->wheels[3].extra_f[0];

        if (mkw_bit_on(&k->st, MK_ST_BURNOUT)) {
            v54 = 1.0f;
            float s = mkw_sin_fidx((float)(uint16_t)k->move.extra_i[1] * (1.0f / 256.0f));
            float yaw = MKW_DEG2RAD * (40.0f * s) * k->move.extra_f[11];
            float f2 = yaw + 75.0f * (yaw - v2e8);
            float f4 = 0.04f * fabsf(f2);
            if (f4 > 0.2f) f4 = 0.2f;
            f4 = (f2 > 0.0f) ? f4 : -f4;
            v2e8 = yaw;
            v58 += f4;
        } else {
            v2e8 = 0.0f;
            v58 *= 0.9f;
        }

        bool frozen_ice = false;
        float x_stick = frozen_ice ? 0.0f : ((float)k->race.prev_pad_sx / 7.0f);
        bool in_cannon = mkw_bit_on(&k->st, MK_ST_IN_CANNON);
        float f2 = in_cannon ? 0.02f : 0.1f;

        float local_f31 = v58;
        if (x_stick <= 0.2f) {
            if (x_stick < -0.2f) {
                v58 -= f2;
            }
        } else {
            v58 += f2;
        }

        x_stick = fabsf(x_stick);
        if (in_cannon) {
            x_stick *= 0.8f;
            f2 = 0.05f;
        }
        v54 += f2 * (x_stick - v54);

        if (local_f31 < -v54 || v54 < local_f31) {
            if (-v54 <= v58) {
                if (v54 < v58) {
                    v58 -= 0.1f;
                }
            } else {
                v58 += 0.1f;
            }
        } else if (-v54 <= v58) {
            v58 = (v54 < v58) ? v54 : v58;
        } else {
            v58 = -v54;
        }

        bool is_inside_drift = (k->param.stats.drift_type_veh == 2);
        float d13 = is_drifting ? (is_inside_drift ? 5.0f : 20.0f) : 15.0f;
        float v64 = d13 * 0.1f;
        float d12 = -v58 * d13;
        if (left) {
            d12 += is_inside_drift ? 5.0f : 10.0f;
        } else if (right) {
            d12 -= is_inside_drift ? 5.0f : 10.0f;
        }

        if (d12 <= v5c) {
            v5c -= v64;
            if (v5c < d12) v5c = d12;
        } else {
            v5c += v64;
            if (v5c > d12) v5c = d12;
        }

        k->dyn.extra_f[6] = v5c;
        k->dyn.extra_f[7] = v58;
        k->race.extra_i[7] = (int32_t)mkw_f2u(v54);
        k->wheels[3].extra_f[0] = v2e8;
    }
}

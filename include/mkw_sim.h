#ifndef MKW_SIM_H
#define MKW_SIM_H

#include "mkw_types.h"

/* ---- math.c ---- */
MK_HD float   mkw_fres(float x);
MK_HD float   mkw_frsqrte(float x);
MK_HD float   mkw_sqrtf(float x);
MK_HD float   mkw_inv_sqrtf(float x);
MK_HD float   mkw_sinf(float x);
MK_HD float   mkw_cosf(float x);
MK_HD float   mkw_acosf(float x);
MK_HD float   mkw_atan2f(float y, float x);

MK_HD MkwVec3 mkw_v3_add(MkwVec3 a, MkwVec3 b);
MK_HD MkwVec3 mkw_v3_sub(MkwVec3 a, MkwVec3 b);
MK_HD MkwVec3 mkw_v3_scale(MkwVec3 a, float s);
MK_HD float   mkw_v3_dot(MkwVec3 a, MkwVec3 b);
MK_HD MkwVec3 mkw_v3_cross(MkwVec3 a, MkwVec3 b);
MK_HD float   mkw_v3_sqlen(MkwVec3 a);
MK_HD float   mkw_v3_len(MkwVec3 a);
MK_HD MkwVec3 mkw_v3_norm(MkwVec3 a, float *out_len);
MK_HD MkwVec3 mkw_v3_proj(MkwVec3 a, MkwVec3 onto);
MK_HD MkwVec3 mkw_v3_rej(MkwVec3 a, MkwVec3 onto);

MK_HD MkwQuat mkw_q_ident(void);
MK_HD MkwQuat mkw_q_mul(MkwQuat a, MkwQuat b);
MK_HD MkwQuat mkw_q_norm(MkwQuat q);
MK_HD MkwVec3 mkw_q_rotate(MkwQuat q, MkwVec3 v);
MK_HD MkwQuat mkw_q_from_rpy_deg(MkwVec3 deg);
MK_HD MkwQuat mkw_q_from_axis_angle(MkwVec3 axis, float rad);
MK_HD MkwQuat mkw_q_slerp(MkwQuat a, MkwQuat b, float t);
MK_HD void    mkw_m34_from_qt(MkwMat34 *m, MkwQuat q, MkwVec3 t);
MK_HD MkwVec3 mkw_m34_mul_pos(const MkwMat34 *m, MkwVec3 v);
MK_HD MkwVec3 mkw_m34_mul_vec(const MkwMat34 *m, MkwVec3 v);

int mkw_math_selftest(void);

/* ---- assets.c ---- */
int  mkw_load_course(MkwCourse *c, const char *disc_root, const char *course_szs);
void mkw_free_course(MkwCourse *c);
int  mkw_load_param(MkwParam *p, const char *disc_root, uint32_t driver_id, uint32_t vehicle_id, uint32_t auto_drift);

/* ---- kcl.c ---- */
typedef struct {
    MkwVec3  floor_nrm;
    MkwVec3  wall_nrm;
    MkwVec3  wall3_nrm;
    MkwVec3  soft_wall_nrm;
    MkwVec3  tangent_off;
    float    floor_dist;
    float    wall_dist;
    float    wall3_dist;
    uint32_t surface_flags;
    uint16_t floor_attr;
    uint16_t wall_attr;
    int      hit_floor;
    int      hit_wall;
    int      hit_wall3;
    int      hit_soft_wall;
} MkwColInfo;

MK_HD void mkw_kcl_check_sphere_full_push(const MkwKcl *kcl, MkwVec3 pos, MkwVec3 prev_pos,
                                          float radius, uint32_t type_mask,
                                          MkwVec3 *out_push, MkwColInfo *out_info);

/* ---- dynamics.c ---- */
MK_HD void mkw_dyn_init(MkwKart *k);
MK_HD void mkw_dyn_calc(MkwKart *k, float dt, float max_speed, bool air);
MK_HD void mkw_phys_update_pose(MkwKart *k);

/* ---- susp.c ---- */
MK_HD void mkw_susp_init(MkwKart *k);
MK_HD void mkw_susp_calc_all(MkwKart *k, const MkwCourse *c);

/* ---- collide.c ---- */
MK_HD void mkw_collide_init(MkwKart *k);
MK_HD void mkw_collide_set_hitbox_last_pos(MkwKart *k);
MK_HD void mkw_collide_update_status(MkwKart *k);
MK_HD void mkw_collide_calc(MkwKart *k, const MkwCourse *c);
MK_HD void mkw_collide_post_susp(MkwKart *k);

/* ---- move.c ---- */
MK_HD void mkw_state_init(MkwKart *k);
MK_HD void mkw_state_calc(MkwKart *k, MkwPadIn pad);
MK_HD void mkw_move_init(MkwKart *k);
MK_HD void mkw_move_calc(MkwKart *k, const MkwCourse *c);

/* ---- race.c ---- */
MK_HD void mkw_init_kart(MkwKart *k, const MkwCourse *c, const MkwParam *p);
MK_HD void mkw_step_kart(MkwKart *k, const MkwCourse *c, MkwPadIn pad);
MK_HD void mkw_export_raw(const MkwKart *k, uint32_t out_w[MKW_NF]);

#endif

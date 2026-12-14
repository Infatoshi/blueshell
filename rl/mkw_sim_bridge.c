#include "mkw_sim.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

size_t mkw_sim_sizeof_course(void) { return sizeof(MkwCourse); }
size_t mkw_sim_sizeof_param(void) { return sizeof(MkwParam); }
size_t mkw_sim_sizeof_kart(void) { return sizeof(MkwKart); }

int mkw_sim_load_course_wrap(void *course, const char *disc_root, const char *course_szs) {
    return mkw_load_course((MkwCourse *)course, disc_root, course_szs);
}

void mkw_sim_free_course_wrap(void *course) {
    mkw_free_course((MkwCourse *)course);
}

int mkw_sim_load_param_wrap(void *param, const char *disc_root,
                            uint32_t driver_id, uint32_t vehicle_id, uint32_t auto_drift) {
    return mkw_load_param((MkwParam *)param, disc_root, driver_id, vehicle_id, auto_drift);
}

void mkw_sim_init_kart_wrap(void *kart, const void *course, const void *param) {
    mkw_init_kart((MkwKart *)kart, (const MkwCourse *)course, (const MkwParam *)param);
}

void mkw_sim_step_and_export(void *kart, const void *course,
                             uint16_t button, int8_t stick_x, int8_t stick_y,
                             uint32_t out_w[MKW_NF]) {
    MkwPadIn pad = {button, stick_x, stick_y, 0};
    mkw_step_kart((MkwKart *)kart, (const MkwCourse *)course, pad);
    mkw_export_raw((const MkwKart *)kart, out_w);
}

void mkw_sim_export_raw_wrap(const void *kart, uint32_t out_w[MKW_NF]) {
    mkw_export_raw((const MkwKart *)kart, out_w);
}

void mkw_sim_copy_ckpts(const void *course, float *out_lx_lz_rx_rz, int *out_n, int max_n) {
    const MkwCourse *c = (const MkwCourse *)course;
    int n = (int)c->num_ckpts;
    if (n > max_n) n = max_n;
    for (int i = 0; i < n; i++) {
        out_lx_lz_rx_rz[i * 4 + 0] = c->ckpts[i].lx;
        out_lx_lz_rx_rz[i * 4 + 1] = c->ckpts[i].lz;
        out_lx_lz_rx_rz[i * 4 + 2] = c->ckpts[i].rx;
        out_lx_lz_rx_rz[i * 4 + 3] = c->ckpts[i].rz;
    }
    *out_n = n;
}

/* KMP checkpoint table plus the first successor of every checkpoint
 * (ckpts[i].next[0]); falls back to (i + 1) % n when a checkpoint has no
 * successor or the successor index is out of range. */
void mkw_sim_copy_ckpts_dag(const void *course, float *out_lx_lz_rx_rz,
                            uint16_t *out_next0, int *out_n, int max_n) {
    const MkwCourse *c = (const MkwCourse *)course;
    int n = (int)c->num_ckpts;
    if (n > max_n) n = max_n;
    for (int i = 0; i < n; i++) {
        out_lx_lz_rx_rz[i * 4 + 0] = c->ckpts[i].lx;
        out_lx_lz_rx_rz[i * 4 + 1] = c->ckpts[i].lz;
        out_lx_lz_rx_rz[i * 4 + 2] = c->ckpts[i].rx;
        out_lx_lz_rx_rz[i * 4 + 3] = c->ckpts[i].rz;
        int nx = (int)c->ckpts[i].next[0];
        if (c->ckpts[i].n_next == 0 || nx >= n) nx = (i + 1) % n;
        out_next0[i] = (uint16_t)nx;
    }
    *out_n = n;
}

/* Raw successor info for DAG sanity checks: returns n_next of checkpoint i
 * and writes up to 6 successors. */
int mkw_sim_ckpt_succ(const void *course, int i, int *out_next6) {
    const MkwCourse *c = (const MkwCourse *)course;
    if (i < 0 || i >= (int)c->num_ckpts) return -1;
    for (int j = 0; j < 6; j++) out_next6[j] = (int)c->ckpts[i].next[j];
    return (int)c->ckpts[i].n_next;
}

int mkw_sim_num_ckpts(const void *course) {
    return (int)((const MkwCourse *)course)->num_ckpts;
}

/* Chaos perturbations (shell / bump stand-ins for live 12-player races). */
void mkw_sim_chaos_speed_scale(void *kart, float s) {
    MkwKart *k = (MkwKart *)kart;
    k->move.speed *= s;
}

/* Adds dv (units/frame) of external velocity along the kart's right axis,
 * the same channel the game uses for kart-kart bumps (move.c bump push). */
void mkw_sim_chaos_lateral(void *kart, float dv) {
    MkwKart *k = (MkwKart *)kart;
    MkwVec3 ax = k->phys.x_axis;
    k->dyn.ext_vel.x += ax.x * dv;
    k->dyn.ext_vel.y += ax.y * dv;
    k->dyn.ext_vel.z += ax.z * dv;
}

/* ---------------------------------------------------------------------- */
/* 12-player Grand Prix (mkw-sim race12) bridge, used by gp12_mode=1 and   */
/* libmkw_live_obs_gp12.so. Everything crosses as flat arrays.             */
/* ---------------------------------------------------------------------- */
#include "mkw_race12.h"
#include <string.h>

size_t mkw_sim_sizeof_race12(void) { return sizeof(MkwRace12); }
size_t mkw_sim_sizeof_item_table(void) { return sizeof(MkwItemSlotTable); }

int mkw_sim_load_item_table(void *table, const char *disc_root) {
    return mkw_load_item_slot((MkwItemSlotTable *)table, disc_root);
}

/* params: array of 12 MkwParam pointers (may repeat). */
void mkw_sim_r12_init(void *race, const void *course, const void *const *params,
                      const void *item_table, int tier, int target_lap, uint32_t seed) {
    MkwParam *ps = (MkwParam *)malloc(sizeof(MkwParam) * MKW_NUM_PLAYERS);
    for (int p = 0; p < MKW_NUM_PLAYERS; p++) ps[p] = *(const MkwParam *)params[p];
    MkwRace12Config cfg = mkw_race12_default_config();
    cfg.tier = (uint8_t)(tier == 1 ? 1 : 2);
    cfg.num_players = MKW_NUM_PLAYERS;
    cfg.target_lap = (uint8_t)(target_lap > 0 ? target_lap : 4);
    cfg.seed = seed;
    mkw_race12_init((MkwRace12 *)race, (const MkwCourse *)course, ps,
                    (const MkwItemSlotTable *)item_table, cfg);
    free(ps);
}

/* Re-seed a copied init template. Must equal mkw_race12_init's seeding
 * (race12.c); test_gp12_env.py checks template+reseed == fresh init. */
void mkw_sim_r12_reseed(void *race, uint32_t seed) {
    MkwRace12 *r = (MkwRace12 *)race;
    r->cfg.seed = seed;
    r->rng = 0xD1B54A32D192ED03ull ^ ((uint64_t)seed * 0x9E3779B97F4A7C15ull);
}

void mkw_sim_r12_step(void *race, const void *course, const uint16_t *buttons,
                      const int8_t *sx, const int8_t *sy) {
    MkwPadIn pads[MKW_NUM_PLAYERS];
    for (int p = 0; p < MKW_NUM_PLAYERS; p++) {
        pads[p].button = buttons[p];
        pads[p].stick_x = sx[p];
        pads[p].stick_y = sy[p];
        pads[p]._pad = 0;
    }
    mkw_race12_step((MkwRace12 *)race, (const MkwCourse *)course, pads);
}

void *mkw_sim_r12_kart(void *race, int p) { return &((MkwRace12 *)race)->karts[p]; }
uint32_t mkw_sim_r12_frame(const void *race) { return ((const MkwRace12 *)race)->race_frame; }

/* Per-kart state used by the live observation and reward functions. */
void mkw_sim_r12_export(const void *race, uint32_t *raws, float *flags, int nflags) {
    const MkwRace12 *r = (const MkwRace12 *)race;
    for (int p = 0; p < MKW_NUM_PLAYERS; p++) {
        if (raws) mkw_export_raw(&r->karts[p], raws + (size_t)p * MKW_NF);
        if (!flags) continue;
        const MkwKartMP *m = &r->mp[p];
        float v[18];
        v[0] = (float)m->rank;
        v[1] = (float)m->finished;
        v[2] = (float)m->finish_frame;
        v[3] = (float)m->is_trailing;
        v[4] = (m->star_timer > 0 || m->mega_timer > 0 || m->bullet_timer > 0) ? 1.0f : 0.0f;
        v[5] = (m->stun_timer > 0 || m->shrink_timer > 0) ? 1.0f : 0.0f;
        v[6] = m->incoming_threat_dist;
        v[7] = (m->roulette_timer > 0) ? 1.0f : 0.0f;
        v[8] = (float)m->held_item;
        v[9] = (float)m->held_count;
        v[10] = (float)m->stat_bumps;
        v[11] = (float)m->stat_slipstreams;
        v[12] = (float)m->stat_boxes;
        v[13] = (float)m->stat_items_used;
        v[14] = (float)m->stat_hits_landed;
        v[15] = (float)m->stat_hits_taken;
        v[16] = (float)m->stat_blocks;
        v[17] = (float)m->stat_shock_dodges;
        for (int i = 0; i < nflags && i < 18; i++) flags[(size_t)p * nflags + i] = v[i];
    }
}

/* ---- test hooks (test_gp12_env.py item trailing / block gates) ---- */

/* Hand kart p an item (no roulette, not yet trailing). */
void mkw_sim_r12_test_give_item(void *race, int p, int item, int count) {
    MkwKartMP *m = &((MkwRace12 *)race)->mp[p];
    m->held_item = item;
    m->held_count = count;
    m->pending_item = MKW_GP_ITEM_NONE;
    m->roulette_timer = 0;
    m->is_trailing = 0;
    m->triple_out = 0;
}

/* Red shell owned by `owner`, homing on `target`, placed `back` units
 * directly behind the target and flying along its heading. Returns the item
 * slot or -1. */
int mkw_sim_r12_test_red_shell_behind(void *race, int owner, int target, float back) {
    MkwRace12 *r = (MkwRace12 *)race;
    int slot = mkw_race12_spawn_item(r, (uint32_t)owner, MKW_GP_ITEM_RED_SHELL, 0, 0.0f);
    if (slot < 0) return -1;
    const MkwKart *k = &r->karts[target];
    MkwVec3 d = k->move.dir;
    float n = sqrtf(d.x * d.x + d.z * d.z);
    if (n < 1e-6f) {
        d = k->phys.z_axis;
        n = sqrtf(d.x * d.x + d.z * d.z);
    }
    d.x /= n;
    d.z /= n;
    MkwWorldItem *w = &r->items[slot];
    w->type = MKW_GP_ITEM_RED_SHELL;
    w->target = (uint8_t)target;
    w->pos.x = k->dyn.pos.x - d.x * back;
    w->pos.y = k->dyn.pos.y + 30.0f;
    w->pos.z = k->dyn.pos.z - d.z * back;
    w->vel.x = d.x * 130.0f;
    w->vel.y = 0.0f;
    w->vel.z = d.z * 130.0f;
    w->cur_ckpt = (uint16_t)k->race.checkpoint_id;
    return slot;
}

int mkw_sim_r12_test_state_bit(const void *race, int p, int bit) {
    return mkw_bit_on(&((const MkwRace12 *)race)->karts[p].st, bit) ? 1 : 0;
}

/* KMP item boxes as flat x,y,z triples; returns the count. */
int mkw_sim_copy_item_boxes(const void *course, float *xyz, int max_n) {
    const MkwCourse *c = (const MkwCourse *)course;
    int n = (int)c->num_item_boxes;
    if (n > MKW_MAX_ITEM_BOXES) n = MKW_MAX_ITEM_BOXES;
    if (n > max_n) n = max_n;
    for (int b = 0; b < n; b++) {
        xyz[b * 3 + 0] = c->item_boxes[b].pos.x;
        xyz[b * 3 + 1] = c->item_boxes[b].pos.y;
        xyz[b * 3 + 2] = c->item_boxes[b].pos.z;
    }
    return n;
}

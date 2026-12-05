/* race12.c -- 12-player Grand Prix layer (Tier 1 contact/slipstream/ranking,
 * Tier 2 item boxes, roulette, trailing, projectiles, global items).
 *
 * The single-kart step (mkw_step_kart) is called unchanged for every kart; all
 * multiplayer effects are applied before/after it through MkwKartMP side state
 * and the public MkwKart fields (move.speed, soft_speed_limit, dyn.ext_vel,
 * offroad invincibility, mushroom boost slot). The TT item director never sees
 * the L button (race12 owns items), so TT starting mushrooms are never fired.
 *
 * Every stepping function is MK_HD, flat and allocation-free.
 */
#include <string.h>

#include "mkw_race12.h"
#include "mkw_sim.h"

#ifndef __CUDACC__
#include <stdio.h>
#include <stdlib.h>
#include "mkw_arc.h"
#endif

/* ---- tunables (frames are 60 Hz, distances in KMP units) ---- */
#define R12_BOX_RADIUS        220.0f
#define R12_BOX_RESPAWN       180u
#define R12_ROULETTE_FRAMES   180u
#define R12_ROULETTE_MIN_SPIN 30u
#define R12_GLOBAL_COOLDOWN   1800u
#define R12_BUMP_COOLDOWN     8u
#define R12_KNOCK_FRAMES      30u
#define R12_SLIP_MIN_DIST     300.0f
#define R12_SLIP_MAX_DIST     2400.0f
#define R12_SLIP_CHARGE       120u
#define R12_SLIP_BOOST        45u
#define R12_SLIP_BONUS        22.0f
#define R12_STAR_FRAMES       450u
#define R12_MEGA_FRAMES       450u
#define R12_GOLDEN_FRAMES     450u
#define R12_BLOOPER_FRAMES    420u
#define R12_POW_WARN          180u
#define R12_BULLET_SPEED      145.0f
#define R12_GREEN_FWD         135.0f
#define R12_GREEN_BWD         115.0f
#define R12_RED_SPEED         130.0f
#define R12_BLUE_SPEED        175.0f
#define R12_BOBOMB_FUSE       180u
#define R12_BOBOMB_RADIUS     700.0f
#define R12_BLUE_RADIUS       800.0f
#define R12_GREEN_MAX_BOUNCE  8u
#define R12_SHELL_LIFETIME    900u
#define R12_OWNER_GRACE       20u
#define R12_STUN_SPIN         90u
#define R12_STUN_TUMBLE       90u
#define R12_STUN_SQUISH       120u
#define R12_STUN_BANANA       60u
#define R12_STUN_POW          60u
#define R12_INVULN_AFTER_HIT  60u

/* KCL attribute masks for item projectiles (subset of collide.c's masks). */
#define R12_KCL_FLOOR         0x20E80FFFu
#define R12_KCL_WALL          (0xD010F000u & ~(1u << 20)) /* items pass player-only walls */
#define R12_KCL_FALL          (1u << 16)

/* ---- small math helpers ---- */
static MK_HD float r12_minf(float a, float b) { return a < b ? a : b; }
static MK_HD float r12_maxf(float a, float b) { return a > b ? a : b; }
static MK_HD float r12_clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
static MK_HD int r12_finite(float x) { return (mkw_f2u(x) & 0x7F800000u) != 0x7F800000u; }
static MK_HD int r12_v3_finite(MkwVec3 v) { return r12_finite(v.x) && r12_finite(v.y) && r12_finite(v.z); }

static MK_HD MkwVec3 r12_hnorm(MkwVec3 v, float *out_len) {
    float l = mkw_sqrtf(v.x * v.x + v.z * v.z);
    if (out_len) *out_len = l;
    if (!(l > 1e-4f)) return (MkwVec3){0.0f, 0.0f, 0.0f};
    return (MkwVec3){v.x / l, 0.0f, v.z / l};
}

static MK_HD float r12_dist(MkwVec3 a, MkwVec3 b) { return mkw_v3_len(mkw_v3_sub(a, b)); }

/* ---- deterministic PRNG (splitmix64) ---- */
static MK_HD uint32_t r12_rand(MkwRace12 *r) {
    r->rng += 0x9E3779B97F4A7C15ull;
    uint64_t z = r->rng;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return (uint32_t)((z ^ (z >> 31)) >> 32);
}

/* ---- per-kart helpers ---- */
static MK_HD MkwVec3 r12_kart_dir(const MkwKart *k) {
    MkwVec3 d = r12_hnorm(k->move.dir, NULL);
    if (d.x == 0.0f && d.z == 0.0f) d = r12_hnorm(k->phys.z_axis, NULL);
    return d;
}

static MK_HD float r12_kart_radius(const MkwRace12 *r, uint32_t p) {
    float rad = r12_clampf(r->karts[p].phys.bounding_radius * 1.25f, 140.0f, 170.0f);
    if (r->mp[p].mega_timer > 0) rad *= 1.6f;
    else if (r->mp[p].shrink_timer > 0) rad *= 0.6f;
    return rad;
}

static MK_HD int r12_is_invincible(const MkwKartMP *m) {
    return m->star_timer > 0 || m->bullet_timer > 0 || m->mega_timer > 0;
}

static MK_HD int r12_item_trailable(int32_t it) {
    return it == MKW_GP_ITEM_GREEN_SHELL || it == MKW_GP_ITEM_RED_SHELL ||
           it == MKW_GP_ITEM_BANANA || it == MKW_GP_ITEM_FIB || it == MKW_GP_ITEM_BOBOMB;
}

static MK_HD int r12_item_triple(int32_t it) {
    return it == MKW_GP_ITEM_TRIPLE_GREEN || it == MKW_GP_ITEM_TRIPLE_RED ||
           it == MKW_GP_ITEM_TRIPLE_BANANA;
}

static MK_HD void r12_clear_item(MkwKartMP *m) {
    m->held_item = MKW_GP_ITEM_NONE;
    m->held_count = 0;
    m->is_trailing = 0;
    m->triple_out = 0;
}

static MK_HD void r12_stun(MkwRace12 *r, uint32_t victim, uint16_t frames, uint8_t kind, int attacker) {
    MkwKartMP *m = &r->mp[victim];
    if (m->stun_timer < frames) m->stun_timer = frames;
    m->stun_kind = kind;
    m->invuln_timer = (uint16_t)(frames + R12_INVULN_AFTER_HIT);
    m->slipstream_charge = 0;
    m->slipstream_boost = 0;
    m->is_trailing = (m->triple_out != 0) ? m->is_trailing : 0;
    if (m->stat_hits_taken < 0xFFFFu) m->stat_hits_taken++;
    if (attacker >= 0 && (uint32_t)attacker != victim && r->mp[attacker].stat_hits_landed < 0xFFFFu)
        r->mp[attacker].stat_hits_landed++;
}

/* Can this kart be hit by an item/attack right now? */
static MK_HD int r12_hittable(const MkwRace12 *r, uint32_t p) {
    const MkwKartMP *m = &r->mp[p];
    return !r12_is_invincible(m) && m->invuln_timer == 0;
}

/* ---- checkpoint helpers ---- */
static MK_HD MkwVec3 r12_ckpt_mid(const MkwCourse *c, uint32_t i) {
    const MkwCkpt *ck = &c->ckpts[i];
    return (MkwVec3){0.5f * (ck->lx + ck->rx), 0.0f, 0.5f * (ck->lz + ck->rz)};
}

static MK_HD MkwVec3 r12_ckpt_fwd(const MkwCourse *c, uint32_t i) {
    const MkwCkpt *ck = &c->ckpts[i];
    return r12_hnorm((MkwVec3){ck->rz - ck->lz, 0.0f, ck->lx - ck->rx}, NULL);
}

static MK_HD uint16_t r12_ckpt_next(const MkwCourse *c, uint32_t i) {
    const MkwCkpt *ck = &c->ckpts[i];
    uint32_t n = (ck->n_next > 0) ? ck->next[0] : (i + 1u);
    return (uint16_t)((c->num_ckpts > 0) ? (n % c->num_ckpts) : 0u);
}

/* Advance a path cursor past every checkpoint line already crossed. */
static MK_HD uint16_t r12_ckpt_advance(const MkwCourse *c, uint16_t cur, MkwVec3 pos, float reach) {
    if (c->num_ckpts == 0) return 0;
    for (int it = 0; it < 4; it++) {
        MkwVec3 mid = r12_ckpt_mid(c, cur);
        MkwVec3 fwd = r12_ckpt_fwd(c, cur);
        MkwVec3 d = {pos.x - mid.x, 0.0f, pos.z - mid.z};
        float along = d.x * fwd.x + d.z * fwd.z;
        float hl = mkw_sqrtf(d.x * d.x + d.z * d.z);
        if (along > 0.0f || hl < reach) cur = r12_ckpt_next(c, cur);
        else break;
    }
    return cur;
}

/* ================================================================ */
/* Grid                                                              */
/* ================================================================ */
static const int8_t R12_GRID_X[12][12] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {-5, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {-10, 0, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {-10, 5, -5, 10, 0, 0, 0, 0, 0, 0, 0, 0},
    {-10, 0, 10, -5, 5, 0, 0, 0, 0, 0, 0, 0},
    {-10, -2, 6, -6, 2, 10, 0, 0, 0, 0, 0, 0},
    {-5, 5, -10, 0, 10, -5, 5, 0, 0, 0, 0, 0},
    {-10, 0, 10, -5, 5, -10, 0, 10, 0, 0, 0, 0},
    {-10, -2, 6, -6, 2, 10, -10, -2, 6, 0, 0, 0},
    {-10, 0, 10, -5, 5, -10, 0, 10, -5, 5, 0, 0},
    {-10, -2, 6, -6, 2, 10, -10, -2, 6, -6, 2, 0},
    {-10, -2, 6, -6, 2, 10, -10, -2, 6, -6, 2, 10},
};
static const int8_t R12_GRID_Z[12][12] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0},
    {0, 0, 1, 1, 1, 2, 2, 0, 0, 0, 0, 0},
    {0, 0, 0, 1, 1, 2, 2, 2, 0, 0, 0, 0},
    {0, 0, 0, 1, 1, 1, 2, 2, 2, 0, 0, 0},
    {0, 0, 0, 1, 1, 2, 2, 2, 3, 3, 0, 0},
    {0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 0},
    {0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3},
};

MK_HD MkwVec3 mkw_race12_grid_pos(const MkwCourse *c, uint32_t placement, uint32_t n) {
    const float DEG2RAD = 3.1415927f / 180.0f;
    if (n < 1) n = 1;
    if (n > 12) n = 12;
    if (placement >= n) placement = n - 1;
    MkwQuat rot = mkw_q_from_rpy_deg(c->ktpt_rot_deg);
    MkwVec3 z_axis = mkw_q_rotate(rot, (MkwVec3){0.0f, 0.0f, -1.0f});
    MkwVec3 x_axis = mkw_q_rotate(rot, (MkwVec3){-1.0f, 0.0f, 0.0f});
    int dir = (c->pole_pos == 1) ? -1 : 1;
    int narrow = (c->narrow_start == 1);
    float ang = narrow ? 25.0f : 30.0f;
    float tmp0 = 800.0f, tmp1 = 1200.0f;
    float tmp2 = narrow ? 250.0f : 400.0f;
    float tmp3 = narrow ? 0.0f : 100.0f;
    float cs = mkw_cosf(ang * DEG2RAD);
    float sn = mkw_sinf(ang * DEG2RAD) * (float)dir;

    int xt = dir * R12_GRID_X[n - 1][0];
    float x_scalar = sn * (tmp0 * ((float)xt + 10.0f) / 10.0f) / cs;
    MkwVec3 x_tmp = mkw_v3_scale(z_axis, -x_scalar);
    int zt = R12_GRID_Z[n - 1][placement];
    float z_scalar = tmp2 * (float)(zt / 2) + tmp1 * (float)zt + tmp3 * (float)((zt + 1) / 2);
    MkwVec3 z_tmp = mkw_v3_scale(z_axis, z_scalar);
    MkwVec3 tmp_pos = mkw_v3_add(mkw_v3_sub(mkw_v3_add(x_tmp, z_tmp), mkw_v3_scale(x_axis, tmp0)), c->ktpt_pos);
    MkwVec3 v_res = mkw_v3_add(mkw_v3_scale(x_axis, cs), mkw_v3_scale(z_axis, sn));
    int pt = dir * R12_GRID_X[n - 1][placement];
    float t_scalar = tmp0 * ((float)pt + 10.0f) / (cs * 10.0f);
    return mkw_v3_add(tmp_pos, mkw_v3_scale(v_res, t_scalar));
}

static MK_HD void r12_place_kart(MkwKart *k, const MkwCourse *c, MkwVec3 pos) {
    MkwVec3 inf_pos = {1e30f, 1e30f, 1e30f};
    MkwVec3 push = {0.0f, 0.0f, 0.0f};
    MkwColInfo ci;
    memset(&ci, 0, sizeof(ci));
    mkw_kcl_check_sphere_full_push(&c->kcl, pos, inf_pos, 100.0f, 0xFFFFFFFFu, &push, &ci);
    if (ci.hit_floor) {
        pos = mkw_v3_add(mkw_v3_add(pos, ci.tangent_off), mkw_v3_scale(ci.floor_nrm, -100.0f));
        pos = mkw_v3_add(pos, mkw_v3_scale(ci.floor_nrm, k->param.bsp.initial_y_pos));
    } else {
        pos.y += k->param.bsp.initial_y_pos;
    }
    k->dyn.pos = pos;
    mkw_phys_update_pose(k);
    mkw_collide_set_hitbox_last_pos(k);
    k->phys.pos = k->dyn.pos;
}

/* ================================================================ */
/* Item table                                                        */
/* ================================================================ */
/* Cleanroom fallback weights (used only when ItemSlot.bin is unavailable):
 * hand-shaped rank buckets, front = defensive, back = power items. */
MK_HD void mkw_item_slot_fallback(MkwItemSlotTable *t) {
    memset(t, 0, sizeof(*t));
    for (int p = 0; p < MKW_NUM_PLAYERS; p++) {
        float f = (float)p / 11.0f; /* 0 = 1st, 1 = 12th */
        float front = 1.0f - f, back = f;
        float mid = 1.0f - 2.0f * (f > 0.5f ? f - 0.5f : 0.5f - f);
        t->w[MKW_GP_ITEM_GREEN_SHELL][p]   = (uint8_t)(40.0f * front + 10.0f * mid);
        t->w[MKW_GP_ITEM_BANANA][p]        = (uint8_t)(60.0f * front * front);
        t->w[MKW_GP_ITEM_FIB][p]           = (uint8_t)(30.0f * front * front);
        t->w[MKW_GP_ITEM_RED_SHELL][p]     = (uint8_t)(15.0f * front + 40.0f * mid);
        t->w[MKW_GP_ITEM_MUSHROOM][p]      = (uint8_t)(10.0f * front + 30.0f * mid);
        t->w[MKW_GP_ITEM_TRIPLE_SHROOM][p] = (uint8_t)(40.0f * mid + 40.0f * back);
        t->w[MKW_GP_ITEM_TRIPLE_GREEN][p]  = (uint8_t)(25.0f * mid);
        t->w[MKW_GP_ITEM_TRIPLE_BANANA][p] = (uint8_t)(20.0f * front);
        t->w[MKW_GP_ITEM_TRIPLE_RED][p]    = (uint8_t)(30.0f * mid);
        t->w[MKW_GP_ITEM_BOBOMB][p]        = (uint8_t)(15.0f * mid);
        t->w[MKW_GP_ITEM_BLOOPER][p]       = (uint8_t)(10.0f * mid);
        t->w[MKW_GP_ITEM_POW][p]           = (uint8_t)(8.0f * mid);
        if (p >= 3) {
            t->w[MKW_GP_ITEM_MEGA_SHROOM][p]   = (uint8_t)(15.0f * mid + 10.0f * back);
            t->w[MKW_GP_ITEM_BLUE_SHELL][p]    = (uint8_t)(10.0f * back);
            t->w[MKW_GP_ITEM_GOLDEN_SHROOM][p] = (uint8_t)(35.0f * back);
            t->w[MKW_GP_ITEM_STAR][p]          = (uint8_t)(35.0f * back);
        }
        if (p >= 6) {
            t->w[MKW_GP_ITEM_LIGHTNING][p]   = (uint8_t)(20.0f * back);
            t->w[MKW_GP_ITEM_BULLET_BILL][p] = (uint8_t)(40.0f * back * back);
        }
    }
    t->loaded = 0;
}

#ifndef __CUDACC__
int mkw_load_item_slot(MkwItemSlotTable *t, const char *disc_root) {
    char path[512];
    snprintf(path, sizeof(path), "%s/Race/Common.szs", disc_root);
    uint8_t *u8 = NULL;
    uint32_t n = 0;
    const uint8_t *d = NULL;
    uint32_t sz = 0;
    int rc = -1;
    if (mk_szs_load(path, &u8, &n) == 0 && mk_u8_find(u8, n, "ItemSlot.bin", &d, &sz) == 0 && sz >= 3) {
        /* Layout: u8 table_count, then per table u8 rows(positions), u8 cols(items),
         * data stored item-major: cols x rows bytes. Table 0 = 12-player GP. */
        uint32_t npos = d[1], nitem = d[2];
        if (d[0] >= 1 && npos == MKW_NUM_PLAYERS && nitem == MKW_GP_NUM_ITEMS &&
            3u + npos * nitem <= sz) {
            memset(t, 0, sizeof(*t));
            for (uint32_t it = 0; it < nitem; it++)
                for (uint32_t p = 0; p < npos; p++)
                    t->w[it][p] = d[3 + it * npos + p];
            t->loaded = 1;
            rc = 0;
        }
    }
    free(u8);
    if (rc != 0) mkw_item_slot_fallback(t);
    return rc;
}
#endif

MkwRace12Config mkw_race12_default_config(void) {
    MkwRace12Config cfg;
    cfg.tier = 2;
    cfg.num_players = MKW_NUM_PLAYERS;
    cfg.target_lap = 4;
    cfg._pad = 0;
    cfg.seed = 0x12345678u;
    return cfg;
}

/* ================================================================ */
/* Init                                                              */
/* ================================================================ */
MK_HD void mkw_activate_mushroom(MkwKart *k) {
    if (!k->move.boost_active[1] || k->move.boost_mush_timer < 90) {
        k->move.boost_mush_timer = 90;
        k->move.boost_active[1] = 1;
        k->move.boost_types |= 0x0004u;
        mkw_bit_set(&k->st, MK_ST_BOOST);
    }
    k->move.extra_i[4] = 90;
    mkw_bit_set(&k->st, MK_ST_MUSHROOM_BOOST);
    if (k->move.offroad_invinc < 90) k->move.offroad_invinc = 90;
    mkw_bit_set(&k->st, MK_ST_BOOST_OFFROAD_INVINC);
}

MK_HD void mkw_race12_init(MkwRace12 *r, const MkwCourse *c, const MkwParam *params,
                           const MkwItemSlotTable *item_table, MkwRace12Config cfg) {
    memset(r, 0, sizeof(*r));
    if (cfg.num_players < 2) cfg.num_players = 2;
    if (cfg.num_players > MKW_NUM_PLAYERS) cfg.num_players = MKW_NUM_PLAYERS;
    if (cfg.target_lap == 0) cfg.target_lap = 4;
    if (cfg.tier != 1) cfg.tier = 2;
    r->cfg = cfg;
    r->rng = 0xD1B54A32D192ED03ull ^ ((uint64_t)cfg.seed * 0x9E3779B97F4A7C15ull);
    if (item_table) r->item_table = *item_table;
    else mkw_item_slot_fallback(&r->item_table);
    r->shock_cooldown = R12_GLOBAL_COOLDOWN;
    r->blue_cooldown = R12_GLOBAL_COOLDOWN;

    uint32_t n = cfg.num_players;
    for (uint32_t p = 0; p < n; p++) {
        MkwKart *k = &r->karts[p];
        mkw_init_kart(k, c, &params[p]);
        r12_place_kart(k, c, mkw_race12_grid_pos(c, p, n));
        /* GP starts with an empty item slot (no TT triple mushrooms). */
        k->race.item_id = MKW_GP_ITEM_NONE;
        k->race.item_count = 0;
        MkwKartMP *m = &r->mp[p];
        r12_clear_item(m);
        m->pending_item = MKW_GP_ITEM_NONE;
        m->finish_frame = -1;
        m->rank = (uint8_t)(p + 1);
    }

    /* Intro: zero-input frames let every kart settle onto the road. */
    MkwPadIn zpad = {0, 0, 0, 0};
    for (uint32_t f = 0; f < MKW_R12_INTRO_FRAMES; f++) {
        for (uint32_t p = 0; p < n; p++) mkw_step_kart(&r->karts[p], c, zpad);
    }
    mkw_race12_update_ranks(r);
}

/* ================================================================ */
/* Ranking                                                           */
/* ================================================================ */
static MK_HD int r12_beats(const MkwRace12 *r, uint32_t a, uint32_t b) {
    const MkwKartMP *ma = &r->mp[a], *mb = &r->mp[b];
    if (ma->finished != mb->finished) return ma->finished > mb->finished;
    if (ma->finished) {
        if (ma->finish_frame != mb->finish_frame) return ma->finish_frame < mb->finish_frame;
        return a < b;
    }
    float ca = r->karts[a].race.race_completion, cb = r->karts[b].race.race_completion;
    if (ca != cb) return ca > cb;
    return a < b;
}

MK_HD void mkw_race12_update_ranks(MkwRace12 *r) {
    uint32_t n = r->cfg.num_players;
    for (uint32_t p = 0; p < n; p++) {
        uint32_t rank = 1;
        for (uint32_t q = 0; q < n; q++)
            if (q != p && r12_beats(r, q, p)) rank++;
        r->mp[p].rank = (uint8_t)rank;
        r->karts[p].race.position = (uint8_t)rank;
    }
}

static MK_HD int r12_kart_at_rank(const MkwRace12 *r, uint32_t rank) {
    for (uint32_t p = 0; p < r->cfg.num_players; p++)
        if (r->mp[p].rank == rank) return (int)p;
    return -1;
}

/* ================================================================ */
/* Tier 1: contact                                                   */
/* ================================================================ */
static MK_HD void r12_bounce(MkwRace12 *r, uint32_t i, uint32_t j, MkwVec3 n, float overlap) {
    MkwKart *ki = &r->karts[i], *kj = &r->karts[j];
    float wi = r12_maxf(ki->param.stats.weight, 0.1f);
    float wj = r12_maxf(kj->param.stats.weight, 0.1f);
    /* Mega / star / bullet karts behave as very heavy. */
    if (r12_is_invincible(&r->mp[i])) wi *= 4.0f;
    if (r12_is_invincible(&r->mp[j])) wj *= 4.0f;
    float ratio_i = wj / (wi + wj);
    float ratio_j = wi / (wi + wj);

    /* Positional depenetration, split by weight. */
    float sep = r12_minf(overlap, 80.0f);
    ki->dyn.pos = mkw_v3_add(ki->dyn.pos, mkw_v3_scale(n, sep * ratio_i));
    kj->dyn.pos = mkw_v3_sub(kj->dyn.pos, mkw_v3_scale(n, sep * ratio_j));
    ki->phys.pos = ki->dyn.pos;
    kj->phys.pos = kj->dyn.pos;

    if (r->mp[i].bump_cooldown > 0 || r->mp[j].bump_cooldown > 0) return;

    MkwVec3 rel = mkw_v3_sub(ki->dyn.vel, kj->dyn.vel);
    float approach = -(rel.x * n.x + rel.z * n.z); /* > 0 when closing */
    if (!r12_finite(approach)) approach = 0.0f;
    float dv = 1.5f * r12_clampf(approach, 0.0f, 120.0f) + 10.0f;
    MkwVec3 di = mkw_v3_scale(n, dv * ratio_i);
    MkwVec3 dj = mkw_v3_scale(n, -dv * ratio_j);
    ki->dyn.ext_vel.x += di.x;
    ki->dyn.ext_vel.z += di.z;
    kj->dyn.ext_vel.x += dj.x;
    kj->dyn.ext_vel.z += dj.z;
    r->mp[i].bump_cooldown = R12_BUMP_COOLDOWN;
    r->mp[j].bump_cooldown = R12_BUMP_COOLDOWN;
    r->mp[i].knock_timer = R12_KNOCK_FRAMES;
    r->mp[j].knock_timer = R12_KNOCK_FRAMES;
    if (r->mp[i].stat_bumps < 0xFFFFu) r->mp[i].stat_bumps++;
    if (r->mp[j].stat_bumps < 0xFFFFu) r->mp[j].stat_bumps++;
}

static MK_HD void step_kart_vs_kart(MkwRace12 *r) {
    uint32_t n = r->cfg.num_players;
    for (uint32_t i = 0; i < n; i++) {
        for (uint32_t j = i + 1; j < n; j++) {
            MkwKart *ki = &r->karts[i], *kj = &r->karts[j];
            MkwVec3 d = mkw_v3_sub(ki->dyn.pos, kj->dyn.pos);
            float rsum = r12_kart_radius(r, i) + r12_kart_radius(r, j);
            float d2 = mkw_v3_dot(d, d);
            if (!(d2 < rsum * rsum)) continue;
            float dist = mkw_sqrtf(d2);
            float hl;
            MkwVec3 nrm = r12_hnorm(d, &hl);
            if (hl < 1e-3f) {
                MkwVec3 x = r12_hnorm(ki->phys.x_axis, NULL);
                nrm = (x.x == 0.0f && x.z == 0.0f) ? (MkwVec3){1.0f, 0.0f, 0.0f} : x;
            }
            float overlap = rsum - dist;

            MkwKartMP *mi = &r->mp[i], *mj = &r->mp[j];
            int si = mi->star_timer > 0 || mi->bullet_timer > 0;
            int sj = mj->star_timer > 0 || mj->bullet_timer > 0;
            int gi = mi->mega_timer > 0, gj = mj->mega_timer > 0;
            int ti = mi->shrink_timer > 0, tj = mj->shrink_timer > 0;

            /* Crush interactions first: star/bullet tumble, mega/normal-vs-shrunk squish. */
            if (si != sj && !(si ? (gj || sj) : (gi || si))) {
                uint32_t att = si ? i : j, vic = si ? j : i;
                if (r12_hittable(r, vic)) r12_stun(r, vic, R12_STUN_TUMBLE, 2, (int)att);
            } else if (!si && !sj && gi != gj) {
                uint32_t att = gi ? i : j, vic = gi ? j : i;
                if (r12_hittable(r, vic)) r12_stun(r, vic, R12_STUN_SQUISH, 3, (int)att);
            } else if (!si && !sj && !gi && !gj && ti != tj) {
                uint32_t att = ti ? j : i, vic = ti ? i : j;
                if (r12_hittable(r, vic)) r12_stun(r, vic, R12_STUN_SQUISH, 3, (int)att);
            }
            r12_bounce(r, i, j, nrm, overlap);
        }
    }
}

/* ================================================================ */
/* Tier 1: slipstream                                                */
/* ================================================================ */
static MK_HD void step_slipstream(MkwRace12 *r) {
    uint32_t n = r->cfg.num_players;
    for (uint32_t i = 0; i < n; i++) {
        MkwKart *ki = &r->karts[i];
        MkwKartMP *mi = &r->mp[i];
        int drafting = 0;
        if (ki->move.speed > 50.0f && mi->stun_timer == 0 && ki->race.stage >= 2u) {
            MkwVec3 di = r12_kart_dir(ki);
            for (uint32_t j = 0; j < n && !drafting; j++) {
                if (j == i) continue;
                MkwVec3 d = mkw_v3_sub(r->karts[j].dyn.pos, ki->dyn.pos);
                float dist = mkw_v3_len(d);
                if (!(dist > R12_SLIP_MIN_DIST && dist < R12_SLIP_MAX_DIST)) continue;
                MkwVec3 to_j = mkw_v3_scale(d, 1.0f / dist);
                MkwVec3 dj = r12_kart_dir(&r->karts[j]);
                if (di.x * to_j.x + di.z * to_j.z > 0.94f && mkw_v3_dot(di, dj) > 0.85f) drafting = 1;
            }
        }
        if (drafting) {
            if (++mi->slipstream_charge >= R12_SLIP_CHARGE) {
                mi->slipstream_charge = 0;
                mi->slipstream_boost = R12_SLIP_BOOST;
                if (mi->stat_slipstreams < 0xFFFFu) mi->stat_slipstreams++;
            }
        } else {
            mi->slipstream_charge = (mi->slipstream_charge > 2u) ? (uint16_t)(mi->slipstream_charge - 2u) : 0u;
        }
    }
}

/* Raise the speed cap by `bonus` above base speed and push speed toward it.
 * Applied after mkw_step_kart: move.calc next frame decays soft_speed_limit by
 * at most 3 u/f, so the effect is smooth and bounded. */
static MK_HD void r12_speed_bonus(MkwKart *k, float bonus, float accel) {
    float target = r12_minf(k->move.base_speed + bonus, 150.0f);
    if (!r12_finite(target)) return;
    if (k->move.soft_speed_limit < target) k->move.soft_speed_limit = target;
    if (k->move.speed > 0.0f && k->move.speed < target)
        k->move.speed = r12_minf(k->move.speed + accel, target);
}

/* ================================================================ */
/* Tier 2: items                                                     */
/* ================================================================ */
MK_HD int32_t mkw_race12_roll_item(MkwRace12 *r, uint32_t rank) {
    uint32_t n = r->cfg.num_players;
    if (rank < 1) rank = 1;
    if (rank > n) rank = n;
    /* Map the rank onto the 12-column table for smaller fields. */
    uint32_t col = (n == MKW_NUM_PLAYERS) ? (rank - 1u) : ((rank - 1u) * 11u) / (n - 1u);

    int blue_live = 0, shock_live = 0, blooper_live = 0, pow_live = 0;
    for (uint32_t p = 0; p < n; p++) {
        int32_t h = r->mp[p].held_item, q = r->mp[p].pending_item;
        if (h == MKW_GP_ITEM_BLUE_SHELL || q == MKW_GP_ITEM_BLUE_SHELL) blue_live = 1;
        if (h == MKW_GP_ITEM_LIGHTNING || q == MKW_GP_ITEM_LIGHTNING) shock_live = 1;
        if (h == MKW_GP_ITEM_BLOOPER || q == MKW_GP_ITEM_BLOOPER) blooper_live = 1;
        if (h == MKW_GP_ITEM_POW || q == MKW_GP_ITEM_POW) pow_live = 1;
    }
    for (uint32_t i = 0; i < MKW_MAX_WORLD_ITEMS; i++)
        if (r->items[i].active && r->items[i].type == MKW_GP_ITEM_BLUE_SHELL) blue_live = 1;

    uint32_t w[MKW_GP_NUM_ITEMS];
    uint32_t total = 0;
    for (uint32_t it = 0; it < MKW_GP_NUM_ITEMS; it++) {
        uint32_t v = r->item_table.w[it][col];
        if (it == MKW_GP_ITEM_THUNDERCLOUD) v = 0; /* not simulated */
        if (it == MKW_GP_ITEM_BLUE_SHELL && (blue_live || r->blue_cooldown > 0)) v = 0;
        if (it == MKW_GP_ITEM_LIGHTNING && (shock_live || r->shock_cooldown > 0)) v = 0;
        if (it == MKW_GP_ITEM_BLOOPER && blooper_live) v = 0;
        if (it == MKW_GP_ITEM_POW && pow_live) v = 0;
        w[it] = v;
        total += v;
    }
    if (total == 0) return MKW_GP_ITEM_MUSHROOM;
    uint32_t x = r12_rand(r) % total;
    for (uint32_t it = 0; it < MKW_GP_NUM_ITEMS; it++) {
        if (x < w[it]) return (int32_t)it;
        x -= w[it];
    }
    return MKW_GP_ITEM_MUSHROOM;
}

static MK_HD int32_t r12_item_count(int32_t it) {
    if (it == MKW_GP_ITEM_TRIPLE_SHROOM || r12_item_triple(it)) return 3;
    if (it == MKW_GP_ITEM_NONE) return 0;
    return 1;
}

/* World-item type for a held item (triples fire their single variant). */
static MK_HD int32_t r12_single_of(int32_t it) {
    if (it == MKW_GP_ITEM_TRIPLE_GREEN) return MKW_GP_ITEM_GREEN_SHELL;
    if (it == MKW_GP_ITEM_TRIPLE_RED) return MKW_GP_ITEM_RED_SHELL;
    if (it == MKW_GP_ITEM_TRIPLE_BANANA) return MKW_GP_ITEM_BANANA;
    return it;
}

static MK_HD int r12_alloc_item(MkwRace12 *r) {
    int oldest = -1;
    uint32_t oldest_age = 0;
    for (int i = 0; i < MKW_MAX_WORLD_ITEMS; i++) {
        if (!r->items[i].active) return i;
        uint8_t t = r->items[i].type;
        if ((t == MKW_GP_ITEM_BANANA || t == MKW_GP_ITEM_FIB) && r->items[i].timer >= oldest_age) {
            oldest_age = r->items[i].timer;
            oldest = i;
        }
    }
    return oldest; /* recycle the oldest lying banana/FIB when full */
}

MK_HD int mkw_race12_spawn_item(MkwRace12 *r, uint32_t owner, int32_t type, int backward, float stick_y) {
    int slot = r12_alloc_item(r);
    if (slot < 0) return -1;
    const MkwKart *k = &r->karts[owner];
    MkwWorldItem *w = &r->items[slot];
    memset(w, 0, sizeof(*w));
    MkwVec3 dir = r12_kart_dir(k);
    float off = r12_kart_radius(r, owner) + 90.0f;
    w->active = 1;
    w->type = (uint8_t)type;
    w->owner = (uint8_t)owner;
    w->target = 0xFF;
    w->cur_ckpt = (uint16_t)k->race.checkpoint_id;
    MkwVec3 base = k->dyn.pos;
    base.y += 30.0f;
    switch (type) {
    case MKW_GP_ITEM_GREEN_SHELL:
        w->pos = mkw_v3_add(base, mkw_v3_scale(dir, backward ? -off : off));
        w->vel = mkw_v3_scale(dir, backward ? -R12_GREEN_BWD : R12_GREEN_FWD);
        break;
    case MKW_GP_ITEM_RED_SHELL:
        w->pos = mkw_v3_add(base, mkw_v3_scale(dir, backward ? -off : off));
        if (backward) {
            w->vel = mkw_v3_scale(dir, -R12_GREEN_BWD);
            w->type = MKW_GP_ITEM_GREEN_SHELL; /* backward red = straight reverse shell */
        } else {
            w->vel = mkw_v3_scale(dir, R12_RED_SPEED);
            int t = (r->mp[owner].rank > 1) ? r12_kart_at_rank(r, r->mp[owner].rank - 1u) : -1;
            w->target = (t >= 0) ? (uint8_t)t : 0xFF;
        }
        break;
    case MKW_GP_ITEM_BANANA:
    case MKW_GP_ITEM_FIB:
        if (type == MKW_GP_ITEM_BANANA && stick_y > 0.5f) {
            w->pos = mkw_v3_add(base, mkw_v3_scale(dir, off));
            w->vel = mkw_v3_add(mkw_v3_scale(dir, r12_maxf(k->move.speed, 0.0f) + 40.0f),
                                (MkwVec3){0.0f, 35.0f, 0.0f});
        } else {
            w->pos = mkw_v3_sub(base, mkw_v3_scale(dir, off));
            w->vel = (MkwVec3){0.0f, 0.0f, 0.0f};
        }
        break;
    case MKW_GP_ITEM_BOBOMB:
        if (stick_y < -0.25f) {
            w->pos = mkw_v3_sub(base, mkw_v3_scale(dir, off));
            w->vel = (MkwVec3){0.0f, 0.0f, 0.0f};
        } else {
            w->pos = mkw_v3_add(base, mkw_v3_scale(dir, off));
            w->vel = mkw_v3_add(mkw_v3_scale(dir, r12_maxf(k->move.speed, 0.0f) + 30.0f),
                                (MkwVec3){0.0f, 40.0f, 0.0f});
        }
        break;
    case MKW_GP_ITEM_BLUE_SHELL:
        w->pos = mkw_v3_add(base, (MkwVec3){0.0f, 300.0f, 0.0f});
        w->vel = mkw_v3_scale(dir, R12_BLUE_SPEED);
        {
            int t = r12_kart_at_rank(r, 1);
            w->target = (t >= 0) ? (uint8_t)t : 0xFF;
        }
        break;
    default:
        w->active = 0;
        return -1;
    }
    return slot;
}

static MK_HD void r12_explode(MkwRace12 *r, MkwVec3 at, float radius, uint32_t owner, int main_target) {
    for (uint32_t p = 0; p < r->cfg.num_players; p++) {
        if (r12_dist(r->karts[p].dyn.pos, at) > radius) continue;
        if ((int)p == main_target && r->karts[p].move.boost_active[1]) continue; /* mushroom dodge */
        if (!r12_hittable(r, p)) continue;
        r12_stun(r, p, (int)p == main_target ? (uint16_t)120u : R12_STUN_TUMBLE, 2, (int)owner);
    }
}

MK_HD void mkw_race12_use_item(MkwRace12 *r, const MkwCourse *c, uint32_t p, float stick_y) {
    MkwKartMP *m = &r->mp[p];
    MkwKart *k = &r->karts[p];
    uint32_t n = r->cfg.num_players;
    int32_t it = m->held_item;
    if (it == MKW_GP_ITEM_NONE || m->held_count <= 0) return;
    int backward = stick_y < -0.25f;
    int consumed = 1;

    switch (it) {
    case MKW_GP_ITEM_MUSHROOM:
    case MKW_GP_ITEM_TRIPLE_SHROOM:
        mkw_activate_mushroom(k);
        break;
    case MKW_GP_ITEM_GOLDEN_SHROOM:
        if (m->golden_timer == 0) m->golden_timer = R12_GOLDEN_FRAMES;
        mkw_activate_mushroom(k);
        consumed = 0; /* unlimited presses until golden_timer expires */
        break;
    case MKW_GP_ITEM_STAR:
        m->star_timer = R12_STAR_FRAMES;
        m->stun_timer = 0;
        break;
    case MKW_GP_ITEM_MEGA_SHROOM:
        m->mega_timer = R12_MEGA_FRAMES;
        m->shrink_timer = 0;
        m->stun_timer = 0;
        break;
    case MKW_GP_ITEM_BULLET_BILL:
        m->bullet_timer = (uint16_t)(360u + ((uint32_t)(m->rank > 0 ? m->rank - 1u : 0u) * 180u) / 11u);
        m->bullet_ckpt = (c->num_ckpts > 0) ? r12_ckpt_next(c, k->race.checkpoint_id) : 0;
        m->stun_timer = 0;
        m->shrink_timer = 0;
        break;
    case MKW_GP_ITEM_LIGHTNING:
        for (uint32_t q = 0; q < n; q++) {
            if (q == p) continue;
            MkwKartMP *mq = &r->mp[q];
            const MkwKart *kq = &r->karts[q];
            if (mq->star_timer > 0 || mq->bullet_timer > 0 || mq->mega_timer > 0 ||
                mkw_bit_on(&kq->st, MK_ST_IN_CANNON) || mkw_bit_on(&kq->st, MK_ST_CANNON_START)) {
                if (mq->stat_shock_dodges < 0xFFFFu) mq->stat_shock_dodges++;
                continue;
            }
            r12_stun(r, q, R12_STUN_SPIN, 1, (int)p);
            mq->shrink_timer = (uint16_t)(300u + (12u - (uint32_t)mq->rank) * 25u);
            r12_clear_item(mq);
        }
        m->shrink_timer = 0;
        r->shock_cooldown = R12_GLOBAL_COOLDOWN;
        break;
    case MKW_GP_ITEM_BLOOPER:
        for (uint32_t q = 0; q < n; q++)
            if (q != p && r->mp[q].rank < m->rank) r->mp[q].blooper_timer = R12_BLOOPER_FRAMES;
        break;
    case MKW_GP_ITEM_POW:
        for (uint32_t q = 0; q < n; q++)
            if (q != p && r->mp[q].rank < m->rank) r->mp[q].pow_warn_timer = R12_POW_WARN;
        break;
    case MKW_GP_ITEM_BLUE_SHELL:
        mkw_race12_spawn_item(r, p, MKW_GP_ITEM_BLUE_SHELL, 0, stick_y);
        r->blue_cooldown = R12_GLOBAL_COOLDOWN;
        break;
    case MKW_GP_ITEM_THUNDERCLOUD:
        break;
    default:
        mkw_race12_spawn_item(r, p, r12_single_of(it), backward, stick_y);
        break;
    }

    if (m->stat_items_used < 0xFFFFu) m->stat_items_used++;
    if (consumed) {
        if (--m->held_count <= 0) r12_clear_item(m);
    }
}

/* Per-kart item input: roulette stop, trailing on hold, throw on release. */
static MK_HD void r12_item_input(MkwRace12 *r, const MkwCourse *c, uint32_t p, uint16_t raw_btn) {
    MkwKartMP *m = &r->mp[p];
    MkwKart *k = &r->karts[p];
    int btn = (raw_btn & MKW_R12_BTN_ITEM) != 0;
    int prev = m->prev_item_btn == 1;
    int press = btn && !prev && m->prev_item_btn != 2;
    int release = !btn && prev;
    float sy = k->st.stick_y;

    if (m->prev_item_btn == 2) { /* L held through a roulette stop: wait for release */
        m->prev_item_btn = btn ? 2 : 0;
        return;
    }
    m->prev_item_btn = (uint8_t)btn;

    int locked = k->race.stage < 2u || m->stun_timer > 0 || m->bullet_timer > 0 ||
                 mkw_bit_on(&k->st, MK_ST_BEFORE_RESPAWN) || mkw_bit_on(&k->st, MK_ST_IN_RESPAWN) ||
                 mkw_bit_on(&k->st, MK_ST_IN_CANNON);

    if (m->roulette_timer > 0) {
        if (press && m->roulette_timer <= R12_ROULETTE_FRAMES - R12_ROULETTE_MIN_SPIN) {
            m->roulette_timer = 1; /* revealed this frame by the timer tick */
            m->prev_item_btn = 2;
        }
        return;
    }
    if (locked) return;
    int32_t it = m->held_item;
    if (it == MKW_GP_ITEM_NONE) {
        m->is_trailing = 0;
        return;
    }

    if (r12_item_triple(it)) {
        if (!m->triple_out) {
            if (press) {
                m->triple_out = 1;
                m->is_trailing = 1;
            }
        } else if (press) {
            mkw_race12_use_item(r, c, p, sy);
            if (m->held_item != MKW_GP_ITEM_NONE) m->is_trailing = 1;
        }
        return;
    }
    if (r12_item_trailable(it)) {
        if (btn) {
            m->is_trailing = 1;
        } else if (release && m->is_trailing) {
            m->is_trailing = 0;
            mkw_race12_use_item(r, c, p, sy);
        }
        return;
    }
    if (press) mkw_race12_use_item(r, c, p, sy);
}

/* Shell/banana ground physics against course KCL. Returns 0 if the item died. */
static MK_HD int r12_item_ground(MkwWorldItem *w, const MkwCourse *c, int bounce, float radius) {
    MkwVec3 prev = w->pos;
    w->vel.y = r12_maxf(w->vel.y - 3.0f, -60.0f);
    w->pos = mkw_v3_add(w->pos, w->vel);
    MkwVec3 push = {0.0f, 0.0f, 0.0f};
    MkwColInfo ci;
    memset(&ci, 0, sizeof(ci));
    mkw_kcl_check_sphere_full_push(&c->kcl, w->pos, prev, radius,
                                   R12_KCL_FLOOR | R12_KCL_WALL | R12_KCL_FALL, &push, &ci);
    if (ci.surface_flags & R12_KCL_FALL) return 0;
    if (ci.hit_wall) {
        MkwVec3 wn = r12_hnorm(ci.wall_nrm, NULL);
        float vn = w->vel.x * wn.x + w->vel.z * wn.z;
        if (!bounce) return 0;
        if (vn < 0.0f) {
            w->vel.x -= 2.0f * vn * wn.x;
            w->vel.z -= 2.0f * vn * wn.z;
            if (++w->bounces > R12_GREEN_MAX_BOUNCE) return 0;
        }
    }
    if (ci.hit_wall || ci.hit_floor) {
        if (r12_v3_finite(push) && mkw_v3_len(push) < 4.0f * radius) w->pos = mkw_v3_add(w->pos, push);
    }
    if (ci.hit_floor && w->vel.y < 0.0f) w->vel.y = 0.0f;
    if (w->pos.y < -20000.0f || !r12_v3_finite(w->pos)) return 0;
    return 1;
}

/* Steer a homing projectile toward a waypoint (KMP path) or its locked target. */
static MK_HD void r12_steer(MkwWorldItem *w, MkwVec3 goal, float speed, float turn) {
    MkwVec3 want = r12_hnorm(mkw_v3_sub(goal, w->pos), NULL);
    MkwVec3 cur = r12_hnorm(w->vel, NULL);
    if (want.x == 0.0f && want.z == 0.0f) want = cur;
    MkwVec3 nd = r12_hnorm(mkw_v3_add(mkw_v3_scale(cur, 1.0f - turn), mkw_v3_scale(want, turn)), NULL);
    if (nd.x == 0.0f && nd.z == 0.0f) nd = want;
    w->vel.x = nd.x * speed;
    w->vel.z = nd.z * speed;
}

/* Try to block an incoming shell with a trailed item. Returns 1 if blocked. */
static MK_HD int r12_try_block(MkwRace12 *r, uint32_t p, const MkwWorldItem *w) {
    MkwKartMP *m = &r->mp[p];
    if (!m->is_trailing || m->held_item == MKW_GP_ITEM_NONE) return 0;
    if (!m->triple_out) {
        /* A single trailed item only covers the back and sides. */
        MkwVec3 dir = r12_kart_dir(&r->karts[p]);
        MkwVec3 to = r12_hnorm(mkw_v3_sub(w->pos, r->karts[p].dyn.pos), NULL);
        if (dir.x * to.x + dir.z * to.z > 0.5f) return 0;
    }
    if (--m->held_count <= 0) r12_clear_item(m);
    if (m->stat_blocks < 0xFFFFu) m->stat_blocks++;
    return 1;
}

static MK_HD void step_world_items(MkwRace12 *r, const MkwCourse *c) {
    uint32_t n = r->cfg.num_players;
    for (int i = 0; i < MKW_MAX_WORLD_ITEMS; i++) {
        MkwWorldItem *w = &r->items[i];
        if (!w->active) continue;
        if (w->timer < 0xFFFFu) w->timer++;
        int alive = 1;
        float rad = 70.0f;
        switch (w->type) {
        case MKW_GP_ITEM_GREEN_SHELL:
            alive = r12_item_ground(w, c, 1, 50.0f) && w->timer < R12_SHELL_LIFETIME;
            break;
        case MKW_GP_ITEM_RED_SHELL: {
            MkwVec3 goal;
            int t = (w->target != 0xFF) ? (int)w->target : -1;
            if (t >= 0 && r12_dist(r->karts[t].dyn.pos, w->pos) < 2000.0f) {
                goal = r->karts[t].dyn.pos;
                r12_steer(w, goal, R12_RED_SPEED, 0.45f);
            } else if (c->num_ckpts > 0) {
                w->cur_ckpt = r12_ckpt_advance(c, w->cur_ckpt, w->pos, 700.0f);
                goal = r12_ckpt_mid(c, w->cur_ckpt);
                r12_steer(w, goal, R12_RED_SPEED, 0.3f);
            }
            alive = r12_item_ground(w, c, 0, 50.0f) && w->timer < R12_SHELL_LIFETIME;
            break;
        }
        case MKW_GP_ITEM_BLUE_SHELL: {
            int t = r12_kart_at_rank(r, 1); /* always whoever is 1st right now */
            w->target = (t >= 0) ? (uint8_t)t : 0xFF;
            if (t < 0) { alive = 0; break; }
            MkwVec3 tp = r->karts[t].dyn.pos;
            float d = r12_dist(tp, w->pos);
            MkwVec3 goal;
            if (d < 1500.0f || w->timer > 1200u || c->num_ckpts == 0) {
                goal = tp;
            } else {
                w->cur_ckpt = r12_ckpt_advance(c, w->cur_ckpt, w->pos, 900.0f);
                goal = r12_ckpt_mid(c, w->cur_ckpt);
                goal.y = tp.y;
            }
            r12_steer(w, goal, R12_BLUE_SPEED, d < 1500.0f ? 0.6f : 0.35f);
            float hover = d < 1500.0f ? 0.0f : 400.0f;
            w->vel.y = r12_clampf((tp.y + hover - w->pos.y) * 0.2f, -60.0f, 60.0f);
            if (d < 1500.0f) {
                float sp = r12_minf(R12_BLUE_SPEED, r12_maxf(d, 20.0f));
                MkwVec3 dd = mkw_v3_sub(tp, w->pos);
                w->vel = mkw_v3_scale(dd, sp / r12_maxf(d, 1e-3f));
            }
            w->pos = mkw_v3_add(w->pos, w->vel);
            if (r12_dist(tp, w->pos) < 250.0f) {
                r12_explode(r, w->pos, R12_BLUE_RADIUS, w->owner, t);
                alive = 0;
            }
            if (w->timer > 3600u || !r12_v3_finite(w->pos)) alive = 0;
            break;
        }
        case MKW_GP_ITEM_BANANA:
        case MKW_GP_ITEM_FIB:
            rad = (w->type == MKW_GP_ITEM_FIB) ? 110.0f : 90.0f;
            if (w->bounces == 0) {
                alive = r12_item_ground(w, c, 0, 40.0f);
                w->vel.x *= 0.9f;
                w->vel.z *= 0.9f;
                if (w->vel.y == 0.0f && mkw_v3_len(w->vel) < 1.0f) {
                    w->vel = (MkwVec3){0.0f, 0.0f, 0.0f};
                    w->bounces = 1; /* settled: static from now on */
                }
                if (w->timer > 600u) w->bounces = 1;
            }
            break;
        case MKW_GP_ITEM_BOBOMB:
            rad = 90.0f;
            alive = r12_item_ground(w, c, 0, 40.0f);
            w->vel.x *= 0.95f;
            w->vel.z *= 0.95f;
            if (!alive || w->timer >= R12_BOBOMB_FUSE) {
                r12_explode(r, w->pos, R12_BOBOMB_RADIUS, w->owner, -1);
                alive = 0;
            }
            break;
        default:
            alive = 0;
            break;
        }
        if (!alive) {
            w->active = 0;
            continue;
        }

        /* Item vs kart. */
        if (w->type == MKW_GP_ITEM_BLUE_SHELL) continue;
        for (uint32_t p = 0; p < n && w->active; p++) {
            if (p == w->owner && w->timer < R12_OWNER_GRACE) continue;
            float hr = rad + r12_kart_radius(r, p) * 0.8f;
            if (mkw_v3_sqlen(mkw_v3_sub(r->karts[p].dyn.pos, w->pos)) > hr * hr) continue;
            if (w->type == MKW_GP_ITEM_BOBOMB) {
                r12_explode(r, w->pos, R12_BOBOMB_RADIUS, w->owner, -1);
                w->active = 0;
                break;
            }
            int is_shell = (w->type == MKW_GP_ITEM_GREEN_SHELL || w->type == MKW_GP_ITEM_RED_SHELL);
            if (is_shell && r12_try_block(r, p, w)) {
                w->active = 0;
                break;
            }
            if (r12_hittable(r, p)) {
                if (w->type == MKW_GP_ITEM_BANANA) r12_stun(r, p, R12_STUN_BANANA, 1, w->owner);
                else r12_stun(r, p, R12_STUN_TUMBLE, 2, w->owner);
            }
            w->active = 0; /* invincible karts destroy the item */
        }
    }

    /* Shell vs lying item: both destroyed. */
    for (int i = 0; i < MKW_MAX_WORLD_ITEMS; i++) {
        MkwWorldItem *a = &r->items[i];
        if (!a->active || (a->type != MKW_GP_ITEM_GREEN_SHELL && a->type != MKW_GP_ITEM_RED_SHELL)) continue;
        for (int j = 0; j < MKW_MAX_WORLD_ITEMS; j++) {
            MkwWorldItem *b = &r->items[j];
            if (j == i || !b->active || b->type == MKW_GP_ITEM_BLUE_SHELL) continue;
            if (mkw_v3_sqlen(mkw_v3_sub(a->pos, b->pos)) < 140.0f * 140.0f) {
                if (b->type == MKW_GP_ITEM_BOBOMB) r12_explode(r, b->pos, R12_BOBOMB_RADIUS, b->owner, -1);
                a->active = 0;
                b->active = 0;
                break;
            }
        }
    }
}

static MK_HD void step_item_boxes(MkwRace12 *r, const MkwCourse *c) {
    uint32_t n = r->cfg.num_players;
    uint32_t nb = c->num_item_boxes < MKW_MAX_ITEM_BOXES ? c->num_item_boxes : MKW_MAX_ITEM_BOXES;
    for (uint32_t b = 0; b < nb; b++) {
        if (r->box_respawn[b] > 0) {
            r->box_respawn[b]--;
            continue;
        }
        MkwVec3 bp = c->item_boxes[b].pos;
        for (uint32_t p = 0; p < n; p++) {
            MkwVec3 d = mkw_v3_sub(r->karts[p].dyn.pos, bp);
            if (mkw_v3_dot(d, d) > R12_BOX_RADIUS * R12_BOX_RADIUS) continue;
            r->box_respawn[b] = R12_BOX_RESPAWN;
            MkwKartMP *m = &r->mp[p];
            if (m->stat_boxes < 0xFFFFu) m->stat_boxes++;
            if (m->held_item == MKW_GP_ITEM_NONE && m->roulette_timer == 0 && m->golden_timer == 0) {
                m->pending_item = mkw_race12_roll_item(r, m->rank);
                m->roulette_timer = R12_ROULETTE_FRAMES;
            }
            break;
        }
    }
}

static MK_HD void r12_update_threats(MkwRace12 *r) {
    uint32_t n = r->cfg.num_players;
    for (uint32_t p = 0; p < n; p++) {
        float best = 0.0f;
        MkwVec3 kp = r->karts[p].dyn.pos;
        for (int i = 0; i < MKW_MAX_WORLD_ITEMS; i++) {
            const MkwWorldItem *w = &r->items[i];
            if (!w->active) continue;
            if (w->type != MKW_GP_ITEM_GREEN_SHELL && w->type != MKW_GP_ITEM_RED_SHELL &&
                w->type != MKW_GP_ITEM_BLUE_SHELL) continue;
            MkwVec3 d = mkw_v3_sub(kp, w->pos);
            float dist = mkw_v3_len(d);
            int threat = (w->target == p);
            if (!threat && w->type == MKW_GP_ITEM_GREEN_SHELL && dist < 3000.0f) {
                float vl = mkw_v3_len(w->vel);
                if (vl > 1.0f) {
                    float along = mkw_v3_dot(d, w->vel) / vl;
                    float lat2 = mkw_v3_dot(d, d) - along * along;
                    threat = along > 0.0f && lat2 < 400.0f * 400.0f;
                }
            }
            if (threat && (best == 0.0f || dist < best)) best = r12_maxf(dist, 1.0f);
        }
        r->mp[p].incoming_threat_dist = best;
    }
}

/* ================================================================ */
/* Step                                                              */
/* ================================================================ */
MK_HD void mkw_race12_step(MkwRace12 *r, const MkwCourse *c, const MkwPadIn *pads) {
    uint32_t n = r->cfg.num_players;
    int tier2 = (r->cfg.tier == 2);
    MkwVec3 prev_pos[MKW_NUM_PLAYERS];
    r->race_frame++;

    /* 1. Pre-step: effective pads and status overrides. */
    for (uint32_t p = 0; p < n; p++) {
        MkwKart *k = &r->karts[p];
        MkwKartMP *m = &r->mp[p];
        MkwPadIn pad = pads[p];
        pad.button = (uint16_t)(pad.button & ~MKW_R12_BTN_ITEM); /* race12 owns items */
        prev_pos[p] = k->dyn.pos;
        if (m->stun_timer > 0) {
            pad.button = 0;
            pad.stick_x = pad._pad == 1 ? 7 : 0;
            pad.stick_y = pad._pad == 1 ? 7 : 0;
        }
        if (m->bullet_timer > 0) {
            pad.button = 0x0100u; /* hold A; steering is done by the autopilot */
            pad.stick_x = pad._pad == 1 ? 7 : 0;
            pad.stick_y = pad._pad == 1 ? 7 : 0;
        }
        if (m->star_timer > 0 || m->mega_timer > 0 || m->bullet_timer > 0) {
            if (k->move.offroad_invinc < 2) k->move.offroad_invinc = 2;
            mkw_bit_set(&k->st, MK_ST_BOOST_OFFROAD_INVINC);
        }
        k->race.item_id = m->held_item;
        k->race.item_count = m->held_count;
        mkw_step_kart(k, c, pad);
        /* Respawn (fall-off) clears the item slot inside the TT step. */
        if (k->race.item_id == MKW_GP_ITEM_NONE && m->held_item != MKW_GP_ITEM_NONE) r12_clear_item(m);
    }

    /* 2. Post-step speed / control modifiers. */
    for (uint32_t p = 0; p < n; p++) {
        MkwKart *k = &r->karts[p];
        MkwKartMP *m = &r->mp[p];
        if (m->bullet_timer > 0 && c->num_ckpts > 0) {
            m->bullet_ckpt = r12_ckpt_advance(c, m->bullet_ckpt, k->dyn.pos, 900.0f);
            MkwVec3 goal = r12_ckpt_mid(c, m->bullet_ckpt);
            MkwVec3 to = mkw_v3_sub(goal, prev_pos[p]);
            float hl;
            MkwVec3 dir = r12_hnorm(to, &hl);
            if (hl > 1.0f) {
                MkwVec3 np = k->dyn.pos;
                np.x = prev_pos[p].x + dir.x * R12_BULLET_SPEED;
                np.z = prev_pos[p].z + dir.z * R12_BULLET_SPEED;
                if (np.y < prev_pos[p].y - 5.0f) np.y = prev_pos[p].y - 5.0f; /* flies over gaps */
                k->dyn.pos = np;
                k->phys.pos = np;
                float yaw = mkw_atan2f(dir.x, dir.z);
                MkwQuat q = mkw_q_from_axis_angle((MkwVec3){0.0f, 1.0f, 0.0f}, yaw);
                k->dyn.main_rot = q;
                k->dyn.full_rot = q;
                k->dyn.ext_vel = (MkwVec3){0.0f, r12_maxf(k->dyn.ext_vel.y, 0.0f), 0.0f};
                k->move.dir = dir;
                mkw_phys_update_pose(k);
                mkw_collide_set_hitbox_last_pos(k);
            }
            k->move.speed = r12_minf(k->move.soft_speed_limit, k->move.hard_speed_limit);
        }
        if (m->stun_timer > 0) {
            float damp = (m->stun_kind == 3) ? 0.80f : 0.90f;
            k->move.speed *= damp;
            k->dyn.ext_vel.x *= damp;
            k->dyn.ext_vel.z *= damp;
        } else {
            if (m->star_timer > 0) r12_speed_bonus(k, k->move.base_speed * 0.20f, 4.0f);
            else if (m->mega_timer > 0) r12_speed_bonus(k, k->move.base_speed * 0.10f, 3.0f);
            if (m->slipstream_boost > 0) r12_speed_bonus(k, R12_SLIP_BONUS, 3.5f);
        }
        if (m->shrink_timer > 0 && m->bullet_timer == 0) {
            float cap = k->move.soft_speed_limit * 0.78f;
            if (k->move.speed > cap) k->move.speed = cap;
        }
        if (m->knock_timer > 0) {
            k->dyn.ext_vel.x *= 0.85f;
            k->dyn.ext_vel.z *= 0.85f;
        }
        /* Never let a multiplayer effect leak a NaN into the TT state. */
        if (!r12_finite(k->move.speed)) k->move.speed = 0.0f;
        if (!r12_v3_finite(k->dyn.ext_vel)) k->dyn.ext_vel = (MkwVec3){0.0f, 0.0f, 0.0f};
        if (!r12_v3_finite(k->dyn.pos)) k->dyn.pos = prev_pos[p];
    }

    /* 3. Tier 1: contact + slipstream. */
    step_kart_vs_kart(r);
    step_slipstream(r);

    /* 4. Tier 2: items. */
    if (tier2) {
        if (r->karts[0].race.stage >= 2u) {
            if (r->shock_cooldown > 0) r->shock_cooldown--;
            if (r->blue_cooldown > 0) r->blue_cooldown--;
        }
        for (uint32_t p = 0; p < n; p++) {
            MkwKartMP *m = &r->mp[p];
            r12_item_input(r, c, p, pads[p].button);
            if (m->roulette_timer > 0 && --m->roulette_timer == 0) {
                m->held_item = m->pending_item;
                m->held_count = r12_item_count(m->pending_item);
                m->pending_item = MKW_GP_ITEM_NONE;
                if (m->held_item == MKW_GP_ITEM_NONE) r12_clear_item(m);
            }
            if (m->pow_warn_timer > 0 && --m->pow_warn_timer == 0) {
                const MkwKart *k = &r->karts[p];
                int airborne = !mkw_bit_on(&k->st, MK_ST_TOUCHING_GROUND) || mkw_bit_on(&k->st, MK_ST_HOP) ||
                               mkw_bit_on(&k->st, MK_ST_IN_A_TRICK);
                if (!airborne && r12_hittable(r, p)) {
                    r12_stun(r, p, R12_STUN_POW, 1, -1);
                    r12_clear_item(m);
                }
            }
        }
        step_item_boxes(r, c); /* after the roulette tick: a fresh pickup reads 180 */
        step_world_items(r, c);
        r12_update_threats(r);
    }

    /* 5. Timers, finish, ranking, sync. */
    for (uint32_t p = 0; p < n; p++) {
        MkwKartMP *m = &r->mp[p];
        MkwKart *k = &r->karts[p];
        if (m->bump_cooldown) m->bump_cooldown--;
        if (m->knock_timer) m->knock_timer--;
        if (m->slipstream_boost) m->slipstream_boost--;
        if (m->stun_timer && --m->stun_timer == 0) m->stun_kind = 0;
        if (m->invuln_timer) m->invuln_timer--;
        if (m->star_timer) m->star_timer--;
        if (m->mega_timer) m->mega_timer--;
        if (m->bullet_timer) m->bullet_timer--;
        if (m->shrink_timer) m->shrink_timer--;
        if (m->blooper_timer) m->blooper_timer--;
        if (m->golden_timer && --m->golden_timer == 0 && m->held_item == MKW_GP_ITEM_GOLDEN_SHROOM)
            r12_clear_item(m);
        if (!m->finished && (k->race.current_lap >= (int16_t)r->cfg.target_lap || k->race.stage >= 4u)) {
            m->finished = 1;
            m->finish_frame = (int32_t)r->race_frame;
        }
    }
    mkw_race12_update_ranks(r);
    for (uint32_t p = 0; p < n; p++) {
        r->karts[p].race.item_id = r->mp[p].held_item;
        r->karts[p].race.item_count = r->mp[p].held_count;
    }
}

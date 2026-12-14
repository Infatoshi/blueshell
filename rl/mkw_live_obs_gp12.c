/* Grand Prix observation and replay API.
 * Live use (ctypes, one call per game frame):
 *   lo = mkwlo_gp12_open(disc_root, course_id, 1)
 *   mkwlo_gp12_reset(lo)                          at every countdown
 *   mkwlo_gp12_live_step(lo, raw_w, rank, trailing, invuln, stunned, threat,
 *                        opp7, n_opps, mirrored, has_prev, prev_act, out290)
 * opp7 rows are {pos_x, pos_y, pos_z, vel_x, vel_z, race_completion, rank}
 * read from the opponents' MemoryWatcher chains; a row of all zeros is
 * treated as absent. live_step advances the shared draft counter one frame
 * (mkw_gp12_draft_step) and then writes the observation.
 *
 * Replay use: mkwlo_gp12_race_new / _step / _obs / _export / _free run an
 * MkwRace12 exactly like the env (same pads, same per-frame draft update). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mkw_env.h"
#include "mkw_obs.h"
#include "mkw_ego_obs.h"
#include "mkw_gp12_obs.h"
#include "mkw_pad.h"
#include "mkw_courses.h"

/* mkw_sim_bridge.c */
size_t mkw_sim_sizeof_course(void);
size_t mkw_sim_sizeof_param(void);
int mkw_sim_load_course_wrap(void* course, const char* disc_root, const char* course_szs);
void mkw_sim_free_course_wrap(void* course);
int mkw_sim_load_param_wrap(void* param, const char* disc_root,
                            uint32_t driver_id, uint32_t vehicle_id, uint32_t auto_drift);
void mkw_sim_copy_ckpts_dag(const void* course, float* out_lx_lz_rx_rz,
                            uint16_t* out_next0, int* out_n, int max_n);
size_t mkw_sim_sizeof_race12(void);
size_t mkw_sim_sizeof_item_table(void);
int mkw_sim_load_item_table(void* table, const char* disc_root);
void mkw_sim_r12_init(void* race, const void* course, const void* const* params,
                      const void* item_table, int tier, int target_lap, uint32_t seed);
void mkw_sim_r12_step(void* race, const void* course, const uint16_t* buttons,
                      const int8_t* sx, const int8_t* sy);
uint32_t mkw_sim_r12_frame(const void* race);
void mkw_sim_r12_export(const void* race, uint32_t* raws, float* flags, int nflags);
int mkw_sim_copy_item_boxes(const void* course, float* xyz, int max_n);
void mkw_sim_r12_test_give_item(void* race, int p, int item, int count);
int mkw_sim_r12_test_red_shell_behind(void* race, int owner, int target, float back);
int mkw_sim_r12_test_state_bit(const void* race, int p, int bit);

#define MKWLO_EXPORT __attribute__((visibility("default")))
#define GP12_NFLAGS 18 /* see mkw_sim_r12_export */
enum { F_RANK = 0, F_FINISHED, F_FINISH_FRAME, F_TRAILING, F_INVULN, F_STUNNED, F_THREAT, F_ROULETTE };

typedef struct MkwLiveGp12 {
    int course_id;
    void* course;
    KclRayEgo* kr;
    MkwEgoCourse ec;
    MkwGp12Boxes boxes;
    void* item_table;
    int draft; /* live single-ego draft counter */
} MkwLiveGp12;

typedef struct MkwGp12Race {
    void* race;
    void* params[MKW_GP12_PLAYERS];
    int draft[MKW_GP12_PLAYERS];
    uint32_t raws[MKW_GP12_PLAYERS * MKW_NF];
    float flags[MKW_GP12_PLAYERS * GP12_NFLAGS];
    MkwGp12Kart karts[MKW_GP12_PLAYERS];
} MkwGp12Race;

MKWLO_EXPORT int mkwlo_gp12_abi_version(void) { return 1; }
MKWLO_EXPORT int mkwlo_gp12_obs_dim(void) { return MKW_GP12_OBS_DIM; }
MKWLO_EXPORT int mkwlo_gp12_n_fields(void) { return MKW_NF; }
MKWLO_EXPORT int mkwlo_gp12_kart_n(void) { return MKW_GK_N; }
MKWLO_EXPORT int mkwlo_gp12_flags_n(void) { return GP12_NFLAGS; }
MKWLO_EXPORT const char* mkwlo_gp12_course_name(int course_id) {
    return (course_id >= 0 && course_id < 42) ? MKW_COURSE_NAMES[course_id] : NULL;
}

MKWLO_EXPORT void mkwlo_gp12_close(MkwLiveGp12* lo) {
    if (!lo) return;
    if (lo->kr) kclray_ego_close(lo->kr);
    if (lo->course) {
        mkw_sim_free_course_wrap(lo->course);
        free(lo->course);
    }
    free(lo->item_table);
    free(lo);
}

MKWLO_EXPORT MkwLiveGp12* mkwlo_gp12_open(const char* disc_root, int course_id, int use_kclray) {
    char rel[160], szs[1024];
    float buf[MKW_EGO_MAX_CKPT * 4];
    float xyz[MKW_GP12_MAX_BOXES * 3];
    if (course_id < 0 || course_id >= 42 || !MKW_COURSE_NAMES[course_id] || !disc_root) return NULL;
    MkwLiveGp12* lo = (MkwLiveGp12*)calloc(1, sizeof(MkwLiveGp12));
    if (!lo) return NULL;
    lo->course_id = course_id;
    snprintf(rel, sizeof(rel), "Race/Course/%s.szs", MKW_COURSE_NAMES[course_id]);
    lo->course = calloc(1, mkw_sim_sizeof_course());
    if (!lo->course || mkw_sim_load_course_wrap(lo->course, disc_root, rel) != 0) {
        fprintf(stderr, "mkwlo_gp12: load course failed: %s/%s\n", disc_root, rel);
        free(lo->course);
        free(lo);
        return NULL;
    }
    mkw_sim_copy_ckpts_dag(lo->course, buf, lo->ec.next0, &lo->ec.n, MKW_EGO_MAX_CKPT);
    for (int c = 0; c < lo->ec.n; c++) {
        lo->ec.lx[c] = buf[c * 4 + 0];
        lo->ec.lz[c] = buf[c * 4 + 1];
        lo->ec.rx[c] = buf[c * 4 + 2];
        lo->ec.rz[c] = buf[c * 4 + 3];
    }
    lo->boxes.n = mkw_sim_copy_item_boxes(lo->course, xyz, MKW_GP12_MAX_BOXES);
    for (int b = 0; b < lo->boxes.n; b++) {
        lo->boxes.x[b] = xyz[b * 3 + 0];
        lo->boxes.y[b] = xyz[b * 3 + 1];
        lo->boxes.z[b] = xyz[b * 3 + 2];
    }
    lo->item_table = calloc(1, mkw_sim_sizeof_item_table());
    mkw_sim_load_item_table(lo->item_table, disc_root); /* fallback table on failure */
    if (use_kclray) {
        snprintf(szs, sizeof(szs), "%s/%s", disc_root, rel);
        lo->kr = kclray_ego_open(lo->course);
        if (!lo->kr) {
            fprintf(stderr, "mkwlo_gp12: kclray_ego_open failed: %s\n", szs);
            mkwlo_gp12_close(lo);
            return NULL;
        }
    }
    return lo;
}

MKWLO_EXPORT int mkwlo_gp12_num_item_boxes(const MkwLiveGp12* lo) { return lo->boxes.n; }
MKWLO_EXPORT void mkwlo_gp12_item_boxes(const MkwLiveGp12* lo, float* xyz) {
    for (int b = 0; b < lo->boxes.n; b++) {
        xyz[b * 3 + 0] = lo->boxes.x[b];
        xyz[b * 3 + 1] = lo->boxes.y[b];
        xyz[b * 3 + 2] = lo->boxes.z[b];
    }
}

/* ---- shared primitives ---- */
MKWLO_EXPORT void mkwlo_gp12_kart_from_raw(const uint32_t* raw_w, int rank, int roulette,
                                           int trailing, int invuln, int stunned,
                                           float threat, float* out16) {
    mkw_gp12_kart_from_raw(raw_w, rank, roulette, trailing, invuln, stunned, threat,
                           (MkwGp12Kart*)out16);
}
MKWLO_EXPORT int mkwlo_gp12_draft_step(int charge, const uint32_t* self_raw, const float* all16,
                                       int n, int self_idx) {
    return mkw_gp12_draft_step(charge, self_raw, (const MkwGp12Kart*)all16, n, self_idx);
}
MKWLO_EXPORT void mkwlo_gp12_obs(const MkwLiveGp12* lo, const uint32_t* raw_w, const float* self16,
                                 const float* opps16, int n_opps, int mirrored, int has_prev,
                                 const int* prev_act, int draft, float* out290) {
    mkw_gp12_obs_write(raw_w, &lo->ec, lo->kr, mirrored, has_prev, prev_act,
                       (const MkwGp12Kart*)self16, (const MkwGp12Kart*)opps16, n_opps,
                       &lo->boxes, draft, out290);
}
MKWLO_EXPORT void mkwlo_gp12_mirror290(float* obs) { mkw_gp12_mirror290(obs); }
MKWLO_EXPORT int mkwlo_gp12_item_class(int item_id, int roulette) {
    return mkw_gp12_item_class(item_id, roulette);
}
/* Factored action -> GC pad (mkw_pad.h), so live demos can check their own
 * action_pad() against the env's mapping with only this library loaded. */
MKWLO_EXPORT void mkwlo_gp12_factored_pad(int ax, int ay, int ab, int at, uint16_t* button,
                                          int8_t* stick_x, int8_t* stick_y) {
    MkwPad p = mkw_factored_pad(ax, ay, ab, at);
    *button = p.button;
    *stick_x = p.stick_x;
    *stick_y = p.stick_y;
}

/* ---- live single-ego path ---- */
MKWLO_EXPORT void mkwlo_gp12_reset(MkwLiveGp12* lo) { lo->draft = 0; }
MKWLO_EXPORT int mkwlo_gp12_draft(const MkwLiveGp12* lo) { return lo->draft; }

MKWLO_EXPORT int mkwlo_gp12_live_step(MkwLiveGp12* lo, const uint32_t* raw_w, int self_rank,
                                      int trailing, int invuln, int stunned, float threat,
                                      const float* opp7, int n_opps, int mirrored, int has_prev,
                                      const int* prev_act, float* out290) {
    MkwGp12Kart all[MKW_GP12_PLAYERS];
    if (n_opps > MKW_GP12_PLAYERS - 1) n_opps = MKW_GP12_PLAYERS - 1;
    mkw_gp12_kart_from_raw(raw_w, self_rank, 0, trailing, invuln, stunned, threat, &all[0]);
    for (int j = 0; j < n_opps; j++) {
        const float* o = opp7 + (size_t)j * 7;
        MkwGp12Kart* q = &all[1 + j];
        memset(q, 0, sizeof(*q));
        q->f[MKW_GK_POS_X] = o[0];
        q->f[MKW_GK_POS_Y] = o[1];
        q->f[MKW_GK_POS_Z] = o[2];
        q->f[MKW_GK_VEL_X] = o[3];
        q->f[MKW_GK_VEL_Z] = o[4];
        q->f[MKW_GK_COMP] = o[5];
        q->f[MKW_GK_RANK] = o[6];
        q->f[MKW_GK_ITEM_ID] = (float)MKW_GP12_ITEM_NONE;
        int any = 0;
        for (int k = 0; k < 7; k++) any |= (o[k] != 0.0f);
        q->f[MKW_GK_VALID] = any ? 1.0f : 0.0f;
    }
    lo->draft = mkw_gp12_draft_step(lo->draft, raw_w, all, 1 + n_opps, 0);
    mkw_gp12_obs_write(raw_w, &lo->ec, lo->kr, mirrored, has_prev, prev_act, &all[0], &all[1],
                       n_opps, &lo->boxes, lo->draft, out290);
    return lo->draft;
}

/* ---- cleanroom 12-kart replay race (same stepping as gp12_mode=1) ---- */
static void race_refresh(MkwGp12Race* g) {
    mkw_sim_r12_export(g->race, g->raws, g->flags, GP12_NFLAGS);
    for (int p = 0; p < MKW_GP12_PLAYERS; p++) {
        const float* fl = g->flags + (size_t)p * GP12_NFLAGS;
        mkw_gp12_kart_from_raw(g->raws + (size_t)p * MKW_NF, (int)fl[F_RANK], fl[F_ROULETTE] != 0.0f,
                               fl[F_TRAILING] != 0.0f, fl[F_INVULN] != 0.0f, fl[F_STUNNED] != 0.0f,
                               fl[F_THREAT], &g->karts[p]);
    }
}

MKWLO_EXPORT void mkwlo_gp12_race_free(MkwGp12Race* g) {
    if (!g) return;
    for (int p = 0; p < MKW_GP12_PLAYERS; p++) {
        int dup = 0;
        for (int q = 0; q < p; q++) dup |= (g->params[q] == g->params[p]);
        if (!dup) free(g->params[p]);
    }
    free(g->race);
    free(g);
}

/* veh: 12 x {driver, vehicle, drift}. */
MKWLO_EXPORT MkwGp12Race* mkwlo_gp12_race_new(const MkwLiveGp12* lo, const char* disc_root,
                                              const uint32_t* veh, int tier, int target_lap,
                                              uint32_t seed) {
    MkwGp12Race* g = (MkwGp12Race*)calloc(1, sizeof(MkwGp12Race));
    for (int p = 0; p < MKW_GP12_PLAYERS; p++) {
        const uint32_t* v = veh + p * 3;
        for (int q = 0; q < p; q++) {
            const uint32_t* w = veh + q * 3;
            if (v[0] == w[0] && v[1] == w[1] && v[2] == w[2]) {
                g->params[p] = g->params[q];
                break;
            }
        }
        if (g->params[p]) continue;
        g->params[p] = calloc(1, mkw_sim_sizeof_param());
        if (mkw_sim_load_param_wrap(g->params[p], disc_root, v[0], v[1], v[2]) != 0) {
            fprintf(stderr, "mkwlo_gp12: load_param failed (%u %u %u)\n", v[0], v[1], v[2]);
            mkwlo_gp12_race_free(g);
            return NULL;
        }
    }
    g->race = calloc(1, mkw_sim_sizeof_race12());
    mkw_sim_r12_init(g->race, lo->course, (const void* const*)g->params, lo->item_table, tier,
                     target_lap, seed);
    race_refresh(g);
    return g;
}

/* acts: 12 x 4 physical factored actions; active[p] == 0 -> neutral pad
 * (finished kart coasting). Advances one frame, then the draft counters. */
MKWLO_EXPORT void mkwlo_gp12_race_step(const MkwLiveGp12* lo, MkwGp12Race* g, const int* acts,
                                       const int* active) {
    uint16_t btn[MKW_GP12_PLAYERS];
    int8_t sx[MKW_GP12_PLAYERS], sy[MKW_GP12_PLAYERS];
    for (int p = 0; p < MKW_GP12_PLAYERS; p++) {
        if (active && !active[p]) {
            btn[p] = 0;
            sx[p] = 0;
            sy[p] = 0;
            continue;
        }
        const int* a = acts + p * 4;
        MkwPad pad = mkw_factored_pad(a[0], a[1], a[2], a[3]);
        btn[p] = pad.button;
        sx[p] = pad.stick_x;
        sy[p] = pad.stick_y;
    }
    mkw_sim_r12_step(g->race, lo->course, btn, sx, sy);
    race_refresh(g);
    for (int p = 0; p < MKW_GP12_PLAYERS; p++)
        g->draft[p] = mkw_gp12_draft_step(g->draft[p], g->raws + (size_t)p * MKW_NF, g->karts,
                                          MKW_GP12_PLAYERS, p);
}

/* out: 12 x 290. prev: 12 x 4 physical actions. */
MKWLO_EXPORT void mkwlo_gp12_race_obs(const MkwLiveGp12* lo, const MkwGp12Race* g, int mirrored,
                                      const int* has_prev, const int* prev, float* out) {
    MkwGp12Kart opps[MKW_GP12_PLAYERS - 1];
    for (int p = 0; p < MKW_GP12_PLAYERS; p++) {
        int k = 0;
        for (int q = 0; q < MKW_GP12_PLAYERS; q++)
            if (q != p) opps[k++] = g->karts[q];
        mkw_gp12_obs_write(g->raws + (size_t)p * MKW_NF, &lo->ec, lo->kr, mirrored,
                           has_prev ? has_prev[p] : 0, prev ? prev + p * 4 : NULL, &g->karts[p],
                           opps, MKW_GP12_PLAYERS - 1, &lo->boxes, g->draft[p],
                           out + (size_t)p * MKW_GP12_OBS_DIM);
    }
}

MKWLO_EXPORT void mkwlo_gp12_race_export(const MkwGp12Race* g, uint32_t* raws, float* flags,
                                         float* karts16, int* drafts) {
    if (raws) memcpy(raws, g->raws, sizeof(g->raws));
    if (flags) memcpy(flags, g->flags, sizeof(g->flags));
    if (karts16) memcpy(karts16, g->karts, sizeof(g->karts));
    if (drafts) memcpy(drafts, g->draft, sizeof(g->draft));
}

MKWLO_EXPORT int mkwlo_gp12_race_frame(const MkwGp12Race* g) { return (int)mkw_sim_r12_frame(g->race); }

/* Button head width the pad table supports (6 = A+R+L available). */
MKWLO_EXPORT int mkwlo_gp12_max_buttons(void) { return MKW_ACT_B_MAX; }

/* ---- test hooks (test_gp12_env.py trailing / block gates) ---- */
MKWLO_EXPORT void mkwlo_gp12_race_test_give_item(MkwGp12Race* g, int p, int item, int count) {
    mkw_sim_r12_test_give_item(g->race, p, item, count);
    race_refresh(g);
}
MKWLO_EXPORT int mkwlo_gp12_race_test_red_shell_behind(MkwGp12Race* g, int owner, int target, float back) {
    return mkw_sim_r12_test_red_shell_behind(g->race, owner, target, back);
}
MKWLO_EXPORT int mkwlo_gp12_race_test_state_bit(const MkwGp12Race* g, int p, int bit) {
    return mkw_sim_r12_test_state_bit(g->race, p, bit);
}

void *mkw_sim_r12_kart(void *race, int p);
void *mkwlo_gp12_kart(MkwGp12Race *g, int p) { return mkw_sim_r12_kart(g->race, p); }

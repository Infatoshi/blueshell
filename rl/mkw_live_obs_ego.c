/* Solo observation bridge and replay API. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mkw_env.h"
#include "mkw_obs.h"
#include "mkw_ego_obs.h"
#include "mkw_pad.h"
#include "mkw_courses.h"

/* mkw_sim_bridge.c */
size_t mkw_sim_sizeof_course(void);
size_t mkw_sim_sizeof_param(void);
size_t mkw_sim_sizeof_kart(void);
int mkw_sim_load_course_wrap(void* course, const char* disc_root, const char* course_szs);
void mkw_sim_free_course_wrap(void* course);
int mkw_sim_load_param_wrap(void* param, const char* disc_root,
                            uint32_t driver_id, uint32_t vehicle_id, uint32_t auto_drift);
void mkw_sim_init_kart_wrap(void* kart, const void* course, const void* param);
void mkw_sim_step_and_export(void* kart, const void* course, uint16_t button,
                             int8_t stick_x, int8_t stick_y, uint32_t out_w[MKW_NF]);
void mkw_sim_export_raw_wrap(const void* kart, uint32_t out_w[MKW_NF]);
void mkw_sim_copy_ckpts_dag(const void* course, float* out_lx_lz_rx_rz,
                            uint16_t* out_next0, int* out_n, int max_n);
int mkw_sim_ckpt_succ(const void* course, int i, int* out_next6);
int mkw_sim_num_ckpts(const void* course);

#define MKWLO_EXPORT __attribute__((visibility("default")))

typedef struct MkwLiveObs {
    int course_id;
    void* course; /* static KMP/KCL from the disc (no live state) */
    KclRayEgo* kr;
    MkwEgoCourse ec;
} MkwLiveObs;

typedef struct MkwLiveKart {
    void* param;
    void* kart;
} MkwLiveKart;

MKWLO_EXPORT int mkwlo_abi_version(void) { return 1; }
MKWLO_EXPORT int mkwlo_obs_dim(void) { return MKW_EGO_OBS_DIM; }
MKWLO_EXPORT int mkwlo_n_fields(void) { return MKW_NF; }
MKWLO_EXPORT const char* mkwlo_course_name(int course_id) {
    return (course_id >= 0 && course_id < 42) ? MKW_COURSE_NAMES[course_id] : NULL;
}

MKWLO_EXPORT MkwLiveObs* mkwlo_open(const char* disc_root, int course_id, int use_kclray) {
    char rel[160], szs[1024];
    float buf[MKW_EGO_MAX_CKPT * 4];
    if (course_id < 0 || course_id >= 42 || !disc_root) return NULL;
    MkwLiveObs* lo = (MkwLiveObs*)calloc(1, sizeof(MkwLiveObs));
    if (!lo) return NULL;
    lo->course_id = course_id;
    snprintf(rel, sizeof(rel), "Race/Course/%s.szs", MKW_COURSE_NAMES[course_id]);
    lo->course = calloc(1, mkw_sim_sizeof_course());
    if (!lo->course || mkw_sim_load_course_wrap(lo->course, disc_root, rel) != 0) {
        fprintf(stderr, "mkwlo: load course failed: %s/%s\n", disc_root, rel);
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
    if (use_kclray) {
        snprintf(szs, sizeof(szs), "%s/%s", disc_root, rel);
        lo->kr = kclray_ego_open(lo->course);
        if (!lo->kr) {
            fprintf(stderr, "mkwlo: kclray_ego_open failed: %s\n", szs);
            mkw_sim_free_course_wrap(lo->course);
            free(lo->course);
            free(lo);
            return NULL;
        }
    }
    return lo;
}

MKWLO_EXPORT void mkwlo_close(MkwLiveObs* lo) {
    if (!lo) return;
    if (lo->kr) kclray_ego_close(lo->kr);
    if (lo->course) {
        mkw_sim_free_course_wrap(lo->course);
        free(lo->course);
    }
    free(lo);
}

/* raw_w: MKW_NF uint32 words; prev_act: physical factored action (may be NULL). */
MKWLO_EXPORT void mkwlo_obs(const MkwLiveObs* lo, const uint32_t* raw_w, int mirrored,
                            int has_prev, const int* prev_act, float* out248) {
    mkw_ego_obs_write(raw_w, &lo->ec, lo->kr, mirrored, has_prev, prev_act, out248);
}

MKWLO_EXPORT void mkwlo_obs_batch(const MkwLiveObs* lo, const uint32_t* raw_w, int n,
                                  const int* mirrored, const int* has_prev,
                                  const int* prev_act, float* out) {
    for (int i = 0; i < n; i++) {
        mkw_ego_obs_write(raw_w + (size_t)i * MKW_NF, &lo->ec, lo->kr,
                          mirrored ? mirrored[i] : 0, has_prev ? has_prev[i] : 0,
                          prev_act ? prev_act + (size_t)i * 4 : NULL,
                          out + (size_t)i * MKW_EGO_OBS_DIM);
    }
}

MKWLO_EXPORT void mkwlo_mirror248(float* obs248) { mkw_ego_mirror248(obs248); }
MKWLO_EXPORT int mkwlo_mirror_ray(int r) { return mkw_ego_mirror_ray(r); }
MKWLO_EXPORT int mkwlo_zeroed_channels(int* out, int cap) { return mkw_ego_zeroed_channels(out, cap); }

/* KMP DAG introspection */
MKWLO_EXPORT int mkwlo_num_ckpts(const MkwLiveObs* lo) { return lo->ec.n; }
MKWLO_EXPORT int mkwlo_num_ckpts_raw(const MkwLiveObs* lo) { return mkw_sim_num_ckpts(lo->course); }
MKWLO_EXPORT void mkwlo_get_next0(const MkwLiveObs* lo, uint16_t* out) {
    memcpy(out, lo->ec.next0, sizeof(uint16_t) * (size_t)lo->ec.n);
}
MKWLO_EXPORT int mkwlo_ckpt_succ(const MkwLiveObs* lo, int i, int* out6) {
    return mkw_sim_ckpt_succ(lo->course, i, out6);
}

MKWLO_EXPORT void mkwlo_factored_pad(int ax, int ay, int ab, int at, uint16_t* button,
                                     int8_t* stick_x, int8_t* stick_y) {
    MkwPad p = mkw_factored_pad(ax, ay, ab, at);
    *button = p.button;
    *stick_x = p.stick_x;
    *stick_y = p.stick_y;
}

/* Cleanroom replay kart: init + intro_frames neutral frames, exactly like the
 * env bank's pre-stepped start state. */
MKWLO_EXPORT MkwLiveKart* mkwlo_kart_new(const MkwLiveObs* lo, const char* disc_root,
                                         uint32_t driver_id, uint32_t vehicle_id,
                                         uint32_t drift_type, int intro_frames,
                                         uint32_t* out_raw_w) {
    MkwLiveKart* k = (MkwLiveKart*)calloc(1, sizeof(MkwLiveKart));
    k->param = calloc(1, mkw_sim_sizeof_param());
    if (mkw_sim_load_param_wrap(k->param, disc_root, driver_id, vehicle_id, drift_type) != 0) {
        free(k->param);
        free(k);
        return NULL;
    }
    k->kart = calloc(1, mkw_sim_sizeof_kart());
    mkw_sim_init_kart_wrap(k->kart, lo->course, k->param);
    memset(out_raw_w, 0, sizeof(uint32_t) * MKW_NF);
    mkw_sim_export_raw_wrap(k->kart, out_raw_w);
    for (int f = 0; f < intro_frames; f++) {
        mkw_sim_step_and_export(k->kart, lo->course, 0, 0, 0, out_raw_w);
    }
    return k;
}

MKWLO_EXPORT void mkwlo_kart_step(const MkwLiveObs* lo, MkwLiveKart* k, int ax, int ay,
                                  int ab, int at, uint32_t* out_raw_w) {
    MkwPad p = mkw_factored_pad(ax, ay, ab, at);
    mkw_sim_step_and_export(k->kart, lo->course, p.button, p.stick_x, p.stick_y, out_raw_w);
}

/* n karts on one course: acts is n x 4 physical actions, raws is n x MKW_NF;
 * karts with alive[i] == 0 (alive may be NULL) are not stepped. */
MKWLO_EXPORT void mkwlo_kart_step_batch(const MkwLiveObs* lo, MkwLiveKart** karts, int n,
                                        const int* acts, const uint8_t* alive, uint32_t* raws) {
    for (int i = 0; i < n; i++) {
        if (alive && !alive[i]) continue;
        const int* a = acts + (size_t)i * 4;
        mkwlo_kart_step(lo, karts[i], a[0], a[1], a[2], a[3], raws + (size_t)i * MKW_NF);
    }
}

/* Ground-truth race info from raw words (not part of the ego obs):
 * out4 = {stage, race_timer, lap, checkpoint}; *completion = race completion. */
MKWLO_EXPORT void mkwlo_raw_race_info(const uint32_t* raw_w, int* out4, float* completion) {
    MkwRaw r;
    memset(&r, 0, sizeof(r));
    memcpy(r.w, raw_w, sizeof(r.w));
    out4[0] = (int)r.w[MKW_F_STAGE];
    out4[1] = (int)r.w[MKW_F_RACE_TIMER];
    out4[2] = mkwo_hi(&r, MKW_F_LAP_WORD);
    out4[3] = mkwo_lo(&r, MKW_F_CHECKPOINT_WORD);
    *completion = mkwo_f(&r, MKW_F_RACE_COMPLETION);
}

MKWLO_EXPORT void mkwlo_kart_free(MkwLiveKart* k) {
    if (!k) return;
    free(k->kart);
    free(k->param);
    free(k);
}

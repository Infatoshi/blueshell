/* Shared 248-float observation for training and live races. */
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MKW_EGO_MAX_CKPT 128
#define MKW_EGO_OBS_DIM 248

typedef struct KclRayEgo KclRayEgo;
KclRayEgo* kclray_ego_open(const void* course);
void kclray_ego_close(KclRayEgo* kr);
int kclray_ego_dim(void);
void kclray_ego_cast_batch(const KclRayEgo* kr, const float* obs66, int n, float* out);

/* Static per-course KMP checkpoint geometry + first-successor DAG. */
typedef struct {
    int n;
    float lx[MKW_EGO_MAX_CKPT], lz[MKW_EGO_MAX_CKPT];
    float rx[MKW_EGO_MAX_CKPT], rz[MKW_EGO_MAX_CKPT];
    uint16_t next0[MKW_EGO_MAX_CKPT];
} MkwEgoCourse;

/* Full 248-float ego observation from raw words (MKW_NF uint32).
 *   kr        : may be NULL (kcl144 = 0)
 *   mirrored  : 1 -> left/right mirrored view (mirror augmentation)
 *   prev_act  : physical (unmirrored) previous factored action, used when
 *               has_prev != 0; mirrored view flips ax -> 14 - ax */
void mkw_ego_obs_write(const uint32_t* raw_w, const MkwEgoCourse* ec,
                       const KclRayEgo* kr, int mirrored, int has_prev,
                       const int prev_act[4], float* out248);

/* Previous-button one-hot (5 slots, prev_act38[30..34]). ab 0..4 set slot ab
 * exactly as before; ab >= 5 (A+R+L, num_buttons=6) sets both A+R (3) and
 * A+L (4), so the 248/290 obs ABI is unchanged. ab < 0 -> slot 0. */
static inline void mkw_prev_btn_write(float* pb5, int ab) {
    if (ab >= 5) {
        pb5[3] = 1.0f;
        pb5[4] = 1.0f;
    } else {
        pb5[ab < 0 ? 0 : ab] = 1.0f;
    }
}

/* Steps of mkw_ego_obs_write, exposed for tests. */
void mkw_ego_scrub66(float* o66, const uint32_t* raw_w, const MkwEgoCourse* ec);
void mkw_ego_mirror248(float* obs248);
int mkw_ego_mirror_ray(int r);

/* Indices of obs66 channels that ego_obs=1 forces to exactly 0. */
int mkw_ego_zeroed_channels(int* out, int cap);

#ifdef __cplusplus
}
#endif

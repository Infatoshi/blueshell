/* Zero-leak ego-centric MKW observation (see mkw_ego_obs.h).
 *
 * obs66 channel map when ego_obs=1 (legacy meaning in mkw_obs.h):
 *   0..2   world position          -> 0
 *   3, 5   world vx, vz            -> 0   (4 = vy, 6/7 = ego fwd/lat vel kept)
 *   9, 10  world yaw sin/cos       -> 0   (11 = facing dy kept)
 *   12..14 world quaternion xyz    -> yaw-stripped up vector (right, up, fwd)
 *   15     quaternion w            -> 0
 *   20     race timer              -> MK_ST_WHEELIE   (state bit 29)
 *   22, 23 lap, race completion    -> 0
 *   24     checkpoint fraction     -> MK_ST_TRICKABLE (state bit 62)
 *   25..32 ckpt cp+1, cp+2         -> ckpt next0[cp], next0[next0[cp]]
 *   49     vehicle soft speed cap  -> 0
 *   64, 65 item count, item id     -> mushroom count/3, has-mushroom
 * kcl144 comes from kclray_ego (cast before the scrub, from the world pose).
 */
#include "mkw_ego_obs.h"

#include "mkw_obs.h"

#include <math.h>
#include <string.h>

static const int k_zeroed[] = {0, 1, 2, 3, 5, 9, 10, 15, 22, 23, 49};

int mkw_ego_zeroed_channels(int* out, int cap) {
    int n = (int)(sizeof(k_zeroed) / sizeof(k_zeroed[0]));
    for (int i = 0; i < n && i < cap; i++) out[i] = k_zeroed[i];
    return n;
}

static void ego_ckpt_rel(const MkwEgoCourse* ec, int i, float px, float pz,
                         float sn, float cs, float* o) {
    float dx, dz;
    dx = ec->lx[i] - px;
    dz = ec->lz[i] - pz;
    o[0] = mkwo_clip((dx * cs - dz * sn) / 5000.0f, -5, 5);
    o[1] = mkwo_clip((dx * sn + dz * cs) / 5000.0f, -5, 5);
    dx = ec->rx[i] - px;
    dz = ec->rz[i] - pz;
    o[2] = mkwo_clip((dx * cs - dz * sn) / 5000.0f, -5, 5);
    o[3] = mkwo_clip((dx * sn + dz * cs) / 5000.0f, -5, 5);
}

void mkw_ego_scrub66(float* o, const uint32_t* raw_w, const MkwEgoCourse* ec) {
    MkwRaw r;
    memset(&r, 0, sizeof(r));
    memcpy(r.w, raw_w, sizeof(r.w));

    /* Same heading derivation as mkw_obs_vector. */
    float px = mkwo_f(&r, MKW_F_POS_X), pz = mkwo_f(&r, MKW_F_POS_Z);
    float dx = mkwo_f(&r, MKW_F_DIR_X), dz = mkwo_f(&r, MKW_F_DIR_Z);
    float hn = sqrtf(dx * dx + dz * dz), sn, cs;
    if (hn > 1e-6f) {
        sn = dx / hn;
        cs = dz / hn;
    } else {
        sn = 0;
        cs = 1;
    }
    uint32_t s0 = r.w[MKW_F_STATE0], s1 = r.w[MKW_F_STATE1];

    /* Yaw-stripped up vector from the world quaternion. */
    float qx = mkwo_f(&r, MKW_F_ROT_X), qy = mkwo_f(&r, MKW_F_ROT_Y);
    float qz = mkwo_f(&r, MKW_F_ROT_Z), qw = mkwo_f(&r, MKW_F_ROT_W);
    float ux = 2.0f * (qx * qy - qw * qz);
    float uy = 1.0f - 2.0f * (qx * qx + qz * qz);
    float uz = 2.0f * (qy * qz + qw * qx);

    for (unsigned i = 0; i < sizeof(k_zeroed) / sizeof(k_zeroed[0]); i++) o[k_zeroed[i]] = 0.0f;
    o[12] = ux * cs - uz * sn; /* up_right */
    o[13] = uy;                /* up_y */
    o[14] = ux * sn + uz * cs; /* up_fwd */
    o[20] = (float)((s0 >> 29) & 1u); /* MK_ST_WHEELIE (29) */
    o[24] = (float)((s1 >> 30) & 1u); /* MK_ST_TRICKABLE (62 = state1 bit 30) */

    if (ec && ec->n > 0) {
        int n = ec->n;
        int cp = mkwo_lo(&r, MKW_F_CHECKPOINT_WORD);
        cp = ((cp % n) + n) % n;
        int c1 = ec->next0[cp] % n;
        int c2 = ec->next0[c1] % n;
        ego_ckpt_rel(ec, c1, px, pz, sn, cs, o + 25);
        ego_ckpt_rel(ec, c2, px, pz, sn, cs, o + 29);
    } else {
        for (int i = 25; i < 33; i++) o[i] = 0.0f;
    }

    int item_id = (int)(int32_t)r.w[MKW_F_ITEM_ID];
    int item_count = (int)(int32_t)r.w[MKW_F_ITEM_COUNT];
    int is_mush = (item_id == 4 || item_id == 5);
    o[64] = is_mush ? mkwo_clip((float)item_count / 3.0f, 0.0f, 2.0f) : 0.0f;
    o[65] = (is_mush && item_count > 0) ? 1.0f : 0.0f;
}

/* Ray r's left/right mirror partner. Horizontal yaws are
 * {-180,-135,-90,-60,-40,-25,-14,-6,0,6,14,25,40,60,90,135}: i <-> (16-i)%16.
 * Downward yaws are {-60,-30,-12,0,12,30,60,180}: j <-> 6-j for j<7, 7 self. */
int mkw_ego_mirror_ray(int r) {
    if (r < 16) return (16 - r) % 16;
    int j = r - 16;
    return (j < 7) ? 16 + (6 - j) : r;
}

void mkw_ego_mirror248(float* o) {
    o[7] = -o[7];   /* lateral velocity */
    o[12] = -o[12]; /* up_right */
    o[37] = -o[37]; /* hop stick x (-1/0/1) */
    o[39] = -o[39]; /* outside drift angle (signed deg) */
    o[62] = -o[62]; /* stick x */
    for (int b = 25; b <= 29; b += 4) {
        /* Mirroring swaps a checkpoint's left and right posts. */
        float lx = o[b], lz = o[b + 1], rx = o[b + 2], rz = o[b + 3];
        o[b] = -rx;
        o[b + 1] = rz;
        o[b + 2] = -lx;
        o[b + 3] = lz;
    }
    float* k = o + 66;
    for (int r = 0; r < 24; r++) {
        int m = mkw_ego_mirror_ray(r);
        if (m <= r) continue;
        for (int f = 0; f < 6; f++) {
            float t = k[r * 6 + f];
            k[r * 6 + f] = k[m * 6 + f];
            k[m * 6 + f] = t;
        }
    }
    float* pa = o + 66 + 144; /* stick-x one-hot: ax -> 14 - ax */
    for (int a = 0; a < 7; a++) {
        float t = pa[a];
        pa[a] = pa[14 - a];
        pa[14 - a] = t;
    }
}

void mkw_ego_obs_write(const uint32_t* raw_w, const MkwEgoCourse* ec,
                       const KclRayEgo* kr, int mirrored, int has_prev,
                       const int prev_act[4], float* out) {
    MkwRaw r;
    memset(&r, 0, sizeof(r));
    memcpy(r.w, raw_w, sizeof(r.w));
    mkw_obs_vector(&r, out);

    /* Rays first: they read the world pose (o[0..2], o[9..11]). */
    if (kr) {
        kclray_ego_cast_batch(kr, out, 1, out + 66);
    } else {
        memset(out + 66, 0, 144 * sizeof(float));
    }
    mkw_ego_scrub66(out, raw_w, ec);

    float* pa = out + 66 + 144;
    memset(pa, 0, 38 * sizeof(float));
    if (has_prev && prev_act) {
        int ax = prev_act[0] < 0 ? 0 : (prev_act[0] > 14 ? 14 : prev_act[0]);
        int ay = prev_act[1] < 0 ? 0 : (prev_act[1] > 14 ? 14 : prev_act[1]);
        int at = prev_act[3] < 0 ? 0 : (prev_act[3] > 2 ? 2 : prev_act[3]);
        pa[ax] = 1.0f;
        pa[15 + ay] = 1.0f;
        mkw_prev_btn_write(pa + 30, prev_act[2]);
        pa[35 + at] = 1.0f;
    }
    if (mirrored) mkw_ego_mirror248(out);
}

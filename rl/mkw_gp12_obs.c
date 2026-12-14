/* Shared Grand Prix observation encoder. */
#include "mkw_gp12_obs.h"

#include "mkw_obs.h"

#include <math.h>
#include <string.h>

static float gp_clip(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

void mkw_gp12_kart_from_raw(const uint32_t* raw_w, int rank, int roulette, int trailing,
                            int invuln, int stunned, float threat_dist, MkwGp12Kart* out) {
    MkwRaw r;
    memset(&r, 0, sizeof(r));
    memcpy(r.w, raw_w, sizeof(r.w));
    memset(out, 0, sizeof(*out));
    out->f[MKW_GK_POS_X] = mkwo_f(&r, MKW_F_POS_X);
    out->f[MKW_GK_POS_Y] = mkwo_f(&r, MKW_F_POS_Y);
    out->f[MKW_GK_POS_Z] = mkwo_f(&r, MKW_F_POS_Z);
    out->f[MKW_GK_VEL_X] = mkwo_f(&r, MKW_F_VEL_X);
    out->f[MKW_GK_VEL_Z] = mkwo_f(&r, MKW_F_VEL_Z);
    out->f[MKW_GK_COMP] = mkwo_f(&r, MKW_F_RACE_COMPLETION);
    out->f[MKW_GK_RANK] = (float)rank;
    out->f[MKW_GK_ITEM_ID] = (float)(int32_t)r.w[MKW_F_ITEM_ID];
    out->f[MKW_GK_ITEM_COUNT] = (float)(int32_t)r.w[MKW_F_ITEM_COUNT];
    out->f[MKW_GK_ROULETTE] = roulette ? 1.0f : 0.0f;
    out->f[MKW_GK_TRAILING] = trailing ? 1.0f : 0.0f;
    out->f[MKW_GK_INVULN] = invuln ? 1.0f : 0.0f;
    out->f[MKW_GK_STUNNED] = stunned ? 1.0f : 0.0f;
    out->f[MKW_GK_THREAT] = threat_dist;
    out->f[MKW_GK_VALID] = 1.0f;
    out->f[MKW_GK_SPEED] = mkwo_f(&r, MKW_F_SPEED);
}

int mkw_gp12_item_class(int item_id, int roulette) {
    if (roulette || item_id < 0 || item_id == MKW_GP12_ITEM_NONE) return 0;
    switch (item_id) {
    case 4: case 5: case 10: return 1;                  /* mushroom, triple, golden */
    case 0: case 16: case 1: case 17: case 6: return 2; /* green, red (+triples), bob-omb */
    case 2: case 18: case 3: return 3;                  /* banana (+triple), fake item box */
    case 9: case 11: case 15: return 4;                 /* star, mega, bullet */
    case 7: case 8: case 13: return 5;                  /* blue shell, lightning, POW */
    case 12: case 14: return 6;                         /* blooper, thundercloud */
    default: return 0;
    }
}

/* Ego yaw frame from the raw words: same heading derivation as
 * mkw_ego_scrub66 (sn, cs = normalized dir x, z). */
static void gp_frame(const uint32_t* raw_w, float* px, float* py, float* pz, float* vx, float* vz,
                     float* sn, float* cs) {
    MkwRaw r;
    memset(&r, 0, sizeof(r));
    memcpy(r.w, raw_w, sizeof(r.w));
    *px = mkwo_f(&r, MKW_F_POS_X);
    *py = mkwo_f(&r, MKW_F_POS_Y);
    *pz = mkwo_f(&r, MKW_F_POS_Z);
    *vx = mkwo_f(&r, MKW_F_VEL_X);
    *vz = mkwo_f(&r, MKW_F_VEL_Z);
    float dx = mkwo_f(&r, MKW_F_DIR_X), dz = mkwo_f(&r, MKW_F_DIR_Z);
    float hn = sqrtf(dx * dx + dz * dz);
    if (hn > 1e-6f) {
        *sn = dx / hn;
        *cs = dz / hn;
    } else {
        *sn = 0.0f;
        *cs = 1.0f;
    }
}

int mkw_gp12_draft_step(int charge, const uint32_t* self_raw, const MkwGp12Kart* all, int n,
                        int self_idx) {
    float px, py, pz, vx, vz, sn, cs;
    gp_frame(self_raw, &px, &py, &pz, &vx, &vz, &sn, &cs);
    uint32_t stage = self_raw[MKW_F_STAGE];
    float speed = all[self_idx].f[MKW_GK_SPEED];
    int drafting = 0;
    if (speed > 50.0f && stage >= 2u && stage <= 3u) {
        for (int j = 0; j < n && !drafting; j++) {
            if (j == self_idx || all[j].f[MKW_GK_VALID] == 0.0f) continue;
            float dx = all[j].f[MKW_GK_POS_X] - px;
            float dy = all[j].f[MKW_GK_POS_Y] - py;
            float dz = all[j].f[MKW_GK_POS_Z] - pz;
            float d = sqrtf(dx * dx + dy * dy + dz * dz);
            if (!(d > 300.0f && d < 2400.0f)) continue;
            float cone = (dx * sn + dz * cs) / d;
            float ox = all[j].f[MKW_GK_VEL_X], oz = all[j].f[MKW_GK_VEL_Z];
            float on = sqrtf(ox * ox + oz * oz);
            if (!(on > 1e-3f)) continue;
            float align = (ox * sn + oz * cs) / on;
            if (cone > 0.94f && align > 0.85f) drafting = 1;
        }
    }
    if (drafting) {
        charge += 1;
        if (charge >= MKW_GP12_DRAFT_FULL) charge = 0; /* boost fires */
    } else {
        charge = charge > 2 ? charge - 2 : 0;
    }
    return charge;
}

void mkw_gp12_fill_extra42(const uint32_t* self_raw, const MkwGp12Kart* self,
                           const MkwGp12Kart* opps, int n_opps, const MkwGp12Boxes* boxes,
                           int mirrored, int draft_charge, float* o) {
    float px, py, pz, vx, vz, sn, cs;
    gp_frame(self_raw, &px, &py, &pz, &vx, &vz, &sn, &cs);
    memset(o, 0, MKW_GP12_EXTRA_DIM * sizeof(float));
    float my_comp = self->f[MKW_GK_COMP];
    int my_rank = (int)self->f[MKW_GK_RANK];
    float msign = mirrored ? -1.0f : 1.0f;

    /* 248..271: 4 nearest opponents (insertion sort on 3D distance, ties by index). */
    int idx[MKW_GP12_NEAREST];
    float dist[MKW_GP12_NEAREST];
    int k = 0;
    float lead_comp = my_comp, ahead_comp = my_comp;
    int have_lead = 0, have_ahead = 0;
    for (int j = 0; j < n_opps; j++) {
        const MkwGp12Kart* q = &opps[j];
        if (q->f[MKW_GK_VALID] == 0.0f) continue;
        int qr = (int)q->f[MKW_GK_RANK];
        if (qr == 1 && my_rank != 1) {
            lead_comp = q->f[MKW_GK_COMP];
            have_lead = 1;
        }
        if (my_rank > 1 && qr == my_rank - 1) {
            ahead_comp = q->f[MKW_GK_COMP];
            have_ahead = 1;
        }
        float dx = q->f[MKW_GK_POS_X] - px;
        float dy = q->f[MKW_GK_POS_Y] - py;
        float dz = q->f[MKW_GK_POS_Z] - pz;
        float d = sqrtf(dx * dx + dy * dy + dz * dz);
        int pos = k;
        while (pos > 0 && dist[pos - 1] > d) pos--;
        if (pos >= MKW_GP12_NEAREST) continue;
        int last = (k < MKW_GP12_NEAREST) ? k : MKW_GP12_NEAREST - 1;
        for (int s = last; s > pos; s--) {
            idx[s] = idx[s - 1];
            dist[s] = dist[s - 1];
        }
        idx[pos] = j;
        dist[pos] = d;
        if (k < MKW_GP12_NEAREST) k++;
    }
    for (int s = 0; s < k; s++) {
        const MkwGp12Kart* q = &opps[idx[s]];
        float dx = q->f[MKW_GK_POS_X] - px, dz = q->f[MKW_GK_POS_Z] - pz;
        float dvx = q->f[MKW_GK_VEL_X] - vx, dvz = q->f[MKW_GK_VEL_Z] - vz;
        float* e = o + s * 6;
        e[0] = msign * gp_clip((dx * cs - dz * sn) / 2000.0f, -1.0f, 1.0f);
        e[1] = gp_clip((dx * sn + dz * cs) / 2000.0f, -1.0f, 1.0f);
        e[2] = msign * gp_clip((dvx * cs - dvz * sn) / 100.0f, -1.0f, 1.0f);
        e[3] = gp_clip((dvx * sn + dvz * cs) / 100.0f, -1.0f, 1.0f);
        e[4] = 1.0f / (1.0f + dist[s] / 1000.0f);
        e[5] = gp_clip((q->f[MKW_GK_COMP] - my_comp) * 10.0f, -1.0f, 1.0f);
    }

    /* 272..275: standing. */
    float* st = o + 24;
    st[0] = gp_clip(((float)my_rank - 1.0f) / 11.0f, 0.0f, 1.0f);
    st[1] = (my_rank == 1) ? 1.0f : 0.0f;
    st[2] = have_lead ? gp_clip((lead_comp - my_comp) * 5.0f, 0.0f, 1.0f) : 0.0f;
    st[3] = have_ahead ? gp_clip((ahead_comp - my_comp) * 10.0f, 0.0f, 1.0f) : 0.0f;

    /* 276..284: held item. */
    float* it = o + 28;
    int roulette = self->f[MKW_GK_ROULETTE] != 0.0f;
    int cls = mkw_gp12_item_class((int)self->f[MKW_GK_ITEM_ID], roulette);
    it[cls] = 1.0f;
    it[7] = cls ? gp_clip(self->f[MKW_GK_ITEM_COUNT] / 3.0f, 0.0f, 1.0f) : 0.0f;
    it[8] = (self->f[MKW_GK_TRAILING] != 0.0f) ? 1.0f : 0.0f;

    /* 285..289: status + forward item box. */
    float* s5 = o + 37;
    s5[0] = gp_clip((float)draft_charge / (float)MKW_GP12_DRAFT_FULL, 0.0f, 1.0f);
    s5[1] = (self->f[MKW_GK_INVULN] != 0.0f) ? 1.0f : 0.0f;
    s5[2] = (self->f[MKW_GK_STUNNED] != 0.0f) ? 1.0f : 0.0f;
    float th = self->f[MKW_GK_THREAT];
    s5[3] = (th > 0.0f) ? gp_clip(1.0f - th / 3000.0f, 0.0f, 1.0f) : 0.0f;
    float best = -1.0f;
    if (boxes) {
        for (int b = 0; b < boxes->n; b++) {
            float dx = boxes->x[b] - px, dy = boxes->y[b] - py, dz = boxes->z[b] - pz;
            float d = sqrtf(dx * dx + dy * dy + dz * dz);
            if (!(d < 4000.0f)) continue;
            float hl = sqrtf(dx * dx + dz * dz);
            if (!(hl > 1e-3f)) continue;
            if ((dx * sn + dz * cs) / hl > 0.7f && (best < 0.0f || d < best)) best = d;
        }
    }
    s5[4] = (best >= 0.0f) ? 1.0f / (1.0f + best / 1500.0f) : 0.0f;
}

void mkw_gp12_obs_write(const uint32_t* self_raw, const MkwEgoCourse* ec, const KclRayEgo* kr,
                        int mirrored, int has_prev, const int prev_act[4],
                        const MkwGp12Kart* self, const MkwGp12Kart* opps, int n_opps,
                        const MkwGp12Boxes* boxes, int draft_charge, float* out) {
    mkw_ego_obs_write(self_raw, ec, kr, mirrored, has_prev, prev_act, out);
    mkw_gp12_fill_extra42(self_raw, self, opps, n_opps, boxes, mirrored, draft_charge,
                          out + MKW_EGO_OBS_DIM);
}

void mkw_gp12_mirror290(float* o) {
    mkw_ego_mirror248(o);
    float* e = o + MKW_EGO_OBS_DIM;
    for (int s = 0; s < MKW_GP12_NEAREST; s++) {
        e[s * 6 + 0] = -e[s * 6 + 0];
        e[s * 6 + 2] = -e[s * 6 + 2];
    }
}

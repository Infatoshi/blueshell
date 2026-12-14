/* Build the policy's 24-ray spatial index from the simulator's loaded course. */
#include "mkw_types.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define KCLRAY_N_HORIZ 16
#define KCLRAY_N_DOWN 8
#define KCLRAY_N_RAYS (KCLRAY_N_HORIZ + KCLRAY_N_DOWN)
#define KCLRAY_N_CLASSES 5
#define KCLRAY_FEAT_PER_RAY (1 + KCLRAY_N_CLASSES)
#define KCLRAY_DIM (KCLRAY_N_RAYS * KCLRAY_FEAT_PER_RAY)
#define KCLRAY_MAX_DIST 6000.0f
#define KCLRAY_GRID_N 128
#define KCLRAY_EDGE_SLACK 2.0f

/* Surface classes: 0=road, 1=offroad, 2=boost, 3=wall, 4=trick */
enum {
    KCL_CLS_ROAD = 0,
    KCL_CLS_OFFROAD = 1,
    KCL_CLS_BOOST = 2,
    KCL_CLS_WALL = 3,
    KCL_CLS_TRICK = 4
};

typedef struct {
    float v1x, v1y, v1z;
    float fnx, fny, fnz;
    float e1x, e1y, e1z;
    float e2x, e2y, e2z;
    float e3x, e3y, e3z;
    float height;
    float minx, maxx, miny, maxy, minz, maxz;
    uint8_t cls;
} RayTri;

typedef struct KclRayEgo {
    RayTri *tris;
    int ntri;
    float gx0, gz0, inv_dx, inv_dz;
    int *cell_off;   /* KCLRAY_GRID_N * KCLRAY_GRID_N + 1 */
    int *cell_idx;   /* triangle indices per cell */
    /* Precomputed ray directions in kart frame: (right, up, fwd) */
    float ray_r[KCLRAY_N_RAYS];
    float ray_u[KCLRAY_N_RAYS];
    float ray_f[KCLRAY_N_RAYS];
    float ray_yoff[KCLRAY_N_RAYS];
    float ray_yaw[KCLRAY_N_RAYS]; /* radians, for pitch-following probes */
    uint8_t ray_dyn[KCLRAY_N_RAYS]; /* 1 = forward probe re-pitched per pose */
} KclRayEgo;

#define KclRay KclRayEgo
#define KCLRAY_FWD_PITCH_DEG (-6.0f)
#define KCLRAY_FWD_PITCH_GAIN 0.5f
#define KCLRAY_FWD_PITCH_MIN_DEG (-14.0f)
#define KCLRAY_FWD_PITCH_MAX_DEG (-2.0f)

static inline void vcross(float ax, float ay, float az,
                          float bx, float by, float bz,
                          float *ox, float *oy, float *oz) {
    *ox = ay * bz - az * by;
    *oy = az * bx - ax * bz;
    *oz = ax * by - ay * bx;
}

static uint8_t classify_prism(uint16_t flags, float ny) {
    uint32_t t = (uint32_t)(flags & 0x1Fu);
    if (t == 0x0Cu || t == 0x0Du || t == 0x0Fu || t == 0x1Eu ||
        t == 0x0Au || t == 0x10u)
        return KCL_CLS_WALL;
    if (t == 0x06u || t == 0x07u)
        return KCL_CLS_BOOST;
    if (t == 0x08u || (flags & 0x2000u))
        return KCL_CLS_TRICK;
    if (t == 0x02u || t == 0x03u || t == 0x04u)
        return KCL_CLS_OFFROAD;
    if (t == 0x13u || t == 0x15u || t == 0x16u || t == 0x17u)
        return KCL_CLS_ROAD;
    if (ny < 0.25f)
        return KCL_CLS_WALL;
    return KCL_CLS_ROAD;
}

static int is_skip_type(uint16_t flags) {
    uint32_t low = (uint32_t)(flags & 0x1Fu);
    if (flags & 0x8000u)
        return 1;
    if (low == 0x09u || low == 0x0Eu || low == 0x11u || low == 0x12u ||
        low == 0x18u || low == 0x19u || low == 0x1Au || low == 0x1Cu)
        return 1;
    return 0;
}

static void init_rays(KclRay *kr) {
    static const float h_deg[KCLRAY_N_HORIZ] = {
        -180.0f, -135.0f, -90.0f, -60.0f, -40.0f, -25.0f, -14.0f, -6.0f,
           0.0f,    6.0f,  14.0f,  25.0f,  40.0f,  60.0f,  90.0f, 135.0f
    };
    static const float d_deg[KCLRAY_N_DOWN] = {
        -60.0f, -30.0f, -12.0f, 0.0f, 12.0f, 30.0f, 60.0f, 180.0f
    };
    const float deg2rad = 3.14159265358979323846f / 180.0f;
    int i;
    for (i = 0; i < KCLRAY_N_HORIZ; i++) {
        float a = h_deg[i] * deg2rad;
        kr->ray_r[i] = sinf(a);
        kr->ray_u[i] = 0.0f;
        kr->ray_f[i] = cosf(a);
        kr->ray_yoff[i] = 55.0f;
        kr->ray_yaw[i] = a;
        kr->ray_dyn[i] = 0;
    }
    {
        float pitch = -14.0f * deg2rad;
        float cp = cosf(pitch), sp = sinf(pitch);
        for (i = 0; i < KCLRAY_N_DOWN; i++) {
            float a = d_deg[i] * deg2rad;
            int idx = KCLRAY_N_HORIZ + i;
            kr->ray_r[idx] = cp * sinf(a);
            kr->ray_u[idx] = sp;
            kr->ray_f[idx] = cp * cosf(a);
            kr->ray_yoff[idx] = 180.0f;
            kr->ray_yaw[idx] = a;
            kr->ray_dyn[idx] = (fabsf(d_deg[i]) <= 12.0f) ? 1 : 0;
        }
    }
}

/* Forward-probe pitch (radians) for a kart whose facing has vertical
 * component dy = sin(kart pitch). */
static inline float fwd_probe_pitch(float dy) {
    const float deg2rad = 3.14159265358979323846f / 180.0f;
    float d = dy < -1.0f ? -1.0f : (dy > 1.0f ? 1.0f : dy);
    float p = KCLRAY_FWD_PITCH_DEG * deg2rad + KCLRAY_FWD_PITCH_GAIN * asinf(d);
    float lo = KCLRAY_FWD_PITCH_MIN_DEG * deg2rad, hi = KCLRAY_FWD_PITCH_MAX_DEG * deg2rad;
    return p < lo ? lo : (p > hi ? hi : p);
}

KclRay *kclray_ego_open(const void *course) {
    const MkwKcl *k = &((const MkwCourse *)course)->kcl;
    int n = 0;
    float minx = 1e30f, maxx = -1e30f, minz = 1e30f, maxz = -1e30f;
    KclRay *kr = calloc(1, sizeof *kr);
    if (!kr) return NULL;
    kr->tris = calloc(k->num_prisms, sizeof(RayTri));
    if (!kr->tris) { free(kr); return NULL; }
    init_rays(kr);
    for (uint32_t i = 1; i <= k->num_prisms; i++) {
        const MkwKclPrismFast *t = &k->prisms_fast[i];
        if (is_skip_type(t->attribute)) continue;
        MkwVec3 v1=t->vtx, fn=t->fnrm, e1=t->enrm1, e2=t->enrm2, e3=t->enrm3;
        float cax, cay, caz, cbx, cby, cbz, da, db;
        float v2x, v2y, v2z, v3x, v3y, v3z;
        RayTri *rt;
        vcross(fn.x, fn.y, fn.z, e1.x, e1.y, e1.z, &cax, &cay, &caz);
        vcross(e2.x, e2.y, e2.z, fn.x, fn.y, fn.z, &cbx, &cby, &cbz);
        da = cax * e3.x + cay * e3.y + caz * e3.z;
        db = cbx * e3.x + cby * e3.y + cbz * e3.z;
        if (fabsf(da) < 1e-6f || fabsf(db) < 1e-6f)
            continue;
        v3x = v1.x + cax * (t->len / da);
        v3y = v1.y + cay * (t->len / da);
        v3z = v1.z + caz * (t->len / da);
        v2x = v1.x + cbx * (t->len / db);
        v2y = v1.y + cby * (t->len / db);
        v2z = v1.z + cbz * (t->len / db);

        rt = &kr->tris[n++];
        rt->v1x = v1.x; rt->v1y = v1.y; rt->v1z = v1.z;
        rt->fnx = fn.x; rt->fny = fn.y; rt->fnz = fn.z;
        rt->e1x = e1.x; rt->e1y = e1.y; rt->e1z = e1.z;
        rt->e2x = e2.x; rt->e2y = e2.y; rt->e2z = e2.z;
        rt->e3x = e3.x; rt->e3y = e3.y; rt->e3z = e3.z;
        rt->height = t->len;
        rt->cls = classify_prism(t->attribute, fn.y);

        rt->minx = fminf(v1.x, fminf(v2x, v3x)) - 4.0f;
        rt->maxx = fmaxf(v1.x, fmaxf(v2x, v3x)) + 4.0f;
        rt->miny = fminf(v1.y, fminf(v2y, v3y)) - 4.0f;
        rt->maxy = fmaxf(v1.y, fmaxf(v2y, v3y)) + 4.0f;
        rt->minz = fminf(v1.z, fminf(v2z, v3z)) - 4.0f;
        rt->maxz = fmaxf(v1.z, fmaxf(v2z, v3z)) + 4.0f;

        if (rt->minx < minx) minx = rt->minx;
        if (rt->maxx > maxx) maxx = rt->maxx;
        if (rt->minz < minz) minz = rt->minz;
        if (rt->maxz > maxz) maxz = rt->maxz;
    }
    kr->ntri = n;

    /* Build 2D XZ uniform grid */
    minx -= 10.0f; maxx += 10.0f;
    minz -= 10.0f; maxz += 10.0f;
    kr->gx0 = minx;
    kr->gz0 = minz;
    kr->inv_dx = (float)KCLRAY_GRID_N / (maxx - minx);
    kr->inv_dz = (float)KCLRAY_GRID_N / (maxz - minz);

    {
        int ncells = KCLRAY_GRID_N * KCLRAY_GRID_N;
        int *counts = (int *)calloc((size_t)ncells, sizeof(int));
        int t_idx, total = 0;
        for (t_idx = 0; t_idx < kr->ntri; t_idx++) {
            const RayTri *rt = &kr->tris[t_idx];
            int x0 = (int)floorf((rt->minx - kr->gx0) * kr->inv_dx);
            int x1 = (int)floorf((rt->maxx - kr->gx0) * kr->inv_dx);
            int z0 = (int)floorf((rt->minz - kr->gz0) * kr->inv_dz);
            int z1 = (int)floorf((rt->maxz - kr->gz0) * kr->inv_dz);
            int cx, cz;
            if (x0 < 0) x0 = 0;
            if (x1 >= KCLRAY_GRID_N) x1 = KCLRAY_GRID_N - 1;
            if (z0 < 0) z0 = 0;
            if (z1 >= KCLRAY_GRID_N) z1 = KCLRAY_GRID_N - 1;
            for (cz = z0; cz <= z1; cz++)
                for (cx = x0; cx <= x1; cx++)
                    counts[cz * KCLRAY_GRID_N + cx]++;
        }
        kr->cell_off = (int *)malloc(sizeof(int) * (size_t)(ncells + 1));
        for (t_idx = 0; t_idx < ncells; t_idx++) {
            kr->cell_off[t_idx] = total;
            total += counts[t_idx];
        }
        kr->cell_off[ncells] = total;
        kr->cell_idx = (int *)malloc(sizeof(int) * (size_t)(total > 0 ? total : 1));
        memset(counts, 0, sizeof(int) * (size_t)ncells);
        for (t_idx = 0; t_idx < kr->ntri; t_idx++) {
            const RayTri *rt = &kr->tris[t_idx];
            int x0 = (int)floorf((rt->minx - kr->gx0) * kr->inv_dx);
            int x1 = (int)floorf((rt->maxx - kr->gx0) * kr->inv_dx);
            int z0 = (int)floorf((rt->minz - kr->gz0) * kr->inv_dz);
            int z1 = (int)floorf((rt->maxz - kr->gz0) * kr->inv_dz);
            int cx, cz;
            if (x0 < 0) x0 = 0;
            if (x1 >= KCLRAY_GRID_N) x1 = KCLRAY_GRID_N - 1;
            if (z0 < 0) z0 = 0;
            if (z1 >= KCLRAY_GRID_N) z1 = KCLRAY_GRID_N - 1;
            for (cz = z0; cz <= z1; cz++) {
                for (cx = x0; cx <= x1; cx++) {
                    int c = cz * KCLRAY_GRID_N + cx;
                    kr->cell_idx[kr->cell_off[c] + counts[c]++] = t_idx;
                }
            }
        }
        free(counts);
    }
    return kr;
}

void kclray_ego_close(KclRay *kr) {
    if (!kr) return;
    free(kr->tris);
    free(kr->cell_off);
    free(kr->cell_idx);
    free(kr);
}

int kclray_ego_dim(void) { return KCLRAY_DIM; }
int kclray_ego_n_rays(void) { return KCLRAY_N_RAYS; }

static inline int cls_prio(int c) {
    /* Coplanar boost/trick pads sit flush with road prisms in course.kcl. */
    static const int p[5] = {1, 2, 5, 3, 4}; /* road<offroad<wall<trick<boost */
    return (c >= 0 && c < 5) ? p[c] : 0;
}

static inline int hit_tri(const RayTri *rt,
                          float ox, float oy, float oz,
                          float dx, float dy, float dz,
                          float max_t, float *out_t) {
    float denom = dx * rt->fnx + dy * rt->fny + dz * rt->fnz;
    float t, rx, ry, rz, h;
    if (fabsf(denom) < 1e-6f)
        return 0;
    t = ((rt->v1x - ox) * rt->fnx + (rt->v1y - oy) * rt->fny + (rt->v1z - oz) * rt->fnz) / denom;
    if (t <= 1e-3f || t > max_t)
        return 0;
    rx = ox + t * dx - rt->v1x;
    ry = oy + t * dy - rt->v1y;
    rz = oz + t * dz - rt->v1z;
    if (rx * rt->e1x + ry * rt->e1y + rz * rt->e1z > KCLRAY_EDGE_SLACK)
        return 0;
    if (rx * rt->e2x + ry * rt->e2y + rz * rt->e2z > KCLRAY_EDGE_SLACK)
        return 0;
    h = rx * rt->e3x + ry * rt->e3y + rz * rt->e3z;
    if (h < -KCLRAY_EDGE_SLACK || h > rt->height + KCLRAY_EDGE_SLACK)
        return 0;
    *out_t = t;
    return 1;
}

static inline void accept_hit(float th, int cls, float *best_t, int *best_cls) {
    const float coplanar = 12.0f;
    if (th < *best_t - coplanar) {
        *best_t = th;
        *best_cls = cls;
    } else if (th <= *best_t + coplanar) {
        if (cls_prio(cls) > cls_prio(*best_cls) ||
            (cls_prio(cls) == cls_prio(*best_cls) && th < *best_t)) {
            *best_t = th;
            *best_cls = cls;
        }
    }
}

static void cast_one_dda(const KclRay *kr,
                         float ox, float oy, float oz,
                         float dx, float dy, float dz,
                         float *best_t_out, int *best_cls_out) {
    float best_t = KCLRAY_MAX_DIST;
    int best_cls = -1;
    float cell_w = 1.0f / kr->inv_dx;
    float cell_h = 1.0f / kr->inv_dz;
    /* Clip ray segment [0, KCLRAY_MAX_DIST] to grid XZ bounds */
    float tmin = 0.0f, tmax = KCLRAY_MAX_DIST;
    float gx1 = kr->gx0 + KCLRAY_GRID_N * cell_w;
    float gz1 = kr->gz0 + KCLRAY_GRID_N * cell_h;

    if (fabsf(dx) < 1e-8f) {
        if (ox < kr->gx0 || ox > gx1) { *best_t_out = best_t; *best_cls_out = -1; return; }
    } else {
        float t1 = (kr->gx0 - ox) / dx;
        float t2 = (gx1 - ox) / dx;
        if (t1 > t2) { float tmp = t1; t1 = t2; t2 = tmp; }
        if (t1 > tmin) tmin = t1;
        if (t2 < tmax) tmax = t2;
    }
    if (fabsf(dz) < 1e-8f) {
        if (oz < kr->gz0 || oz > gz1) { *best_t_out = best_t; *best_cls_out = -1; return; }
    } else {
        float t1 = (kr->gz0 - oz) / dz;
        float t2 = (gz1 - oz) / dz;
        if (t1 > t2) { float tmp = t1; t1 = t2; t2 = tmp; }
        if (t1 > tmin) tmin = t1;
        if (t2 < tmax) tmax = t2;
    }
    if (tmin > tmax) {
        *best_t_out = best_t;
        *best_cls_out = -1;
        return;
    }

    {
        float sx = ox + tmin * dx;
        float sz = oz + tmin * dz;
        int cx = (int)floorf((sx - kr->gx0) * kr->inv_dx);
        int cz = (int)floorf((sz - kr->gz0) * kr->inv_dz);
        int step_x, step_z;
        float t_next_x, t_next_z, t_delta_x, t_delta_z;
        if (cx < 0) cx = 0;
        if (cx >= KCLRAY_GRID_N) cx = KCLRAY_GRID_N - 1;
        if (cz < 0) cz = 0;
        if (cz >= KCLRAY_GRID_N) cz = KCLRAY_GRID_N - 1;

        if (dx > 1e-8f) {
            step_x = 1;
            t_next_x = (kr->gx0 + (cx + 1) * cell_w - ox) / dx;
            t_delta_x = cell_w / dx;
        } else if (dx < -1e-8f) {
            step_x = -1;
            t_next_x = (kr->gx0 + cx * cell_w - ox) / dx;
            t_delta_x = -cell_w / dx;
        } else {
            step_x = 0;
            t_next_x = 1e30f;
            t_delta_x = 1e30f;
        }

        if (dz > 1e-8f) {
            step_z = 1;
            t_next_z = (kr->gz0 + (cz + 1) * cell_h - oz) / dz;
            t_delta_z = cell_h / dz;
        } else if (dz < -1e-8f) {
            step_z = -1;
            t_next_z = (kr->gz0 + cz * cell_h - oz) / dz;
            t_delta_z = -cell_h / dz;
        } else {
            step_z = 0;
            t_next_z = 1e30f;
            t_delta_z = 1e30f;
        }

        while (cx >= 0 && cx < KCLRAY_GRID_N && cz >= 0 && cz < KCLRAY_GRID_N) {
            int c = cz * KCLRAY_GRID_N + cx;
            int s = kr->cell_off[c], e = kr->cell_off[c + 1], k;
            float t_exit = (t_next_x < t_next_z) ? t_next_x : t_next_z;
            for (k = s; k < e; k++) {
                const RayTri *rt = &kr->tris[kr->cell_idx[k]];
                float th;
                float lim = best_t + 12.0f;
                if (lim > KCLRAY_MAX_DIST) lim = KCLRAY_MAX_DIST;
                if (hit_tri(rt, ox, oy, oz, dx, dy, dz, lim, &th))
                    accept_hit(th, (int)rt->cls, &best_t, &best_cls);
            }
            if (best_t + 12.0f <= t_exit)
                break;
            if (t_exit > tmax)
                break;
            if (t_next_x < t_next_z) {
                t_next_x += t_delta_x;
                cx += step_x;
            } else {
                t_next_z += t_delta_z;
                cz += step_z;
            }
        }
    }
    *best_t_out = best_t;
    *best_cls_out = best_cls;
}

static void cast_one_brute(const KclRay *kr,
                           float ox, float oy, float oz,
                           float dx, float dy, float dz,
                           float *best_t_out, int *best_cls_out) {
    float best_t = KCLRAY_MAX_DIST;
    int best_cls = -1, k;
    for (k = 0; k < kr->ntri; k++) {
        float th;
        float lim = best_t + 12.0f;
        if (lim > KCLRAY_MAX_DIST) lim = KCLRAY_MAX_DIST;
        if (hit_tri(&kr->tris[k], ox, oy, oz, dx, dy, dz, lim, &th))
            accept_hit(th, (int)kr->tris[k].cls, &best_t, &best_cls);
    }
    *best_t_out = best_t;
    *best_cls_out = best_cls;
}

static void cast_pose(const KclRay *kr, float px, float py, float pz,
                      float sn, float cs, float kdy, float *out, int brute) {
    /* In mkw_obs.h: forward = (sn, 0, cs), right = (cs, 0, -sn) */
    int r;
    float fp = fwd_probe_pitch(kdy);
    float fcp = cosf(fp), fsp = sinf(fp);
    for (r = 0; r < KCLRAY_N_RAYS; r++) {
        float rr = kr->ray_r[r], ru = kr->ray_u[r], rf = kr->ray_f[r];
        if (kr->ray_dyn[r]) {
            rr = fcp * sinf(kr->ray_yaw[r]);
            ru = fsp;
            rf = fcp * cosf(kr->ray_yaw[r]);
        }
        float dx = rr * cs + rf * sn;
        float dy = ru;
        float dz = -rr * sn + rf * cs;
        float bt;
        int bc;
        float *o = out + r * KCLRAY_FEAT_PER_RAY;
        if (brute)
            cast_one_brute(kr, px, py + kr->ray_yoff[r], pz, dx, dy, dz, &bt, &bc);
        else
            cast_one_dda(kr, px, py + kr->ray_yoff[r], pz, dx, dy, dz, &bt, &bc);
        o[0] = bt * (1.0f / KCLRAY_MAX_DIST);
        o[1] = o[2] = o[3] = o[4] = o[5] = 0.0f;
        if (bc >= 0 && bc < KCLRAY_N_CLASSES)
            o[1 + bc] = 1.0f;
    }
}

/* obs66 must still hold the legacy world pose: o[0..2] scaled position,
 * o[9..10] (sin, cos) yaw, o[11] facing dy. Call before any ego scrub. */
void kclray_ego_cast_batch(const KclRay *kr, const float *obs66, int n, float *out) {
    int i;
    for (i = 0; i < n; i++) {
        const float *o = obs66 + (size_t)i * 66;
        float px = o[0] * 10000.0f;
        float py = o[1] * 1000.0f;
        float pz = o[2] * 10000.0f;
        cast_pose(kr, px, py, pz, o[9], o[10], o[11], out + (size_t)i * KCLRAY_DIM, 0);
    }
}

void kclray_ego_cast_batch_brute(const KclRay *kr, const float *obs66, int n, float *out) {
    int i;
    for (i = 0; i < n; i++) {
        const float *o = obs66 + (size_t)i * 66;
        float px = o[0] * 10000.0f;
        float py = o[1] * 1000.0f;
        float pz = o[2] * 10000.0f;
        cast_pose(kr, px, py, pz, o[9], o[10], o[11], out + (size_t)i * KCLRAY_DIM, 1);
    }
}

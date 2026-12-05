#include "mkw_sim.h"
#include "mkw_arc.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint16_t be16(const uint8_t *p) { return (uint16_t)(((uint16_t)p[0] << 8) | p[1]); }
static int16_t  bes16(const uint8_t *p) { return (int16_t)be16(p); }
static uint32_t be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
}
static float bef32(const uint8_t *p) { return mkw_u2f(be32(p)); }
static MkwVec3 bev3(const uint8_t *p) { return (MkwVec3){bef32(p), bef32(p + 4), bef32(p + 8)}; }

static const char *VEH_BSP_NAMES[36] = {
    "sdf_kart", "mdf_kart", "ldf_kart", "sa_kart",  "ma_kart",  "la_kart",
    "sb_kart",  "mb_kart",  "lb_kart",  "sc_kart",  "mc_kart",  "lc_kart",
    "sd_kart",  "md_kart",  "ld_kart",  "se_kart",  "me_kart",  "le_kart",
    "sdf_bike", "mdf_bike", "ldf_bike", "sa_bike",  "ma_bike",  "la_bike",
    "sb_bike",  "mb_bike",  "lb_bike",  "sc_bike",  "mc_bike",  "lc_bike",
    "sd_bike",  "md_bike",  "ld_bike",  "se_bike",  "me_bike",  "le_bike"
};

static int parse_kcl(MkwKcl *k, const uint8_t *buf, uint32_t sz) {
    if (sz < 0x3C) return -1;
    uint32_t pos_off = be32(buf + 0x00);
    uint32_t nrm_off = be32(buf + 0x04);
    uint32_t pri_off = be32(buf + 0x08);
    uint32_t oct_off = be32(buf + 0x0C);
    k->prism_thickness = bef32(buf + 0x10);
    k->min_pos = bev3(buf + 0x14);
    k->x_mask = be32(buf + 0x20);
    k->y_mask = be32(buf + 0x24);
    k->z_mask = be32(buf + 0x28);
    k->coord_shift = be32(buf + 0x2C);
    k->y_shift = be32(buf + 0x30);
    k->z_shift = be32(buf + 0x34);
    k->sphere_radius = bef32(buf + 0x38);

    if (nrm_off <= pos_off || pri_off <= nrm_off || oct_off <= pri_off || oct_off >= sz) return -1;
    k->num_pos = (nrm_off - pos_off) / 12u;
    /* Note: KCL prism array starts at pri_off + 0x10 (1-indexed prisms!), so normal data can run into the unused 0th prism */
    uint32_t pri_start = pri_off + 0x10u;
    k->num_nrm = (pri_start - nrm_off) / 12u;
    k->num_prisms = (oct_off - pri_start) / 16u;
    k->octree_size = sz - oct_off;

    k->pos = (MkwVec3 *)malloc(k->num_pos * sizeof(MkwVec3));
    k->nrm = (MkwVec3 *)malloc(k->num_nrm * sizeof(MkwVec3));
    k->prisms = (MkwKclPrism *)malloc((k->num_prisms + 1) * sizeof(MkwKclPrism));
    k->prisms_fast = (MkwKclPrismFast *)malloc((k->num_prisms + 1) * sizeof(MkwKclPrismFast));
    k->octree = (uint8_t *)malloc(k->octree_size);
    if (!k->pos || !k->nrm || !k->prisms || !k->prisms_fast || !k->octree) return -1;

    for (uint32_t i = 0; i < k->num_pos; i++) k->pos[i] = bev3(buf + pos_off + i * 12u);
    for (uint32_t i = 0; i < k->num_nrm; i++) k->nrm[i] = bev3(buf + nrm_off + i * 12u);
    memset(&k->prisms[0], 0, sizeof(MkwKclPrism));
    memset(&k->prisms_fast[0], 0, sizeof(MkwKclPrismFast));
    for (uint32_t i = 1; i <= k->num_prisms; i++) {
        const uint8_t *p = buf + pri_off + i * 16u;
        k->prisms[i].len = bef32(p + 0);
        k->prisms[i].pos_idx = be16(p + 4);
        k->prisms[i].fnrm_idx = be16(p + 6);
        k->prisms[i].enrm1_idx = be16(p + 8);
        k->prisms[i].enrm2_idx = be16(p + 10);
        k->prisms[i].enrm3_idx = be16(p + 12);
        k->prisms[i].attribute = be16(p + 14);
        MkwKclPrismFast *pf = &k->prisms_fast[i];
        pf->vtx = k->pos[k->prisms[i].pos_idx];
        pf->len = k->prisms[i].len;
        pf->fnrm = k->nrm[k->prisms[i].fnrm_idx];
        pf->attribute = k->prisms[i].attribute;
        pf->_pad = 0;
        pf->enrm1 = k->nrm[k->prisms[i].enrm1_idx];
        pf->enrm2 = k->nrm[k->prisms[i].enrm2_idx];
        pf->enrm3 = k->nrm[k->prisms[i].enrm3_idx];
    }
    memcpy(k->octree, buf + oct_off, k->octree_size);

    /* Pre-swap big-endian octree branch nodes (u32) and leaf prism lists (u16) in-place */
    {
        uint8_t *visited = (uint8_t *)calloc(k->octree_size, 1);
        uint32_t q_cap = k->octree_size / 4u + 16u;
        uint32_t *q_off = (uint32_t *)malloc(q_cap * sizeof(uint32_t));
        uint32_t *q_cnt = (uint32_t *)malloc(q_cap * sizeof(uint32_t));
        if (visited && q_off && q_cnt) {
            uint32_t max_z = (~k->z_mask) >> k->coord_shift;
            uint32_t root_cnt = (max_z + 1u) << k->z_shift;
            uint32_t qh = 0, qt = 0;
            visited[0] = 1;
            q_off[qt] = 0;
            q_cnt[qt] = root_cnt;
            qt++;
            while (qh < qt) {
                uint32_t off = q_off[qh];
                uint32_t cnt = q_cnt[qh];
                qh++;
                for (uint32_t i = 0; i < cnt; i++) {
                    uint32_t eoff = off + i * 4u;
                    if (eoff + 4u > k->octree_size) break;
                    uint32_t val = be32(k->octree + eoff);
                    memcpy(k->octree + eoff, &val, 4);
                    if ((val & 0x80000000u) == 0u) {
                        uint32_t coff = off + val;
                        if (coff + 32u <= k->octree_size && !visited[coff] && qt < q_cap) {
                            visited[coff] = 1;
                            q_off[qt] = coff;
                            q_cnt[qt] = 8u;
                            qt++;
                        }
                    } else {
                        uint32_t loff = off + (val & ~0x80000000u);
                        if (loff + 2u <= k->octree_size && !visited[loff]) {
                            visited[loff] = 1;
                            uint32_t p = loff + 2u;
                            while (p + 2u <= k->octree_size) {
                                uint16_t idx = be16(k->octree + p);
                                memcpy(k->octree + p, &idx, 2);
                                p += 2u;
                                if (idx == 0u) break;
                            }
                        }
                    }
                }
            }
        }
        free(visited);
        free(q_off);
        free(q_cnt);
    }
    return 0;
}

static int parse_kmp(MkwCourse *c, const uint8_t *buf, uint32_t sz) {
    if (sz < 0x10 || memcmp(buf, "RKMD", 4) != 0) return -1;
    uint16_t n_sec = be16(buf + 8);
    uint16_t hdr_len = be16(buf + 10);
    uint32_t kmp_ver = be32(buf + 12);
    for (uint16_t s = 0; s < n_sec; s++) {
        uint32_t off = hdr_len + be32(buf + 0x10 + s * 4u);
        if (off + 8 > sz) continue;
        const uint8_t *sec = buf + off;
        uint16_t cnt = be16(sec + 4);
        if (memcmp(sec, "KTPT", 4) == 0 && cnt > 0) {
            c->ktpt_pos = bev3(sec + 8);
            c->ktpt_rot_deg = bev3(sec + 20);
        } else if (memcmp(sec, "CKPT", 4) == 0) {
            c->num_ckpts = cnt < 128 ? cnt : 128;
            for (uint32_t i = 0; i < c->num_ckpts; i++) {
                const uint8_t *e = sec + 8 + i * 20u;
                MkwCkpt *ck = &c->ckpts[i];
                ck->lx = bef32(e + 0);
                ck->lz = bef32(e + 4);
                ck->rx = bef32(e + 8);
                ck->rz = bef32(e + 12);
                ck->respawn = (int8_t)e[16];
                ck->type = (int8_t)e[17];
                ck->n_prev = 0;
                ck->n_next = 0;
                if (e[18] != 0xFF) ck->prev[ck->n_prev++] = e[18];
                if (e[19] != 0xFF) ck->next[ck->n_next++] = e[19];
            }
        } else if (memcmp(sec, "CKPH", 4) == 0) {
            /* Fill multi-branch prev/next links from checkpoint groups */
            for (uint32_t g = 0; g < cnt; g++) {
                const uint8_t *e = sec + 8 + g * 16u;
                uint8_t start = e[0], len = e[1];
                if (len == 0) continue;
                uint8_t last = (uint8_t)(start + len - 1);
                if (start < c->num_ckpts) {
                    c->ckpts[start].n_prev = 0;
                    for (int k = 0; k < 6; k++) {
                        uint8_t pg = e[2 + k];
                        if (pg != 0xFF && pg < cnt) {
                            const uint8_t *pe = sec + 8 + pg * 16u;
                            uint8_t plast = (uint8_t)(pe[0] + pe[1] - 1);
                            c->ckpts[start].prev[c->ckpts[start].n_prev++] = plast;
                        }
                    }
                }
                if (last < c->num_ckpts) {
                    c->ckpts[last].n_next = 0;
                    for (int k = 0; k < 6; k++) {
                        uint8_t ng = e[8 + k];
                        if (ng != 0xFF && ng < cnt) {
                            const uint8_t *ne = sec + 8 + ng * 16u;
                            c->ckpts[last].next[c->ckpts[last].n_next++] = ne[0];
                        }
                    }
                }
            }
        } else if (memcmp(sec, "JGPT", 4) == 0) {
            c->num_jgpts = cnt < 64 ? cnt : 64;
            for (uint32_t i = 0; i < c->num_jgpts; i++) {
                const uint8_t *e = sec + 8 + i * 28u;
                c->jgpts[i].pos = bev3(e + 0);
                c->jgpts[i].rot_deg = bev3(e + 12);
                c->jgpts[i].id = bes16(e + 24);
                c->jgpts[i].range = bes16(e + 26);
            }
        } else if (memcmp(sec, "CNPT", 4) == 0) {
            c->num_cnpts = cnt < 32 ? cnt : 32;
            for (uint32_t i = 0; i < c->num_cnpts; i++) {
                const uint8_t *e = sec + 8 + i * 28u;
                c->cnpts[i].pos = bev3(e + 0);
                c->cnpts[i].rot_deg = bev3(e + 12);
                c->cnpts[i].id = be16(e + 24);
                c->cnpts[i].param_idx = bes16(e + 26);
            }
        } else if (memcmp(sec, "GOBJ", 4) == 0) {
            memset(c->obake_grid, -1, sizeof(c->obake_grid));
            c->num_obake_blocks = 0;
            c->num_gobjs = 0;
            c->num_item_boxes = 0;
            for (uint32_t i = 0; i < cnt; i++) {
                const uint8_t *e = sec + 8 + i * 60u;
                uint16_t oid = be16(e + 0x00);
                uint16_t pres = be16(e + 0x3A);
                /* Item boxes: itembox (0x065) and the moving item-box variants. Recorded
                 * here, before the collidable-GOBJ filter, so race12 sees every box. */
                if (MKW_IS_ITEMBOX_ID(oid) && (pres & 1u) != 0 &&
                    c->num_item_boxes < MKW_MAX_ITEM_BOXES) {
                    MkwItemBox *ib = &c->item_boxes[c->num_item_boxes++];
                    ib->pos = bev3(e + 0x04);
                    ib->gobj_id = oid;
                    ib->pad = 0;
                }
                if ((oid == 0x13cu || oid == 0x16fu || oid == 0x170u) && (pres & 1u) != 0) {
                    if (c->num_obake_blocks < 656u) {
                        MkwVec3 bpos = bev3(e + 0x04);
                        MkwVec3 brot = bev3(e + 0x10);
                        int16_t s1 = bes16(e + 0x2C);
                        int16_t s2 = bes16(e + 0x2E);
                        uint32_t bidx = c->num_obake_blocks++;
                        c->obake_blocks[bidx].init_pos = bpos;
                        c->obake_blocks[bidx].y_rot = brot.y;
                        c->obake_blocks[bidx].fall_frame = (int32_t)s2 + (int32_t)s1 * 60;
                        int32_t gx = (int32_t)((bpos.x - (-30647.498f) + 162.5f) / 325.0f);
                        int32_t gz = (int32_t)((bpos.z - (-21092.5f) + 162.5f) / 325.0f);
                        if (gx >= 0 && gx < 122 && gz >= 0 && gz < 116) {
                            c->obake_grid[gz][gx] = (int16_t)bidx;
                        }
                    }
                    continue;
                }
                if (c->num_gobjs >= 256u) continue;
                MkwGobj *g = &c->gobjs[c->num_gobjs++];
                memset(g, 0, sizeof(*g));
                g->id = oid;
                g->pos = bev3(e + 0x04);
                g->rot_deg = bev3(e + 0x10);
                g->scale = bev3(e + 0x1C);
                for (int s = 0; s < 8; s++) {
                    g->settings[s] = be16(e + 0x2A + (uint32_t)s * 2u);
                }
                g->presence_flag = pres;
                g->route_id = bes16(e + 0x28);
                g->obj_kcl_idx = -1;
                g->obj_kcl_alts[0] = -1;
                g->obj_kcl_alts[1] = -1;
            }
        } else if (memcmp(sec, "AREA", 4) == 0) {
            uint32_t stride = (kmp_ver > 2200) ? 48u : 44u;
            c->num_areas = 0;
            for (uint32_t i = 0; i < cnt; i++) {
                const uint8_t *e = sec + 8 + i * stride;
                if (off + 8 + (i + 1) * stride > sz) break;
                uint8_t shape = e[0];
                uint8_t type = e[1];
                if (type != 3 || c->num_areas >= 64) continue;
                MkwArea *a = &c->areas[c->num_areas++];
                memset(a, 0, sizeof(*a));
                a->shape = shape;
                a->type = type;
                a->priority = e[3];
                a->pos = bev3(e + 0x04);
                MkwVec3 rot_deg = bev3(e + 0x10);
                MkwVec3 scale = bev3(e + 0x1C);
                a->params[0] = bes16(e + 0x28);
                a->params[1] = bes16(e + 0x2A);
                a->rail_id = (kmp_ver > 2200) ? (int8_t)e[0x2C] : -1;
                MkwQuat q = mkw_q_from_rpy_deg(rot_deg);
                a->right = mkw_q_rotate(q, (MkwVec3){1.0f, 0.0f, 0.0f});
                a->up = mkw_q_rotate(q, (MkwVec3){0.0f, 1.0f, 0.0f});
                a->forward = mkw_q_rotate(q, (MkwVec3){0.0f, 0.0f, 1.0f});
                if (shape == 0) {
                    a->dimensions.x = 0.5f * (10000.0f * scale.x);
                    a->dimensions.y = 10000.0f * scale.y;
                    a->dimensions.z = 0.5f * (10000.0f * scale.z);
                    a->sq_bounding_radius = a->dimensions.x * a->dimensions.x +
                                            a->dimensions.y * a->dimensions.y +
                                            a->dimensions.z * a->dimensions.z;
                } else {
                    a->dimensions = (MkwVec3){scale.x * 5000.0f, scale.y * 5000.0f, scale.z * 5000.0f};
                    a->ellipse_radius_sq = a->dimensions.x * a->dimensions.x;
                    a->sq_bounding_radius = a->dimensions.x * a->dimensions.x +
                                            a->dimensions.z * a->dimensions.z;
                    a->ellipse_aspect_ratio = (scale.z != 0.0f) ? (scale.x / scale.z) : 0.0f;
                }
            }
            /* Sort descending by priority */
            for (uint32_t i = 1; i < c->num_areas; i++) {
                MkwArea tmp = c->areas[i];
                uint32_t j = i;
                while (j > 0 && c->areas[j - 1].priority < tmp.priority) {
                    c->areas[j] = c->areas[j - 1];
                    j--;
                }
                c->areas[j] = tmp;
            }
            for (uint32_t i = 0; i < c->num_areas; i++) {
                c->areas[i].index = (int16_t)i;
            }
        } else if (memcmp(sec, "POTI", 4) == 0) {
            const uint8_t *p = sec + 8;
            c->num_poti_routes = cnt < 32 ? cnt : 32;
            c->num_poti_points = 0;
            for (uint32_t i = 0; i < c->num_poti_routes; i++) {
                if (p + 4 > buf + sz) break;
                uint16_t pcnt = be16(p + 0);
                c->poti_routes[i].settings[0] = p[2];
                c->poti_routes[i].settings[1] = p[3];
                c->poti_routes[i].start = (uint16_t)c->num_poti_points;
                uint16_t stored = 0;
                for (uint16_t j = 0; j < pcnt; j++) {
                    const uint8_t *pe = p + 4 + (uint32_t)j * 16u;
                    if (pe + 16 > buf + sz) break;
                    if (c->num_poti_points < 512) {
                        c->poti_points[c->num_poti_points].pos = bev3(pe + 0);
                        c->poti_points[c->num_poti_points].setting[0] = be16(pe + 12);
                        c->poti_points[c->num_poti_points].setting[1] = be16(pe + 14);
                        c->num_poti_points++;
                        stored++;
                    }
                }
                c->poti_routes[i].count = stored;
                p += 4u + (uint32_t)pcnt * 16u;
            }
        } else if (memcmp(sec, "STGI", 4) == 0 && cnt > 0) {
            c->lap_count = sec[8];
            c->pole_pos = sec[9];
            c->narrow_start = sec[10];
            c->lens_flare = sec[11];
        }
    }
    return 0;
}

/* Cache Common.szs in memory so loading params/tables across 8 tapes is < 0.1 ms */
static uint8_t *g_common_u8 = NULL;
static uint32_t g_common_n = 0;

static int ensure_common_szs(const char *disc_root) {
    if (g_common_u8) return 0;
    char path[512];
    snprintf(path, sizeof(path), "%s/Race/Common.szs", disc_root);
    return mk_szs_load(path, &g_common_u8, &g_common_n);
}

static inline float assets_frsqrt(float x) {
    double est = (double)mkw_frsqrte(x);
    float tmp0 = (float)(est * est);
    float tmp1 = (float)(est * (double)0.5f);
    float tmp2 = (float)((double)3.0f - (double)tmp0 * (double)x);
    return tmp1 * tmp2;
}

static MkwVec3 spline_p1(MkwVec3 p0, MkwVec3 p1, MkwVec3 p2) {
    MkwVec3 d = mkw_v3_sub(p2, p0);
    float len = mkw_v3_len(d);
    float sq = mkw_v3_sqlen(d);
    if (sq > 1.1920928955078125e-7f) {
        d = mkw_v3_scale(d, assets_frsqrt(sq));
    }
    return mkw_v3_add(p1, mkw_v3_scale(d, len * 0.1f));
}

static MkwVec3 spline_p2(MkwVec3 p0, MkwVec3 p1, MkwVec3 p2) {
    MkwVec3 d = mkw_v3_sub(p0, p2);
    float len = mkw_v3_len(d);
    float sq = mkw_v3_sqlen(d);
    if (sq > 1.1920928955078125e-7f) {
        d = mkw_v3_scale(d, assets_frsqrt(sq));
    }
    return mkw_v3_add(p1, mkw_v3_scale(d, len * 0.1f));
}

static MkwVec3 spline_bezier_pos(float t, const MkwSplineTrans *tr) {
    float dt = 1.0f - t;
    MkwVec3 r = mkw_v3_scale(tr->p0, dt * dt * dt);
    r = mkw_v3_add(r, mkw_v3_scale(tr->p1, 3.0f * t * (dt * dt)));
    r = mkw_v3_add(r, mkw_v3_scale(tr->p2, 3.0f * (t * t) * dt));
    r = mkw_v3_add(r, mkw_v3_scale(tr->p3, t * t * t));
    return r;
}

static void spline_estimate_length(MkwSplineTrans *tr) {
    MkwVec3 wp[11];
    for (int i = 0; i <= 10; i++) {
        wp[i] = spline_bezier_pos(0.1f * (float)i, tr);
    }
    float len = 0.0f;
    for (int i = 0; i < 10; i++) {
        tr->pct[i] = len;
        len += mkw_v3_len(mkw_v3_sub(wp[i], wp[i + 1]));
    }
    for (int i = 0; i < 10; i++) {
        tr->pct[i] /= len;
    }
    tr->length = len;
    tr->length_inv = (len > 0.0f) ? (1.0f / len) : 0.0f;
}

static void build_rail_splines(MkwCourse *c) {
    for (uint32_t r = 0; r < c->num_poti_routes; r++) {
        const MkwPotiRoute *rt = &c->poti_routes[r];
        if (rt->settings[0] != 1u || rt->count < 3u) continue;
        if ((uint32_t)rt->start + (uint32_t)rt->count > 512u) continue;
        const MkwPotiPoint *pts = &c->poti_points[rt->start];
        uint32_t tc = (rt->settings[1] == 1u) ? (uint32_t)rt->count - 1u : (uint32_t)rt->count;
        MkwSplineTrans *trs = &c->spline_trans[rt->start];
        if (rt->settings[1] == 1u) {
            trs[0].p0 = pts[0].pos;
            trs[0].p1 = mkw_v3_add(pts[0].pos, mkw_v3_scale(mkw_v3_sub(pts[1].pos, pts[0].pos), 0.25f));
            trs[0].p2 = spline_p2(pts[0].pos, pts[1].pos, pts[2].pos);
            trs[0].p3 = pts[1].pos;
            spline_estimate_length(&trs[0]);
            for (uint32_t i = 1; i + 1 < tc; i++) {
                trs[i].p0 = pts[i].pos;
                trs[i].p1 = spline_p1(pts[i - 1].pos, pts[i].pos, pts[i + 1].pos);
                trs[i].p2 = spline_p2(pts[i].pos, pts[i + 1].pos, pts[i + 2].pos);
                trs[i].p3 = pts[i + 1].pos;
                spline_estimate_length(&trs[i]);
            }
            trs[tc - 1u].p0 = pts[tc - 1u].pos;
            trs[tc - 1u].p1 = spline_p1(pts[tc - 2u].pos, pts[tc - 1u].pos, pts[tc].pos);
            trs[tc - 1u].p2 = mkw_v3_add(pts[tc].pos, mkw_v3_scale(mkw_v3_sub(pts[tc - 1u].pos, pts[tc].pos), 0.25f));
            trs[tc - 1u].p3 = pts[tc].pos;
            spline_estimate_length(&trs[tc - 1u]);
        } else {
            trs[0].p0 = pts[0].pos;
            trs[0].p1 = spline_p1(pts[tc - 1u].pos, pts[0].pos, pts[1].pos);
            trs[0].p2 = spline_p2(pts[0].pos, pts[1].pos, pts[2].pos);
            trs[0].p3 = pts[1].pos;
            spline_estimate_length(&trs[0]);
            for (uint32_t i = 1; i + 1 < tc; i++) {
                MkwVec3 p3 = (i + 2u != tc) ? pts[i + 2u].pos : pts[0].pos;
                trs[i].p0 = pts[i].pos;
                trs[i].p1 = spline_p1(pts[i - 1u].pos, pts[i].pos, pts[i + 1u].pos);
                trs[i].p2 = spline_p2(pts[i].pos, pts[i + 1u].pos, p3);
                trs[i].p3 = pts[i + 1u].pos;
                spline_estimate_length(&trs[i]);
            }
            trs[tc - 1u].p0 = pts[tc - 1u].pos;
            trs[tc - 1u].p1 = spline_p1(pts[tc - 2u].pos, pts[tc - 1u].pos, pts[0].pos);
            trs[tc - 1u].p2 = spline_p2(pts[tc - 1u].pos, pts[0].pos, pts[1].pos);
            trs[tc - 1u].p3 = pts[0].pos;
            spline_estimate_length(&trs[tc - 1u]);
        }
    }
}

static void populate_gobj_collision_tables(MkwCourse *c, const char *disc_root,
                                           const uint8_t *course_u8, uint32_t course_u8_n) {
    if (c->num_gobjs == 0 || ensure_common_szs(disc_root) != 0) return;

    /* Expand ObjectEscalatorGroup (0x260) into right (0x25e) and left (0x25e reversed) */
    uint32_t orig_n = c->num_gobjs;
    for (uint32_t i = 0; i < orig_n; i++) {
        MkwGobj *g = &c->gobjs[i];
        if (g->id == 0x260u && (g->presence_flag & 1u) != 0) {
            const float deg2rad = 3.14159265358979323846f / 180.0f;
            float rx = g->rot_deg.x * deg2rad;
            float ry = g->rot_deg.y * deg2rad;
            float rz = g->rot_deg.z * deg2rad;
            float sx = mkw_sinf(rx), sy = mkw_sinf(ry), sz = mkw_sinf(rz);
            float cx = mkw_cosf(rx), cy = mkw_cosf(ry), cz = mkw_cosf(rz);
            MkwMat34 mat;
            mat.m[0][0] = cy * cz; mat.m[0][1] = (sx * sy * cz) - (cx * sz); mat.m[0][2] = (cx * cz * sy) + (sx * sz); mat.m[0][3] = 0.0f;
            mat.m[1][0] = cy * sz; mat.m[1][1] = (sx * sy * sz) + (cx * cz); mat.m[1][2] = (cx * sz * sy) - (sx * cz); mat.m[1][3] = 0.0f;
            mat.m[2][0] = -sy;     mat.m[2][1] = sx * cy;                    mat.m[2][2] = cx * cy;                    mat.m[2][3] = 0.0f;
            MkwVec3 base_pos = {g->pos.x, g->pos.y + 510.0f, g->pos.z + 50.0f};
            MkwVec3 r_off = mkw_m34_mul_vec(&mat, (MkwVec3){1465.0f, -510.0f, -50.0f});
            MkwVec3 l_off = mkw_m34_mul_vec(&mat, (MkwVec3){-1465.0f, -510.0f, -50.0f});
            MkwGobj left = *g;
            left.id = 0x25eu;
            left.pos = mkw_v3_add(base_pos, l_off);
            left.settings[1] = (uint16_t)(-(int16_t)left.settings[1]);
            left.settings[3] = (uint16_t)(-(int16_t)left.settings[3]);
            left.settings[5] = (uint16_t)(-(int16_t)left.settings[5]);
            g->id = 0x25eu;
            g->pos = mkw_v3_add(base_pos, r_off);
            if (c->num_gobjs < 256u) {
                c->gobjs[c->num_gobjs++] = left;
            }
        }
    }

    const uint8_t *flow = NULL, *hit = NULL;
    uint32_t flow_n = 0, hit_n = 0;
    if (mk_u8_find(g_common_u8, g_common_n, "ObjFlow.bin", &flow, &flow_n) != 0) flow = NULL;
    if (mk_u8_find(g_common_u8, g_common_n, "GeoHitTableKart.bin", &hit, &hit_n) != 0) hit = NULL;

    uint16_t flow_cnt = flow && flow_n >= 2 ? be16(flow) : 0;
    uint32_t flow_slots_off = 2u + (uint32_t)flow_cnt * 0x74u;
    uint16_t hit_cnt = hit && hit_n >= 4 ? be16(hit) : 0;
    uint16_t hit_fields = hit && hit_n >= 4 ? be16(hit + 2) : 0;
    uint32_t hit_stride = 2u + 2u * (uint32_t)hit_fields;
    uint32_t hit_slots_off = 4u + (uint32_t)hit_cnt * hit_stride;

    char okcl_names[32][40];
    MkwVec3 okcl_mid[32];
    float okcl_rad[32];
    memset(okcl_names, 0, sizeof(okcl_names));

    if (hit && hit_slots_off + (0x0e6u + 1u) * 2u <= hit_n) {
        int16_t hslot = bes16(hit + hit_slots_off + 0x0e6u * 2u);
        if (hslot >= 0 && (uint16_t)hslot < hit_cnt) {
            const uint8_t *he = hit + 4u + (uint32_t)hslot * hit_stride;
            c->basa_dummy_reaction = (uint16_t)bes16(he + 2u);
        }
    }

    uint32_t pylon_idx = 0;
    uint32_t flame_pole_count = 0;
    for (uint32_t i = 0; i < c->num_gobjs; i++) {
        MkwGobj *g = &c->gobjs[i];
        uint32_t oid = g->id;
        if (oid == 0x0cdu && (g->presence_flag & 1u) != 0) {
            c->basa_init_x_range = (float)g->settings[3];
            c->basa_init_y_range = (float)g->settings[4];
        }
        if (oid >= 0x2F4u) continue;
        if (oid == 0x144u && (g->presence_flag & 1u) != 0) {
            g->_pad_okcl = (uint16_t)(pylon_idx < 32u ? pylon_idx++ : 31u);
            MkwVec3 init_pos = g->pos;
            g->pos.y -= 20.0f;
            MkwVec3 col_pos = {g->pos.x, g->pos.y + 120.0f, g->pos.z};
            MkwVec3 prev_pos = {g->pos.x, g->pos.y + 140.0f, g->pos.z};
            MkwVec3 push = {0.0f, 0.0f, 0.0f};
            MkwColInfo pinfo;
            memset(&pinfo, 0, sizeof(pinfo));
            mkw_kcl_check_sphere_full_push(&c->kcl, col_pos, prev_pos, 120.0f,
                                           0x6CEBDFFFu, &push, &pinfo);
            if (pinfo.hit_floor || pinfo.hit_wall) {
                g->pos = mkw_v3_add(g->pos, pinfo.tangent_off);
            }
            /* Also precompute ObjectPylon::calcComeBack() respawn position */
            MkwVec3 cb_pos = {init_pos.x, init_pos.y - 10.0f, init_pos.z};
            MkwVec3 cb_col = {cb_pos.x, cb_pos.y + 120.0f, cb_pos.z};
            MkwVec3 cb_prev = {cb_pos.x, cb_pos.y + 130.0f, cb_pos.z};
            memset(&pinfo, 0, sizeof(pinfo));
            mkw_kcl_check_sphere_full_push(&c->kcl, cb_col, cb_prev, 120.0f,
                                           0x60E8DFFFu, &push, &pinfo);
            if (pinfo.hit_floor || pinfo.hit_wall) {
                cb_pos = mkw_v3_add(cb_pos, pinfo.tangent_off);
            }
            g->obj_center = cb_pos;
        }

        char obj_name[33];
        memset(obj_name, 0, sizeof(obj_name));
        if (flow && flow_slots_off + (oid + 1u) * 2u <= flow_n) {
            int16_t slot = bes16(flow + flow_slots_off + oid * 2u);
            if (slot >= 0 && (uint16_t)slot < flow_cnt) {
                const uint8_t *e = flow + 2u + (uint32_t)slot * 0x74u;
                memcpy(obj_name, e + 0x02, 32);
                obj_name[32] = '\0';
                g->col_mode = (uint16_t)bes16(e + 0x6A);
                g->col_params[0] = bes16(e + 0x6C);
                g->col_params[1] = bes16(e + 0x6E);
                g->col_params[2] = bes16(e + 0x70);
            }
        }
        if (hit && hit_slots_off + (oid + 1u) * 2u <= hit_n) {
            int16_t hslot = bes16(hit + hit_slots_off + oid * 2u);
            if (hslot >= 0 && (uint16_t)hslot < hit_cnt) {
                const uint8_t *he = hit + 4u + (uint32_t)hslot * hit_stride;
                g->kart_reaction = (uint16_t)bes16(he + 2u);
            }
        }

        if ((g->presence_flag & 1u) != 0 && course_u8) {
            char kcl_name[40];
            kcl_name[0] = '\0';
            if (oid == 0x142u || oid == 0x1f6u) {
                snprintf(kcl_name, sizeof(kcl_name), "%s.kcl",
                         g->settings[0] == 0 ? "kinoko_r" : "kinoko_d_r");
            } else if (oid == 0x1f5u) {
                snprintf(kcl_name, sizeof(kcl_name), "kinoko_r.kcl");
            } else if (oid == 0x1fau) {
                snprintf(kcl_name, sizeof(kcl_name), "%s.kcl",
                         g->settings[0] == 0 ? "kinoko_g" : "kinoko_d_g");
            } else if (oid == 0x260u) {
                snprintf(kcl_name, sizeof(kcl_name), "monte_a.kcl");
            } else if (oid == 0x1ffu) {
                snprintf(kcl_name, sizeof(kcl_name), "TownBridgeDS3.kcl");
            } else if (oid == 0x1fcu) {
                snprintf(kcl_name, sizeof(kcl_name), "VolcanoPiece%d.kcl", (int)(int16_t)g->settings[0]);
            } else if (oid == 0x1f7u) {
                snprintf(kcl_name, sizeof(kcl_name), "%s.kcl",
                         g->settings[0] == 0 ? "VolcanoRock1" : "VolcanoRock2");
            } else if (oid == 0x208u) {
                snprintf(kcl_name, sizeof(kcl_name), "dc_pillar_base.kcl");
            } else if (g->col_mode == MKW_OBJ_COL_GROUND && obj_name[0] != '\0') {
                snprintf(kcl_name, sizeof(kcl_name), "%s.kcl", obj_name);
            }

            if (kcl_name[0] != '\0') {
                int found_idx = -1;
                for (uint32_t k = 0; k < c->num_obj_kcls; k++) {
                    if (strcmp(okcl_names[k], kcl_name) == 0) {
                        found_idx = (int)k;
                        break;
                    }
                }
                if (found_idx < 0 && c->num_obj_kcls < 32u) {
                    const uint8_t *ok_d = NULL;
                    uint32_t ok_n = 0;
                    if (mk_u8_find(course_u8, course_u8_n, kcl_name, &ok_d, &ok_n) == 0 &&
                        parse_kcl(&c->obj_kcls[c->num_obj_kcls], ok_d, ok_n) == 0) {
                        uint32_t idx = c->num_obj_kcls++;
                        memcpy(okcl_names[idx], kcl_name, sizeof(okcl_names[idx]));
                        const MkwKcl *ok = &c->obj_kcls[idx];
                        MkwVec3 bmin = {1e30f, 1e30f, 1e30f}, bmax = {-1e30f, -1e30f, -1e30f};
                        for (uint32_t p = 0; p < ok->num_pos; p++) {
                            MkwVec3 v = ok->pos[p];
                            if (v.x < bmin.x) bmin.x = v.x;
                            if (v.y < bmin.y) bmin.y = v.y;
                            if (v.z < bmin.z) bmin.z = v.z;
                            if (v.x > bmax.x) bmax.x = v.x;
                            if (v.y > bmax.y) bmax.y = v.y;
                            if (v.z > bmax.z) bmax.z = v.z;
                        }
                        if (ok->num_pos > 0) {
                            okcl_mid[idx] = (MkwVec3){(bmin.x + bmax.x) * 0.5f,
                                                      (bmin.y + bmax.y) * 0.5f,
                                                      (bmin.z + bmax.z) * 0.5f};
                            MkwVec3 hd = {(bmax.x - bmin.x) * 0.5f,
                                          (bmax.y - bmin.y) * 0.5f,
                                          (bmax.z - bmin.z) * 0.5f};
                            okcl_rad[idx] = mkw_v3_len(hd);
                        } else {
                            okcl_mid[idx] = (MkwVec3){0.0f, 0.0f, 0.0f};
                            okcl_rad[idx] = 1000.0f;
                        }
                        found_idx = (int)idx;
                    }
                }
                if (found_idx >= 0) {
                    g->obj_kcl_idx = (int16_t)found_idx;
                    g->obj_q = mkw_q_from_rpy_deg(g->rot_deg);
                    g->obj_inv_q = (MkwQuat){-g->obj_q.x, -g->obj_q.y, -g->obj_q.z, g->obj_q.w};
                    float s = (g->scale.y != 0.0f) ? g->scale.y : 1.0f;
                    g->obj_center = mkw_v3_add(g->pos, mkw_q_rotate(g->obj_q, mkw_v3_scale(okcl_mid[found_idx], s)));
                    g->obj_radius = okcl_rad[found_idx] * s + 100.0f;
                    if (oid == 0x1f8u || oid == 0x1f9u) g->obj_radius += (float)g->settings[1];
                    else if (oid == 0x1fbu) g->obj_radius += (float)g->settings[2] + (float)g->settings[5];
                    else if (oid == 0x0cbu) g->obj_radius += (float)g->settings[3];
                    else if (oid == 0x209u) g->obj_radius += (float)g->settings[1];
                    else if (oid == 0x1f5u) g->obj_radius += (float)g->settings[1];
                    else if (oid == 0x1f7u) {
                        float za = (float)(int16_t)g->settings[2];
                        float ya = (float)(int16_t)g->settings[5];
                        g->obj_radius += (za < 0.0f ? -za : za) + (ya < 0.0f ? -ya : ya);
                    }
                    else if (oid == 0x1fcu) g->obj_radius += 1000.0f;
                    else if (oid == 0x25eu) g->obj_radius += 900.0f;
                    else if (oid == 0x1fdu) {
                        flame_pole_count++;
                        if (g->settings[2] == 0) {
                            g->settings[2] = (uint16_t)(3u + (flame_pole_count % 3u));
                        }
                        float max_s = (float)(int16_t)g->settings[2];
                        float r_kcl = okcl_rad[found_idx] * max_s + 100.0f;
                        float r_col = 245.0f * max_s + 100.0f;
                        g->obj_radius = (r_kcl > r_col) ? r_kcl : r_col;
                    }
                    if (oid == 0x1ffu) {
                        static const char *tb_names[2] = {"TownBridgeDS2.kcl", "TownBridgeDS.kcl"};
                        for (int alt = 0; alt < 2; alt++) {
                            int aidx = -1;
                            for (uint32_t k = 0; k < c->num_obj_kcls; k++) {
                                if (strcmp(okcl_names[k], tb_names[alt]) == 0) {
                                    aidx = (int)k;
                                    break;
                                }
                            }
                            if (aidx < 0 && c->num_obj_kcls < 32u) {
                                const uint8_t *ok_d = NULL;
                                uint32_t ok_n = 0;
                                if (mk_u8_find(course_u8, course_u8_n, tb_names[alt], &ok_d, &ok_n) == 0 &&
                                    parse_kcl(&c->obj_kcls[c->num_obj_kcls], ok_d, ok_n) == 0) {
                                    uint32_t idx = c->num_obj_kcls++;
                                    snprintf(okcl_names[idx], sizeof(okcl_names[idx]), "%s", tb_names[alt]);
                                    okcl_mid[idx] = okcl_mid[found_idx];
                                    okcl_rad[idx] = okcl_rad[found_idx];
                                    aidx = (int)idx;
                                }
                            }
                            g->obj_kcl_alts[alt] = (int16_t)aidx;
                        }
                        g->obj_radius += 500.0f;
                    } else if (oid == 0x208u) {
                        const char *p_name = "dc_pillar.kcl";
                        int aidx = -1;
                        for (uint32_t k = 0; k < c->num_obj_kcls; k++) {
                            if (strcmp(okcl_names[k], p_name) == 0) {
                                aidx = (int)k;
                                break;
                            }
                        }
                        if (aidx < 0 && c->num_obj_kcls < 32u) {
                            const uint8_t *ok_d = NULL;
                            uint32_t ok_n = 0;
                            if (mk_u8_find(course_u8, course_u8_n, p_name, &ok_d, &ok_n) == 0 &&
                                parse_kcl(&c->obj_kcls[c->num_obj_kcls], ok_d, ok_n) == 0) {
                                uint32_t idx = c->num_obj_kcls++;
                                snprintf(okcl_names[idx], sizeof(okcl_names[idx]), "%s", p_name);
                                okcl_mid[idx] = okcl_mid[found_idx];
                                okcl_rad[idx] = okcl_rad[found_idx];
                                aidx = (int)idx;
                            }
                        }
                        g->obj_kcl_alts[0] = (int16_t)aidx;
                        g->obj_radius += 4000.0f;
                    } else if (oid == 0x1fcu) {
                        static const char *vp_sfx[2] = {"b", "c"};
                        for (int alt = 0; alt < 2; alt++) {
                            char vp_name[40];
                            snprintf(vp_name, sizeof(vp_name), "VolcanoPiece%d%s.kcl",
                                     (int)(int16_t)g->settings[0], vp_sfx[alt]);
                            int aidx = -1;
                            for (uint32_t k = 0; k < c->num_obj_kcls; k++) {
                                if (strcmp(okcl_names[k], vp_name) == 0) {
                                    aidx = (int)k;
                                    break;
                                }
                            }
                            if (aidx < 0 && c->num_obj_kcls < 32u) {
                                const uint8_t *ok_d = NULL;
                                uint32_t ok_n = 0;
                                if (mk_u8_find(course_u8, course_u8_n, vp_name, &ok_d, &ok_n) == 0 &&
                                    parse_kcl(&c->obj_kcls[c->num_obj_kcls], ok_d, ok_n) == 0) {
                                    uint32_t idx = c->num_obj_kcls++;
                                    snprintf(okcl_names[idx], sizeof(okcl_names[idx]), "%s", vp_name);
                                    okcl_mid[idx] = okcl_mid[found_idx];
                                    okcl_rad[idx] = okcl_rad[found_idx];
                                    aidx = (int)idx;
                                }
                            }
                            g->obj_kcl_alts[alt] = (int16_t)aidx;
                        }
                    }
                }
            }
        }
    }

    uint32_t out_n = 0;
    for (uint32_t i = 0; i < c->num_gobjs; i++) {
        const MkwGobj *g = &c->gobjs[i];
        if ((g->presence_flag & 1u) == 0) continue;
        bool is_belt = (g->id == 0x25au || g->id == 0x25bu || g->id == 0x25cu);
        bool is_drivable = (g->id == 0x1feu || g->id == 0x202u || g->id == 0x204u || g->id == 0x20eu);
        bool is_okcl = (g->obj_kcl_idx >= 0);
        if (!is_belt && !is_drivable && !is_okcl) {
            if (g->col_mode == MKW_OBJ_COL_NONE || g->kart_reaction == 0) continue;
            if (g->col_mode != MKW_OBJ_COL_SPHERE &&
                g->col_mode != MKW_OBJ_COL_CYLINDER &&
                g->col_mode != MKW_OBJ_COL_BOX) {
                continue;
            }
        }
        c->gobjs[out_n++] = *g;
    }
    c->num_gobjs = out_n;
}

int mkw_load_course(MkwCourse *c, const char *disc_root, const char *course_szs) {
    memset(c, 0, sizeof(*c));
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", disc_root, course_szs);
    uint8_t *u8 = NULL;
    uint32_t u8n = 0;
    if (mk_szs_load(path, &u8, &u8n) != 0) return -1;

    const uint8_t *kcl_d = NULL, *kmp_d = NULL;
    uint32_t kcl_n = 0, kmp_n = 0;
    int rc = 0;
    if (mk_u8_find(u8, u8n, "course.kcl", &kcl_d, &kcl_n) != 0 || parse_kcl(&c->kcl, kcl_d, kcl_n) != 0) rc = -1;
    if (rc == 0 && (mk_u8_find(u8, u8n, "course.kmp", &kmp_d, &kmp_n) != 0 || parse_kmp(c, kmp_d, kmp_n) != 0)) rc = -1;
    if (rc == 0) {
        c->kcl.is_course_kcl = 0x4D4B5743u;
        c->is_koopa_cape = (strstr(course_szs, "water_course") != NULL) ? 1 : 0;
        c->is_dry_dry_ruins = (strstr(course_szs, "desert_course") != NULL) ? 1 : 0;
        build_rail_splines(c);
        populate_gobj_collision_tables(c, disc_root, u8, u8n);
    }
    free(u8);
    return rc;
}

void mkw_free_course(MkwCourse *c) {
    free(c->kcl.pos);
    free(c->kcl.nrm);
    free(c->kcl.prisms);
    free(c->kcl.prisms_fast);
    free(c->kcl.octree);
    for (uint32_t i = 0; i < c->num_obj_kcls; i++) {
        free(c->obj_kcls[i].pos);
        free(c->obj_kcls[i].nrm);
        free(c->obj_kcls[i].prisms);
        free(c->obj_kcls[i].prisms_fast);
        free(c->obj_kcls[i].octree);
    }
    memset(c, 0, sizeof(*c));
}

static void read_stats(MkwStats *s, const uint8_t *p) {
    /* Exact 0x18C-byte KartParam::Stats entry (big-endian, Kinoko KartParam.cc) */
    s->body = be32(p + 0x00);
    s->drift_type_veh = be32(p + 0x04);
    s->weight_class = be32(p + 0x08);
    s->_pad0 = bef32(p + 0x0C);
    s->weight = bef32(p + 0x10);
    s->bump_dev_level = bef32(p + 0x14);
    s->speed = bef32(p + 0x18);
    s->turning_speed = bef32(p + 0x1C);
    s->tilt = bef32(p + 0x20);
    for (int i = 0; i < 4; i++) s->accel_std_a[i] = bef32(p + 0x24 + i * 4);
    for (int i = 0; i < 3; i++) s->accel_std_t[i] = bef32(p + 0x34 + i * 4);
    for (int i = 0; i < 2; i++) s->accel_drift_a[i] = bef32(p + 0x40 + i * 4);
    s->accel_drift_t[0] = bef32(p + 0x48);
    s->handling_manual = bef32(p + 0x4C);
    s->handling_auto = bef32(p + 0x50);
    s->handling_reactivity = bef32(p + 0x54);
    s->drift_manual = bef32(p + 0x58);
    s->drift_auto = bef32(p + 0x5C);
    s->drift_reactivity = bef32(p + 0x60);
    s->drift_outside_target = bef32(p + 0x64);
    s->drift_outside_decr = bef32(p + 0x68);
    s->mini_turbo = be32(p + 0x6C);
    for (int i = 0; i < 32; i++) s->kcl_speed[i] = bef32(p + 0x70 + i * 4);
    for (int i = 0; i < 32; i++) s->kcl_rot[i] = bef32(p + 0xF0 + i * 4);
    s->item_unk170 = bef32(p + 0x170);
    s->item_unk174 = bef32(p + 0x174);
    s->item_unk178 = bef32(p + 0x178);
    s->item_unk17c = bef32(p + 0x17C);
    s->max_normal_accel = bef32(p + 0x180);
    s->mega_scale = bef32(p + 0x184);
    s->shrink_scale = bef32(p + 0x188);
}

static void apply_driver_bonus(MkwStats *v, const uint8_t *p) {
    /* Exact Kinoko KartParam::Stats::applyCharacterBonus (preserving float add order & MKWii quirk) */
    v->weight += bef32(p + 0x10);
    /* skips 0x14 (bump_dev_level) */
    v->speed += bef32(p + 0x18);
    v->turning_speed += bef32(p + 0x1C);
    /* skips 0x20 (tilt) */
    v->accel_std_a[0] += bef32(p + 0x24);
    v->accel_std_a[1] += bef32(p + 0x28);
    v->accel_std_a[2] += bef32(p + 0x2C);
    v->accel_std_a[3] += bef32(p + 0x30);
    /* Exact MKWii bug: driverParam accel_std_t[0..2] adds onto accel_std_a[0..2] */
    v->accel_std_a[0] += bef32(p + 0x34);
    v->accel_std_a[1] += bef32(p + 0x38);
    v->accel_std_a[2] += bef32(p + 0x3C);
    v->accel_drift_a[0] += bef32(p + 0x40);
    v->accel_drift_a[1] += bef32(p + 0x44);
    v->accel_drift_t[0] += bef32(p + 0x48);
    v->handling_manual += bef32(p + 0x4C);
    v->handling_auto += bef32(p + 0x50);
    v->handling_reactivity += bef32(p + 0x54);
    v->drift_manual += bef32(p + 0x58);
    v->drift_auto += bef32(p + 0x5C);
    v->drift_reactivity += bef32(p + 0x60);
    v->drift_outside_target += bef32(p + 0x64);
    v->drift_outside_decr += bef32(p + 0x68);
    v->mini_turbo += be32(p + 0x6C);
    for (int i = 0; i < 32; i++) v->kcl_speed[i] += bef32(p + 0x70 + i * 4);
    for (int i = 0; i < 32; i++) v->kcl_rot[i] += bef32(p + 0xF0 + i * 4);
}

static void read_bsp(MkwBsp *b, const uint8_t *p) {
    b->initial_y_pos = bef32(p + 0x00);
    const uint8_t *q = p + 0x04;
    for (int i = 0; i < 16; i++, q += 24) {
        b->hitboxes[i].enable = be16(q + 0);
        b->hitboxes[i].pos = bev3(q + 4);
        b->hitboxes[i].radius = bef32(q + 16);
        b->hitboxes[i].walls_only = be16(q + 20);
        b->hitboxes[i].tire_col_idx = be16(q + 22);
    }
    b->cuboids[0] = bev3(q); q += 12;
    b->cuboids[1] = bev3(q); q += 12;
    b->ang_vel0_factor = bef32(q); q += 4;
    b->_pad_bsp = bef32(q); q += 4;
    for (int i = 0; i < 4; i++, q += 44) {
        b->wheels[i].enable = be16(q + 0);
        b->wheels[i].spring_stiffness = bef32(q + 4);
        b->wheels[i].damping_factor = bef32(q + 8);
        b->wheels[i].max_travel = bef32(q + 12);
        b->wheels[i].rel_pos = bev3(q + 16);
        b->wheels[i].x_rot = bef32(q + 28);
        b->wheels[i].wheel_radius = bef32(q + 32);
        b->wheels[i].sphere_radius = bef32(q + 36);
        b->wheels[i]._unk = be32(q + 40);
    }
    b->rumble_height = bef32(q);
    b->rumble_speed = (uint16_t)bef32(q + 4);
}

int mkw_load_param(MkwParam *out, const char *disc_root,
                   uint32_t driver_id, uint32_t vehicle_id, uint32_t auto_drift) {
    memset(out, 0, sizeof(*out));
    if (vehicle_id >= 36) return -1;
    if (ensure_common_szs(disc_root) != 0) return -1;

    const uint8_t *kp = NULL, *dp = NULL, *bp = NULL;
    uint32_t kpn = 0, dpn = 0, bpn = 0;
    if (mk_u8_find(g_common_u8, g_common_n, "kartParam.bin", &kp, &kpn) != 0) return -1;
    if (mk_u8_find(g_common_u8, g_common_n, "driverParam.bin", &dp, &dpn) != 0) return -1;

    char bsp_name[64];
    snprintf(bsp_name, sizeof(bsp_name), "%s.bsp", VEH_BSP_NAMES[vehicle_id]);
    if (mk_u8_find(g_common_u8, g_common_n, bsp_name, &bp, &bpn) != 0) return -1;

    uint32_t stride = 0x18C;
    uint32_t k_cnt = be32(kp);
    uint32_t d_cnt = be32(dp);
    if (vehicle_id >= k_cnt || driver_id >= d_cnt) return -1;

    MkwStats vs;
    memset(&vs, 0, sizeof(vs));
    read_stats(&vs, kp + 4 + vehicle_id * stride);
    apply_driver_bonus(&vs, dp + 4 + driver_id * stride);

    out->driver_id = driver_id;
    out->vehicle_id = vehicle_id;
    out->is_bike = (vehicle_id >= 18) ? 1u : 0u;
    out->auto_drift = auto_drift ? 1u : 0u;
    out->stats = vs;
    read_bsp(&out->bsp, bp);
    if (vs.body == 0) { out->susp_count = 4; out->tire_count = 4; }
    else if (vs.body == 3) { out->susp_count = 3; out->tire_count = 3; }
    else { out->susp_count = 2; out->tire_count = 2; }

    if (out->is_bike) {
        const uint8_t *bd = NULL;
        uint32_t bdn = 0;
        if (mk_u8_find(g_common_u8, g_common_n, "bikePartsDispParam.bin", &bd, &bdn) == 0) {
            uint32_t bidx = vehicle_id - 18u;
            uint32_t bcnt = be32(bd);
            if (bidx < bcnt) {
                const uint8_t *e = bd + 4 + bidx * 0xB0u;
                out->bike_handle_pos = bev3(e + 0x0C);
                out->bike_handle_rot = bev3(e + 0x18);
            }
        }
    }
    return 0;
}

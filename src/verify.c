#define _POSIX_C_SOURCE 200809L
#include "mkw_sim.h"
#include "mkw_arc.h"
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

/* Data roots. Defaults are relative to the working directory; override with
 * MKW_DISC_DIR / MKW_ORACLE_DIR / MKW_SAMPLES_DIR or --disc / --oracle / --samples. */
static const char *DISC_ROOT = "./data/files";
static const char *ORACLE_DIR = "./oracle";
static const char *SAMPLES_DIR = "./samples";

static int is_dir(const char *p) {
    struct stat st;
    return p && stat(p, &st) == 0 && S_ISDIR(st.st_mode);
}

static int require_dir(const char *what, const char *path, const char *env, const char *flag, const char *hint) {
    if (is_dir(path)) return 0;
    fprintf(stderr,
            "error: %s directory not found: %s\n"
            "  set %s=<dir> or pass %s <dir> (%s). See README.md.\n",
            what, path, env, flag, hint);
    return -1;
}

static int require_disc(void) {
    char p[1024];
    if (require_dir("disc", DISC_ROOT, "MKW_DISC_DIR", "--disc",
                    "the DATA/files directory dumped from your own RMCE01 disc") != 0) return -1;
    snprintf(p, sizeof(p), "%s/Race/Course", DISC_ROOT);
    if (!is_dir(p)) {
        fprintf(stderr, "error: %s has no Race/Course/ subdirectory; MKW_DISC_DIR must point at DATA/files. See README.md.\n",
                DISC_ROOT);
        return -1;
    }
    return 0;
}

static void usage(const char *argv0) {
    printf("usage: %s [options]\n"
           "  data roots (env var or flag):\n"
           "    --disc DIR       MKW_DISC_DIR     disc DATA/files (default ./data/files)\n"
           "    --oracle DIR     MKW_ORACLE_DIR   .mkbin oracle tapes (default ./oracle)\n"
           "    --samples DIR    MKW_SAMPLES_DIR  .rkg + .krkg ghost pairs (default ./samples)\n"
           "  modes:\n"
           "    (none)           replay oracle tapes up to --tier N (default 3)\n"
           "    --all            oracle tapes (tier 3) plus every ghost pair in the samples dir\n"
           "    --all-courses [DIR]  ghost pairs only\n"
           "    --krkg RKG KRKG  one ghost pair\n"
           "    --tape NAME --frames N --verbose --trace LO HI --dump-oracle F\n"
           "    --check-math --check-assets --check-kcl --groups --json --intro --bench\n",
           argv0);
}

static const char *FIELD_NAMES[MKW_NF] = {
    "race_timer", "stage", "player_frame", "checkpoint_word", "lap_word",
    "race_completion", "race_completion_max", "lap_completion", "position_word",
    "kcp_word", "rmp_flags", "input_word", "stick_x", "stick_y",
    "pos_x", "pos_y", "pos_z", "vel_x", "vel_y", "vel_z",
    "rot_x", "rot_y", "rot_z", "rot_w", "speed",
    "soft_speed_limit", "dir_x", "dir_y", "dir_z", "outside_drift_angle",
    "speed_ratio_capped", "kcl_speed_factor", "hop_stick_x", "hop_frame",
    "drift_word", "smt_word", "boost_mt_word", "boost_mushroom_word",
    "boost_trick_word", "boost_types_word",
    "state0", "state1", "state2", "state3", "airtime", "start_boost_charge",
    "item_id", "item_count"
};

static const uint8_t FIELD_IS_FLOAT[MKW_NF] = {
    0, 0, 0, 0, 0,
    1, 1, 1, 0,
    0, 0, 0, 1, 1,
    1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1,
    1, 1, 1, 1, 1,
    1, 1, 0, 0,
    0, 0, 0, 0,
    0, 0,
    0, 0, 0, 0, 0, 1,
    0, 0
};

/* Subsystem group per field:
 * 0=race (0..10), 1=input (11..13), 2=pos (14..16), 3=vel (17..19),
 * 4=rot (20..23), 5=move (24..39), 6=state (40..45), 7=item (46..47) */
enum { GRP_RACE=0, GRP_INPUT, GRP_POS, GRP_VEL, GRP_ROT, GRP_MOVE, GRP_STATE, GRP_ITEM, GRP_N };
static const char *GRP_NAMES[GRP_N] = {"race","input","pos","vel","rot","move","state","item"};

static int field_group(int i) {
    if (i <= 10) return GRP_RACE;
    if (i <= 13) return GRP_INPUT;
    if (i <= 16) return GRP_POS;
    if (i <= 19) return GRP_VEL;
    if (i <= 23) return GRP_ROT;
    if (i <= 39) return GRP_MOVE;
    if (i <= 45) return GRP_STATE;
    return GRP_ITEM;
}

static const char *TAPE_FILES[] = {
    "t01_lc_straight.mkbin",
    "t02_lc_steer_offroad.mkbin",
    "t03_lc_drift_mt.mkbin",
    "t04_lc_v7_lap.mkbin",
    "t05_kb_straight.mkbin",
    "t06_kb_wr_superslide.mkbin",
    "t07_kb_cas3944.mkbin",
    "t08_fuzz_mario.mkbin",
};
#define NUM_TAPES ((int)(sizeof(TAPE_FILES) / sizeof(TAPE_FILES[0])))

static const char *INTRO_FILES[] = {
    "t00_intro_mario.mkbin",
    "t00_intro_kb.mkbin",
};
#define NUM_INTRO ((int)(sizeof(INTRO_FILES) / sizeof(INTRO_FILES[0])))

static int32_t ulp_diff_u32(uint32_t a, uint32_t b) {
    int32_t ia = (a & 0x80000000u) ? (int32_t)(0x80000000u - a) : (int32_t)a;
    int32_t ib = (b & 0x80000000u) ? (int32_t)(0x80000000u - b) : (int32_t)b;
    int64_t d = (int64_t)ia - (int64_t)ib;
    if (d < 0) d = -d;
    return (d > INT32_MAX) ? INT32_MAX : (int32_t)d;
}

static void print_bit_diffs(const char *label, int base_bit, uint32_t exp_v, uint32_t act_v) {
    uint32_t x = exp_v ^ act_v;
    if (!x) return;
    printf("    %s bit diffs:", label);
    for (int b = 0; b < 32; b++) {
        if (x & (1u << b)) {
            int e = (exp_v >> b) & 1;
            int a = (act_v >> b) & 1;
            printf(" bit%d(e=%d,a=%d)", base_bit + b, e, a);
        }
    }
    printf("\n");
}

typedef struct {
    MkwTapeHeader hdr;
    MkwTapeFrame *frames;
} LoadedTape;

static int load_tape(const char *path, LoadedTape *out) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return -1; }
    if (fread(&out->hdr, sizeof(out->hdr), 1, f) != 1) { fclose(f); return -1; }
    if (out->hdr.magic != MKW_TAPE_MAGIC || out->hdr.version != MKW_TAPE_VERSION) {
        fprintf(stderr, "bad magic in %s\n", path);
        fclose(f);
        return -1;
    }
    size_t n = (size_t)out->hdr.num_frames + 1;
    out->frames = (MkwTapeFrame *)malloc(n * sizeof(MkwTapeFrame));
    if (!out->frames || fread(out->frames, sizeof(MkwTapeFrame), n, f) != n) {
        free(out->frames);
        fclose(f);
        return -1;
    }
    fclose(f);
    return 0;
}

static void dump_oracle_frame(const LoadedTape *t, int f) {
    if (f < 0 || f > (int)t->hdr.num_frames) {
        fprintf(stderr, "frame %d out of range [0..%u]\n", f, t->hdr.num_frames);
        return;
    }
    uint32_t w[MKW_NF];
    memcpy(w, &t->frames[f].w[0], sizeof(w));
    printf("=== ORACLE %s frame %d (next pad: btn=0x%04x sx=%d sy=%d) ===\n",
           t->hdr.name, f, t->frames[f].button, t->frames[f].stick_x, t->frames[f].stick_y);
    for (int i = 0; i < MKW_NF; i++) {
        if (FIELD_IS_FLOAT[i]) {
            printf("  [%2d] %-22s = %13.6f  (0x%08x)\n", i, FIELD_NAMES[i], mkw_u2f(w[i]), w[i]);
        } else {
            printf("  [%2d] %-22s = %13u  (0x%08x)\n", i, FIELD_NAMES[i], w[i], w[i]);
        }
    }
    for (int s = 0; s < 4; s++) {
        uint32_t v = w[MKW_F_STATE0 + s];
        if (!v) continue;
        printf("  state%d bits set:", s);
        for (int b = 0; b < 32; b++) if (v & (1u << b)) printf(" %d", s * 32 + b);
        printf("\n");
    }
}

typedef struct {
    int total_frames;
    int f0_exact;
    int exact_frames;
    int tol_frames;
    int pos1_frames;
    int grp_exact[GRP_N];
    int first_div_frame;
    int first_div_field;
    int32_t first_ulp;
    double max_pos_err;
} TapeResult;

static TapeResult run_tape(const MkwCourse *course, const LoadedTape *t,
                           int max_frames, bool verbose, int trace_lo, int trace_hi) {
    TapeResult r;
    memset(&r, 0, sizeof(r));
    r.first_div_frame = -1;
    r.first_div_field = -1;

    MkwParam param;
    if (mkw_load_param(&param, DISC_ROOT, t->hdr.driver_id, t->hdr.vehicle_id, t->hdr.drift_type) != 0) {
        fprintf(stderr, "ERROR: mkw_load_param failed (driver=%u veh=%u)\n",
                t->hdr.driver_id, t->hdr.vehicle_id);
        return r;
    }

    MkwKart kart;
    mkw_init_kart(&kart, course, &param);

    /* Advance intro frames (zero pad) to align with frame 0's player_frame (171 Mario, 172 KB) */
    uint32_t exp0[MKW_NF];
    memcpy(exp0, &t->frames[0].w[0], sizeof(exp0));
    uint32_t intro_frames = exp0[MKW_F_PLAYER_FRAME];
    if (intro_frames <= 300) {
        MkwPadIn zpad = {0, 0, 0, 0};
        for (uint32_t j = 0; j < intro_frames; j++) {
            mkw_step_kart(&kart, course, zpad);
        }
    }

    int N = (int)t->hdr.num_frames;
    if (max_frames > 0 && max_frames < N) N = max_frames;
    r.total_frames = N;

    int exact_alive = 1, tol_alive = 1, pos1_alive = 1;
    uint32_t act[MKW_NF];

    for (int f = 0; f <= N; f++) {
        if (f > 0) {
            MkwPadIn pad;
            pad.button = t->frames[f - 1].button;
            pad.stick_x = t->frames[f - 1].stick_x;
            pad.stick_y = t->frames[f - 1].stick_y;
            pad._pad = 0;
            mkw_step_kart(&kart, course, pad);
        }
        mkw_export_raw(&kart, act);
        uint32_t exp[MKW_NF];
        memcpy(exp, &t->frames[f].w[0], sizeof(exp));

        int row_exact = 1, row_tol = 1;
        int div_field = -1;
        int32_t div_ulp = 0;
        int grp_ok[GRP_N];
        for (int g = 0; g < GRP_N; g++) grp_ok[g] = 1;

        for (int i = 0; i < MKW_NF; i++) {
            if (act[i] != exp[i]) {
                grp_ok[field_group(i)] = 0;
                if (row_exact) {
                    row_exact = 0;
                    div_field = i;
                    div_ulp = FIELD_IS_FLOAT[i] ? ulp_diff_u32(exp[i], act[i]) : (int32_t)(act[i] ^ exp[i]);
                }
                if (FIELD_IS_FLOAT[i]) {
                    float ef = mkw_u2f(exp[i]), af = mkw_u2f(act[i]);
                    if (isnan(af) || fabsf(ef - af) > 1e-4f) row_tol = 0;
                } else {
                    row_tol = 0;
                }
            }
        }

        double dx = (double)mkw_u2f(act[MKW_F_POS_X]) - (double)mkw_u2f(exp[MKW_F_POS_X]);
        double dy = (double)mkw_u2f(act[MKW_F_POS_Y]) - (double)mkw_u2f(exp[MKW_F_POS_Y]);
        double dz = (double)mkw_u2f(act[MKW_F_POS_Z]) - (double)mkw_u2f(exp[MKW_F_POS_Z]);
        double perr = sqrt(dx * dx + dy * dy + dz * dz);
        if (perr > r.max_pos_err) r.max_pos_err = perr;

        if (trace_lo >= 0 && f >= trace_lo && f <= trace_hi) {
            printf("f=%4d pf=%4u stg=%u|%u pos=(%.2f,%.2f,%.2f)|(%.2f,%.2f,%.2f) spd=%.2f|%.2f s0=%08x|%08x err=%.3f\n",
                   f, act[MKW_F_PLAYER_FRAME], exp[MKW_F_STAGE], act[MKW_F_STAGE],
                   mkw_u2f(exp[MKW_F_POS_X]), mkw_u2f(exp[MKW_F_POS_Y]), mkw_u2f(exp[MKW_F_POS_Z]),
                   mkw_u2f(act[MKW_F_POS_X]), mkw_u2f(act[MKW_F_POS_Y]), mkw_u2f(act[MKW_F_POS_Z]),
                   mkw_u2f(exp[MKW_F_SPEED]), mkw_u2f(act[MKW_F_SPEED]),
                   exp[MKW_F_STATE0], act[MKW_F_STATE0], perr);
        }

        if (f == 0) {
            r.f0_exact = row_exact;
            if (!row_exact) {
                if (verbose) {
                    printf("\n=== INITIAL STATE (frame 0, pf=%u) DIVERGENCE: %s ===\n",
                           intro_frames, t->hdr.name);
                    for (int i = 0; i < MKW_NF; i++) {
                        if (act[i] != exp[i]) {
                            if (FIELD_IS_FLOAT[i]) {
                                printf("  %-22s exp=%11.6f (0x%08x) act=%11.6f (0x%08x) ulp=%d\n",
                                       FIELD_NAMES[i], mkw_u2f(exp[i]), exp[i],
                                       mkw_u2f(act[i]), act[i], ulp_diff_u32(exp[i], act[i]));
                            } else {
                                printf("  %-22s exp=%11u (0x%08x) act=%11u (0x%08x)\n",
                                       FIELD_NAMES[i], exp[i], exp[i], act[i], act[i]);
                            }
                        }
                    }
                    print_bit_diffs("state0", 0, exp[MKW_F_STATE0], act[MKW_F_STATE0]);
                    print_bit_diffs("state1", 32, exp[MKW_F_STATE1], act[MKW_F_STATE1]);
                    print_bit_diffs("state2", 64, exp[MKW_F_STATE2], act[MKW_F_STATE2]);
                    print_bit_diffs("state3", 96, exp[MKW_F_STATE3], act[MKW_F_STATE3]);
                }
            }
        } else {
            for (int g = 0; g < GRP_N; g++) if (grp_ok[g]) r.grp_exact[g]++;
            if (exact_alive && row_exact) r.exact_frames++;
            else if (exact_alive) {
                exact_alive = 0;
                r.first_div_frame = f;
                r.first_div_field = div_field;
                r.first_ulp = div_ulp;
                if (verbose) {
                    printf("\n=== FIRST DIVERGENCE: %s frame %d ===\n", t->hdr.name, f);
                    printf("  input applied at f-1 (%d): btn=0x%04x sx=%d sy=%d\n",
                           f - 1, t->frames[f - 1].button, t->frames[f - 1].stick_x, t->frames[f - 1].stick_y);
                    printf("  %-22s %-24s %-24s %-12s %s\n", "field", "expected", "actual", "diff", "ulp/xor");
                    for (int i = 0; i < MKW_NF; i++) {
                        if (act[i] != exp[i]) {
                            if (FIELD_IS_FLOAT[i]) {
                                float ef = mkw_u2f(exp[i]), af = mkw_u2f(act[i]);
                                printf("  %-22s %11.6f (0x%08x) %11.6f (0x%08x) %+11.6g  ulp=%d\n",
                                       FIELD_NAMES[i], ef, exp[i], af, act[i], af - ef, ulp_diff_u32(exp[i], act[i]));
                            } else {
                                printf("  %-22s %11u (0x%08x) %11u (0x%08x)  xor=0x%08x\n",
                                       FIELD_NAMES[i], exp[i], exp[i], act[i], act[i], exp[i] ^ act[i]);
                            }
                        }
                    }
                    print_bit_diffs("state0", 0, exp[MKW_F_STATE0], act[MKW_F_STATE0]);
                    print_bit_diffs("state1", 32, exp[MKW_F_STATE1], act[MKW_F_STATE1]);
                    print_bit_diffs("state2", 64, exp[MKW_F_STATE2], act[MKW_F_STATE2]);
                    print_bit_diffs("state3", 96, exp[MKW_F_STATE3], act[MKW_F_STATE3]);
                }
            }
            if (tol_alive && row_tol) r.tol_frames++; else tol_alive = 0;
            if (pos1_alive && perr < 1.0) r.pos1_frames++; else pos1_alive = 0;
        }
    }
    return r;
}

static int run_kcl_selftest(const MkwCourse *c) {
    /* 1. Sphere right above Luigi Circuit spawn road must hit road (attr & 0x1F == 0) */
    MkwVec3 pos = {c->ktpt_pos.x, c->ktpt_pos.y + 15.0f, c->ktpt_pos.z};
    MkwVec3 prev = {pos.x, pos.y + 5.0f, pos.z};
    MkwVec3 push = {0, 0, 0};
    MkwColInfo info;
    memset(&info, 0, sizeof(info));
    mkw_kcl_check_sphere_full_push(&c->kcl, pos, prev, 40.0f, 0xFFFFFFFFu, &push, &info);
    int ok_road = info.hit_floor && info.floor_nrm.y > 0.95f && push.y > 0.0f && ((info.floor_attr & 0x1Fu) == 0u);

    /* 2. Sphere high in empty sky must hit nothing */
    MkwVec3 sky = {c->ktpt_pos.x, c->ktpt_pos.y + 5000.0f, c->ktpt_pos.z};
    MkwVec3 push2 = {0, 0, 0};
    MkwColInfo info2;
    memset(&info2, 0, sizeof(info2));
    mkw_kcl_check_sphere_full_push(&c->kcl, sky, sky, 40.0f, 0xFFFFFFFFu, &push2, &info2);
    int ok_sky = !info2.hit_floor && !info2.hit_wall && push2.y == 0.0f;

    printf("[kcl] %s | road: hit=%d nrm=(%.4f,%.4f,%.4f) push=(%.3f,%.3f,%.3f) attr=0x%04x | sky: hit=%d\n",
           (ok_road && ok_sky) ? "PASS" : "FAIL",
           info.hit_floor, info.floor_nrm.x, info.floor_nrm.y, info.floor_nrm.z,
           push.x, push.y, push.z, info.floor_attr, info2.hit_floor || info2.hit_wall);
    return (ok_road && ok_sky) ? 0 : 1;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* ============================================================================
 * Kinoko .rkg + .krkg Multi-Course Verifier (--krkg, --all-courses)
 * ============================================================================ */

static const char *KINOKO_COURSE_NAMES[42] = {
    "castle_course",       "farm_course",        "kinoko_course",      "volcano_course",
    "factory_course",      "shopping_course",    "boardcross_course",  "truck_course",
    "beginner_course",     "senior_course",      "ridgehighway_course","treehouse_course",
    "koopa_course",        "rainbow_course",     "desert_course",      "water_course",
    "old_peach_gc",        "old_mario_gc",       "old_waluigi_gc",     "old_donkey_gc",
    "old_falls_ds",        "old_desert_ds",      "old_garden_ds",      "old_town_ds",
    "old_mario_sfc",       "old_obake_sfc",      "old_mario_64",       "old_sherbet_64",
    "old_koopa_64",        "old_donkey_64",      "old_koopa_gba",      "old_heyho_gba",
    "venice_battle",       "block_battle",       "casino_battle",      "skate_battle",
    "sand_battle",         "old_CookieLand_gc",  "old_House_ds",       "old_battle4_sfc",
    "old_battle3_gba",     "old_matenro_64"
};

static uint16_t rd_u16(const uint8_t *p, int be) {
    return be ? (uint16_t)(((uint16_t)p[0] << 8) | p[1])
              : (uint16_t)(((uint16_t)p[1] << 8) | p[0]);
}

static uint32_t rd_u32(const uint8_t *p, int be) {
    return be ? (((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3])
              : (((uint32_t)p[3] << 24) | ((uint32_t)p[2] << 16) | ((uint32_t)p[1] << 8) | p[0]);
}

static float rd_f32(const uint8_t *p, int be) {
    return mkw_u2f(rd_u32(p, be));
}

typedef struct {
    const uint8_t *buf;
    uint32_t len;
    uint32_t pos;
    uint32_t cur_seq;
    uint16_t seq_frames;
    int is_trick;
    int done;
} RkgStream;

static void rkg_stream_init(RkgStream *s, const uint8_t *buf, uint32_t len, int is_trick) {
    s->buf = buf;
    s->len = len;
    s->pos = 0;
    s->cur_seq = 0xFFFFFFFFu;
    s->seq_frames = 0;
    s->is_trick = is_trick;
    s->done = (len < 2) ? 1 : 0;
}

static uint8_t rkg_stream_read(RkgStream *s, uint8_t fallback) {
    if (s->done) return fallback;
    uint16_t dur = 0;
    if (s->cur_seq != 0xFFFFFFFFu) {
        dur = s->is_trick
            ? (uint16_t)((s->cur_seq & 0xFFu) + 256u * ((s->cur_seq >> 8) & 0x0Fu))
            : (uint16_t)(s->cur_seq & 0xFFu);
    }
    if (s->cur_seq == 0xFFFFFFFFu || s->seq_frames >= dur) {
        if (s->pos + 2 > s->len) {
            s->done = 1;
            return fallback;
        }
        s->cur_seq = rd_u16(s->buf + s->pos, 1);
        s->pos += 2;
        s->seq_frames = 0;
        dur = s->is_trick
            ? (uint16_t)((s->cur_seq & 0xFFu) + 256u * ((s->cur_seq >> 8) & 0x0Fu))
            : (uint16_t)(s->cur_seq & 0xFFu);
    }
    s->seq_frames++;
    uint8_t val = s->is_trick ? (uint8_t)((s->cur_seq >> 8) & ~0x80u)
                              : (uint8_t)(s->cur_seq >> 8);
    if (s->pos >= s->len && s->seq_frames >= dur) {
        s->done = 1;
    }
    return val;
}

typedef struct {
    uint32_t course_id;
    uint32_t vehicle_id;
    uint32_t driver_id;
    uint32_t drift_auto;
    uint8_t *inp_alloc;
    const uint8_t *inp;
    uint32_t inp_len;
    RkgStream face;
    RkgStream dir;
    RkgStream trick;
} LoadedRkg;

static int load_rkg(const char *path, LoadedRkg *out) {
    memset(out, 0, sizeof(*out));
    uint8_t *raw = NULL;
    uint32_t raw_len = 0;
    if (mk_read_file(path, &raw, &raw_len) != 0) return -1;
    if (raw_len < 0x88u || memcmp(raw, "RKGD", 4) != 0) {
        free(raw);
        return -1;
    }

    uint32_t w0 = rd_u32(raw + 0x04, 1);
    uint32_t w1 = rd_u32(raw + 0x08, 1);
    uint32_t w2 = rd_u32(raw + 0x0C, 1);
    out->course_id  = (w0 >> 2) & 0x3Fu;
    out->vehicle_id = (w1 >> 26) & 0x3Fu;
    out->driver_id  = (w1 >> 20) & 0x3Fu;
    out->drift_auto = (w2 >> 17) & 1u;
    int compressed  = (raw[0x0C] >> 3) & 1;

    if (compressed) {
        if (raw_len < 0x8Cu + 16u) { free(raw); return -1; }
        uint8_t *dec = NULL;
        uint32_t dec_len = 0;
        if (mk_yaz0_decode(raw + 0x8Cu, raw_len - 0x8Cu, &dec, &dec_len) != 0) {
            free(raw);
            return -1;
        }
        free(raw);
        out->inp_alloc = dec;
        out->inp = dec;
        out->inp_len = dec_len;
    } else {
        out->inp_alloc = raw;
        out->inp = raw + 0x88u;
        out->inp_len = raw_len - 0x88u;
    }

    if (out->inp_len < 8u) {
        free(out->inp_alloc);
        out->inp_alloc = NULL;
        return -1;
    }
    uint16_t face_cnt  = rd_u16(out->inp + 0, 1);
    uint16_t dir_cnt   = rd_u16(out->inp + 2, 1);
    uint16_t trick_cnt = rd_u16(out->inp + 4, 1);
    uint32_t off = 8u;
    uint32_t face_sz  = (uint32_t)face_cnt * 2u;
    uint32_t dir_sz   = (uint32_t)dir_cnt * 2u;
    uint32_t trick_sz = (uint32_t)trick_cnt * 2u;
    if (off + face_sz + dir_sz + trick_sz > out->inp_len) {
        free(out->inp_alloc);
        out->inp_alloc = NULL;
        return -1;
    }
    rkg_stream_init(&out->face,  out->inp + off, face_sz, 0);
    rkg_stream_init(&out->dir,   out->inp + off + face_sz, dir_sz, 0);
    rkg_stream_init(&out->trick, out->inp + off + face_sz + dir_sz, trick_sz, 1);
    return 0;
}

static MkwPadIn rkg_next_pad(LoadedRkg *rkg) {
    uint8_t f = rkg_stream_read(&rkg->face, 0);
    uint8_t d = rkg_stream_read(&rkg->dir, 0x77);
    uint8_t t = rkg_stream_read(&rkg->trick, 0);

    uint16_t btn = 0;
    if (f & 0x01u) btn |= 0x0100u; /* A -> Accel */
    if (f & 0x02u) btn |= 0x0200u; /* B -> Brake/Drift */
    if (f & 0x04u) btn |= 0x0040u; /* L -> Item */
    switch ((t >> 4) & 0x0Fu) {
    case 1: btn |= 0x0008u; break; /* D-Up */
    case 2: btn |= 0x0004u; break; /* D-Down */
    case 3: btn |= 0x0001u; break; /* D-Left */
    case 4: btn |= 0x0002u; break; /* D-Right */
    default: break;
    }

    MkwPadIn pad;
    pad.button = btn;
    pad.stick_x = (int8_t)((d >> 4) & 0x0Fu);
    pad.stick_y = (int8_t)(d & 0x0Fu);
    pad._pad = 1;
    return pad;
}

typedef struct {
    MkwVec3 pos;
    MkwQuat full_rot;
    MkwVec3 ext_vel;
    MkwVec3 int_vel;
    float speed;
    float accel;
    float soft_speed_limit;
    MkwQuat main_rot;
    MkwVec3 ang_vel2;
    float race_completion;
    uint16_t checkpoint_id;
    uint8_t jugem_id;
} KrkgFrame;

typedef struct {
    uint16_t frame_count;
    uint16_t ver_major;
    uint16_t ver_minor;
    KrkgFrame *frames;
} LoadedKrkg;

static int load_krkg(const char *path, LoadedKrkg *out) {
    memset(out, 0, sizeof(*out));
    uint8_t *raw = NULL;
    uint32_t raw_len = 0;
    if (mk_read_file(path, &raw, &raw_len) != 0) return -1;
    if (raw_len < 16u) { free(raw); return -1; }

    int be = (raw[4] == 0xFE && raw[5] == 0xFF) ? 1 : 0;
    if (rd_u32(raw + 0, be) != 0x4B524B47u) { free(raw); return -1; }

    out->frame_count = rd_u16(raw + 6, be);
    out->ver_major   = rd_u16(raw + 8, be);
    out->ver_minor   = rd_u16(raw + 10, be);
    uint32_t data_off = rd_u32(raw + 12, be);

    uint32_t stride = 28u;
    if (out->ver_minor >= 2) stride += 12u;
    if (out->ver_minor >= 3) stride += 12u;
    if (out->ver_minor >= 4) stride += 12u;
    if (out->ver_minor >= 5) stride += 28u;
    if (out->ver_minor >= 6) stride += 8u;

    uint32_t n = (uint32_t)out->frame_count + 1u;
    if (data_off + n * stride > raw_len) { free(raw); return -1; }

    out->frames = (KrkgFrame *)calloc(n, sizeof(KrkgFrame));
    if (!out->frames) { free(raw); return -1; }

    for (uint32_t i = 0; i < n; i++) {
        const uint8_t *p = raw + data_off + i * stride;
        KrkgFrame *fr = &out->frames[i];
        uint32_t o = 0;
        fr->pos      = (MkwVec3){rd_f32(p+o, be), rd_f32(p+o+4, be), rd_f32(p+o+8, be)}; o += 12;
        fr->full_rot = (MkwQuat){rd_f32(p+o, be), rd_f32(p+o+4, be), rd_f32(p+o+8, be), rd_f32(p+o+12, be)}; o += 16;
        if (out->ver_minor >= 2) { fr->ext_vel = (MkwVec3){rd_f32(p+o, be), rd_f32(p+o+4, be), rd_f32(p+o+8, be)}; o += 12; }
        if (out->ver_minor >= 3) { fr->int_vel = (MkwVec3){rd_f32(p+o, be), rd_f32(p+o+4, be), rd_f32(p+o+8, be)}; o += 12; }
        if (out->ver_minor >= 4) {
            fr->speed = rd_f32(p+o, be); fr->accel = rd_f32(p+o+4, be); fr->soft_speed_limit = rd_f32(p+o+8, be); o += 12;
        }
        if (out->ver_minor >= 5) {
            fr->main_rot = (MkwQuat){rd_f32(p+o, be), rd_f32(p+o+4, be), rd_f32(p+o+8, be), rd_f32(p+o+12, be)}; o += 16;
            fr->ang_vel2 = (MkwVec3){rd_f32(p+o, be), rd_f32(p+o+4, be), rd_f32(p+o+8, be)}; o += 12;
        }
        if (out->ver_minor >= 6) {
            fr->race_completion = rd_f32(p+o, be); o += 4;
            fr->checkpoint_id   = rd_u16(p+o, be); o += 2;
            fr->jugem_id        = p[o];
        }
    }
    free(raw);
    return 0;
}

typedef struct {
    int total_frames;
    int exact0;
    int tol1e4;
    int pos1;
    int first_div_frame;
    char first_div_field[32];
    float first_exp;
    float first_act;
    int first_perr_001;
    int first_perr_1;
    double max_perr;
} KrkgResult;

static KrkgResult run_krkg(const MkwCourse *course, const MkwParam *param,
                           LoadedRkg *rkg, const LoadedKrkg *krkg,
                           int trace_lo, int trace_hi) {
    KrkgResult res;
    memset(&res, 0, sizeof(res));
    res.total_frames = (int)krkg->frame_count;
    res.first_div_frame = -1;
    res.first_perr_001 = -1;
    res.first_perr_1 = -1;
    snprintf(res.first_div_field, sizeof(res.first_div_field), "PASS");

    MkwKart k;
    mkw_init_kart(&k, course, param);

    int exact_alive = 1, tol_alive = 1, pos1_alive = 1;
    int N = (int)krkg->frame_count;

    for (int f = 0; f <= N; f++) {
        if (f > 0) {
            MkwPadIn pad = {0, 0, 0, 0};
            if (k.race.stage >= 2 || (k.race.stage == 1 && f >= 173)) {
                pad = rkg_next_pad(rkg);
            }
            mkw_step_kart(&k, course, pad);
        }

        const KrkgFrame *ref = &krkg->frames[f];
        double dx = (double)k.dyn.pos.x - (double)ref->pos.x;
        double dy = (double)k.dyn.pos.y - (double)ref->pos.y;
        double dz = (double)k.dyn.pos.z - (double)ref->pos.z;
        double perr = sqrt(dx * dx + dy * dy + dz * dz);
        if (perr > res.max_perr) res.max_perr = perr;
        if (res.first_perr_001 < 0 && perr > 0.001) res.first_perr_001 = f;
        if (res.first_perr_1 < 0 && perr > 1.0) res.first_perr_1 = f;

        if (trace_lo >= 0 && f >= trace_lo && f <= trace_hi) {
            printf("f=%4d stg=%u pos=(%.2f,%.2f,%.2f)|(%.2f,%.2f,%.2f) spd=%.2f|%.2f ck=%u|%u err=%.4f\n",
                   f, k.race.stage,
                   ref->pos.x, ref->pos.y, ref->pos.z,
                   k.dyn.pos.x, k.dyn.pos.y, k.dyn.pos.z,
                   ref->speed, k.move.speed,
                   ref->checkpoint_id, k.race.checkpoint_id, perr);
        }

        struct { const char *name; float exp; float act; } checks[10] = {
            {"pos_x",  ref->pos.x,      k.dyn.pos.x},
            {"pos_y",  ref->pos.y,      k.dyn.pos.y},
            {"pos_z",  ref->pos.z,      k.dyn.pos.z},
            {"rot_x",  ref->full_rot.x, k.dyn.full_rot.x},
            {"rot_y",  ref->full_rot.y, k.dyn.full_rot.y},
            {"rot_z",  ref->full_rot.z, k.dyn.full_rot.z},
            {"rot_w",  ref->full_rot.w, k.dyn.full_rot.w},
            {"vel_x",  ref->ext_vel.x,  k.dyn.ext_vel.x},
            {"vel_y",  ref->ext_vel.y,  k.dyn.ext_vel.y},
            {"vel_z",  ref->ext_vel.z,  k.dyn.ext_vel.z},
        };
        int n_chk = (krkg->ver_minor >= 2) ? 10 : 7;
        int row_exact = 1, row_tol = 1;
        for (int c = 0; c < n_chk; c++) {
            uint32_t eu = mkw_f2u(checks[c].exp), au = mkw_f2u(checks[c].act);
            if (eu != au) {
                if (row_exact && exact_alive && f > 0) {
                    res.first_div_frame = f;
                    snprintf(res.first_div_field, sizeof(res.first_div_field), "%s", checks[c].name);
                    res.first_exp = checks[c].exp;
                    res.first_act = checks[c].act;
                }
                row_exact = 0;
                if (isnan(checks[c].act) || fabsf(checks[c].exp - checks[c].act) > 1e-4f) {
                    row_tol = 0;
                }
            }
        }

        if (f > 0) {
            if (exact_alive && row_exact) res.exact0++; else exact_alive = 0;
            if (tol_alive && row_tol) res.tol1e4++; else tol_alive = 0;
            if (pos1_alive && perr < 1.0) res.pos1++; else pos1_alive = 0;
        }
    }
    return res;
}

typedef struct {
    char stem[128];
    char rkg_path[512];
    char krkg_path[512];
} SamplePair;

static int cmp_sample_pair(const void *a, const void *b) {
    return strcmp(((const SamplePair *)a)->stem, ((const SamplePair *)b)->stem);
}

static int run_all_courses(const char *samples_dir) {
    DIR *d = opendir(samples_dir);
    if (!d) { perror(samples_dir); return 1; }

    SamplePair *pairs = (SamplePair *)calloc(128, sizeof(SamplePair));
    if (!pairs) { closedir(d); return 1; }
    int n_pairs = 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL && n_pairs < 128) {
        size_t len = strlen(ent->d_name);
        if (len > 5 && strcmp(ent->d_name + len - 5, ".krkg") == 0) {
            size_t stem_len = len - 5;
            if (stem_len >= sizeof(pairs[0].stem)) continue;
            SamplePair *sp = &pairs[n_pairs];
            memcpy(sp->stem, ent->d_name, stem_len);
            sp->stem[stem_len] = '\0';
            snprintf(sp->krkg_path, sizeof(sp->krkg_path), "%s/%s", samples_dir, ent->d_name);
            snprintf(sp->rkg_path, sizeof(sp->rkg_path), "%s/%.*s.rkg", samples_dir, (int)stem_len, ent->d_name);
            FILE *rf = fopen(sp->rkg_path, "rb");
            if (rf) {
                fclose(rf);
                n_pairs++;
            }
        }
    }
    closedir(d);

    qsort(pairs, (size_t)n_pairs, sizeof(SamplePair), cmp_sample_pair);

    double t0 = now_sec();
    MkwCourse course;
    int loaded_course_id = -1;
    int pass_90 = 0, total_pos1 = 0, total_exact0 = 0, total_frames = 0, ran = 0;
    uint64_t course_seen_mask = 0;
    uint64_t course_pass_mask = 0;

    printf("%-24s %-19s %5s %6s %6s %6s %7s %9s %s\n",
           "sample", "course", "d/v/m", "frames", "exact0", "tol1e4", "pos<1", "max_perr", "div_001/1.0");

    for (int i = 0; i < n_pairs; i++) {
        LoadedRkg rkg;
        LoadedKrkg krkg;
        if (load_rkg(pairs[i].rkg_path, &rkg) != 0) {
            printf("%-24s LOAD_RKG_FAIL\n", pairs[i].stem);
            continue;
        }
        if (load_krkg(pairs[i].krkg_path, &krkg) != 0) {
            printf("%-24s LOAD_KRKG_FAIL\n", pairs[i].stem);
            free(rkg.inp_alloc);
            continue;
        }
        if (rkg.course_id >= 42 || !KINOKO_COURSE_NAMES[rkg.course_id]) {
            printf("%-24s UNKNOWN_COURSE(%u)\n", pairs[i].stem, rkg.course_id);
            free(rkg.inp_alloc);
            free(krkg.frames);
            continue;
        }

        if ((int)rkg.course_id != loaded_course_id) {
            if (loaded_course_id >= 0) mkw_free_course(&course);
            char szs[128];
            snprintf(szs, sizeof(szs), "Race/Course/%s.szs", KINOKO_COURSE_NAMES[rkg.course_id]);
            if (mkw_load_course(&course, DISC_ROOT, szs) != 0) {
                printf("%-24s %-19s LOAD_SZS_FAIL\n", pairs[i].stem, KINOKO_COURSE_NAMES[rkg.course_id]);
                loaded_course_id = -1;
                free(rkg.inp_alloc);
                free(krkg.frames);
                continue;
            }
            loaded_course_id = (int)rkg.course_id;
        }

        MkwParam param;
        if (mkw_load_param(&param, DISC_ROOT, rkg.driver_id, rkg.vehicle_id, rkg.drift_auto) != 0) {
            printf("%-24s %-19s LOAD_PARAM_FAIL\n", pairs[i].stem, KINOKO_COURSE_NAMES[rkg.course_id]);
            free(rkg.inp_alloc);
            free(krkg.frames);
            continue;
        }

        KrkgResult res = run_krkg(&course, &param, &rkg, &krkg, -1, -1);
        double pct = res.total_frames > 0 ? (100.0 * res.pos1 / res.total_frames) : 0.0;
        if (rkg.course_id < 32) course_seen_mask |= (1ULL << rkg.course_id);
        if (pct > 90.0) {
            pass_90++;
            if (rkg.course_id < 32) course_pass_mask |= (1ULL << rkg.course_id);
        }

        printf("%-24s %-19s %2u/%2u/%c %6d %6d %6d %7d %9.3f %d/%d (%s)\n",
               pairs[i].stem, KINOKO_COURSE_NAMES[rkg.course_id],
               rkg.driver_id, rkg.vehicle_id, rkg.drift_auto ? 'A' : 'M',
               res.total_frames, res.exact0, res.tol1e4, res.pos1,
               res.max_perr, res.first_perr_001, res.first_perr_1, res.first_div_field);

        total_frames += res.total_frames;
        total_exact0 += res.exact0;
        total_pos1 += res.pos1;
        ran++;

        free(rkg.inp_alloc);
        free(krkg.frames);
    }

    if (loaded_course_id >= 0) mkw_free_course(&course);
    free(pairs);

    int courses_seen = 0, courses_pass = 0;
    for (int c = 0; c < 32; c++) {
        if (course_seen_mask & (1ULL << c)) courses_seen++;
        if (course_pass_mask & (1ULL << c)) courses_pass++;
    }
    double dt_ms = (now_sec() - t0) * 1e3;
    printf("ALL-COURSES SUMMARY: ghosts_gt90=%d/%d courses_gt90=%d/%d exact0=%d/%d pos<1=%d/%d (%.2f%%) time=%.1fms\n",
           pass_90, ran, courses_pass, courses_seen,
           total_exact0, total_frames, total_pos1, total_frames,
           total_frames ? 100.0 * total_pos1 / total_frames : 0.0, dt_ms);
    if (ran == 0) {
        fprintf(stderr, "error: no .rkg/.krkg pairs found in %s\n", samples_dir);
        return 1;
    }
    return (total_exact0 == total_frames) ? 0 : 2;
}

int main(int argc, char **argv) {
    int max_tier = 3;
    int max_frames = 0;
    int dump_frame = -1;
    int trace_lo = -1, trace_hi = -1;
    const char *only_tape = NULL;
    const char *krkg_rkg_path = NULL;
    const char *krkg_ref_path = NULL;
    const char *all_courses_dir = NULL;
    bool verbose = false, do_math = false, do_assets = false, do_kcl = false, do_bench = false, do_json = false, do_groups = false, do_intro = false, do_all_courses = false, do_all = false;

    if (getenv("MKW_DISC_DIR") && *getenv("MKW_DISC_DIR")) DISC_ROOT = getenv("MKW_DISC_DIR");
    if (getenv("MKW_ORACLE_DIR") && *getenv("MKW_ORACLE_DIR")) ORACLE_DIR = getenv("MKW_ORACLE_DIR");
    if (getenv("MKW_SAMPLES_DIR") && *getenv("MKW_SAMPLES_DIR")) SAMPLES_DIR = getenv("MKW_SAMPLES_DIR");

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) { usage(argv[0]); return 0; }
        else if (strcmp(argv[i], "--disc") == 0 && i + 1 < argc) DISC_ROOT = argv[++i];
        else if (strcmp(argv[i], "--oracle") == 0 && i + 1 < argc) ORACLE_DIR = argv[++i];
        else if (strcmp(argv[i], "--samples") == 0 && i + 1 < argc) SAMPLES_DIR = argv[++i];
        else if (strcmp(argv[i], "--all") == 0) do_all = true;
        else
        if (strcmp(argv[i], "--tier") == 0 && i + 1 < argc) max_tier = atoi(argv[++i]);
        else if (strcmp(argv[i], "--tape") == 0 && i + 1 < argc) only_tape = argv[++i];
        else if (strcmp(argv[i], "--frames") == 0 && i + 1 < argc) max_frames = atoi(argv[++i]);
        else if (strcmp(argv[i], "--dump-oracle") == 0 && i + 1 < argc) dump_frame = atoi(argv[++i]);
        else if (strcmp(argv[i], "--trace") == 0 && i + 2 < argc) { trace_lo = atoi(argv[++i]); trace_hi = atoi(argv[++i]); }
        else if (strcmp(argv[i], "--krkg") == 0 && i + 2 < argc) { krkg_rkg_path = argv[++i]; krkg_ref_path = argv[++i]; }
        else if (strcmp(argv[i], "--all-courses") == 0) {
            do_all_courses = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') all_courses_dir = argv[++i];
        }
        else if (strcmp(argv[i], "--verbose") == 0 || strcmp(argv[i], "-v") == 0) verbose = true;
        else if (strcmp(argv[i], "--check-math") == 0) do_math = true;
        else if (strcmp(argv[i], "--check-assets") == 0) do_assets = true;
        else if (strcmp(argv[i], "--check-kcl") == 0) do_kcl = true;
        else if (strcmp(argv[i], "--bench") == 0) do_bench = true;
        else if (strcmp(argv[i], "--json") == 0) do_json = true;
        else if (strcmp(argv[i], "--groups") == 0) do_groups = true;
        else if (strcmp(argv[i], "--intro") == 0) do_intro = true;
        else { fprintf(stderr, "error: unknown or incomplete option: %s\n", argv[i]); usage(argv[0]); return 1; }
    }
    if (!all_courses_dir) all_courses_dir = SAMPLES_DIR;

    if (require_disc() != 0) return 1;
    if (do_all_courses) {
        if (require_dir("samples", all_courses_dir, "MKW_SAMPLES_DIR", "--samples",
                        "directory of .rkg ghosts with matching .krkg reference traces") != 0) return 1;
        return run_all_courses(all_courses_dir);
    }
    if (do_all) {
        if (require_dir("samples", SAMPLES_DIR, "MKW_SAMPLES_DIR", "--samples",
                        "directory of .rkg ghosts with matching .krkg reference traces") != 0) return 1;
        max_tier = 3;
    }
    if (!krkg_rkg_path && !do_bench) {
        if (require_dir("oracle", ORACLE_DIR, "MKW_ORACLE_DIR", "--oracle",
                        "directory of .mkbin oracle tapes") != 0) return 1;
    }

    if (krkg_rkg_path && krkg_ref_path) {
        LoadedRkg rkg;
        LoadedKrkg krkg;
        if (load_rkg(krkg_rkg_path, &rkg) != 0) {
            fprintf(stderr, "FATAL: failed to load RKG: %s\n", krkg_rkg_path);
            return 1;
        }
        if (load_krkg(krkg_ref_path, &krkg) != 0) {
            fprintf(stderr, "FATAL: failed to load KRKG: %s\n", krkg_ref_path);
            free(rkg.inp_alloc);
            return 1;
        }
        if (rkg.course_id >= 42 || !KINOKO_COURSE_NAMES[rkg.course_id]) {
            fprintf(stderr, "FATAL: unknown course_id=%u\n", rkg.course_id);
            free(rkg.inp_alloc);
            free(krkg.frames);
            return 1;
        }
        char szs[128];
        snprintf(szs, sizeof(szs), "Race/Course/%s.szs", KINOKO_COURSE_NAMES[rkg.course_id]);
        MkwCourse c;
        if (mkw_load_course(&c, DISC_ROOT, szs) != 0) {
            fprintf(stderr, "FATAL: failed to load course %s\n", szs);
            free(rkg.inp_alloc);
            free(krkg.frames);
            return 1;
        }
        MkwParam param;
        if (mkw_load_param(&param, DISC_ROOT, rkg.driver_id, rkg.vehicle_id, rkg.drift_auto) != 0) {
            fprintf(stderr, "FATAL: failed to load param d=%u v=%u\n", rkg.driver_id, rkg.vehicle_id);
            mkw_free_course(&c);
            free(rkg.inp_alloc);
            free(krkg.frames);
            return 1;
        }
        KrkgResult res = run_krkg(&c, &param, &rkg, &krkg, trace_lo, trace_hi);
        printf("course=%s (%u) driver=%u vehicle=%u drift=%s frames=%d exact0=%d tol1e4=%d pos<1=%d max_perr=%.3f first_001=%d first_1=%d first_div=%d (%s exp=%.6f act=%.6f)\n",
               KINOKO_COURSE_NAMES[rkg.course_id], rkg.course_id,
               rkg.driver_id, rkg.vehicle_id, rkg.drift_auto ? "auto" : "manual",
               res.total_frames, res.exact0, res.tol1e4, res.pos1, res.max_perr,
               res.first_perr_001, res.first_perr_1,
               res.first_div_frame, res.first_div_field, res.first_exp, res.first_act);
        mkw_free_course(&c);
        free(rkg.inp_alloc);
        free(krkg.frames);
        return (res.exact0 == res.total_frames) ? 0 : 2;
    }

    if (do_math) {
        int rc = mkw_math_selftest();
        printf("[math] %s\n", rc == 0 ? "PASS" : "FAIL");
        if (rc != 0) return 1;
    }

    if (dump_frame >= 0) {
        for (int i = 0; i < NUM_TAPES; i++) {
            char path[512];
            snprintf(path, sizeof(path), "%s/%s", ORACLE_DIR, TAPE_FILES[i]);
            LoadedTape lt;
            if (load_tape(path, &lt) != 0) continue;
            if (!only_tape || strstr(lt.hdr.name, only_tape) != NULL) {
                dump_oracle_frame(&lt, dump_frame);
                free(lt.frames);
                return 0;
            }
            free(lt.frames);
        }
        return 1;
    }

    MkwCourse course;
    double t_load0 = now_sec();
    if (mkw_load_course(&course, DISC_ROOT, "Race/Course/beginner_course.szs") != 0) {
        fprintf(stderr, "FATAL: failed to load Luigi Circuit course assets\n");
        return 1;
    }
    double load_ms = (now_sec() - t_load0) * 1e3;

    if (do_assets) {
        MkwParam pm, pk;
        int r1 = mkw_load_param(&pm, DISC_ROOT, 0, 1, 0);
        int r2 = mkw_load_param(&pk, DISC_ROOT, 19, 26, 1);
        printf("[assets] load=%.1fms kcl_prisms=%u octree=%uB ckpts=%u jgpts=%u ktpt=(%.2f,%.2f,%.2f)\n",
               load_ms, course.kcl.num_prisms, course.kcl.octree_size,
               course.num_ckpts, course.num_jgpts,
               course.ktpt_pos.x, course.ktpt_pos.y, course.ktpt_pos.z);
        printf("[assets] Mario/SKM rc=%d body=%u susp=%u speed=%.2f wt=%.2f maxAcc=%.2f | KB/Wario rc=%d body=%u susp=%u speed=%.2f wt=%.2f hpos=(%.1f,%.1f,%.1f)\n",
               r1, pm.stats.body, pm.susp_count, pm.stats.speed, pm.stats.weight, pm.stats.max_normal_accel,
               r2, pk.stats.body, pk.susp_count, pk.stats.speed, pk.stats.weight,
               pk.bike_handle_pos.x, pk.bike_handle_pos.y, pk.bike_handle_pos.z);
        printf("[assets] sizeof(MkwKart) = %zu bytes\n", sizeof(MkwKart));
        if (r1 != 0 || r2 != 0 || course.kcl.num_prisms != 4180 || course.num_ckpts != 23 ||
            pm.stats.max_normal_accel <= 0.0f || pk.susp_count != 2) {
            mkw_free_course(&course);
            return 1;
        }
    }

    if (do_kcl) {
        int rc = run_kcl_selftest(&course);
        if (rc != 0) { mkw_free_course(&course); return 1; }
    }

    if (do_bench) {
        MkwParam p;
        mkw_load_param(&p, DISC_ROOT, 19, 26, 1);
        MkwKart k;
        mkw_init_kart(&k, &course, &p);
        MkwPadIn pad = {0x0100, 30, 0, 0};
        const int steps = 200000;
        double t0 = now_sec();
        for (int i = 0; i < steps; i++) mkw_step_kart(&k, &course, pad);
        double dt = now_sec() - t0;
        printf("[bench] 1-core %d steps in %.3fs = %.1f kfps (pos=%.2f,%.2f,%.2f)\n",
               steps, dt, (steps / dt) / 1e3, k.dyn.pos.x, k.dyn.pos.y, k.dyn.pos.z);
        mkw_free_course(&course);
        return 0;
    }

    double t_ver0 = now_sec();
    int total_f = 0, exact_f = 0, tol_f = 0, pos1_f = 0, passed_tapes = 0, ran_tapes = 0;
    int grp_tot[GRP_N] = {0};

    if (!do_json) {
        printf("%-22s %4s %2s %7s %7s %7s %6s %-20s %9s\n",
               "tape", "tier", "f0", "exact0", "tol1e4", "pos<1", "first", "first_field", "max_perr");
    } else {
        printf("{\"tapes\":[");
    }

    const char **files = do_intro ? INTRO_FILES : TAPE_FILES;
    int n_files = do_intro ? NUM_INTRO : NUM_TAPES;
    for (int i = 0; i < n_files; i++) {
        char path[512];
        snprintf(path, sizeof(path), "%s/%s", ORACLE_DIR, files[i]);
        LoadedTape lt;
        if (load_tape(path, &lt) != 0) continue;
        if (only_tape && strstr(lt.hdr.name, only_tape) == NULL) { free(lt.frames); continue; }
        if (!do_intro && !only_tape && (int)lt.hdr.tier > max_tier) { free(lt.frames); continue; }

        TapeResult res = run_tape(&course, &lt, max_frames, verbose, trace_lo, trace_hi);
        if (do_json) {
            printf("%s{\"name\":\"%s\",\"tier\":%u,\"f0\":%d,\"total\":%d,\"exact\":%d,\"tol\":%d,\"pos1\":%d,\"first\":%d,\"field\":\"%s\",\"max_perr\":%.6g}",
                   ran_tapes ? "," : "", lt.hdr.name, lt.hdr.tier, res.f0_exact, res.total_frames,
                   res.exact_frames, res.tol_frames, res.pos1_frames, res.first_div_frame,
                   res.first_div_field >= 0 ? FIELD_NAMES[res.first_div_field] : "NONE",
                   res.max_pos_err);
        } else {
            printf("%-22s %4u %2s %7d %7d %7d %6d %-20s %9.3f\n",
                   lt.hdr.name, lt.hdr.tier, res.f0_exact ? "OK" : "--",
                   res.exact_frames, res.tol_frames, res.pos1_frames,
                   res.first_div_frame,
                   res.first_div_field >= 0 ? FIELD_NAMES[res.first_div_field] : "PASS",
                   res.max_pos_err);
        }
        total_f += res.total_frames;
        exact_f += res.exact_frames;
        tol_f += res.tol_frames;
        pos1_f += res.pos1_frames;
        for (int g = 0; g < GRP_N; g++) grp_tot[g] += res.grp_exact[g];
        if (res.f0_exact && res.exact_frames == res.total_frames && res.total_frames > 0) passed_tapes++;
        ran_tapes++;
        free(lt.frames);
    }

    double ver_ms = (now_sec() - t_ver0) * 1e3;
    if (do_json) {
        printf("],\"exact\":%d,\"tol\":%d,\"pos1\":%d,\"total\":%d,\"passed_tapes\":%d,\"ran_tapes\":%d,\"ms\":%.2f}\n",
               exact_f, tol_f, pos1_f, total_f, passed_tapes, ran_tapes, ver_ms);
    } else {
        printf("SUMMARY: exact=%d/%d (%.2f%%) tol=%d/%d pos<1=%d/%d tapes=%d/%d time=%.1fms\n",
               exact_f, total_f, total_f ? 100.0 * exact_f / total_f : 0.0,
               tol_f, total_f, pos1_f, total_f, passed_tapes, ran_tapes, ver_ms);
        if (do_groups && total_f > 0) {
            printf("GROUPS:");
            for (int g = 0; g < GRP_N; g++) {
                printf(" %s=%.1f%%", GRP_NAMES[g], 100.0 * grp_tot[g] / total_f);
            }
            printf("\n");
        }
    }

    mkw_free_course(&course);
    if (ran_tapes == 0) fprintf(stderr, "error: no oracle tapes loaded from %s\n", ORACLE_DIR);
    int rc = (passed_tapes == ran_tapes && ran_tapes > 0) ? 0 : 2;
    if (do_all) {
        printf("\n");
        int rc_courses = run_all_courses(SAMPLES_DIR);
        if (rc == 0) rc = rc_courses;
        printf("ALL: %s\n", rc == 0 ? "PASS" : "FAIL");
    }
    return rc;
}

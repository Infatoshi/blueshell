/* test_race12.c -- unit tests, 32-course stress test and throughput benchmark
 * for the 12-player GP layer (race12.c).
 *
 *   ./test_race12 [--disc DIR] [--threads N] [--bench-frames N] [--steer-sign S]
 *
 * Exit code 0 only if every check passes.
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "mkw_race12.h"
#include "mkw_sim.h"

static const char *COURSES[32] = {
    "castle_course",  "farm_course",    "kinoko_course",  "volcano_course",      "factory_course",
    "shopping_course", "boardcross_course", "truck_course", "beginner_course",   "senior_course",
    "ridgehighway_course", "treehouse_course", "koopa_course", "rainbow_course", "desert_course",
    "water_course",   "old_peach_gc",   "old_mario_gc",   "old_waluigi_gc",      "old_donkey_gc",
    "old_falls_ds",   "old_desert_ds",  "old_garden_ds",  "old_town_ds",         "old_mario_sfc",
    "old_obake_sfc",  "old_mario_64",   "old_sherbet_64", "old_koopa_64",        "old_donkey_64",
    "old_koopa_gba",  "old_heyho_gba"};

static const char *ITEM_NAMES[MKW_GP_NUM_ITEMS] = {
    "green", "red", "banana", "fib", "shroom", "3shroom", "bobomb", "blue", "shock", "star",
    "golden", "mega", "blooper", "pow", "cloud", "bullet", "3green", "3red", "3banana"};

/* 12-kart roster: (driver, vehicle), size-matched. */
static const uint32_t ROSTER[12][2] = {
    {22, 23}, /* Funky Kong / Flame Runner */
    {4, 27},  /* Baby Daisy / Quacker */
    {15, 22}, /* Daisy / Mach Bike */
    {21, 32}, /* Dry Bowser / Spear */
    {13, 30}, /* Toadette / Magikruiser */
    {0, 16},  /* Mario / Sprinter */
    {3, 8},   /* Bowser / Flame Flyer */
    {12, 21}, /* Baby Luigi / Bullet Bike */
    {16, 25}, /* Peach / Sugarscoot */
    {19, 35}, /* King Boo / Phantom */
    {5, 33},  /* Dry Bones / Jet Bubble */
    {10, 7},  /* Yoshi / Wild Wing */
};

static const char *g_disc = "./data/files";
static MkwParam g_params[12];
static MkwItemSlotTable g_table;
static float g_steer_sign = 1.0f;
static int g_fail = 0;
static int g_stress_ok600 = 0;

#define CHECK(cond, ...)                                    \
    do {                                                    \
        if (!(cond)) {                                      \
            printf("  FAIL: " __VA_ARGS__);                 \
            printf("  [%s:%d]\n", __FILE__, __LINE__);      \
            g_fail++;                                       \
        }                                                   \
    } while (0)

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static MkwCourse *load_course(const char *name) {
    MkwCourse *c = (MkwCourse *)calloc(1, sizeof(MkwCourse));
    char p[256];
    snprintf(p, sizeof(p), "Race/Course/%s.szs", name);
    if (!c || mkw_load_course(c, g_disc, p) != 0) {
        printf("cannot load %s\n", p);
        exit(2);
    }
    return c;
}

static void free_course(MkwCourse *c) {
    mkw_free_course(c);
    free(c);
}

static MkwVec3 hn(MkwVec3 v) {
    float l = sqrtf(v.x * v.x + v.z * v.z);
    if (l < 1e-6f) return (MkwVec3){0, 0, 0};
    return (MkwVec3){v.x / l, 0, v.z / l};
}

static MkwVec3 ckpt_mid(const MkwCourse *c, uint32_t i) {
    const MkwCkpt *k = &c->ckpts[i];
    return (MkwVec3){0.5f * (k->lx + k->rx), 0, 0.5f * (k->lz + k->rz)};
}

static uint32_t ckpt_next(const MkwCourse *c, uint32_t i) {
    const MkwCkpt *k = &c->ckpts[i];
    return (k->n_next > 0 ? k->next[0] : i + 1) % c->num_ckpts;
}

/* Simple path-following AI: hold A, steer at the checkpoint two ahead. */
static MkwPadIn ai_pad(const MkwRace12 *r, const MkwCourse *c, uint32_t p) {
    const MkwKart *k = &r->karts[p];
    MkwPadIn pad = {0x0100u, 7, 7, 1};
    if (k->race.stage < 2u || c->num_ckpts == 0) {
        pad.button = 0;
        return pad;
    }
    uint32_t t = ckpt_next(c, ckpt_next(c, k->race.checkpoint_id));
    MkwVec3 to = hn((MkwVec3){ckpt_mid(c, t).x - k->dyn.pos.x, 0, ckpt_mid(c, t).z - k->dyn.pos.z});
    MkwVec3 d = hn(k->move.dir);
    float cross = d.x * to.z - d.z * to.x;
    float dot = d.x * to.x + d.z * to.z;
    float s = g_steer_sign * (dot < 0.0f ? (cross >= 0.0f ? 1.0f : -1.0f) : cross * 3.0f);
    if (s > 1.0f) s = 1.0f;
    if (s < -1.0f) s = -1.0f;
    pad.stick_x = (int8_t)(7 + (int)lrintf(s * 7.0f));
    return pad;
}

static void ai_pads(const MkwRace12 *r, const MkwCourse *c, MkwPadIn *pads) {
    for (uint32_t p = 0; p < r->cfg.num_players; p++) pads[p] = ai_pad(r, c, p);
}

static void zero_pads(MkwPadIn *pads) {
    for (int p = 0; p < 12; p++) pads[p] = (MkwPadIn){0, 7, 7, 1};
}

static void run_countdown(MkwRace12 *r, const MkwCourse *c) {
    MkwPadIn pads[12];
    zero_pads(pads);
    while (r->karts[0].race.stage < 2u) mkw_race12_step(r, c, pads);
}

static MkwRace12Config cfg_of(uint8_t tier, uint8_t n, uint32_t seed) {
    MkwRace12Config cfg = mkw_race12_default_config();
    cfg.tier = tier;
    cfg.num_players = n;
    cfg.seed = seed;
    return cfg;
}

static int race_finite(const MkwRace12 *r) {
    for (uint32_t p = 0; p < r->cfg.num_players; p++) {
        const MkwKart *k = &r->karts[p];
        float v[] = {k->dyn.pos.x, k->dyn.pos.y, k->dyn.pos.z, k->dyn.vel.x, k->dyn.vel.y, k->dyn.vel.z,
                     k->dyn.ext_vel.x, k->dyn.ext_vel.y, k->dyn.ext_vel.z, k->move.speed,
                     k->move.soft_speed_limit, k->race.race_completion};
        for (size_t i = 0; i < sizeof(v) / sizeof(v[0]); i++)
            if (!isfinite(v[i])) return 0;
    }
    for (int i = 0; i < MKW_MAX_WORLD_ITEMS; i++) {
        const MkwWorldItem *w = &r->items[i];
        if (w->active && (!isfinite(w->pos.x) || !isfinite(w->pos.y) || !isfinite(w->pos.z))) return 0;
    }
    return 1;
}

static int ranks_valid(const MkwRace12 *r) {
    uint32_t seen = 0;
    for (uint32_t p = 0; p < r->cfg.num_players; p++) {
        uint32_t rk = r->mp[p].rank;
        if (rk < 1 || rk > r->cfg.num_players || (seen & (1u << rk))) return 0;
        if (r->karts[p].race.position != rk) return 0;
        seen |= 1u << rk;
    }
    return 1;
}

/* Put kart q at kart p's position + fwd*ahead + right*side (same heading). */
static void teleport_rel(MkwRace12 *r, uint32_t q, uint32_t p, float ahead, float side) {
    MkwKart *kp = &r->karts[p], *kq = &r->karts[q];
    MkwVec3 d = hn(kp->move.dir);
    MkwVec3 rt = {d.z, 0, -d.x};
    MkwVec3 pos = kp->dyn.pos;
    pos.x += d.x * ahead + rt.x * side;
    pos.z += d.z * ahead + rt.z * side;
    kq->dyn.main_rot = kp->dyn.main_rot;
    kq->dyn.full_rot = kp->dyn.full_rot;
    kq->dyn.pos = pos;
    mkw_phys_update_pose(kq);
    mkw_collide_set_hitbox_last_pos(kq);
    kq->phys.pos = pos;
    kq->move.dir = kp->move.dir;
}

/* ------------------------------------------------------------------ */
/* Gate 2a: 32-course load + 600-frame 12-kart stress                  */
/* ------------------------------------------------------------------ */
static void test_all_courses(void) {
    printf("[courses] 32 retail courses, 12 karts, tier 2, 2400 frames after intro (gate at 600)\n");
    int ok_courses = 0;
    uint64_t tot_boxes = 0, tot_used = 0, tot_bumps = 0, tot_hits = 0;
    for (int ci = 0; ci < 32; ci++) {
        MkwCourse *c = load_course(COURSES[ci]);
        MkwRace12 *r = (MkwRace12 *)malloc(sizeof(MkwRace12));
        mkw_race12_init(r, c, g_params, &g_table, cfg_of(2, 12, 1000u + (uint32_t)ci));
        int finite = race_finite(r), ranks = ranks_valid(r);
        MkwPadIn pads[12];
        int finite600 = 0, ranks600 = 0;
        for (int f = 0; f < 2400; f++) {
            ai_pads(r, c, pads);
            /* Item policy: hold L for 20 frames every 90 frames, staggered per kart. */
            for (int p = 0; p < 12; p++)
                if (((f + p * 7) % 90) < 20) pads[p].button |= MKW_R12_BTN_ITEM;
            mkw_race12_step(r, c, pads);
            if (!race_finite(r)) finite = 0;
            if (!ranks_valid(r)) ranks = 0;
            if (f == 599) {
                finite600 = finite;
                ranks600 = ranks;
            }
        }
        g_stress_ok600 += (c->num_item_boxes > 0 && finite600 && ranks600);
        uint32_t boxes = 0, used = 0, bumps = 0, hits = 0;
        float maxc = 0;
        for (int p = 0; p < 12; p++) {
            boxes += r->mp[p].stat_boxes;
            used += r->mp[p].stat_items_used;
            bumps += r->mp[p].stat_bumps;
            hits += r->mp[p].stat_hits_taken;
            if (r->karts[p].race.race_completion > maxc) maxc = r->karts[p].race.race_completion;
        }
        int ok = c->num_item_boxes > 0 && finite && ranks;
        ok_courses += ok;
        tot_boxes += boxes;
        tot_used += used;
        tot_bumps += bumps;
        tot_hits += hits;
        printf("  %-20s boxes=%2u finite=%d ranks=%d picked=%3u used=%3u bumps=%3u hits=%3u lead_rc=%.3f %s\n",
               COURSES[ci], c->num_item_boxes, finite, ranks, boxes, used, bumps, hits, maxc,
               ok ? "PASS" : "FAIL");
        CHECK(ok, "%s\n", COURSES[ci]);
        free(r);
        free_course(c);
    }
    printf("[courses] 600-frame gate %d/32 PASS\n", g_stress_ok600);
    CHECK(g_stress_ok600 == 32, "600-frame gate\n");
    printf("[courses] 2400-frame %d/32 PASS (boxes picked=%llu items used=%llu bumps=%llu hits=%llu)\n", ok_courses,
           (unsigned long long)tot_boxes, (unsigned long long)tot_used, (unsigned long long)tot_bumps,
           (unsigned long long)tot_hits);
}

/* ------------------------------------------------------------------ */
/* Unit 0: grid + GP start state + determinism                         */
/* ------------------------------------------------------------------ */
static void test_grid_and_determinism(const MkwCourse *c) {
    printf("[grid] 12-kart grid, empty item slots, determinism\n");
    MkwRace12 *a = (MkwRace12 *)malloc(sizeof(MkwRace12));
    MkwRace12 *b = (MkwRace12 *)malloc(sizeof(MkwRace12));
    mkw_race12_init(a, c, g_params, &g_table, cfg_of(2, 12, 77));
    float min_d = 1e9f;
    for (int i = 0; i < 12; i++)
        for (int j = i + 1; j < 12; j++) {
            float dx = a->karts[i].dyn.pos.x - a->karts[j].dyn.pos.x;
            float dz = a->karts[i].dyn.pos.z - a->karts[j].dyn.pos.z;
            float d = sqrtf(dx * dx + dz * dz);
            if (d < min_d) min_d = d;
        }
    int empty = 1, grounded = 0;
    for (int p = 0; p < 12; p++) {
        if (a->karts[p].race.item_id != MKW_GP_ITEM_NONE || a->karts[p].race.item_count != 0) empty = 0;
        grounded += mkw_bit_on(&a->karts[p].st, MK_ST_TOUCHING_GROUND) ? 1 : 0;
    }
    printf("  min kart spacing=%.0f u, grounded after intro=%d/12, empty slots=%d\n", min_d, grounded, empty);
    CHECK(min_d > 340.0f, "grid karts overlap (min spacing %.1f)\n", min_d);
    CHECK(empty, "GP must start with empty item slots\n");
    CHECK(grounded == 12, "karts not settled on road after intro (%d/12)\n", grounded);

    mkw_race12_init(b, c, g_params, &g_table, cfg_of(2, 12, 77));
    MkwPadIn pads[12];
    for (int f = 0; f < 900; f++) {
        ai_pads(a, c, pads);
        for (int p = 0; p < 12; p++)
            if (((f + p * 11) % 70) < 15) pads[p].button |= MKW_R12_BTN_ITEM;
        mkw_race12_step(a, c, pads);
        mkw_race12_step(b, c, pads);
    }
    int same = memcmp(a, b, sizeof(MkwRace12)) == 0;
    printf("  determinism after 900 frames: %s\n", same ? "identical" : "DIVERGED");
    CHECK(same, "same seed + pads must give identical state\n");
    free(a);
    free(b);
}

/* ------------------------------------------------------------------ */
/* Unit 1: weight-weighted bump                                        */
/* ------------------------------------------------------------------ */
static void test_bump(const MkwCourse *c) {
    printf("[1 bump] Flame Runner (Funky) vs Quacker (Baby Daisy)\n");
    MkwRace12 *r = (MkwRace12 *)malloc(sizeof(MkwRace12));
    mkw_race12_init(r, c, g_params, &g_table, cfg_of(1, 2, 1));
    run_countdown(r, c);
    teleport_rel(r, 1, 0, 0.0f, 200.0f); /* overlap side by side */
    MkwVec3 p0 = r->karts[0].dyn.pos, p1 = r->karts[1].dyn.pos;
    MkwPadIn pads[12];
    zero_pads(pads);
    for (int f = 0; f < 20; f++) mkw_race12_step(r, c, pads);
    float d0 = sqrtf(powf(r->karts[0].dyn.pos.x - p0.x, 2) + powf(r->karts[0].dyn.pos.z - p0.z, 2));
    float d1 = sqrtf(powf(r->karts[1].dyn.pos.x - p1.x, 2) + powf(r->karts[1].dyn.pos.z - p1.z, 2));
    printf("  weights FR=%.3f Q=%.3f, 20f lateral shove: FR=%.1f u, Quacker=%.1f u (ratio %.2fx), bumps=%u\n",
           r->karts[0].param.stats.weight, r->karts[1].param.stats.weight, d0, d1, d1 / (d0 > 1e-3f ? d0 : 1e-3f),
           r->mp[0].stat_bumps);
    CHECK(r->mp[0].stat_bumps >= 1, "no bump registered\n");
    CHECK(d1 > 1.5f * d0 && d1 > 30.0f, "Quacker must be shoved harder (FR %.1f, Q %.1f)\n", d0, d1);
    CHECK(race_finite(r), "NaN after bump\n");
    free(r);
}

/* ------------------------------------------------------------------ */
/* Unit 2: slipstream                                                  */
/* ------------------------------------------------------------------ */
static void test_slipstream(const MkwCourse *c) {
    printf("[2 slipstream] same combo, follower 900 u behind leader\n");
    MkwParam saved = g_params[1];
    g_params[1] = g_params[0];
    MkwRace12 *r = (MkwRace12 *)malloc(sizeof(MkwRace12));
    mkw_race12_init(r, c, g_params, &g_table, cfg_of(1, 2, 2));
    g_params[1] = saved;
    run_countdown(r, c);
    teleport_rel(r, 1, 0, 900.0f, 0.0f);
    MkwPadIn pads[12];
    int boost_frame = -1;
    float max_follow = 0, max_lead = 0, max_charge = 0;
    for (int f = 0; f < 400; f++) {
        ai_pads(r, c, pads);
        pads[1].stick_x = pads[0].stick_x; /* leader mirrors steering to stay in line */
        mkw_race12_step(r, c, pads);
        if (r->mp[0].slipstream_charge > max_charge) max_charge = r->mp[0].slipstream_charge;
        if (boost_frame < 0 && r->mp[0].slipstream_boost > 0) boost_frame = f;
        if (r->mp[0].slipstream_boost > 0) {
            if (r->karts[0].move.speed > max_follow) max_follow = r->karts[0].move.speed;
            if (r->karts[1].move.speed > max_lead) max_lead = r->karts[1].move.speed;
        }
    }
    printf("  stat_slipstreams=%u (leader %u), first boost at f=%d, max charge=%.0f, follower speed in boost=%.1f vs leader %.1f (base %.1f)\n",
           r->mp[0].stat_slipstreams, r->mp[1].stat_slipstreams, boost_frame, max_charge, max_follow, max_lead,
           r->karts[0].move.base_speed);
    CHECK(r->mp[0].stat_slipstreams >= 1, "follower never triggered slipstream\n");
    CHECK(max_follow > r->karts[0].move.base_speed + 5.0f, "slipstream boost did not raise speed\n");
    CHECK(race_finite(r), "NaN in slipstream\n");
    free(r);
}

/* ------------------------------------------------------------------ */
/* Unit 3: item box pickup, respawn, roulette, rank distribution       */
/* ------------------------------------------------------------------ */
static void test_boxes_and_distribution(const MkwCourse *c) {
    printf("[3 boxes] pickup/respawn/roulette + ItemSlot.bin rank distribution (table %s)\n",
           g_table.loaded ? "from disc" : "FALLBACK");
    MkwRace12 *r = (MkwRace12 *)malloc(sizeof(MkwRace12));
    mkw_race12_init(r, c, g_params, &g_table, cfg_of(2, 2, 3));
    run_countdown(r, c);
    MkwKart *k = &r->karts[0];
    k->dyn.pos = c->item_boxes[0].pos;
    k->phys.pos = k->dyn.pos;
    mkw_collide_set_hitbox_last_pos(k);
    MkwPadIn pads[12];
    zero_pads(pads);
    mkw_race12_step(r, c, pads);
    uint16_t resp0 = r->box_respawn[0], roul0 = r->mp[0].roulette_timer;
    uint32_t boxes0 = r->mp[0].stat_boxes;
    int revealed_at = -1, respawned_at = -1;
    for (int f = 1; f < 400; f++) {
        mkw_race12_step(r, c, pads);
        if (revealed_at < 0 && r->mp[0].held_item != MKW_GP_ITEM_NONE) revealed_at = f;
        if (respawned_at < 0 && r->box_respawn[0] == 0) respawned_at = f;
        if (respawned_at >= 0 && revealed_at >= 0) break;
    }
    printf("  pickup: respawn=%u roulette=%u boxes=%u -> item %s x%d revealed after %d f, box respawned after %d f\n",
           resp0, roul0, boxes0, r->mp[0].held_item < MKW_GP_NUM_ITEMS ? ITEM_NAMES[r->mp[0].held_item] : "none",
           r->mp[0].held_count, revealed_at, respawned_at);
    CHECK(boxes0 == 1 && resp0 == 180 && roul0 == 180, "box pickup state wrong\n");
    CHECK(revealed_at == 180, "roulette must reveal 180 frames after pickup (got %d)\n", revealed_at);
    CHECK(respawned_at == 180, "box must respawn 180 frames after pickup (got %d)\n", respawned_at);
    CHECK(r->karts[0].race.item_id == r->mp[0].held_item, "item_id not synced to kart\n");

    /* Rank distribution, global cooldowns cleared. */
    MkwRace12 *d = (MkwRace12 *)malloc(sizeof(MkwRace12));
    mkw_race12_init(d, c, g_params, &g_table, cfg_of(2, 12, 33));
    d->shock_cooldown = 0;
    d->blue_cooldown = 0;
    const int N = 200000;
    static int hist[12][MKW_GP_NUM_ITEMS];
    memset(hist, 0, sizeof(hist));
    for (int rank = 1; rank <= 12; rank++)
        for (int i = 0; i < N; i++) hist[rank - 1][mkw_race12_roll_item(d, (uint32_t)rank)]++;
    for (int rank = 1; rank <= 12; rank += (rank == 1 ? 4 : (rank == 5 ? 3 : 4))) {
        printf("  rank %2d:", rank);
        for (int it = 0; it < MKW_GP_NUM_ITEMS; it++)
            if (hist[rank - 1][it]) printf(" %s=%.1f%%", ITEM_NAMES[it], 100.0 * hist[rank - 1][it] / N);
        printf("\n");
    }
    int h1 = hist[0][MKW_GP_ITEM_LIGHTNING] + hist[0][MKW_GP_ITEM_BULLET_BILL];
    int power12 = hist[11][MKW_GP_ITEM_STAR] + hist[11][MKW_GP_ITEM_BULLET_BILL] + hist[11][MKW_GP_ITEM_LIGHTNING] +
                  hist[11][MKW_GP_ITEM_GOLDEN_SHROOM] + hist[11][MKW_GP_ITEM_MEGA_SHROOM] +
                  hist[11][MKW_GP_ITEM_BLUE_SHELL];
    int defensive12 = hist[11][MKW_GP_ITEM_BANANA] + hist[11][MKW_GP_ITEM_GREEN_SHELL] + hist[11][MKW_GP_ITEM_FIB];
    printf("  1st lightning+bullet=%d/%d, 12th power items=%.1f%%, 12th banana/green/fib=%d\n", h1, N,
           100.0 * power12 / N, defensive12);
    CHECK(h1 == 0, "1st place must never pull Lightning/Bullet\n");
    CHECK(power12 > N / 2, "12th must mostly pull power items\n");
    CHECK(defensive12 == 0, "12th must not pull banana/green/FIB\n");

    /* Cooldown: with shock/blue cooldown active they must never roll. */
    d->shock_cooldown = 100;
    d->blue_cooldown = 100;
    int cd = 0;
    for (int i = 0; i < 100000; i++) {
        int32_t it = mkw_race12_roll_item(d, 10);
        cd += (it == MKW_GP_ITEM_LIGHTNING || it == MKW_GP_ITEM_BLUE_SHELL);
    }
    CHECK(cd == 0, "lightning/blue rolled during global cooldown (%d)\n", cd);
    printf("  rolls of shock/blue during global cooldown: %d\n", cd);
    free(d);
    free(r);
}

/* ------------------------------------------------------------------ */
/* Unit 4: red shell homing hit vs defensive trail block               */
/* ------------------------------------------------------------------ */
static void red_scenario(const MkwCourse *c, int defend, uint32_t *hits, uint32_t *blocks, int *max_stun,
                         int *hit_frame) {
    MkwRace12 *r = (MkwRace12 *)malloc(sizeof(MkwRace12));
    mkw_race12_init(r, c, g_params, &g_table, cfg_of(2, 2, 4));
    run_countdown(r, c);
    teleport_rel(r, 1, 0, 1500.0f, 0.0f);
    MkwPadIn pads[12];
    /* Get both moving and ranked (kart 1 ahead => rank 1). */
    for (int f = 0; f < 10; f++) {
        ai_pads(r, c, pads);
        mkw_race12_step(r, c, pads);
    }
    r->mp[0].held_item = MKW_GP_ITEM_RED_SHELL;
    r->mp[0].held_count = 1;
    if (defend) {
        r->mp[1].held_item = MKW_GP_ITEM_BANANA;
        r->mp[1].held_count = 1;
    }
    *max_stun = 0;
    *hit_frame = -1;
    for (int f = 0; f < 240; f++) {
        ai_pads(r, c, pads);
        if (f == 0) pads[0].button |= MKW_R12_BTN_ITEM; /* tap L: trail one frame, release fires */
        if (defend) pads[1].button |= MKW_R12_BTN_ITEM; /* hold L: trail banana */
        mkw_race12_step(r, c, pads);
        if (r->mp[1].stun_timer > *max_stun) *max_stun = r->mp[1].stun_timer;
        if (*hit_frame < 0 && (r->mp[1].stat_hits_taken || r->mp[1].stat_blocks)) *hit_frame = f;
    }
    *hits = r->mp[1].stat_hits_taken;
    *blocks = r->mp[1].stat_blocks;
    CHECK(r->mp[0].rank == 2 || *hit_frame >= 0, "thrower should be rank 2 at throw\n");
    free(r);
}

static void test_red_and_block(const MkwCourse *c) {
    printf("[4 red] forward red from 2nd onto 1st (1500 u ahead); then 1st trails a banana\n");
    uint32_t hits, blocks;
    int stun, hf;
    red_scenario(c, 0, &hits, &blocks, &stun, &hf);
    printf("  undefended: hits_taken=%u blocks=%u max_stun=%d hit at +%d f\n", hits, blocks, stun, hf);
    CHECK(hits == 1 && stun > 0, "red shell must home onto 1st and hit\n");
    red_scenario(c, 1, &hits, &blocks, &stun, &hf);
    printf("  trailing banana: hits_taken=%u blocks=%u max_stun=%d blocked at +%d f\n", hits, blocks, stun, hf);
    CHECK(blocks >= 1 && hits == 0 && stun == 0, "trailed item must block with zero stun\n");
}

/* ------------------------------------------------------------------ */
/* Unit 5: blue shell retargets when 1st changes                       */
/* ------------------------------------------------------------------ */
static void test_blue(const MkwCourse *c) {
    printf("[5 blue] blue shell targets current 1st; leader brakes and hands the lead over\n");
    MkwParam same[3] = {g_params[2], g_params[2], g_params[2]};
    MkwRace12 *r = (MkwRace12 *)malloc(sizeof(MkwRace12));
    mkw_race12_init(r, c, same, &g_table, cfg_of(2, 3, 5));
    run_countdown(r, c);
    MkwPadIn pads[12];
    /* Identical combos up to speed side by side, then stage P1 (1st) 40 u ahead
     * of P2 and move the thrower P0 back 4500 u along road it already drove. */
    teleport_rel(r, 1, 0, 0.0f, -400.0f);
    teleport_rel(r, 2, 0, 0.0f, 400.0f);
    for (int f = 0; f < 150; f++) {
        ai_pads(r, c, pads);
        pads[1].stick_x = pads[2].stick_x = pads[0].stick_x;
        mkw_race12_step(r, c, pads);
    }
    teleport_rel(r, 1, 0, 600.0f, -350.0f);
    teleport_rel(r, 2, 0, 560.0f, 350.0f);
    teleport_rel(r, 0, 0, -4500.0f, 0.0f);
    for (int f = 0; f < 3; f++) {
        ai_pads(r, c, pads);
        mkw_race12_step(r, c, pads);
    }
    printf("  ranks before throw: P0=%u P1=%u P2=%u (speeds %.0f %.0f %.0f)\n", r->mp[0].rank, r->mp[1].rank,
           r->mp[2].rank, r->karts[0].move.speed, r->karts[1].move.speed, r->karts[2].move.speed);
    r->mp[0].held_item = MKW_GP_ITEM_BLUE_SHELL;
    r->mp[0].held_count = 1;
    int first_target = -1, switched_at = -1, hit_frame = -1, blue_slot = -1, lead_change = -1;
    for (int f = 0; f < 600; f++) {
        ai_pads(r, c, pads);
        if (f == 0) pads[0].button |= MKW_R12_BTN_ITEM;
        pads[1].button = 0x0200u; /* leader brakes hard to hand over the lead */
        mkw_race12_step(r, c, pads);
        if (lead_change < 0 && r->mp[2].rank == 1) lead_change = f;
        if (blue_slot < 0)
            for (int i = 0; i < MKW_MAX_WORLD_ITEMS; i++)
                if (r->items[i].active && r->items[i].type == MKW_GP_ITEM_BLUE_SHELL) blue_slot = i;
        if (blue_slot >= 0 && r->items[blue_slot].active) {
            int t = r->items[blue_slot].target;
            if (first_target < 0) first_target = t;
            if (switched_at < 0 && t != first_target) switched_at = f;
        }
        if (hit_frame < 0 && (r->mp[1].stat_hits_taken || r->mp[2].stat_hits_taken)) hit_frame = f;
    }
    printf("  lead change P1->P2 at f=%d; first target=P%d, switched to P%d at f=%d, hits: P1=%u P2=%u (first hit f=%d), blue_cooldown=%u\n",
           lead_change, first_target, blue_slot >= 0 ? r->items[blue_slot].target : -1, switched_at, r->mp[1].stat_hits_taken,
           r->mp[2].stat_hits_taken, hit_frame, r->blue_cooldown);
    CHECK(first_target == 1, "blue must first target the leader P1\n");
    CHECK(switched_at >= 0, "blue must retarget when P1 drops to 2nd\n");
    CHECK(r->mp[2].stat_hits_taken >= 1, "new leader P2 must be hit\n");
    CHECK(race_finite(r), "NaN in blue test\n");
    free(r);
}

/* ------------------------------------------------------------------ */
/* Unit 6: lightning hit + star/bullet dodge                           */
/* ------------------------------------------------------------------ */
static void test_shock(const MkwCourse *c) {
    printf("[6 shock] P0 fires lightning; P1 star, P2 bullet, P3 normal (holding a banana)\n");
    MkwRace12 *r = (MkwRace12 *)malloc(sizeof(MkwRace12));
    mkw_race12_init(r, c, g_params, &g_table, cfg_of(2, 4, 6));
    run_countdown(r, c);
    MkwPadIn pads[12];
    for (int f = 0; f < 30; f++) {
        ai_pads(r, c, pads);
        mkw_race12_step(r, c, pads);
    }
    r->mp[1].held_item = MKW_GP_ITEM_STAR;
    r->mp[1].held_count = 1;
    r->mp[2].held_item = MKW_GP_ITEM_BULLET_BILL;
    r->mp[2].held_count = 1;
    r->mp[3].held_item = MKW_GP_ITEM_BANANA;
    r->mp[3].held_count = 1;
    ai_pads(r, c, pads);
    pads[1].button |= MKW_R12_BTN_ITEM;
    pads[2].button |= MKW_R12_BTN_ITEM;
    mkw_race12_step(r, c, pads);
    printf("  P1 star_timer=%u, P2 bullet_timer=%u\n", r->mp[1].star_timer, r->mp[2].bullet_timer);
    r->mp[0].held_item = MKW_GP_ITEM_LIGHTNING;
    r->mp[0].held_count = 1;
    ai_pads(r, c, pads);
    pads[0].button |= MKW_R12_BTN_ITEM;
    mkw_race12_step(r, c, pads);
    printf("  P1 dodges=%u stun=%u | P2 dodges=%u stun=%u | P3 stun=%u shrink=%u item=%d | shock_cooldown=%u\n",
           r->mp[1].stat_shock_dodges, r->mp[1].stun_timer, r->mp[2].stat_shock_dodges, r->mp[2].stun_timer,
           r->mp[3].stun_timer, r->mp[3].shrink_timer, r->mp[3].held_item, r->shock_cooldown);
    CHECK(r->mp[1].stat_shock_dodges == 1 && r->mp[1].stun_timer == 0, "star must dodge shock\n");
    CHECK(r->mp[2].stat_shock_dodges == 1 && r->mp[2].stun_timer == 0, "bullet must dodge shock\n");
    CHECK(r->mp[3].stun_timer > 0 && r->mp[3].shrink_timer >= 300, "normal kart must spin + shrink\n");
    CHECK(r->mp[3].held_item == MKW_GP_ITEM_NONE, "shock must drop held item\n");
    CHECK(r->mp[0].stun_timer == 0 && r->mp[0].shrink_timer == 0, "user must be unaffected\n");
    /* Shrunk speed cap. */
    float sum_s = 0, sum_n = 0;
    for (int f = 0; f < 200; f++) {
        ai_pads(r, c, pads);
        mkw_race12_step(r, c, pads);
        if (f >= 120) {
            sum_s += r->karts[3].move.speed / r->karts[3].move.soft_speed_limit;
            sum_n += r->karts[0].move.speed / r->karts[0].move.soft_speed_limit;
        }
    }
    printf("  shrunk speed/limit=%.3f vs normal %.3f\n", sum_s / 80, sum_n / 80);
    CHECK(sum_s / 80 <= 0.781f, "shrunk kart must be capped at 0.78x\n");
    CHECK(race_finite(r), "NaN in shock test\n");
    free(r);
}

/* ------------------------------------------------------------------ */
/* Unit 7: bullet bill autopilot                                       */
/* ------------------------------------------------------------------ */
static void test_bullet(const MkwCourse *c) {
    printf("[7 bullet] bullet autopilot vs identical AI kart over 300 frames\n");
    MkwParam saved = g_params[1];
    g_params[1] = g_params[0];
    MkwRace12 *r = (MkwRace12 *)malloc(sizeof(MkwRace12));
    mkw_race12_init(r, c, g_params, &g_table, cfg_of(2, 2, 7));
    g_params[1] = saved;
    run_countdown(r, c);
    teleport_rel(r, 1, 0, 0.0f, 600.0f);
    MkwPadIn pads[12];
    for (int f = 0; f < 60; f++) {
        ai_pads(r, c, pads);
        mkw_race12_step(r, c, pads);
    }
    float rc0 = r->karts[0].race.race_completion, rc1 = r->karts[1].race.race_completion;
    uint16_t ck0 = r->karts[0].race.checkpoint_id;
    r->mp[0].held_item = MKW_GP_ITEM_BULLET_BILL;
    r->mp[0].held_count = 1;
    r->mp[0].rank = 12; /* longest bullet */
    MkwVec3 p_prev = r->karts[0].dyn.pos;
    double step_sum = 0;
    int bullet_frames = 0, respawns = 0;
    uint32_t ck_changes = 0;
    uint16_t last_ck = ck0;
    for (int f = 0; f < 300; f++) {
        ai_pads(r, c, pads);
        if (f == 0) pads[0].button |= MKW_R12_BTN_ITEM;
        mkw_race12_step(r, c, pads);
        if (r->mp[0].bullet_timer > 0) {
            MkwVec3 p = r->karts[0].dyn.pos;
            step_sum += sqrt((p.x - p_prev.x) * (p.x - p_prev.x) + (p.z - p_prev.z) * (p.z - p_prev.z));
            bullet_frames++;
        }
        if (mkw_bit_on(&r->karts[0].st, MK_ST_IN_RESPAWN)) respawns++;
        if (r->karts[0].race.checkpoint_id != last_ck) {
            ck_changes++;
            last_ck = r->karts[0].race.checkpoint_id;
        }
        p_prev = r->karts[0].dyn.pos;
    }
    float g0 = r->karts[0].race.race_completion - rc0, g1 = r->karts[1].race.race_completion - rc1;
    printf("  bullet frames=%d avg horiz step=%.1f u/f, ckpt changes=%u, completion gain bullet=%.3f vs AI=%.3f (%.2fx), respawn frames=%d\n",
           bullet_frames, bullet_frames ? step_sum / bullet_frames : 0.0, ck_changes, g0, g1, g0 / (g1 > 1e-6f ? g1 : 1e-6f),
           respawns);
    CHECK(bullet_frames > 200, "bullet should last > 200 frames\n");
    CHECK(bullet_frames && step_sum / bullet_frames > 130.0, "bullet must move ~145 u/f\n");
    CHECK(g0 > 1.3f * g1, "bullet must out-progress normal driving\n");
    CHECK(ck_changes >= 5, "bullet must advance checkpoints\n");
    CHECK(race_finite(r), "NaN in bullet test\n");
    free(r);
}

/* ------------------------------------------------------------------ */
/* Benchmark                                                           */
/* ------------------------------------------------------------------ */
static double bench_one(const MkwCourse *c, uint8_t tier, int frames, uint32_t seed) {
    MkwRace12 *r = (MkwRace12 *)malloc(sizeof(MkwRace12));
    mkw_race12_init(r, c, g_params, &g_table, cfg_of(tier, 12, seed));
    MkwPadIn pads[12];
    double t0 = now_s();
    for (int f = 0; f < frames; f++) {
        ai_pads(r, c, pads);
        for (int p = 0; p < 12; p++)
            if (((f + p * 7) % 90) < 20) pads[p].button |= MKW_R12_BTN_ITEM;
        mkw_race12_step(r, c, pads);
    }
    double dt = now_s() - t0;
    free(r);
    return dt;
}

static void bench(const MkwCourse *c, int frames, int threads) {
    printf("[8 bench] luigi circuit, 12 karts, AI pads, %d frames per race\n", frames);
    for (uint8_t tier = 1; tier <= 2; tier++) {
        bench_one(c, tier, 200, 1); /* warm */
        double dt = bench_one(c, tier, frames, 1);
        printf("  tier %u single-core: %.0f race-frames/s = %.0f agent-steps/s\n", tier, frames / dt,
               12.0 * frames / dt);
    }
#ifdef _OPENMP
    for (uint8_t tier = 1; tier <= 2; tier++) {
        double t0 = now_s();
#pragma omp parallel for num_threads(threads) schedule(static, 1)
        for (int i = 0; i < threads; i++) bench_one(c, tier, frames, 100u + (uint32_t)i);
        double dt = now_s() - t0;
        printf("  tier %u %d-thread OpenMP (%d races): %.0f agent-steps/s\n", tier, threads, threads,
               12.0 * frames * threads / dt);
    }
#else
    (void)threads;
    printf("  (built without OpenMP)\n");
#endif
}

int main(int argc, char **argv) {
    int threads = 44, bench_frames = 3000;
    const char *env = getenv("MKW_DISC_DIR");
    if (env) g_disc = env;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--disc") && i + 1 < argc) g_disc = argv[++i];
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bench-frames") && i + 1 < argc) bench_frames = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--steer-sign") && i + 1 < argc) g_steer_sign = (float)atof(argv[++i]);
    }
    printf("sizeof(MkwKart)=%zu sizeof(MkwRace12)=%zu sizeof(MkwCourse)=%zu\n", sizeof(MkwKart),
           sizeof(MkwRace12), sizeof(MkwCourse));
    for (int p = 0; p < 12; p++) {
        if (mkw_load_param(&g_params[p], g_disc, ROSTER[p][0], ROSTER[p][1], 0) != 0) {
            printf("cannot load param %u/%u\n", ROSTER[p][0], ROSTER[p][1]);
            return 2;
        }
    }
    if (mkw_load_item_slot(&g_table, g_disc) != 0) printf("WARNING: ItemSlot.bin not loaded, fallback table\n");
    CHECK(g_table.loaded == 1, "ItemSlot.bin must load from the disc\n");

    double t0 = now_s();
    MkwCourse *lc = load_course("beginner_course");
    test_grid_and_determinism(lc);
    test_bump(lc);
    test_slipstream(lc);
    test_boxes_and_distribution(lc);
    test_red_and_block(lc);
    test_blue(lc);
    test_shock(lc);
    test_bullet(lc);
    test_all_courses();
    printf("[tests] wall time %.2f s\n", now_s() - t0);
    bench(lc, bench_frames, threads);
    free_course(lc);
    printf("%s: %d failure(s)\n", g_fail ? "TEST_RACE12 FAIL" : "TEST_RACE12 PASS", g_fail);
    return g_fail ? 1 : 0;
}

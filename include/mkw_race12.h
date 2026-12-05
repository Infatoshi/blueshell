/* mkw_race12.h -- 12-player Grand Prix layer on top of the single-kart sim.
 *
 * Tier 1: 12-kart GP grid, kart-vs-kart contact, slipstream drafting, live ranking.
 * Tier 2: Tier 1 + GP item boxes, rank-weighted roulette, trailing, projectiles
 *         and global items.
 *
 * The single-kart Time Trial step (mkw_step_kart) is reused unchanged: every
 * multiplayer effect is applied around it through MkwKartMP side state, so the
 * MkwKart layout and TT physics stay bit-exact.
 *
 * All stepping code is MK_HD, flat, pointer-free and allocation-free so an
 * MkwRace12 can live in a CUDA buffer as well as on the host.
 */
#ifndef MKW_RACE12_H
#define MKW_RACE12_H

#include "mkw_types.h"

#define MKW_NUM_PLAYERS     12
#define MKW_MAX_WORLD_ITEMS 96
#define MKW_GP_NUM_ITEMS    19
#define MKW_R12_INTRO_FRAMES 172u /* zero-input frames to settle suspension (stage INTRO) */

/* Item IDs match the MKWii in-RAM item slot encoding. */
enum {
    MKW_GP_ITEM_GREEN_SHELL    = 0,
    MKW_GP_ITEM_RED_SHELL      = 1,
    MKW_GP_ITEM_BANANA         = 2,
    MKW_GP_ITEM_FIB            = 3,
    MKW_GP_ITEM_MUSHROOM       = 4,
    MKW_GP_ITEM_TRIPLE_SHROOM  = 5,
    MKW_GP_ITEM_BOBOMB         = 6,
    MKW_GP_ITEM_BLUE_SHELL     = 7,
    MKW_GP_ITEM_LIGHTNING      = 8,
    MKW_GP_ITEM_STAR           = 9,
    MKW_GP_ITEM_GOLDEN_SHROOM  = 10,
    MKW_GP_ITEM_MEGA_SHROOM    = 11,
    MKW_GP_ITEM_BLOOPER        = 12,
    MKW_GP_ITEM_POW            = 13,
    MKW_GP_ITEM_THUNDERCLOUD   = 14,
    MKW_GP_ITEM_BULLET_BILL    = 15,
    MKW_GP_ITEM_TRIPLE_GREEN   = 16,
    MKW_GP_ITEM_TRIPLE_RED     = 17,
    MKW_GP_ITEM_TRIPLE_BANANA  = 18,
    MKW_GP_ITEM_NONE           = 20
};

/* Raw GCN pad bit for L (the sim maps it to the internal item bit 0x0004). */
#define MKW_R12_BTN_ITEM 0x0040u

/* Item roulette weights: w[item][position-1]. Loaded from the user's own disc
 * (Race/Common.szs:ItemSlot.bin) by mkw_load_item_slot(); never bundled. */
typedef struct {
    uint8_t  w[MKW_GP_NUM_ITEMS][MKW_NUM_PLAYERS];
    uint8_t  loaded;   /* 1 = from ItemSlot.bin, 0 = cleanroom fallback table */
    uint8_t  _pad[3];
} MkwItemSlotTable;

typedef struct {
    uint8_t  tier;        /* 1 = contact + slipstream + ranking, 2 = + full GP items */
    uint8_t  num_players; /* 2..12 */
    uint8_t  target_lap;  /* finish when current_lap >= target_lap (4 = 3 laps) */
    uint8_t  _pad;
    uint32_t seed;
} MkwRace12Config;

typedef struct {
    uint16_t bump_cooldown;
    uint16_t slipstream_charge;
    uint16_t slipstream_boost;
    uint16_t stun_timer;
    uint16_t invuln_timer;
    uint16_t star_timer;
    uint16_t mega_timer;
    uint16_t bullet_timer;
    uint16_t golden_timer;
    uint16_t shrink_timer;
    uint16_t blooper_timer;
    uint16_t pow_warn_timer;
    uint16_t roulette_timer;
    uint16_t knock_timer;     /* lateral ext_vel damping window after a bump */
    int32_t  held_item;
    int32_t  held_count;
    int32_t  pending_item;    /* item revealed when the roulette stops */
    uint8_t  is_trailing;
    uint8_t  prev_item_btn;
    uint8_t  rank;
    uint8_t  finished;
    uint8_t  triple_out;      /* triple shells/bananas orbiting (activated) */
    uint8_t  stun_kind;       /* 0 none, 1 spin, 2 tumble, 3 squish */
    uint16_t bullet_ckpt;     /* bullet bill autopilot target checkpoint */
    int32_t  finish_frame;
    float    incoming_threat_dist;
    uint16_t stat_bumps, stat_slipstreams, stat_boxes, stat_items_used;
    uint16_t stat_hits_landed, stat_hits_taken, stat_blocks, stat_shock_dodges;
} MkwKartMP;

typedef struct {
    uint8_t  active, type, owner, target;
    uint16_t timer, bounces;
    MkwVec3  pos, vel;
    uint16_t cur_ckpt, _pad;
} MkwWorldItem;

typedef struct {
    MkwKart          karts[MKW_NUM_PLAYERS];
    MkwKartMP        mp[MKW_NUM_PLAYERS];
    MkwWorldItem     items[MKW_MAX_WORLD_ITEMS];
    uint16_t         box_respawn[MKW_MAX_ITEM_BOXES];
    uint16_t         shock_cooldown;
    uint16_t         blue_cooldown;
    uint32_t         race_frame;
    uint64_t         rng;
    MkwRace12Config  cfg;
    MkwItemSlotTable item_table;
} MkwRace12;

/* C linkage for C++ hosts; CUDA unity builds (namespace mkw_dev) keep C++
 * linkage so device copies never collide with the host race12.o symbols. */
#if defined(__cplusplus) && !defined(__CUDACC__)
extern "C" {
#endif

/* Host-only: load the GP item table (ItemSlot.bin table 0, 12-player GP) from
 * DISC/Race/Common.szs. Returns 0 on success; on failure fills the cleanroom
 * fallback table and returns -1. */
int mkw_load_item_slot(MkwItemSlotTable *t, const char *disc_root);
MK_HD void mkw_item_slot_fallback(MkwItemSlotTable *t);

MkwRace12Config mkw_race12_default_config(void);

/* params[p] for p < cfg.num_players. item_table may be NULL (fallback table). */
MK_HD void mkw_race12_init(MkwRace12 *r, const MkwCourse *c, const MkwParam *params,
                           const MkwItemSlotTable *item_table, MkwRace12Config cfg);
MK_HD void mkw_race12_step(MkwRace12 *r, const MkwCourse *c, const MkwPadIn *pads);

/* Grid position for placement 0..n-1 (MKWii findKartStartPoint, n players). */
MK_HD MkwVec3 mkw_race12_grid_pos(const MkwCourse *c, uint32_t placement, uint32_t n);

/* Real mushroom boost (same effect as the TT item director's activation). */
MK_HD void mkw_activate_mushroom(MkwKart *k);

/* Roll one item for a kart in `rank` (1..n) under the current global rules. */
MK_HD int32_t mkw_race12_roll_item(MkwRace12 *r, uint32_t rank);

/* Exposed for unit tests. */
MK_HD void mkw_race12_update_ranks(MkwRace12 *r);
MK_HD int  mkw_race12_spawn_item(MkwRace12 *r, uint32_t owner, int32_t type, int backward,
                                 float stick_y);
MK_HD void mkw_race12_use_item(MkwRace12 *r, const MkwCourse *c, uint32_t p, float stick_y);

#if defined(__cplusplus) && !defined(__CUDACC__)
}
#endif

#endif /* MKW_RACE12_H */

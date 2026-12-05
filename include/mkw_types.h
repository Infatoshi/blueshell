#ifndef MKW_TYPES_H
#define MKW_TYPES_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

#ifdef __CUDACC__
#define MK_HD __host__ __device__
#else
#define MK_HD
#endif

typedef struct { float x, y, z; } MkwVec3;
typedef struct { float x, y, z, w; } MkwQuat;
typedef struct { float m[3][4]; } MkwMat34;

typedef struct {
    uint16_t button;
    int8_t   stick_x;
    int8_t   stick_y;
    uint8_t  _pad; /* 0 = GCN raw [-128..127], 1 = RKG quantized [0..14] */
} MkwPadIn;

/* Exact 48-field indices matching recomp/port/runtime/mkw_obs_fields.def */
enum {
    MKW_F_RACE_TIMER = 0,
    MKW_F_STAGE,
    MKW_F_PLAYER_FRAME,
    MKW_F_CHECKPOINT_WORD,
    MKW_F_LAP_WORD,
    MKW_F_RACE_COMPLETION,
    MKW_F_RACE_COMPLETION_MAX,
    MKW_F_LAP_COMPLETION,
    MKW_F_POSITION_WORD,
    MKW_F_KCP_WORD,
    MKW_F_RMP_FLAGS,
    MKW_F_INPUT_WORD,
    MKW_F_STICK_X,
    MKW_F_STICK_Y,
    MKW_F_POS_X,
    MKW_F_POS_Y,
    MKW_F_POS_Z,
    MKW_F_VEL_X,
    MKW_F_VEL_Y,
    MKW_F_VEL_Z,
    MKW_F_ROT_X,
    MKW_F_ROT_Y,
    MKW_F_ROT_Z,
    MKW_F_ROT_W,
    MKW_F_SPEED,
    MKW_F_SOFT_SPEED_LIMIT,
    MKW_F_DIR_X,
    MKW_F_DIR_Y,
    MKW_F_DIR_Z,
    MKW_F_OUTSIDE_DRIFT_ANGLE,
    MKW_F_SPEED_RATIO_CAPPED,
    MKW_F_KCL_SPEED_FACTOR,
    MKW_F_HOP_STICK_X,
    MKW_F_HOP_FRAME,
    MKW_F_DRIFT_WORD,
    MKW_F_SMT_WORD,
    MKW_F_BOOST_MT_WORD,
    MKW_F_BOOST_MUSHROOM_WORD,
    MKW_F_BOOST_TRICK_WORD,
    MKW_F_BOOST_TYPES_WORD,
    MKW_F_STATE0,
    MKW_F_STATE1,
    MKW_F_STATE2,
    MKW_F_STATE3,
    MKW_F_AIRTIME,
    MKW_F_START_BOOST_CHARGE,
    MKW_F_ITEM_ID,
    MKW_F_ITEM_COUNT,
    MKW_NF = 48
};

/* Binary oracle tape format (.mkbin) */
#define MKW_TAPE_MAGIC   0x4D4B5431u
#define MKW_TAPE_VERSION 1u

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t course_id;
    uint32_t driver_id;
    uint32_t vehicle_id;
    uint32_t drift_type; /* 0 = manual, 1 = automatic */
    uint32_t num_frames;
    uint32_t tier;
    char     name[64];
} MkwTapeHeader;

typedef struct __attribute__((packed)) {
    uint16_t button;
    int8_t   stick_x;
    int8_t   stick_y;
    uint32_t w[MKW_NF];
} MkwTapeFrame;

/* KartState eStatus bit indices (Kinoko Status.hh) */
enum {
    MK_ST_ACCELERATE = 0,
    MK_ST_BRAKE = 1,
    MK_ST_DRIFT_INPUT = 2,
    MK_ST_DRIFT_MANUAL = 3,
    MK_ST_BEFORE_RESPAWN = 4,
    MK_ST_WALL3_COLLISION = 5,
    MK_ST_WALL_COLLISION = 6,
    MK_ST_HOP_START = 7,
    MK_ST_ACCELERATE_START = 8,
    MK_ST_GROUND_START = 9,
    MK_ST_VEHICLE_BODY_FLOOR_COL = 10,
    MK_ST_ANY_WHEEL_COL = 11,
    MK_ST_ALL_WHEELS_COL = 12,
    MK_ST_STICK_LEFT = 13,
    MK_ST_WALL_COL_START = 14,
    MK_ST_AIRTIME_OVER_20 = 15,
    MK_ST_STICKY_ROAD = 16,
    MK_ST_TOUCHING_GROUND = 18,
    MK_ST_HOP = 19,
    MK_ST_BOOST = 20,
    MK_ST_DISABLE_ACCEL = 22,
    MK_ST_AIR_START = 23,
    MK_ST_STICK_RIGHT = 24,
    MK_ST_LARGE_FLIP_HIT = 25,
    MK_ST_MUSHROOM_BOOST = 26,
    MK_ST_SLIPDRIFT_CHARGE = 27,
    MK_ST_DRIFT_AUTO = 28,
    MK_ST_WHEELIE = 29,
    MK_ST_JUMP_PAD = 30,
    MK_ST_RAMP_BOOST = 31,

    MK_ST_IN_ACTION = 32,
    MK_ST_TRIGGER_RESPAWN = 33,
    MK_ST_CANNON_START = 35,
    MK_ST_IN_CANNON = 36,
    MK_ST_TRICK_START = 37,
    MK_ST_IN_A_TRICK = 38,
    MK_ST_BOOST_OFFROAD_INVINC = 39,
    MK_ST_HALFPIPE_RAMP = 41,
    MK_ST_OVER_ZIPPER = 42,
    MK_ST_DISABLE_BACKWARDS_ACCEL = 48,
    MK_ST_RESPAWN_KILL_Y = 49,
    MK_ST_BURNOUT = 50,
    MK_ST_TRICK_ROT = 54,
    MK_ST_CHARGING_SSMT = 57,
    MK_ST_REJECT_ROAD = 59,
    MK_ST_REJECT_ROAD_TRIGGER = 60,
    MK_ST_TRICKABLE = 62,

    MK_ST_WHEELIE_ROT = 68,
    MK_ST_SKIP_WHEEL_CALC = 69,
    MK_ST_MOVING_WATER_STICKY_ROAD = 73,
    MK_ST_COLLIDING_OFFROAD = 76,
    MK_ST_IN_RESPAWN = 77,
    MK_ST_AFTER_RESPAWN = 78,
    MK_ST_MOVING_WATER_DECAY_SPEED = 85,

    MK_ST_SOFT_WALL_SUSP = 97,
    MK_ST_SOFT_WALL_PUSH = 99,
    MK_ST_SOFT_WALL_UNLOCK_ROT = 100,
    MK_ST_HWG = 101,
    MK_ST_AFTER_CANNON = 102,
    MK_ST_CHARGE_START_BOOST = 104,
    MK_ST_MOVING_WATER_VERTICAL = 105,
    MK_ST_AUTO_DRIFT = 133,
};

/* ---- Static course assets (read-only across all parallel karts) ---- */
typedef struct {
    float    len;
    uint16_t pos_idx;
    uint16_t fnrm_idx;
    uint16_t enrm1_idx;
    uint16_t enrm2_idx;
    uint16_t enrm3_idx;
    uint16_t attribute;
} MkwKclPrism;

typedef struct {
    MkwVec3  vtx;
    float    len;
    MkwVec3  fnrm;
    uint16_t attribute;
    uint16_t _pad;
    MkwVec3  enrm1;
    MkwVec3  enrm2;
    MkwVec3  enrm3;
} MkwKclPrismFast;

typedef struct {
    MkwVec3         *pos;
    MkwVec3         *nrm;
    MkwKclPrism     *prisms;
    uint8_t         *octree;
    uint32_t         num_pos, num_nrm, num_prisms, octree_size;
    float            prism_thickness;
    MkwVec3          min_pos;
    uint32_t         x_mask, y_mask, z_mask;
    uint32_t         coord_shift, y_shift, z_shift;
    float            sphere_radius;
    MkwKclPrismFast *prisms_fast;
    uint32_t         is_course_kcl;
    uint32_t         _pad_kcl;
} MkwKcl;

typedef struct {
    float lx, lz, rx, rz;
    float dir_x, dir_z;
    float len;
    int8_t respawn;
    int8_t type; /* 0 = lap gate, >0 = KCP, -1 = normal */
    uint8_t prev[6];
    uint8_t next[6];
    uint8_t n_prev, n_next;
} MkwCkpt;

typedef struct {
    MkwVec3 pos;
    MkwVec3 rot_deg;
    int16_t id;
    int16_t range;
} MkwJgpt;

typedef struct {
    MkwVec3  pos;
    MkwVec3  rot_deg;
    uint16_t id;
    int16_t  param_idx;
} MkwCnpt;

typedef enum {
    MKW_OBJ_COL_NONE     = 0,
    MKW_OBJ_COL_SPHERE   = 1,
    MKW_OBJ_COL_CYLINDER = 2,
    MKW_OBJ_COL_BOX      = 3,
    MKW_OBJ_COL_GROUND   = 4
} MkwObjColMode;

typedef struct {
    uint16_t id;
    uint16_t col_mode;      /* MkwObjColMode (from ObjFlow.bin) */
    int16_t  col_params[3]; /* sphere: r; cylinder: r, h; box: x, y, z */
    uint16_t kart_reaction; /* Kinoko Kart::Reaction (from GeoHitTableKart.bin) */
    uint16_t presence_flag;
    uint16_t settings[8];
    MkwVec3  pos;
    MkwVec3  rot_deg;
    MkwVec3  scale;
    int16_t  obj_kcl_idx;
    int16_t  obj_kcl_alts[2];
    int16_t  route_id;
    uint16_t _pad_okcl;
    MkwQuat  obj_q;
    MkwQuat  obj_inv_q;
    MkwVec3  obj_center;
    float    obj_radius;
} MkwGobj;

typedef struct {
    MkwVec3  pos;
    MkwVec3  right;
    MkwVec3  up;
    MkwVec3  forward;
    MkwVec3  dimensions;
    float    ellipse_radius_sq;
    float    ellipse_aspect_ratio;
    float    sq_bounding_radius;
    int16_t  params[2];
    int16_t  index;
    uint8_t  shape; /* 0 = Box, 1 = Cylinder */
    uint8_t  type;  /* 3 = MovingRoad */
    uint8_t  priority;
    int8_t   rail_id;
    uint8_t  _pad[2];
} MkwArea;

typedef struct {
    MkwVec3  pos;
    uint16_t setting[2];
} MkwPotiPoint;

typedef struct {
    uint16_t start;
    uint16_t count;
    uint8_t  settings[2];
    uint16_t _pad;
} MkwPotiRoute;

typedef struct {
    MkwVec3 p0, p1, p2, p3;
    float   length;
    float   length_inv;
    float   pct[10];
} MkwSplineTrans;

typedef struct {
    MkwVec3  init_pos;
    float    y_rot;
    int32_t  fall_frame;
} MkwObakeBlock;

/* KMP GOBJ item boxes (itembox 0x0065 and moving item-box variants).
 * Recorded before collidable-GOBJ filtering; used only by race12 GP mode. */
#define MKW_MAX_ITEM_BOXES 64
/* Only ObjectId 0x065 (Itembox) is an item box. 0x0CE is HeyhoShipGBA and 0x192
 * is Choropu (moles); 0x0D5 ItemboxLine is the Toad's Factory stomper line. */
#define MKW_IS_ITEMBOX_ID(id) ((id) == 0x0065u)
typedef struct {
    MkwVec3  pos;
    uint16_t gobj_id;
    uint16_t pad;
} MkwItemBox;

typedef struct {
    MkwKcl       kcl;
    MkwVec3      ktpt_pos;
    MkwVec3      ktpt_rot_deg;
    uint8_t      lap_count;
    uint8_t      pole_pos;
    uint8_t      narrow_start;
    uint8_t      lens_flare;
    uint8_t      is_koopa_cape;
    uint8_t      is_dry_dry_ruins;
    uint16_t     basa_dummy_reaction;
    float        basa_init_x_range;
    float        basa_init_y_range;
    MkwCkpt      ckpts[128];
    uint32_t     num_ckpts;
    MkwJgpt      jgpts[64];
    uint32_t     num_jgpts;
    MkwCnpt      cnpts[32];
    uint32_t     num_cnpts;
    MkwGobj      gobjs[256];
    uint32_t     num_gobjs;
    MkwKcl       obj_kcls[32];
    uint32_t     num_obj_kcls;
    MkwArea      areas[64];
    uint32_t     num_areas;
    MkwPotiRoute poti_routes[32];
    uint32_t     num_poti_routes;
    MkwPotiPoint poti_points[512];
    uint32_t     num_poti_points;
    MkwSplineTrans spline_trans[512];
    MkwObakeBlock obake_blocks[656];
    uint32_t     num_obake_blocks;
    int16_t      obake_grid[116][122];
    /* Appended last so every pre-existing MkwCourse field keeps its offset. */
    MkwItemBox   item_boxes[MKW_MAX_ITEM_BOXES];
    uint32_t     num_item_boxes;
    uint32_t     _pad_item_boxes;
} MkwCourse;

/* ---- Vehicle + Driver Stats & BSP (parsed from Common.szs) ---- */
typedef struct {
    uint32_t body;           /* 0=4W kart, 1=handle bike, 2=veh bike, 3=3W kart */
    uint32_t drift_type_veh; /* 0=outside kart, 1=outside bike, 2=inside bike */
    uint32_t weight_class;
    float    _pad0;
    float    weight;
    float    bump_dev_level;
    float    speed;
    float    turning_speed;
    float    tilt;
    float    accel_std_a[4];
    float    accel_std_t[3];
    float    accel_drift_a[2];
    float    accel_drift_t[1];
    float    handling_manual;
    float    handling_auto;
    float    handling_reactivity;
    float    drift_manual;
    float    drift_auto;
    float    drift_reactivity;
    float    drift_outside_target;
    float    drift_outside_decr;
    uint32_t mini_turbo;
    float    kcl_speed[32];
    float    kcl_rot[32];
    float    item_unk170;
    float    item_unk174;
    float    item_unk178;
    float    item_unk17c;
    float    max_normal_accel;
    float    mega_scale;
    float    shrink_scale;
} MkwStats;

typedef struct {
    uint16_t enable;
    uint16_t _pad;
    MkwVec3  pos;
    float    radius;
    uint16_t walls_only;
    uint16_t tire_col_idx;
} MkwBspHitbox;

typedef struct {
    uint16_t enable;
    uint16_t _pad;
    float    spring_stiffness;
    float    damping_factor;
    float    max_travel;
    MkwVec3  rel_pos;
    float    x_rot;
    float    wheel_radius;
    float    sphere_radius;
    uint32_t _unk;
} MkwBspWheel;

typedef struct {
    float        initial_y_pos;
    MkwBspHitbox hitboxes[16];
    MkwVec3      cuboids[2];
    float        ang_vel0_factor;
    float        _pad_bsp;
    MkwBspWheel  wheels[4];
    float        rumble_height;
    uint16_t     rumble_speed;
    uint16_t     _pad_rumble;
} MkwBsp;

typedef struct {
    uint32_t driver_id;
    uint32_t vehicle_id;
    uint32_t is_bike;
    uint32_t auto_drift;
    uint16_t susp_count;
    uint16_t tire_count;
    MkwStats stats;
    MkwBsp   bsp;
    MkwVec3  bike_handle_pos;
    MkwVec3  bike_handle_rot;
} MkwParam;

/* ---- Flat, zero-pointer, GPU-ready per-kart simulation state ---- */
typedef struct {
    MkwVec3  pos;
    MkwVec3  vel;
    MkwVec3  ext_vel;
    MkwVec3  int_vel;
    MkwVec3  moving_road_vel;
    MkwVec3  moving_water_vel;
    MkwVec3  moving_obj_vel;
    MkwVec3  accel;
    MkwVec3  ang_vel0;
    MkwVec3  ang_vel1;
    MkwVec3  ang_vel2;
    MkwVec3  ang_vel2_decay;
    MkwVec3  total_force;
    MkwVec3  total_torque;
    MkwVec3  top;
    MkwVec3  inertia;
    MkwVec3  inv_inertia;
    MkwVec3  inertia_scale;
    MkwMat34 inv_inertia_tensor;
    MkwQuat  main_rot;
    MkwQuat  full_rot;
    MkwQuat  extra_rot;
    MkwQuat  special_rot;
    MkwVec3  up;
    float    gravity;
    float    ang_vel0_y_factor;
    float    ang_vel0_factor;
    float    stabilization_factor;
    float    speed_norm;
    float    rot_speed_norm;
    uint8_t  force_upright;
    uint8_t  no_gravity;
    uint8_t  kill_ext_vel;
    uint8_t  _pad;
    float    extra_f[8];
    int32_t  extra_i[8];
} MkwDynamics;

typedef struct {
    MkwVec3  pos;
    MkwVec3  vel;
    MkwVec3  x_axis;
    MkwVec3  y_axis;
    MkwVec3  z_axis;
    MkwMat34 pose;
    MkwQuat  decaying_extra_rot;
    MkwQuat  inst_extra_rot;
    MkwQuat  special_rot;
    MkwQuat  extra_rot;
    MkwVec3  hitbox_last_pos[16];
    MkwVec3  hitbox_pos[16];
    MkwVec3  hitbox_rel_pos[16];
    float    bounding_radius;
    float    extra_f[8];
    int32_t  extra_i[8];
} MkwPhysics;

typedef struct {
    MkwVec3  top_world;
    MkwVec3  bottom_world;
    MkwVec3  topmost_pos;
    float    max_travel;
    float    susp_top;
    float    travel;
    float    prev_travel;
    float    speed;
    float    wheel_x_rot;
    MkwVec3  tire_pos;
    MkwVec3  tire_last_pos;
    MkwVec3  floor_nrm;
    MkwVec3  col_pos;
    uint32_t col_flags;
    uint16_t kcl_attr;
    uint8_t  has_floor;
    uint8_t  has_wall;
    float    extra_f[8];
    int32_t  extra_i[4];
} MkwWheelState;

typedef struct {
    /* Boost timers (Kinoko KartBoost + MKWii 6-slot RAM layout) */
    int16_t  boost_mt_timer;
    int16_t  boost_mush_timer;
    int16_t  boost_trick_timer;
    uint16_t boost_types;
    uint8_t  boost_active[3];
    uint8_t  _pad_b;
    float    boost_multiplier;
    float    boost_accel;
    float    boost_speed_limit;

    /* KartMove core */
    float    base_speed;
    float    soft_speed_limit;
    float    speed;
    float    last_speed;
    float    hard_speed_limit;
    float    accel;
    float    speed_fix;
    MkwVec3  dir;
    MkwVec3  last_dir;
    MkwVec3  vel1_dir;
    MkwVec3  landing_dir;
    MkwVec3  smoothed_up;
    MkwVec3  up;
    MkwVec3  last_pos;
    float    dir_diff_x;
    float    raw_turn;
    float    weighted_turn;
    float    outside_drift_angle;
    float    outside_drift_bonus;
    MkwVec3  outside_drift_last_dir;
    float    speed_ratio;
    float    speed_ratio_capped;
    float    kcl_speed_factor;
    float    kcl_rot_factor;
    float    kcl_wheel_speed_factor;
    float    kcl_wheel_rot_factor;
    int32_t  floor_collision_count;
    int32_t  hop_stick_x;
    int32_t  hop_frame;
    MkwVec3  hop_up;
    MkwVec3  hop_dir;
    float    hop_vel_y;
    float    hop_pos_y;
    float    hop_gravity;
    int16_t  drift_state;
    int16_t  mt_charge;
    int16_t  smt_charge;
    int16_t  mt_boost_timer;
    int16_t  ssmt_charge;
    int16_t  ssmt_leeway;
    int16_t  offroad_invinc;
    int16_t  driving_dir;
    int16_t  backwards_allow;
    int16_t  burnout_timer;
    int16_t  ramp_boost_timer;
    int16_t  stand_still_boost_rot_timer;
    float    dive_rot;
    float    stand_still_boost_rot;
    /* Bike */
    float    lean_rot;
    float    lean_rot_cap;
    float    lean_rot_inc;
    float    wheelie_rot;
    float    max_wheelie_rot;
    uint32_t wheelie_frames;
    int16_t  wheelie_cooldown;
    int16_t  auto_drift_timer;
    /* Jump / Trick */
    int16_t  trick_timer;
    int16_t  trick_cooldown;
    uint8_t  trick_type;
    uint8_t  trick_state;
    uint8_t  _pad[2];
    /* Cannon */
    MkwVec3  cannon_entry_pos;
    MkwVec3  cannon_entry_ofs;
    float    cannon_entry_ofs_len;
    MkwVec3  cannon_orthog;
    MkwVec3  cannon_progress;
    float    extra_f[16];
    int32_t  extra_i[16];
} MkwMove;

typedef struct {
    uint32_t bits[5];
    uint32_t airtime;
    float    start_boost_charge;
    int16_t  start_boost_idx;
    uint16_t buttons;
    uint16_t prev_buttons;
    uint16_t raw_buttons;
    uint16_t prev_raw_buttons;
    uint16_t trick_input;
    float    stick_x;
    float    stick_y;
    int8_t   raw_stick_x;
    int8_t   raw_stick_y;
    int16_t  hwg_timer;
    int16_t  wall_bonk_timer;
    int16_t  trickable_timer;
    int16_t  boost_ramp_type;
    int16_t  jump_pad_type;
    uint16_t cannon_point_id;
    uint16_t _pad_st;
    MkwVec3  top;
    MkwVec3  soft_wall_nrm;
    float    soft_wall_speed;
    float    extra_f[8];
    int32_t  extra_i[8];
} MkwState;

typedef struct {
    MkwVec3  movement;
    MkwVec3  tangent_off;
    MkwVec3  floor_nrm;
    MkwVec3  wall_nrm;
    MkwVec3  wall3_nrm;
    MkwVec3  soft_wall_nrm;
    MkwVec3  rel_pos;
    MkwVec3  max_susp_overtravel;
    MkwVec3  min_susp_overtravel;
    uint32_t surface_flags;
    uint16_t floor_kcl_attr;
    uint16_t wall_kcl_attr;
    int32_t  floor_col_count;
    int32_t  wall_col_count;
    int32_t  moving_obj_col_count;
    int32_t  moving_water_col_count;
    MkwVec3  obj_vel;
    float    col_speed_factor;
    float    col_rot_factor;
    float    extra_f[8];
    int32_t  extra_i[8];
    MkwVec3  obj_tangent_off;
    MkwVec3  obj_wall_nrm;
    uint32_t obj_wall_flags;
    int16_t  pole_ang_vel_timer;
    int16_t  _pole_pad;
    float    pole_yaw;
} MkwCollide;

typedef struct {
    MkwVec3  pos;
    MkwVec3  curr_vel;
    float    seg_t;
    float    curr_speed;
    float    seg_vel;
    float    vel_len;
    uint16_t gobj_idx;
    int16_t  curr_idx;
    int16_t  next_idx;
    uint8_t  forward;
    uint8_t  active;
} MkwRailObjState;

typedef struct {
    uint16_t gobj_idx;
    uint16_t cycle_timer;
    uint16_t bat_spacing;
    uint8_t  bats_active;
    uint8_t  num_bats;
    uint8_t  bat_start;
    uint8_t  _pad[3];
} MkwBasaSpawner;

typedef struct {
    MkwVec3  pos;
    MkwVec3  up;
    float    off_x;
    float    off_y;
    float    seg_t;
    float    vel_len;
    uint16_t curr_idx;
    uint16_t next_idx;
    uint8_t  spawner_idx;
    uint8_t  active;
    uint8_t  _pad[2];
} MkwBasaBat;

typedef struct {
    uint16_t gobj_idx;
    uint16_t spawn_interval;
    int16_t  spawn_timer;
    uint8_t  box_count;
    uint8_t  box_start;
    uint8_t  next_box;
    uint8_t  _pad[3];
} MkwWoodboxWSpawner;

typedef struct {
    MkwVec3  pos;
    float    seg_t;
    float    curr_speed;
    float    seg_vel;
    float    vel_len;
    float    curr_pt_vel;
    float    next_pt_vel;
    int16_t  curr_idx;
    int16_t  next_idx;
    uint8_t  spawner_idx;
    uint8_t  active;
    uint8_t  forward;
    uint8_t  _pad;
} MkwWoodboxWBox;

typedef struct {
    uint32_t race_timer;
    uint32_t stage; /* 0=intro, 1=countdown, 2=race, 3=finished */
    uint32_t player_frame;
    uint16_t checkpoint_id;
    int16_t  current_lap;
    int8_t   max_lap;
    int8_t   current_kcp;
    int8_t   max_kcp;
    uint8_t  position;
    uint8_t  respawn_id;
    uint8_t  _pad0;
    uint32_t rmp_flags;
    float    race_completion;
    float    race_completion_max;
    float    lap_completion;
    int32_t  item_id;
    int32_t  item_count;
    int16_t  respawn_timer;
    int16_t  _pad1;
    uint16_t prev_pad_btn;
    int8_t   prev_pad_sx;
    int8_t   prev_pad_sy;
    float    extra_f[8];
    int32_t  extra_i[8];
    uint16_t pylon_respawn_frame[32];
    MkwRailObjState rail_objs[24];
    uint32_t num_rail_objs;
    uint64_t rng_x;
    MkwBasaSpawner basa_spawners[8];
    MkwBasaBat basa_bats[32];
    uint8_t num_basa_spawners;
    uint8_t num_basa_bats;
    uint8_t num_woodbox_spawners;
    uint8_t num_woodbox_boxes;
    MkwWoodboxWSpawner woodbox_spawners[4];
    MkwWoodboxWBox woodbox_boxes[16];
} MkwRace;

typedef struct {
    MkwVec3 pull_dir;
    MkwVec3 phys_moving_road_vel;
    float   distance;
    float   pull_speed;
    float   max_pull_speed;
    float   road_speed_decay;
    int16_t area_id;
    int16_t current_idx;
    int16_t incoming_idx;
    int16_t global_idx;
    int16_t regional_idx;
    int16_t rail_id;
} MkwPullPath;

typedef struct {
    MkwVec3 up;
    MkwQuat rotation;
    float   rot_angle;
    float   rot_ang_vel;
    float   decay_rate;
    float   decay_rate_delta;
    float   final_rot_angle;
    float   rotation_side;
    float   min_rot_speed;
    float   min_decay_rate;
    float   slowdown_threshold;
    float   calc_speed_mult;
    uint32_t frame;
    int16_t  priority;
    uint8_t  current_action; /* 0=None, 1=SpinOnce, 2=SpinTwice */
    uint8_t  flags;          /* bit 0 = Rotating */
} MkwAction;

typedef struct {
    MkwParam      param;
    MkwDynamics   dyn;
    MkwPhysics    phys;
    MkwWheelState wheels[4];
    MkwMove       move;
    MkwState      st;
    MkwCollide    col;
    MkwRace       race;
    MkwPullPath   pull_path;
    MkwAction     action;
} MkwKart;

/* Helper bit ops for MkwState */
static inline MK_HD bool mkw_bit_on(const MkwState *s, int b) {
    return (s->bits[b >> 5] & (1u << (b & 31))) != 0;
}
static inline MK_HD void mkw_bit_set(MkwState *s, int b) {
    s->bits[b >> 5] |= (1u << (b & 31));
}
static inline MK_HD void mkw_bit_clr(MkwState *s, int b) {
    s->bits[b >> 5] &= ~(1u << (b & 31));
}
static inline MK_HD void mkw_bit_chg(MkwState *s, int b, bool v) {
    if (v) mkw_bit_set(s, b); else mkw_bit_clr(s, b);
}

static inline MK_HD uint32_t mkw_f2u(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, 4);
    return u;
}
static inline MK_HD float mkw_u2f(uint32_t u) {
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

#endif

"""Shared plumbing for the live Dolphin demo scripts in tools/demos/.

Everything here was checked against the real game (RMCE01):
  * menu cursor routes for all 24 characters, all 36 vehicles (by grid
    formula), all 32 courses and the 150cc Grand Prix were verified with the
    recompiled game (boot_pgo4) by reading RaceConfig from guest RAM at the
    countdown (see verify_route());
  * the Dolphin side replays the recompile's menu pad schedule by VI field
    and then drives the race through the GC pipe, one field per lockstep
    release (DOLPHIN_LOCKSTEP patch), reading MemoryWatcher words each field.

No GPU is touched unless a caller asks for backend="Vulkan"; adapters listed
in MKW_VULKAN_DENY (e.g. "0,3") are refused.

Paths come from environment variables (see README.md, Live Dolphin demos):
MKW_DOLPHIN_BIN, MKW_WBFS, MKW_DISC_DIR, MKW_TEMPLATE_DIR, MKW_SAVE_UNLOCK,
MKW_RECOMP_DIR / MKW_DEMO_BOOT, and for policy demos MKW_POLICY_ROOT and
MKW_OBS_LIB (248-dim solo policies) / MKW_OBS_LIB_GP12 (290-dim 12-player
Grand Prix policies). A missing one is reported when it is first needed.
"""
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import time
import zlib

import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


class _EnvPath(str):
    """A path read from an environment variable. Empty when unset; need()
    turns a missing value into a clear error at the point of use."""


_ENV_HELP = {
    "MKW_DOLPHIN_BIN": "Dolphin headless binary (dolphin-emu-nogui) built with the DOLPHIN_LOCKSTEP patch",
    "MKW_WBFS": "your own RMCE01 disc image (.wbfs or .iso)",
    "MKW_DISC_DIR": "DATA/files extracted from your own RMCE01 disc",
    "MKW_TEMPLATE_DIR": "Dolphin user directory template (Config/, Wii/ NAND, GCPad pipe profile)",
    "MKW_SAVE_UNLOCK": "save data directory holding an unlocked rksys.dat (title/00010004/524d4345/data/)",
    "MKW_POLICY_ROOT": "PufferLib tree that provides ocean.mkw.diagnose_policy (policy demos only)",
    "MKW_OBS_LIB": "libmkw_live_obs_ego.so built from the PufferLib mkw ocean env (policy demos only)",
    "MKW_OBS_LIB_GP12": "libmkw_live_obs_gp12.so built from the PufferLib mkw ocean env (290-dim GP policies)",
    "MKW_SAMPLES_DIR": ".rkg/.krkg ghost sample directory",
    "MKW_RECOMP_DIR": "static recompile tree used for menu-route checks (contains out/disc)",
    "MKW_DEMO_BOOT": "static recompile binary used for menu-route checks",
}


def _env(name, default=""):
    return os.environ.get(name, default)


def need(name):
    """Value of a required environment variable, or exit with a pointer to README.md."""
    v = os.environ.get(name, "")
    if not v:
        raise SystemExit(f"error: {name} is not set: {_ENV_HELP.get(name, name)}. See README.md (Live Dolphin demos).")
    if not os.path.exists(v):
        raise SystemExit(f"error: {name}={v} does not exist: {_ENV_HELP.get(name, name)}. See README.md.")
    return v


RC = _env("MKW_RECOMP_DIR")
BOOT = _env("MKW_DEMO_BOOT", f"{RC}/out/boot_pgo4" if RC else "")
DOLPHIN = _env("MKW_DOLPHIN_BIN")
DISC = _env("MKW_WBFS")
TEMPLATE = _env("MKW_TEMPLATE_DIR")
DISC_ROOT = _env("MKW_DISC_DIR", str(REPO_ROOT / "data/files"))
OBS_DEF = str(REPO_ROOT / "include/mkw_obs_fields.def")
SAVE_UNLOCK = _env("MKW_SAVE_UNLOCK")
KINOKO_SAMPLES = _env("MKW_SAMPLES_DIR", str(REPO_ROOT / "samples"))
# PufferLib tree that defines MkwPolicy / load_bin_into_policy and builds
# libmkw_live_obs_ego.so (ego_obs=1, mkwlo_* ABI)
POLICY_ROOT = _env("MKW_POLICY_ROOT")
OBS_LIB = _env("MKW_OBS_LIB")
OBS_LIB_GP12 = _env("MKW_OBS_LIB_GP12")
RKSYS = "title/00010004/524d4345/data/rksys.dat"
CACHE = _env("MKW_CACHE_DIR", os.path.join(os.path.expanduser("~"), ".cache"))
# Vulkan adapters the demos must never use, e.g. MKW_VULKAN_DENY=0,3 on a host
# whose other GPUs are busy. Empty by default.
FORBIDDEN_ADAPTERS = {int(a) for a in _env("MKW_VULKAN_DENY").replace(",", " ").split()}


class mktraj:
    """GameCube PADStatus stick model: s8 stick -> PAD_ClampCircle -> the
    game's float stick word, plus its inverse. Pure Python, f32-exact."""

    @staticmethod
    def f32(h):
        return struct.unpack(">f", bytes.fromhex(h))[0]

    @staticmethod
    def sgl(x):
        return struct.unpack(">f", struct.pack(">f", x))[0]

    @staticmethod
    def word(x):
        return struct.pack(">f", x).hex()

    @staticmethod
    def _clamp_circle(x, y, radius=62, mn=15):
        """PAD_ClampCircle (0x801ae538), integer semantics."""
        def dz(v):
            if -mn < v < mn:
                return 0
            return v - mn if v > 0 else v + mn
        x, y = dz(x), dz(y)
        r2 = x * x + y * y
        if radius * radius < r2:
            d = int(mktraj.sgl(math.sqrt(r2)))     # sqrt, frsp, fctiwz
            x = int(x * radius / d)                # divw truncates to 0
            y = int(y * radius / d)
        return x, y

    @staticmethod
    def _game_float(v):
        b = int(mktraj.sgl(float(62 + v) * _PAD_SCALE)) & 0xFF   # fmuls, fctiwz, stb
        return mktraj.word(mktraj.sgl(mktraj.sgl(float(b) - 7.0) / 7.0))   # fsubs, fdivs

    _STICK = {}

    @staticmethod
    def stick_s8(hx, hy):
        """PADStatus (stickX, stickY) s8 for the observed game floats."""
        S, word = mktraj._STICK, mktraj.word
        key = (hx.lower(), hy.lower())
        if not S:
            bins = {}
            for x in range(-128, 128):
                for y in range(-128, 128):
                    cx, cy = mktraj._clamp_circle(x, y)
                    k = (mktraj._game_float(cx), mktraj._game_float(cy))
                    bins.setdefault(k, []).append((x, y))
            for k, v in bins.items():
                if k == (word(0.0), word(0.0)):
                    S[k] = (0, 0)
                    continue
                v.sort(key=lambda p: (abs(p[0]) + abs(p[1]), p))
                S[k] = v[len(v) // 2] if len(v) > 2 else v[0]
                # axis-only bins: the other axis at rest; a full-scale value
                # is +-127, what Dolphin's GCPad sends for a full deflection
                full = {word(1.0): 127, word(-1.0): -127}
                if k[1] == word(0.0):
                    xs = sorted(p[0] for p in v if p[1] == 0)
                    S[k] = (full.get(k[0], xs[len(xs) // 2]), 0)
                elif k[0] == word(0.0):
                    ys = sorted(p[1] for p in v if p[0] == 0)
                    S[k] = (0, full.get(k[1], ys[len(ys) // 2]))
        if key not in S:
            raise ValueError(f"stick words {hx} {hy}: no PADStatus maps to them")
        return S[key]


_PAD_SCALE = mktraj.f32("3de739ce")  # *(float *)0x809b8f40 in race

# --------------------------------------------------------------------------
# MemoryWatcher chains
# --------------------------------------------------------------------------


def _load_obs_fields():
    names, chains = [], []
    pat = re.compile(r'MK_OBS_FIELD\(\s*\w+\s*,\s*"([^"]+)"\s*,\s*"([^"]+)"\s*\)')
    for line in open(OBS_DEF):
        m = pat.search(line)
        if m:
            names.append(m.group(1))
            chains.append(m.group(2))
    if len(chains) != 48:
        raise RuntimeError(f"{OBS_DEF}: expected 48 fields, got {len(chains)}")
    return names, chains


FIELD_NAMES, FIELD_CHAINS = _load_obs_fields()
N_RAW = len(FIELD_CHAINS)

# RaceConfig (0x809B8F68 -> instance): race scenario at +0x20, players at
# +0x28 (0xF0 each: +8 vehicle, +0xC character, +0x10 type), settings at
# +0xB68 (course, engine class, game mode). Layout verified from boot_pgo4
# countdown RAM in TT, ghost race and GP (types: 0 local, 1 CPU, 3 ghost, 5 none).
EXTRA = [
    ("rc_vehicle", "809B8F68 30"), ("rc_character", "809B8F68 34"),
    ("fin_w1", "809B8F70 C 0 40 4"), ("fin_w2", "809B8F70 C 0 40 8"),
    ("lap1_w1", "809B8F70 C 0 3C 4"), ("lap1_w2", "809B8F70 C 0 3C 8"),
    ("lap2_w1", "809B8F70 C 0 3C 10"), ("lap2_w2", "809B8F70 C 0 3C 14"),
    ("lap3_w1", "809B8F70 C 0 3C 1C"), ("lap3_w2", "809B8F70 C 0 3C 20"),
    ("rc_course", "809B8F68 B68"), ("rc_engine", "809B8F68 B6C"), ("rc_mode", "809B8F68 B70"),
] + [(f"rc_type{k}", f"809B8F68 {0x38 + 0xF0 * k:X}") for k in range(12)] + [
    # RaceManagerPlayer[1] (the ghost in a ghost race)
    ("p1_lap_word", "809B8F70 C 4 24"), ("p1_completion", "809B8F70 C 4 C"),
    ("p1_rmp_flags", "809B8F70 C 4 38"),
    ("p1_fin_w1", "809B8F70 C 4 40 4"), ("p1_fin_w2", "809B8F70 C 4 40 8"),
    ("p1_pos_x", "809BD110 20 4 0 8 90 4 68"), ("p1_pos_z", "809BD110 20 4 0 8 90 4 70"),
]

# 12-player Grand Prix opponents p = 1..11: RaceManagerPlayer[p] race completion
# (+0xC f32) and position word (+0x20, byte 0 = placement), kart p position and
# horizontal velocity. These feed the 290-dim gp12 observation (opponent rows
# {pos_x, pos_y, pos_z, vel_x, vel_z, completion, rank}). A chain that is already
# listed above (p1_completion, p1_pos_x, p1_pos_z) is not watched twice; its
# opp name is an alias of the existing field index.
GP_OPP_CHAINS = {
    "comp": "809B8F70 C {o} C", "pos_word": "809B8F70 C {o} 20",
    "pos_x": "809BD110 20 {o} 0 8 90 4 68", "pos_y": "809BD110 20 {o} 0 8 90 4 6C",
    "pos_z": "809BD110 20 {o} 0 8 90 4 70",
    "vel_x": "809BD110 20 {o} 0 8 90 4 D4", "vel_z": "809BD110 20 {o} 0 8 90 4 DC",
}
GP_OPPONENTS = range(1, 12)


def _norm_chain(c):
    return " ".join(t.upper() for t in c.split())


_have = {_norm_chain(c) for c in FIELD_CHAINS} | {_norm_chain(c) for _, c in EXTRA}
_gp_alias = []
for _p in GP_OPPONENTS:
    for _k, _fmt in GP_OPP_CHAINS.items():
        _c = _fmt.format(o=f"{4 * _p:X}")
        _gp_alias.append((f"opp{_p}_{_k}", _c))
        if _norm_chain(_c) not in _have:
            _have.add(_norm_chain(_c))
            EXTRA.append((f"opp{_p}_{_k}", _c))
NAMES = FIELD_NAMES + [n for n, _ in EXTRA]
CHAINS = FIELD_CHAINS + [c for _, c in EXTRA]
F = {n: i for i, n in enumerate(NAMES)}
_chain_idx = {}
for _i, _c in enumerate(CHAINS):
    _chain_idx.setdefault(_norm_chain(_c), _i)
for _n, _c in _gp_alias:
    F.setdefault(_n, _chain_idx[_norm_chain(_c)])
del _have, _gp_alias, _chain_idx

PLAYER_TYPE = {0: "local", 1: "cpu", 2: "unknown", 3: "ghost", 4: "remote", 5: "none"}
GAME_MODE = {0: "grand_prix", 1: "vs", 2: "time_trial", 3: "battle"}
ENGINE = {0: "50cc", 1: "100cc", 2: "150cc", 3: "battle"}

# --------------------------------------------------------------------------
# Courses, characters, vehicles (menu routes verified in boot_pgo4)
# --------------------------------------------------------------------------
CUPS = ["mushroom", "flower", "star", "special", "shell", "banana", "leaf", "lightning"]
# (szs, course id, short aliases); listed in cup order, 4 per cup
COURSES = [
    ("beginner_course", 0x08, "lc luigi_circuit"), ("farm_course", 0x01, "mmm moo_moo_meadows"),
    ("kinoko_course", 0x02, "mg mushroom_gorge"), ("factory_course", 0x04, "tf toads_factory"),
    ("castle_course", 0x00, "mc mario_circuit"), ("shopping_course", 0x05, "cm coconut_mall"),
    ("boardcross_course", 0x06, "dks dk_summit"), ("truck_course", 0x07, "wgm warios_gold_mine"),
    ("senior_course", 0x09, "dc daisy_circuit"), ("water_course", 0x0F, "kc koopa_cape"),
    ("treehouse_course", 0x0B, "mt maple_treeway"), ("volcano_course", 0x03, "gv grumble_volcano"),
    ("desert_course", 0x0E, "ddr dry_dry_ruins"), ("ridgehighway_course", 0x0A, "mh moonview_highway"),
    ("koopa_course", 0x0C, "bc bowsers_castle"), ("rainbow_course", 0x0D, "rr rainbow_road"),
    ("old_peach_gc", 0x10, "rpb gcn_peach_beach"), ("old_falls_ds", 0x14, "ryf ds_yoshi_falls"),
    ("old_obake_sfc", 0x19, "rgv2 snes_ghost_valley_2"), ("old_mario_64", 0x1A, "rmr n64_mario_raceway"),
    ("old_sherbet_64", 0x1B, "rsl n64_sherbet_land"), ("old_heyho_gba", 0x1F, "rsgb gba_shy_guy_beach"),
    ("old_town_ds", 0x17, "rds ds_delfino_square"), ("old_waluigi_gc", 0x12, "rws gcn_waluigi_stadium"),
    ("old_desert_ds", 0x15, "rdh ds_desert_hills"), ("old_koopa_gba", 0x1E, "rbc3 gba_bowser_castle_3"),
    ("old_donkey_64", 0x1D, "rdkjp n64_dks_jungle_parkway"), ("old_mario_gc", 0x11, "rmc gcn_mario_circuit"),
    ("old_mario_sfc", 0x18, "rmc3 snes_mario_circuit_3"), ("old_garden_ds", 0x16, "rpg ds_peach_gardens"),
    ("old_donkey_gc", 0x13, "rdkm gcn_dk_mountain"), ("old_koopa_64", 0x1C, "rbc n64_bowsers_castle"),
]
COURSE_BY_ID = {cid: szs for szs, cid, _ in COURSES}

CHARACTERS = {  # id: (name, verified cursor route on the character page)
    0: ("mario", ""), 7: ("luigi", "RIGHT"), 16: ("peach", "RIGHT RIGHT"),
    15: ("daisy", "RIGHT RIGHT RIGHT"), 10: ("yoshi", "DOWN"), 17: ("birdo", "RIGHT DOWN"),
    18: ("diddy_kong", "RIGHT RIGHT DOWN"), 20: ("bowser_jr", "RIGHT RIGHT RIGHT DOWN"),
    11: ("wario", "DOWN DOWN"), 2: ("waluigi", "RIGHT DOWN DOWN"),
    9: ("donkey_kong", "RIGHT RIGHT DOWN DOWN"), 3: ("bowser", "RIGHT RIGHT RIGHT DOWN DOWN"),
    19: ("king_boo", "DOWN DOWN DOWN"), 23: ("rosalina", "RIGHT DOWN DOWN DOWN"),
    22: ("funky_kong", "RIGHT RIGHT DOWN DOWN DOWN"), 21: ("dry_bowser", "RIGHT RIGHT RIGHT DOWN DOWN DOWN"),
    6: ("baby_mario", "DOWN DOWN DOWN DOWN"), 12: ("baby_luigi", "RIGHT DOWN DOWN DOWN DOWN"),
    1: ("baby_peach", "RIGHT RIGHT DOWN DOWN DOWN DOWN DOWN"),
    4: ("baby_daisy", "RIGHT RIGHT RIGHT DOWN DOWN DOWN DOWN DOWN"),
    8: ("toad", "UP"), 13: ("toadette", "UP RIGHT"), 14: ("koopa_troopa", "UP RIGHT RIGHT"),
    5: ("dry_bones", "LEFT UP"),
}
CHAR_WEIGHT = {c: w for w, cs in enumerate(([6, 1, 12, 4, 8, 13, 14, 5], [0, 7, 16, 15, 10, 17, 18, 20],
                                            [11, 2, 9, 3, 19, 23, 22, 21])) for c in cs}
VEHICLES = [
    "standard_kart_s", "standard_kart_m", "standard_kart_l", "booster_seat", "classic_dragster",
    "offroader", "mini_beast", "wild_wing", "flame_flyer", "cheep_charger", "super_blooper",
    "piranha_prowler", "tiny_titan", "daytripper", "jetsetter", "blue_falcon", "sprinter",
    "honeycoupe", "standard_bike_s", "standard_bike_m", "standard_bike_l", "bullet_bike",
    "mach_bike", "flame_runner", "bit_bike", "sugarscoot", "wario_bike", "quacker", "zip_zip",
    "shooting_star", "magikruiser", "sneakster", "spear", "jet_bubble", "dolphin_dasher", "phantom",
]
COMBOS = {  # preset name: (character, vehicle, auto drift)
    "funky_flame_runner": (22, 23, 0), "funky_spear": (22, 32, 0), "daisy_mach_bike": (15, 22, 0),
    "funky_flame_flyer": (22, 8, 0), "mario_skm": (0, 1, 0), "king_boo_wario_bike": (19, 26, 1),
}


def course_lookup(key):
    k = str(key).strip().lower()
    if k.endswith(".szs"):
        k = k[:-4]
    for i, (szs, cid, aliases) in enumerate(COURSES):
        if k in (szs, str(cid), f"0x{cid:02x}") or k in aliases.split():
            return {"szs": szs, "id": cid, "cup": i // 4, "track": i % 4, "cup_name": CUPS[i // 4]}
    raise KeyError(f"unknown course {key!r}")


def char_lookup(key):
    k = str(key).strip().lower()
    for cid, (name, _) in CHARACTERS.items():
        if k in (str(cid), name, name.split("_")[0]):
            return cid
    raise KeyError(f"unknown character {key!r}")


def vehicle_lookup(key):
    k = str(key).strip().lower()
    if k.isdigit() and int(k) < len(VEHICLES):
        return int(k)
    if k in VEHICLES:
        return VEHICLES.index(k)
    raise KeyError(f"unknown vehicle {key!r}")


def parse_drift(v):
    s = str(v).strip().lower()
    return 1 if s in ("1", "auto", "automatic", "true") else 0


def char_moves(c):
    return CHARACTERS[c][1].split()


def vehicle_moves(c, v):
    """vehicle page: column 0 karts / column 1 bikes, row = (id % 18) // 3,
    and only the character's weight class is listed (id % 3)."""
    if v % 3 != CHAR_WEIGHT[c]:
        raise ValueError(f"vehicle {VEHICLES[v]} ({v}) is not in {CHARACTERS[c][0]}'s weight class")
    return ["RIGHT"] * (v // 18) + ["DOWN"] * ((v % 18) // 3)


def drift_moves(auto):
    return ["UP"] if auto else []


def cup_moves(cup):
    return ["RIGHT"] * (cup % 4) + ["DOWN"] * (cup // 4)


def _page(L, t_a, moves):
    t = t_a - 24 * (len(moves) + 1)
    for m in moves:
        L.append(f"{t} 3 {m}")
        t += 24
    L.append(f"{t_a} 3 A")


def tt_route(c, v, auto, course, ghost=False, ghost_moves=()):
    """Single Player -> Time Trials -> combo -> cup -> course -> page 113.
    Page 113 (verified): option 0 = Race Ghost, 1 = Watch Replay,
    2 = Solo Time Trial. ghost_moves (LEFT/RIGHT) flip the ghost card."""
    co = course_lookup(course)
    L = ["1 3 A", "240 3 A", "360 3 A", "480 3 A", "780 3 DOWN", "900 3 A"]
    _page(L, 1200, char_moves(c))
    _page(L, 1500, vehicle_moves(c, v))
    _page(L, 1800, drift_moves(auto))
    _page(L, 2200, cup_moves(co["cup"]))
    _page(L, 2500, ["DOWN"] * co["track"])
    if ghost:
        t = 2700
        for m in ghost_moves:
            L.append(f"{t} 3 {m}")
            t += 60
        L += [f"{max(3100, t + 60)} 3 A", f"{max(3460, t + 420)} 3 A"]
    else:
        L += ["2860 3 DOWN", "2980 3 DOWN", "3100 3 A", "3460 3 A"]
    return "\n".join(L) + "\n"


def gp_route(c, v, auto, cup, engine=2):
    """Single Player -> Grand Prix -> engine class -> combo -> cup (race 1)."""
    L = ["1 3 A", "240 3 A", "360 3 A", "480 3 A", "900 3 A"]
    _page(L, 1200, ["DOWN"] * engine)
    _page(L, 1600, char_moves(c))
    _page(L, 1900, vehicle_moves(c, v))
    _page(L, 2200, drift_moves(auto))
    _page(L, 2600, cup_moves(cup))
    L += ["3000 3 A"]
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------
# Save files
# --------------------------------------------------------------------------


def rksys_fix_crc(d):
    struct.pack_into(">I", d, 0x27FFC, zlib.crc32(bytes(d[:0x27FFC])))


def allcups_rksys():
    """the unlocked save with every cup/character/vehicle flag set (license 1)"""
    d = bytearray(open(f"{need('MKW_SAVE_UNLOCK')}/{RKSYS}", "rb").read())
    for o in range(0x30, 0x3A):
        d[0x08 + o] = 0xFF
    rksys_fix_crc(d)
    return d


GHOST_BASE, GHOST_SLOT, LICENSE_GHOSTS = 0x28000, 0x2800, 0xA5000
# RKG header bytes 0x20..0x87 (location + 'no name' Mii + Mii CRC16) exactly as
# the game wrote them for a PB ghost saved from this license in Dolphin
DEFAULT_GHOST_MII = bytes.fromhex(
    "0000000000000000000000000000000000000000ffffffff000000000008006e006f0020006e0061006d0065"
    "000000000000404080000000ecff82d210048800318008a2088c0858144ab88d008a008a2504000000000000"
    "00000000000000000000000000009f51")


# PB ghost slot per course (bit in the RKPD ghost bitfields == data slot).
# Not the menu order: found by injecting a ghost at each candidate slot and
# checking which one the game loads into a Race Ghost (boot_pgo4 RaceConfig),
# confirmed by the game's own saves in Dolphin (castle_course -> 4,
# old_obake_sfc -> 17). Retro slots are grouped SNES/GBA, N64, GCN, DS.
PB_SLOT = {
    "beginner_course": 0, "farm_course": 1, "kinoko_course": 2, "factory_course": 3,
    "castle_course": 4, "shopping_course": 5, "boardcross_course": 6, "truck_course": 7,
    "senior_course": 8, "water_course": 9, "volcano_course": 10, "treehouse_course": 11,
    "ridgehighway_course": 12, "desert_course": 13, "koopa_course": 14, "rainbow_course": 15,
    "old_heyho_gba": 16, "old_obake_sfc": 17, "old_mario_sfc": 18, "old_koopa_gba": 19,
    "old_sherbet_64": 20, "old_mario_64": 21, "old_donkey_64": 22, "old_koopa_64": 23,
    "old_peach_gc": 24, "old_mario_gc": 25, "old_waluigi_gc": 26, "old_donkey_gc": 27,
    "old_falls_ds": 28, "old_desert_ds": 29, "old_garden_ds": 30, "old_town_ds": 31,
}


def course_slot(szs):
    return PB_SLOT[course_lookup(szs)["szs"]]


def rkg_uncompressed(path, ghost_type=1):
    """RKG as the game stores a PB ghost in rksys.dat: uncompressed body,
    compressed flag clear, ghost type 1 (player best)."""
    h, _, d = rkg_load(path)
    hdr = bytearray(d[:0x88])
    body = d[0x88:]
    if h["compressed"]:
        n = struct.unpack(">I", body[:4])[0]
        body = _yaz(body[4:4 + n])
    else:
        body = body[:-4]  # drop the file CRC
    w = struct.unpack(">H", hdr[0xC:0xE])[0]
    w &= ~(1 << 11)                              # compressed flag (bit 4 of byte 0xC)
    w = (w & ~(0x7F << 2)) | ((ghost_type & 0x7F) << 2)
    struct.pack_into(">H", hdr, 0xC, w)
    blob = bytes(hdr) + body
    if len(blob) > GHOST_SLOT - 4:
        raise ValueError(f"{path}: ghost too large for a save slot ({len(blob):#x} bytes)")
    return blob, h


def inject_pb_ghost(rksys, rkg_path, license_idx=0, default_mii=False):
    """Write an RKG into the license's personal-best ghost slot for its course
    and set the slot bit in the three RKPD ghost bitfields (+0x04, +0x0C,
    +0x10), as the game does when it saves a PB ghost (layout taken from a
    Dolphin save diff after finishing a Time Trial). Fixes both CRCs."""
    blob, h = rkg_uncompressed(rkg_path)
    if default_mii:
        blob = blob[:0x20] + DEFAULT_GHOST_MII + blob[0x88:]
    szs = COURSE_BY_ID[h["course_id"]]
    slot = course_slot(szs)
    off = GHOST_BASE + license_idx * LICENSE_GHOSTS + slot * GHOST_SLOT
    s = bytearray(GHOST_SLOT)
    s[:len(blob)] = blob
    struct.pack_into(">I", s, GHOST_SLOT - 4, zlib.crc32(bytes(s[:GHOST_SLOT - 4])))
    rksys[off:off + GHOST_SLOT] = s
    lic = 0x08 + license_idx * 0x8CC0
    for fo in (0x04, 0x0C, 0x10):
        v = struct.unpack(">I", rksys[lic + fo:lic + fo + 4])[0] | (1 << slot)
        struct.pack_into(">I", rksys, lic + fo, v)
    rksys_fix_crc(rksys)
    return {"slot": slot, "offset": off, "course": szs, "header": h}


def write_save_dir(path, rksys_bytes):
    if os.path.exists(path):
        shutil.rmtree(path)
    shutil.copytree(need("MKW_SAVE_UNLOCK"), path)
    open(f"{path}/{RKSYS}", "wb").write(bytes(rksys_bytes))
    return path


# --------------------------------------------------------------------------
# RKG ghosts (mkwiiki RKG layout) -> GC pad tape
# --------------------------------------------------------------------------


def _bits(b, off, n):
    v = int.from_bytes(b, "big")
    return (v >> (len(b) * 8 - off - n)) & ((1 << n) - 1)


def _ftime(b3):
    return _bits(b3, 0, 7), _bits(b3, 7, 7), _bits(b3, 14, 10)


def _yaz(src):
    size = struct.unpack(">I", src[4:8])[0]
    out = bytearray()
    i = 16
    while len(out) < size:
        code = src[i]
        i += 1
        for k in range(8):
            if len(out) >= size:
                break
            if code & (0x80 >> k):
                out.append(src[i])
                i += 1
            else:
                b1, b2 = src[i], src[i + 1]
                i += 2
                dist = ((b1 & 0xF) << 8 | b2) + 1
                n = b1 >> 4
                if n == 0:
                    n = src[i] + 0x12
                    i += 1
                else:
                    n += 2
                for _ in range(n):
                    out.append(out[-dist])
    return bytes(out)


def rkg_load(path):
    d = open(path, "rb").read()
    if d[:4] != b"RKGD":
        raise ValueError(f"{path}: not an RKG file")
    h = {
        "time": _ftime(d[4:7]), "course_id": d[7] >> 2,
        "vehicle": _bits(d[8:10], 0, 6), "character": _bits(d[8:10], 6, 6),
        "compressed": _bits(d[0xC:0xD], 4, 1), "auto_drift": _bits(d[0xD:0xE], 6, 1),
        "laps": d[0x10],
    }
    h["splits"] = [_ftime(d[0x11 + 3 * k:0x14 + 3 * k]) for k in range(h["laps"])]
    body = d[0x88:]
    if h["compressed"]:
        n = struct.unpack(">I", body[:4])[0]
        body = _yaz(body[4:4 + n])
    nf, nd, nt = struct.unpack(">HHH", body[:6])
    p = 8
    face = [(body[p + 2 * k], body[p + 2 * k + 1]) for k in range(nf)]
    p += 2 * nf
    dirs = [(body[p + 2 * k], body[p + 2 * k + 1]) for k in range(nd)]
    p += 2 * nd
    tricks = []
    for k in range(nt):
        a, b = body[p + 2 * k], body[p + 2 * k + 1]
        tricks.append(((a >> 4) & 7, ((a & 0xF) << 8) | b))

    def expand(entries):
        out = []
        for v, n in entries:
            out += [v] * n
        return out
    fa, dv, tr = expand(face), expand(dirs), expand(tricks)
    n = max(len(fa), len(dv), len(tr))
    frames = []
    for k in range(n):
        dd = dv[k] if k < len(dv) else 0x77
        frames.append((fa[k] if k < len(fa) else 0, dd >> 4, dd & 0xF, tr[k] if k < len(tr) else 0))
    return h, frames, d


def krkg_positions(path):
    """Kinoko .krkg reference: per kart frame (index = player_frame) the
    position as raw u32 words, plus checkpoint id when present (v>=0.6)."""
    raw = open(path, "rb").read()
    be = raw[4] == 0xFE and raw[5] == 0xFF
    e = ">" if be else "<"
    if struct.unpack(e + "I", raw[0:4])[0] != 0x4B524B47:
        raise ValueError(f"{path}: not a KRKG file")
    n, _, minor = struct.unpack(e + "HHH", raw[6:12])
    off = struct.unpack(e + "I", raw[12:16])[0]
    stride = 28 + 12 * (minor >= 2) + 12 * (minor >= 3) + 12 * (minor >= 4) + 28 * (minor >= 5) + 8 * (minor >= 6)
    out = []
    for i in range(n + 1):
        p = off + i * stride
        out.append(struct.unpack(e + "III", raw[p:p + 12]))
    return out


def fmt_mst(t):
    m, s, ms = t
    return f"{m}'{s:02d}\"{ms:03d}"


_S8 = {}


def level_s8(bx, by):
    """PADStatus s8 pair whose game stick floats are levels (bx, by) 0..14
    (mktraj.stick_s8 exact inverse; unreachable corners -> nearest level)."""
    if not _S8:
        ok = {}
        for x in range(15):
            for y in range(15):
                try:
                    ok[x, y] = mktraj.stick_s8(_lvl_word(x), _lvl_word(y))
                except ValueError:
                    pass
        for x in range(15):
            for y in range(15):
                k = (x, y) if (x, y) in ok else min(ok, key=lambda q: abs(q[0] - x) * 16 + abs(q[1] - y))
                _S8[x, y] = ok[k]
    return _S8[bx, by]


def _lvl_word(b):
    return mktraj.word(mktraj.sgl(mktraj.sgl(float(b) - 7.0) / 7.0))


A, B, R, L, UP, DOWN, LEFT, RIGHT = 0x0100, 0x0200, 0x0020, 0x0040, 0x0008, 0x0004, 0x0001, 0x0002


def rkg_pad(face, bx, by, trick):
    b = (A if face & 0x1 else 0) | (R if face & 0xA else 0) | (L if face & 0x4 else 0)
    b |= {0: 0, 1: UP, 2: DOWN, 3: LEFT, 4: RIGHT}[int(trick)]
    sx, sy = level_s8(bx, by)
    return b, int(sx), int(sy)


def rkg_unreachable(path):
    """ghost frames whose stick levels no GC PADStatus reproduces exactly"""
    _, frames, _ = rkg_load(path)
    bad = []
    for k, (_, bx, by, _) in enumerate(frames):
        sx, sy = level_s8(bx, by)
        if expected_stick_words(sx, sy) != (_lvl_word(bx), _lvl_word(by)):
            bad.append(k)
    return bad


def expected_stick_words(sx, sy):
    """game stick floats (hex words) for a PADStatus s8 pair"""
    cx, cy = mktraj._clamp_circle(sx, sy)
    return mktraj._game_float(cx), mktraj._game_float(cy)


def race_bits(buttons):
    """KPadGCController race bits for a GC pad (accel 1, brake 2, item 4)"""
    return (1 if buttons & A else 0) | (2 if buttons & (B | R) else 0) | (4 if buttons & L else 0)


# --------------------------------------------------------------------------
# Pad tapes (cuda/mkw_search text format)
# --------------------------------------------------------------------------


def read_tape(path):
    """'# course=... driver=... vehicle=... drift=...' header, then
    'frame button_hex stick_x stick_y' rows. Frame k = the race_timer value
    of the game frame that reads the pad (RKG frame indexing: 0 = first
    countdown frame). Returns (meta dict, {frame: (buttons, sx, sy)})."""
    meta, pads = {}, {}
    for line in open(path):
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            for tok in s[1:].split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    meta[k.strip().lower()] = v.strip()
            continue
        p = s.split()
        if len(p) < 4:
            raise ValueError(f"{path}: bad row {s!r}")
        pads[int(p[0])] = (int(p[1], 16), int(p[2]), int(p[3]))
    return meta, pads


def write_tape(path, meta, pads):
    with open(path, "w") as f:
        f.write("# " + " ".join(f"{k}={v}" for k, v in meta.items()) + "\n")
        for k in sorted(pads):
            b, x, y = pads[k]
            f.write(f"{k} {b:04x} {x} {y}\n")


def rkg_to_tape(rkg_path):
    h, frames, _ = rkg_load(rkg_path)
    pads = {k: rkg_pad(*fr) for k, fr in enumerate(frames)}
    meta = {"course": COURSE_BY_ID[h["course_id"]], "driver": h["character"], "vehicle": h["vehicle"],
            "drift": h["auto_drift"], "frames": len(frames), "time": fmt_mst(h["time"]),
            "source": os.path.basename(rkg_path)}
    return meta, pads, h


# --------------------------------------------------------------------------
# Recompile (boot_pgo4) menu routing + verification
# --------------------------------------------------------------------------


def boot_route(name, route_text, rksys_bytes, exit_after=2, dump=True, secs=90, keep=False):
    """Boot the recompile headless (no GPU, ~5 s) on route_text; returns a dict
    with the pad schedule for Dolphin, UI/race log lines and RaceConfig."""
    rd = f"{CACHE}/mkw_demo_boot_{name}"
    if os.path.exists(rd):
        shutil.rmtree(rd)
    os.makedirs(rd)
    write_save_dir(f"{rd}/save", rksys_bytes)
    open(f"{rd}/route.txt", "w").write(route_text)
    env = dict(os.environ, PORT_SAVE_DIR=f"{rd}/save", PORT_DUMP_DIR=rd,
               PORT_PAD_SCRIPT_FILE=f"{rd}/route.txt", PORT_RACE_DUMP="1" if dump else "0",
               PORT_RACE_EXIT=str(exit_after), PORT_NODRAW="1", PORT_UI_TRACE="1")
    t0 = time.time()
    with open(f"{rd}/log", "w") as f:
        rc_dir = need("MKW_RECOMP_DIR")
        boot = BOOT if BOOT and os.path.exists(BOOT) else need("MKW_DEMO_BOOT")
        subprocess.run(["timeout", str(secs), boot, "--quiet", "--disc", f"{rc_dir}/out/disc"],
                       env=env, stdout=f, stderr=subprocess.STDOUT, cwd=rc_dir)
    out = {"dir": rd, "elapsed": time.time() - t0, "sched": [], "ui": [], "race": [], "szs": [], "rc": None}
    for line in open(f"{rd}/log", errors="replace"):
        m = re.match(r"\[pad\] n=(\d+) hold=([0-9a-f]+) stick=(-?\d+),(-?\d+) retrace=(\d+)", line)
        if m:
            out["sched"].append((int(m.group(5)), int(m.group(2), 16), int(m.group(3)), int(m.group(4))))
        elif line.startswith("[ui]"):
            out["ui"].append(line.rstrip())
        elif line.startswith("[race]"):
            out["race"].append(line.rstrip())
        elif "open Race/Course/" in line and "_d.szs" not in line:
            out["szs"].append(line.split("Race/Course/")[1].split(".szs")[0])
    dumps = sorted(f for f in os.listdir(rd) if f.startswith("ram_race_countdown"))
    if dumps:
        d = open(f"{rd}/{dumps[0]}", "rb").read()

        def r32(a):
            o = a - 0x80000000 if a < 0x90000000 else a - 0x90000000 + 0x1800000
            return struct.unpack(">I", d[o:o + 4])[0]
        rc = r32(0x809B8F68)
        players = []
        for k in range(12):
            p = rc + 0x28 + 0xF0 * k
            t = r32(p + 0x10)
            if t != 5:
                players.append({"slot": k, "type": PLAYER_TYPE.get(t, t), "vehicle": r32(p + 8),
                                "character": r32(p + 0xC)})
        s = rc + 0x20 + 0xB48
        out["rc"] = {"course": r32(s), "engine": r32(s + 4), "mode": r32(s + 8), "players": players}
        if not keep:
            for f in dumps:
                os.remove(f"{rd}/{f}")
    return out


def describe_rc(rc):
    if rc is None:
        return "RaceConfig: <no countdown RAM dump: route did not reach a race>"
    ps = ", ".join(f"{p['slot']}:{p['type']}(char={p['character']},veh={p['vehicle']})" for p in rc["players"])
    return (f"RaceConfig: mode={GAME_MODE.get(rc['mode'], rc['mode'])} engine={ENGINE.get(rc['engine'], rc['engine'])} "
            f"course=0x{rc['course']:02x}({COURSE_BY_ID.get(rc['course'], '?')}) players={len(rc['players'])} [{ps}]")


# --------------------------------------------------------------------------
# Dolphin (lockstep, GC pipe, MemoryWatcher)
# --------------------------------------------------------------------------
BTN = [(0x0100, "A"), (0x0200, "B"), (0x0400, "X"), (0x0800, "Y"), (0x1000, "START"),
       (0x0040, "L"), (0x0020, "R"), (0x0010, "Z"), (0x0008, "D_UP"), (0x0004, "D_DOWN"),
       (0x0002, "D_RIGHT"), (0x0001, "D_LEFT")]


def chain_line(c):
    return " ".join(t.upper() for t in c.split())


def stick_pipe(s):
    """GC pipe 'SET MAIN' value for a PADStatus s8 (0.5 + s/254: +-127 -> 0/1).
    The per-frame stick check in dolphin_replay_tape.py confirms the game
    floats match mktraj's PADStatus model for every frame of a ghost."""
    return 0.5 + s / 254.0


class DolphinRunner:
    def __init__(self, run_root, rksys_bytes, backend="Null", adapter=1, dump_xfb=False, sock_timeout=180):
        if backend != "Null" and adapter in FORBIDDEN_ADAPTERS:
            raise SystemExit(f"refusing Vulkan adapter {adapter}: it maps to a shared CUDA GPU (2 or 3)")
        self.rd = run_root
        self.u = f"{run_root}/user"
        if os.path.exists(run_root):
            shutil.rmtree(run_root)
        os.makedirs(run_root)
        dolphin, disc = need("MKW_DOLPHIN_BIN"), need("MKW_WBFS")
        shutil.copytree(need("MKW_TEMPLATE_DIR"), self.u)
        self.save_path = f"{self.u}/Wii/{RKSYS}"
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
        open(self.save_path, "wb").write(bytes(rksys_bytes))
        os.makedirs(f"{self.u}/MemoryWatcher", exist_ok=True)
        os.makedirs(f"{self.u}/Pipes", exist_ok=True)
        with open(f"{self.u}/MemoryWatcher/Locations.txt", "w") as f:
            f.write("\n".join(chain_line(c) for c in CHAINS) + "\n")
        self.pipe_path = f"{self.u}/Pipes/ctrl1"
        self.lock_path = f"{run_root}/lockstep"
        os.mkfifo(self.pipe_path)
        os.mkfifo(self.lock_path)
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sock.bind(f"{self.u}/MemoryWatcher/MemoryWatcher")
        self.sock.settimeout(sock_timeout)
        self.addr = {chain_line(c): i for i, c in enumerate(CHAINS)}
        self.vals = [0] * len(CHAINS)
        self.tex_dir = f"{self.u}/Dump/Textures"
        os.makedirs(self.tex_dir, exist_ok=True)
        dump = "True" if (dump_xfb and backend != "Null") else "False"
        with open(f"{self.u}/Config/GFX.ini", "w") as f:
            f.write(f"[Hardware]\nAdapter = {adapter}\n[Settings]\nBackend = {backend}\nDumpTextures = False\n"
                    f"DumpFrames = False\nDumpXFBTarget = {dump}\nDumpEFBTarget = False\n"
                    f"InternalResolution = 1\nShowFPS = False\n")
        env = dict(os.environ, DOLPHIN_LOCKSTEP=self.lock_path)
        self.log = open(f"{run_root}/dolphin.log", "w")
        self.p = subprocess.Popen(
            [dolphin, "-u", self.u, "-p", "headless", "-v", backend,
             "-C", "Dolphin.Core.CPUThread=False", "-C", "Dolphin.Core.EmulationSpeed=0",
             "-C", "Dolphin.Core.SIDevice0=6", "-C", "Dolphin.Interface.ConfirmStop=False",
             "-e", disc], env=env, stdout=self.log, stderr=subprocess.STDOUT)
        self.pipe = None
        self.lock = None
        self.state = (0, 0, 0)
        self.frame = 0

    def recv(self):
        msg = self.sock.recv(1 << 16).decode("ascii", "replace").rstrip("\x00")
        lines = msg.split("\n")
        for k in range(0, len(lines) - 1, 2):
            i = self.addr.get(lines[k].strip().upper())
            if i is not None:
                self.vals[i] = int(lines[k + 1], 16)
        self.frame += 1
        return self.vals

    def _open(self):
        if self.pipe is None:
            for _ in range(600):
                try:
                    self.pipe = os.open(self.pipe_path, os.O_WRONLY | os.O_NONBLOCK)
                    break
                except OSError:
                    time.sleep(0.05)
            else:
                raise RuntimeError("Dolphin never opened the GC pipe")
        if self.lock is None:
            self.lock = os.open(self.lock_path, os.O_WRONLY)

    def go(self, buttons, sx=0, sy=0):
        """set the pad for the next frame and release the current field"""
        self._open()
        b0, x0, y0 = self.state
        cmd = []
        for m, n in BTN:
            if (buttons ^ b0) & m:
                cmd.append(("PRESS " if buttons & m else "RELEASE ") + n)
        if (sx, sy) != (x0, y0):
            cmd.append(f"SET MAIN {stick_pipe(sx):.6f} {stick_pipe(sy):.6f}")
        if cmd:
            os.write(self.pipe, ("\n".join(cmd) + "\n").encode())
        self.state = (buttons, sx, sy)
        os.write(self.lock, b"g")

    def race_pngs(self):
        return sorted(f for f in os.listdir(self.tex_dir) if f.startswith("xfb") and f.endswith(".png"))

    def prune_pngs(self, keep_last=10):
        fs = self.race_pngs()
        for f in fs[:max(0, len(fs) - keep_last)]:
            try:
                os.remove(f"{self.tex_dir}/{f}")
            except OSError:
                pass
        return max(0, len(fs) - keep_last)

    def close(self):
        try:
            if self.lock is not None:
                os.close(self.lock)
        except OSError:
            pass
        self.p.terminate()
        try:
            self.p.wait(10)
        except subprocess.TimeoutExpired:
            self.p.kill()
        self.sock.close()
        self.log.close()


class FieldFilter:
    """some field ends read the chains through a null root (stage word > 4);
    keep the last good words for those fields"""

    def __init__(self):
        self.good = None
        self.bad = 0

    def __call__(self, vals):
        if vals[F["stage"]] > 4:
            self.bad += 1
            return list(self.good) if self.good is not None else list(vals)
        self.good = list(vals)
        return self.good


def fmt_time(w1, w2):
    """RaceManagerPlayer Timer words -> M'SS"mmm"""
    return f"{(w1 >> 16) & 0xFFFF}'{(w1 >> 8) & 0xFF:02d}\"{(w2 >> 16) & 0xFFFF:03d}"


def times(vals, prefix=""):
    g = lambda k: vals[F[prefix + k]]  # noqa: E731
    return {"official": fmt_time(g("fin_w1"), g("fin_w2"))} if prefix else {
        "official": fmt_time(g("fin_w1"), g("fin_w2")), "L1": fmt_time(g("lap1_w1"), g("lap1_w2")),
        "L2": fmt_time(g("lap2_w1"), g("lap2_w2")), "L3": fmt_time(g("lap3_w1"), g("lap3_w2"))}


def u2f(u):
    return struct.unpack(">f", struct.pack(">I", u & 0xFFFFFFFF))[0]


def encode_mp4(png_dir, pngs, out, fps=60, scale="912:684"):
    """PNG sequence (sorted names) -> H.264 MP4 via a symlinked %06d sequence"""
    seq = f"{png_dir}/_seq"
    if os.path.exists(seq):
        shutil.rmtree(seq)
    os.makedirs(seq)
    for i, p in enumerate(pngs):
        os.symlink(f"{png_dir}/{p}", f"{seq}/{i:06d}.png")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{seq}/%06d.png",
                    "-vf", f"scale={scale}:flags=lanczos", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], check=True)
    shutil.rmtree(seq, ignore_errors=True)
    return out


# --------------------------------------------------------------------------
# Closed-loop policy (PufferLib MkwPolicy + live obs shared library)
# --------------------------------------------------------------------------
_BTN5 = [0, A, R, A | R, A | L]                # 5-button policies (every pre-num_buttons checkpoint)
_BTN6 = [0, A, R, A | R, A | L, A | R | L]     # num_buttons=6: 5 = A+R+L (drift/hop while trailing)
_TRK3 = [0, UP, DOWN]


def action_pad(x, yi, bi, ti):
    """factored action (x 0..14, y 0..14, buttons 0..5, trick 0..2) -> GC pad (mkw_pad.h).
    Buttons 0..4 are the 5-button table; 5 = A+R+L (0x0160); out of range clamps like mkw_pad.h."""
    sx, sy = level_s8(int(x), int(yi))
    bi = min(max(int(bi), 0), len(_BTN6) - 1)
    return _BTN6[bi] | _TRK3[int(ti)], int(sx), int(sy)


EGO_OBS_DIM = 248   # obs66 + kcl144 + prev_act38 (mkw_ego_obs.h)
GP12_OBS_DIM = 290  # ego 248 + 42 gp12 extras (mkw_gp12_obs.h)
ACT_SIZES = [15, 15, 5, 3]
ACT_SIZES_BTN6 = [15, 15, 6, 3]
# MKWii item slot ids (809BEE20 14 8C); 20 = empty slot
ITEM_NAMES = {0: "green_shell", 1: "red_shell", 2: "banana", 3: "fake_item_box", 4: "mushroom",
              5: "triple_mushroom", 6: "bob-omb", 7: "blue_shell", 8: "lightning", 9: "star",
              10: "golden_mushroom", 11: "mega_mushroom", 12: "blooper", 13: "pow", 14: "thundercloud",
              15: "bullet_bill", 16: "triple_green", 17: "triple_red", 18: "triple_banana", 20: "none"}
ITEM_NONE = 20
GP_POINTS = [15, 12, 10, 8, 7, 6, 5, 4, 3, 2, 1, 0]
_TRAILABLE = {0, 1, 2, 3, 6}   # held behind while L is down (race12 r12_item_trailable)
_TRIPLE = {16, 17, 18}         # trail after the first L press (race12 r12_item_triple)


def s32(u):
    u &= 0xFFFFFFFF
    return u - (1 << 32) if u & 0x80000000 else u


def item_slot(vals):
    """(item id, count) for player 0; id 20 (none) for an empty or unreadable slot."""
    it, n = s32(vals[F["item_id"]]), s32(vals[F["item_count"]])
    if it not in ITEM_NAMES or n <= 0:
        return ITEM_NONE, 0
    return it, n


def gp_opponents(vals):
    """11 x 7 opponent rows {pos_x, pos_y, pos_z, vel_x, vel_z, race_completion,
    rank} for players 1..11. Slots whose RaceConfig type is 5 (none) stay all
    zero, which libmkw_live_obs_gp12 treats as absent."""
    rows = []
    for p in GP_OPPONENTS:
        if vals[F[f"rc_type{p}"]] == 5:
            rows.append([0.0] * 7)
            continue
        g = lambda k: vals[F[f"opp{p}_{k}"]]  # noqa: E731
        rows.append([u2f(g("pos_x")), u2f(g("pos_y")), u2f(g("pos_z")), u2f(g("vel_x")), u2f(g("vel_z")),
                     u2f(g("comp")), float((g("pos_word") >> 24) & 0xFF)])
    return rows


def szs_name(course):
    """'senior_course', 'Race/Course/senior_course.szs', 'dc', 0x09 -> 'senior_course'"""
    s = os.path.basename(str(course).strip())
    if s.endswith(".szs"):
        s = s[:-4]
    try:
        return course_lookup(s)["szs"]
    except KeyError:
        return s


class LiveObsBridge:
    """raw MemoryWatcher words -> policy observation.

    ego ABI (libmkw_live_obs_ego.so exports mkwlo_open): obs() returns the
    full 248 floats, prev-action one-hot included, from the same
    mkw_ego_obs_write() the PufferLib env and eval_matrix.py call.
    legacy ABI (live_obs_open): obs() returns 210 floats; the caller appends
    the 38-float prev-action one-hot."""

    def __init__(self, lib_path, course_szs):
        import ctypes as C
        import numpy as np
        self.C = C
        self.path = lib_path
        self.lib = L = C.CDLL(lib_path)
        try:
            L.mkwlo_open
            self.ego = True
        except AttributeError:
            self.ego = False
        if self.ego:
            L.mkwlo_open.restype = C.c_void_p
            L.mkwlo_open.argtypes = [C.c_char_p, C.c_int, C.c_int]
            L.mkwlo_close.argtypes = [C.c_void_p]
            L.mkwlo_close.restype = None
            L.mkwlo_course_name.restype = C.c_char_p
            L.mkwlo_course_name.argtypes = [C.c_int]
            L.mkwlo_obs_batch.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_void_p, C.c_void_p,
                                          C.c_void_p, C.c_void_p]
            L.mkwlo_obs_batch.restype = None
            L.mkwlo_factored_pad.argtypes = [C.c_int] * 4 + [C.c_void_p] * 3
            L.mkwlo_factored_pad.restype = None
            nf, od = L.mkwlo_n_fields(), L.mkwlo_obs_dim()
            if nf != N_RAW or od != EGO_OBS_DIM:
                raise RuntimeError(f"{lib_path}: mkwlo_n_fields={nf} obs_dim={od}, "
                                   f"expected {N_RAW}/{EGO_OBS_DIM}")
            self.course_ids = {L.mkwlo_course_name(i).decode(): i for i in range(42)}
            self.dim = EGO_OBS_DIM
            # lockstep-batch-of-1 buffers, laid out exactly as eval_matrix.eval_cell
            self.raws = np.zeros((1, N_RAW), np.uint32)
            self.mir = np.zeros(1, np.int32)
            self.has_prev = np.zeros(1, np.int32)
            self.prev = np.zeros((1, 4), np.int32)
            self.out = np.zeros((1, EGO_OBS_DIM), np.float32)
        else:
            L.live_obs_open.argtypes = [C.c_char_p, C.c_char_p]
            L.live_obs_open.restype = C.c_void_p
            L.live_obs_compute.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p]
            L.live_obs_compute.restype = None
            L.live_obs_close.argtypes = [C.c_void_p]
            L.live_obs_close.restype = None
            self.raw = (C.c_uint32 * N_RAW)()
            self.dim = 210
            self.out = np.zeros(210, dtype=np.float32)
        self.ctx = None
        self.szs = None
        self.course_id = None
        self.switch(course_szs)

    def switch(self, course_szs):
        szs = szs_name(course_szs)
        if szs == self.szs:
            return
        self.close()
        if self.ego:
            if szs not in self.course_ids:
                raise RuntimeError(f"{self.path}: no mkwlo course named {szs!r}")
            cid = self.course_ids[szs]
            self.ctx = self.lib.mkwlo_open(DISC_ROOT.encode(), cid, 1)
            self.course_id = cid
        else:
            self.ctx = self.lib.live_obs_open(DISC_ROOT.encode(), szs.encode())
        if not self.ctx:
            raise RuntimeError(f"live obs open failed for {szs} ({self.path})")
        self.szs = szs

    def obs(self, vals, has_prev=0, prev_act=None):
        """ego: 248 floats (prev one-hot from has_prev/prev_act inside the lib);
        legacy: 210 floats (prev ignored). Returns the lib's buffer (copy to keep)."""
        if self.ego:
            for i in range(N_RAW):
                self.raws[0, i] = vals[i] & 0xFFFFFFFF
            self.has_prev[0] = 1 if has_prev else 0
            self.prev[0] = prev_act if prev_act is not None else 0
            self.lib.mkwlo_obs_batch(self.ctx, self.raws.ctypes.data, 1, self.mir.ctypes.data,
                                     self.has_prev.ctypes.data, self.prev.ctypes.data, self.out.ctypes.data)
            return self.out[0]
        for i in range(N_RAW):
            self.raw[i] = vals[i] & 0xFFFFFFFF
        self.lib.live_obs_compute(self.ctx, self.C.byref(self.raw), self.out.ctypes.data_as(self.C.c_void_p))
        return self.out

    def check_action_pad(self, n_buttons=5):
        """action_pad() vs the lib's mkw_factored_pad (MKW_STICK_S8 + BTN + TRK)
        for all 15*15*n_buttons*3 actions; returns the mismatch count (ego ABI only)."""
        if not self.ego:
            return None
        C = self.C
        b, x, y = C.c_uint16(), C.c_int8(), C.c_int8()
        bad = 0
        for ax in range(15):
            for ay in range(15):
                for ab in range(n_buttons):
                    for at in range(3):
                        self.lib.mkwlo_factored_pad(ax, ay, ab, at, C.byref(b), C.byref(x), C.byref(y))
                        bad += action_pad(ax, ay, ab, at) != (b.value, x.value, y.value)
        return bad

    def close(self):
        if self.ctx:
            (self.lib.mkwlo_close if self.ego else self.lib.live_obs_close)(self.ctx)
            self.ctx = None
            self.szs = None
            self.course_id = None


class Gp12LiveBridge:
    """raw MemoryWatcher words + 11 opponent rows -> 290-float gp12 observation
    through libmkw_live_obs_gp12.so (mkwlo_gp12_* ABI), the same
    mkw_gp12_fill_extra42() the PufferLib gp12_mode=1 env calls. The draft
    counter lives in the lib (reset() at every countdown, one live_step per
    race frame). Not readable live (no RAM chain yet) and fed as 0:
    invincibility, stun and incoming-threat; trailing is derived from the
    pad (see PolicyDriver)."""

    ego = True

    def __init__(self, lib_path, course_szs):
        import ctypes as C
        import numpy as np
        self.C, self.np = C, np
        self.path = lib_path
        self.lib = L = C.CDLL(lib_path)
        _p, _i = C.c_void_p, C.c_int
        for name, res, argt in [
            ("mkwlo_gp12_open", _p, [C.c_char_p, _i, _i]), ("mkwlo_gp12_close", None, [_p]),
            ("mkwlo_gp12_reset", None, [_p]), ("mkwlo_gp12_course_name", C.c_char_p, [_i]),
            ("mkwlo_gp12_num_item_boxes", _i, [_p]),
            ("mkwlo_gp12_live_step", _i, [_p, _p, _i, _i, _i, _i, C.c_float, _p, _i, _i, _i, _p, _p]),
            ("mkwlo_gp12_factored_pad", None, [_i] * 4 + [_p] * 3),
        ]:
            fn = getattr(L, name)
            fn.restype, fn.argtypes = res, argt
        nf, od = L.mkwlo_gp12_n_fields(), L.mkwlo_gp12_obs_dim()
        if nf != N_RAW or od != GP12_OBS_DIM:
            raise RuntimeError(f"{lib_path}: mkwlo_gp12_n_fields={nf} obs_dim={od}, expected {N_RAW}/{GP12_OBS_DIM}")
        self.course_ids = {}
        for i in range(42):
            nm = L.mkwlo_gp12_course_name(i)
            if nm:
                self.course_ids[nm.decode()] = i
        self.dim = GP12_OBS_DIM
        self.raw = np.zeros(N_RAW, np.uint32)
        self.opp = np.zeros((len(GP_OPPONENTS), 7), np.float32)
        self.prev = np.zeros(4, np.int32)
        self.out = np.zeros(GP12_OBS_DIM, np.float32)
        self.draft = 0
        self.n_boxes = 0
        self.ctx = None
        self.szs = None
        self.course_id = None
        self.switch(course_szs)

    def switch(self, course_szs):
        szs = szs_name(course_szs)
        if szs == self.szs:
            return
        self.close()
        if szs not in self.course_ids:
            raise RuntimeError(f"{self.path}: no mkwlo_gp12 course named {szs!r}")
        cid = self.course_ids[szs]
        self.ctx = self.lib.mkwlo_gp12_open(DISC_ROOT.encode(), cid, 1)
        if not self.ctx:
            raise RuntimeError(f"gp12 live obs open failed for {szs} ({self.path})")
        self.szs, self.course_id = szs, cid
        self.n_boxes = self.lib.mkwlo_gp12_num_item_boxes(self.ctx)

    def reset(self):
        if self.ctx:
            self.lib.mkwlo_gp12_reset(self.ctx)
        self.draft = 0

    def obs(self, vals, has_prev=0, prev_act=None, trailing=0):
        for i in range(N_RAW):
            self.raw[i] = vals[i] & 0xFFFFFFFF
        self.opp[:] = gp_opponents(vals)
        self.prev[:] = prev_act if prev_act is not None else 0
        rank = (vals[F["position_word"]] >> 24) & 0xFF
        self.draft = self.lib.mkwlo_gp12_live_step(
            self.ctx, self.raw.ctypes.data, int(rank), int(trailing), 0, 0, 0.0, self.opp.ctypes.data,
            len(self.opp), 0, 1 if has_prev else 0, self.prev.ctypes.data, self.out.ctypes.data)
        return self.out

    def check_action_pad(self, n_buttons=5):
        """action_pad() vs mkwlo_gp12_factored_pad over 15*15*n_buttons*3 actions
        (n_buttons=6 needs a lib built with A+R+L, else button 5 mismatches)."""
        C = self.C
        b, x, y = C.c_uint16(), C.c_int8(), C.c_int8()
        bad = 0
        for ax in range(15):
            for ay in range(15):
                for ab in range(n_buttons):
                    for at in range(3):
                        self.lib.mkwlo_gp12_factored_pad(ax, ay, ab, at, C.byref(b), C.byref(x), C.byref(y))
                        bad += action_pad(ax, ay, ab, at) != (b.value, x.value, y.value)
        return bad

    def close(self):
        if self.ctx:
            self.lib.mkwlo_gp12_close(self.ctx)
            self.ctx = None
            self.szs = None
            self.course_id = None


def infer_policy_spec(n_floats, hidden=None, layers=None):
    """(obs_dim, hidden, layers, act_sizes) of an MkwPolicy .bin from its float count:
    1719808 -> (248, 512, 2, [15,15,5,3]) solo ego policy, 1741312 -> (290, 512, 2, [15,15,5,3])
    gp12, 1741824 -> (290, 512, 2, [15,15,6,3]) gp12 with A+R+L. General h / layers are
    solved from the same formula."""
    fits = []
    for acts in (ACT_SIZES, ACT_SIZES_BTN6):
        for od in (EGO_OBS_DIM, GP12_OBS_DIM):
            try:
                fits.append((od,) + infer_policy_shape(n_floats, od, hidden, layers, acts) + (list(acts),))
            except ValueError:
                pass
    if len(fits) != 1:
        raise ValueError(f"{n_floats} floats: {'no' if not fits else 'ambiguous'} MkwPolicy shape "
                         f"for obs_dim 248/290 x 5/6 buttons {fits}")
    return fits[0]


def infer_obs_dim(n_floats, hidden=None, layers=None):
    """(obs_dim, hidden, layers) of an MkwPolicy .bin (see infer_policy_spec)."""
    return infer_policy_spec(n_floats, hidden, layers)[:3]


def infer_policy_shape(n_floats, obs_dim=EGO_OBS_DIM, hidden=None, layers=None, act_sizes=ACT_SIZES):
    """MkwPolicy .bin float count = obs*h + h*(sum(act_sizes)+1) + layers*3*h^2
    (bias-free encoder, decoder, MinGRU layers). Solves for hidden given the
    layer count (default 2): 466688 -> (256, 2), 1719808 -> (512, 2)."""
    lin = obs_dim + sum(act_sizes) + 1
    if hidden:
        for L in ([layers] if layers else range(1, 9)):
            if lin * hidden + 3 * L * hidden * hidden == n_floats:
                return hidden, L
        raise ValueError(f"{n_floats} floats do not fit hidden={hidden} layers={layers}")
    for L in ([layers] if layers else [2, 1, 3, 4]):
        disc = lin * lin + 12 * L * n_floats
        r = int(round(disc ** 0.5))
        for rr in (r - 1, r, r + 1):
            if rr * rr == disc and (rr - lin) % (6 * L) == 0:
                h = (rr - lin) // (6 * L)
                if h > 0 and lin * h + 3 * L * h * h == n_floats:
                    return h, L
    raise ValueError(f"cannot infer MkwPolicy shape from {n_floats} floats (layers={layers})")


def import_policy_module():
    root = need("MKW_POLICY_ROOT")
    if root not in sys.path:
        sys.path.insert(0, root)
    from ocean.mkw.diagnose_policy import MkwPolicy, load_bin_into_policy
    return MkwPolicy, load_bin_into_policy


class PolicyDriver:
    """MkwPolicy closed loop: one decision per game frame keyed to the race
    timer. With the ego ABI it mirrors eval_matrix.eval_cell for one episode:
    obs(raw, mirrored=0, has_prev, prev[4]) -> policy.step -> argmax or
    multinomial(softmax) with a seeded torch.Generator -> prev = action,
    has_prev = 1. reset() (call at every countdown) zeroes the MinGRU state,
    has_prev and prev, and the RNG is reseeded so each race is reproducible."""

    def __init__(self, weights, obs_lib, course_szs, det=False, seed=7, hidden=None, layers=None,
                 threads=1, trace=False):
        import numpy as np
        self.np, self.torch = np, None
        import hashlib
        import tempfile
        # snapshot the bytes once: a training run may rewrite latest.bin mid-load
        blob = open(weights, "rb").read()
        self.sha256 = hashlib.sha256(blob).hexdigest()
        # 248-dim solo (ego_obs=1) or 290-dim 12-player GP (gp12_mode=1), 5 or 6 buttons, from the size
        self.obs_dim, self.hidden, self.layers, self.act_sizes = infer_policy_spec(len(blob) // 4, hidden, layers)
        self.n_buttons = self.act_sizes[2]
        self.gp12 = self.obs_dim == GP12_OBS_DIM
        if obs_lib is None:
            obs_lib = default_obs_lib(self.obs_dim)
        if POLICY_ROOT:
            import torch
            MkwPolicy, load_bin_into_policy = import_policy_module()
            torch.set_num_threads(threads)
            self.torch = torch
            self.pol = MkwPolicy(obs_dim=self.obs_dim, hidden_size=self.hidden, num_layers=self.layers,
                                 act_sizes=self.act_sizes)
            with tempfile.NamedTemporaryFile(dir=CACHE, suffix=".bin") as tf:
                tf.write(blob)
                tf.flush()
                load_bin_into_policy(self.pol, tf.name)
            self.pol.eval()
        else:
            from numpy_policy import Policy
            self.pol = Policy(blob, self.obs_dim, self.hidden, self.layers, self.act_sizes)
        self.weights = weights
        self.det = det
        self.seed = seed
        self.gen = self.torch.Generator(device="cpu") if self.torch else None
        self.bridge = Gp12LiveBridge(obs_lib, course_szs) if self.gp12 else LiveObsBridge(obs_lib, course_szs)
        if self.bridge.dim + (0 if self.bridge.ego else 38) != self.obs_dim:
            raise SystemExit(f"[policy] {weights} is a {self.obs_dim}-dim policy but {obs_lib} "
                             f"produces {self.bridge.dim} floats (set MKW_OBS_LIB_GP12 / --obs-lib)")
        self.trace_on = trace
        self.trace = []
        self.decisions = 0
        self.btn_counts = [0] * self.n_buttons   # decisions per button index (whole run)
        self.pad_btn_counts = {}                 # sent pad button word -> decisions
        self.trail_decisions = 0                 # decisions with trailing == 1 (gp12)
        self.reset()

    def describe(self):
        abi = ("mkwlo_gp12 (gp12_mode=1, 290 = ego 248 + 42 GP)" if self.gp12 else
               "mkwlo (ego_obs=1, 248 incl prev)" if self.bridge.ego else "live_obs (210+38)")
        return (f"MkwPolicy obs_dim={self.obs_dim} hidden={self.hidden} layers={self.layers} "
                f"act_sizes={self.act_sizes} weights={self.weights} sha256={self.sha256[:16]} "
                f"obs_lib={self.bridge.path} abi={abi} "
                f"course={self.bridge.szs}"
                f"{'' if self.bridge.course_id is None else f' (mkwlo id {self.bridge.course_id})'} "
                f"{'det' if self.det else f'stochastic seed={self.seed}'}")

    def reset(self):
        np = self.np
        if self.torch:
            self.h = self.pol.initial_state(1, self.torch.device("cpu"))
            self.gen.manual_seed(self.seed)
        else:
            self.h = self.pol.state
            self.h.fill(0)
            self.gen = np.random.default_rng(self.seed)
        self.has_prev = 0
        self.prev_act = np.zeros(4, np.int32)
        self.prev = np.zeros(38, dtype=np.float32)  # legacy-ABI one-hot
        self.last_T = None
        self.pad = (0, 0, 0)
        self.act = None
        self.triple_out = False
        self.trailing = 0
        if self.gp12:
            self.bridge.reset()

    def _trailing(self, vals):
        """Held-item trailing, derived from player 0's own pad (no RAM chain):
        a trailable item (shell, banana, fake box, bob-omb) trails while L is
        down; a triple trails after its first L press, like race12."""
        it, _ = item_slot(vals)
        held_l = bool(self.pad[0] & L)
        if it in _TRIPLE:
            self.triple_out = self.triple_out or held_l
            return int(self.triple_out)
        self.triple_out = False
        return int(it in _TRAILABLE and held_l)

    def step(self, vals):
        np, torch = self.np, self.torch
        T = vals[F["race_timer"]]
        if T == self.last_T:
            return self.pad
        if self.gp12:
            self.trailing = self._trailing(vals)
            o = self.bridge.obs(vals, self.has_prev, self.prev_act, self.trailing)
        elif self.bridge.ego:
            o = self.bridge.obs(vals, self.has_prev, self.prev_act)
        else:
            o = np.concatenate([self.bridge.obs(vals), self.prev])
        if self.trace_on:
            self.trace_course = self.bridge.szs
            self.trace.append((T,[v & 0xFFFFFFFF for v in vals[:N_RAW]], self.has_prev, self.prev_act.copy(),
                               np.array(o, np.float32)))
        if torch:
            heads, _, self.h = self.pol.step(torch.from_numpy(np.array(o, np.float32)).unsqueeze(0), self.h)
            if self.det:
                a = [int(lg.argmax(-1)[0]) for lg in heads]
            else:
                a = [int(torch.multinomial(torch.softmax(lg, -1), 1, generator=self.gen)[0, 0]) for lg in heads]
        else:
            a = self.pol.actions(o, self.gen, self.det)
        if self.trace_on:
            self.trace[-1] = self.trace[-1] + (np.array(a, np.int32),)
        self.prev_act[:] = a
        self.has_prev = 1
        self.prev[:] = 0
        self.prev[a[0]] = 1
        self.prev[15 + a[1]] = 1
        if a[2] >= 5:  # A+R+L sets both A+R and A+L (mkw_prev_btn_write)
            self.prev[33] = self.prev[34] = 1
        else:
            self.prev[30 + a[2]] = 1
        self.prev[35 + a[3]] = 1
        self.act = a
        self.pad = action_pad(*a)
        self.last_T = T
        self.decisions += 1
        self.btn_counts[a[2]] += 1
        bw = self.pad[0] & ~(UP | DOWN)
        self.pad_btn_counts[bw] = self.pad_btn_counts.get(bw, 0) + 1
        self.trail_decisions += int(self.trailing)
        return self.pad

    def usage(self):
        """One-line button usage summary (A+R+L = button 5 on 6-button policies)."""
        names = ["none", "A", "R", "A+R", "A+L", "A+R+L"][:self.n_buttons]
        n = max(1, self.decisions)
        btn = " ".join(f"{nm}={c / n:.3f}" for nm, c in zip(names, self.btn_counts))
        pads = " ".join(f"0x{k:04x}:{v}" for k, v in sorted(self.pad_btn_counts.items()))
        return (f"{self.decisions} decisions, buttons {btn}; pad button words {pads}; "
                f"trailing decisions={self.trail_decisions}")

    def save_trace(self, path):
        np = self.np
        if not self.trace:
            return None
        np.savez(path, timer=np.array([t[0] for t in self.trace], np.int64),
                 raw=np.array([t[1] for t in self.trace], np.uint32),
                 has_prev=np.array([t[2] for t in self.trace], np.int32),
                 prev=np.stack([t[3] for t in self.trace]), obs=np.stack([t[4] for t in self.trace]),
                 act=np.stack([t[5] for t in self.trace]), course=str(self.trace_course), det=int(self.det),
                 seed=self.seed, hidden=self.hidden, layers=self.layers, weights_sha256=self.sha256)
        return path

    def close(self):
        self.bridge.close()


def default_obs_lib(obs_dim=EGO_OBS_DIM):
    """248: MKW_OBS_LIB, else MKW_POLICY_ROOT/build/mkw/libmkw_live_obs_ego.so.
    290: MKW_OBS_LIB_GP12, else MKW_POLICY_ROOT/build/mkw/libmkw_live_obs_gp12.so."""
    var, so = (("MKW_OBS_LIB_GP12", "libmkw_live_obs_gp12.so") if obs_dim == GP12_OBS_DIM
               else ("MKW_OBS_LIB", "libmkw_live_obs_ego.so"))
    if _env(var):
        return need(var)
    if POLICY_ROOT:
        p = f"{POLICY_ROOT}/build/mkw/{so}"
        if os.path.exists(p):
            return p
    local = REPO_ROOT / "out/lib/libblueshell.so"
    return str(local) if local.exists() else need(var)

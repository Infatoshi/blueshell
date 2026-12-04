"""Live head-to-head ghost race in Dolphin: player 0 (pad tape or closed-loop
MkwPolicy) vs a ghost racing on screen at the same time.

  # vs an injected human ghost (.rkg goes into the license's PB ghost slot)
  python dolphin_ghost_race.py --rkg mc-rta-0-46-553.rkg --tape my_tape.txt --out-full vs.mp4
  # vs the built-in Nintendo staff ghost on any course
  python dolphin_ghost_race.py --staff --course rainbow_course --weights best.bin --obs-lib libmkw_live_obs_ego.so
  # route check only (boot_pgo4, ~5 s, no GPU): proves Race Ghost mode + both players load
  python dolphin_ghost_race.py --rkg mc-rta-0-46-553.rkg --driver funky --vehicle spear --boot-only

Menu facts (verified in boot_pgo4 from RaceConfig at the countdown):
  TT course page 113: option 0 = Race Ghost, 1 = Watch Replay, 2 = Solo.
  Option 0 with no card change races the staff ghost (RaceConfig player 1 type 3).
  With a PB ghost saved, RIGHT flips the ghost card and DOWN returns focus to
  'Race Ghost'; A then races that ghost.
The .rkg is stored the way the game itself saves a PB ghost (Dolphin save
diff): uncompressed RKG at 0x28000 + slot * 0x2800 (slot = M.PB_SLOT[course],
a per-course table recovered by slot scans; not the menu order),
CRC32 of the slot at +0x27FC, slot bit set in RKPD +0x04/+0x0C/+0x10, file
CRC32 at 0x27FFC. Run with the cleanroom venv when using --weights.
"""
import argparse
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mkw_demo_common as M  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--rkg", help="ghost to inject and race")
    g.add_argument("--staff", action="store_true", help="race the built-in Nintendo staff ghost")
    ap.add_argument("--course", help="course (default: the .rkg's course / the tape's course)")
    d = ap.add_mutually_exclusive_group()
    d.add_argument("--tape", help="player 0 raw pad tape (cuda/mkw_search format)")
    d.add_argument("--weights", help="player 0 closed-loop MkwPolicy .bin")
    ap.add_argument("--obs-lib", default=None, help="live obs .so (default: libmkw_live_obs_ego.so if built)")
    ap.add_argument("--det", action="store_true", help="argmax policy actions")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--driver", default=None)
    ap.add_argument("--vehicle", default=None)
    ap.add_argument("--drift", default=None)
    ap.add_argument("--combo", choices=sorted(M.COMBOS), default=None, help="preset driver/vehicle/drift")
    ap.add_argument("--frames", type=int, default=12000)
    ap.add_argument("--post-finish", type=int, default=None)
    ap.add_argument("--out-full", default="")
    ap.add_argument("--adapter", type=int, default=1, choices=[1, 2])
    ap.add_argument("--dry-run", action="store_true", help="Null backend (no GPU, no video)")
    ap.add_argument("--boot-only", action="store_true", help="verify the route in boot_pgo4 and exit")
    ap.add_argument("--name", default=None)
    ap.add_argument("--force", action="store_true", help="run Dolphin even if the boot_pgo4 route check fails")
    args = ap.parse_args()

    meta, pads = ({}, None)
    if args.tape:
        meta, pads = M.read_tape(args.tape)
    ghost_h = None
    if args.rkg:
        ghost_h = M.rkg_load(args.rkg)[0]
    course = args.course or (M.COURSE_BY_ID[ghost_h["course_id"]] if ghost_h else None) or meta.get("course")
    if not course:
        raise SystemExit("need --course (or a .rkg / tape that names one)")
    co = M.course_lookup(course)
    if ghost_h and ghost_h["course_id"] != co["id"]:
        raise SystemExit(f"ghost is for course 0x{ghost_h['course_id']:02x}, not {co['szs']}")
    if args.combo:
        ch, veh, auto = M.COMBOS[args.combo]
    else:
        ch = M.char_lookup(args.driver or meta.get("driver", "funky_kong"))
        veh = M.vehicle_lookup(args.vehicle or meta.get("vehicle", "flame_runner"))
        auto = M.parse_drift(args.drift if args.drift is not None else meta.get("drift", "0"))
    if not (args.tape or args.weights or args.boot_only):
        raise SystemExit("player 0 needs --tape or --weights (or use --boot-only)")
    name = args.name or f"ghost_{co['szs']}_{os.getpid()}"

    rksys = M.allcups_rksys()
    moves = ()
    if args.rkg:
        info = M.inject_pb_ghost(rksys, args.rkg)
        moves = ("RIGHT", "DOWN")
        print(f"[ghost] injected {os.path.basename(args.rkg)} time={M.fmt_mst(ghost_h['time'])} "
              f"char={M.CHARACTERS[ghost_h['character']][0]}({ghost_h['character']}) "
              f"veh={M.VEHICLES[ghost_h['vehicle']]}({ghost_h['vehicle']}) -> PB slot {info['slot']} "
              f"@0x{info['offset']:05x}", flush=True)
    else:
        print(f"[ghost] Nintendo staff ghost on {co['szs']}", flush=True)
    print(f"[combo] player0 driver={M.CHARACTERS[ch][0]}({ch}) vehicle={M.VEHICLES[veh]}({veh}) "
          f"drift={'auto' if auto else 'manual'} course={co['szs']}", flush=True)

    route = M.tt_route(ch, veh, auto, co["szs"], ghost=True, ghost_moves=moves)
    b = M.boot_route(name, route, rksys, secs=40)
    print(f"[route] boot_pgo4 {b['elapsed']:.1f}s, {len(b['sched'])} pad transitions, course szs={b['szs'][:1]}",
          flush=True)
    for ln in b["ui"][-4:]:
        print(f"[route]   {ln}", flush=True)
    for ln in b["race"]:
        if "countdown start" in ln:
            print(f"[route]   {ln}", flush=True)
    print(f"[route] {M.describe_rc(b['rc'])}", flush=True)
    rc = b["rc"]
    ok = rc is not None and rc["mode"] == 2 and len(rc["players"]) == 2 and rc["players"][0]["type"] == "local" \
        and rc["players"][0]["character"] == ch and rc["players"][0]["vehicle"] == veh \
        and rc["players"][1]["type"] == "ghost"
    if ok and ghost_h:
        ok = rc["players"][1]["character"] == ghost_h["character"] and rc["players"][1]["vehicle"] == ghost_h["vehicle"]
    shutil.rmtree(b["dir"], ignore_errors=True)
    if not ok:
        msg = ("[route] FAIL: race-a-ghost route did not load player 0 + the requested ghost in boot_pgo4 "
               "(last UI section above; section 0x11 = the recompile rejected the ghost)")
        if not args.force:
            raise SystemExit(msg)
        print(msg + "; --force: continuing in Dolphin", flush=True)
    else:
        print("[route] PASS: Time Trial 'Race Ghost' mode, player 0 local + player 1 ghost loaded", flush=True)
    if args.boot_only:
        return

    backend = "Null" if args.dry_run else "Vulkan"
    dump = not args.dry_run and bool(args.out_full)
    post_finish = args.post_finish if args.post_finish is not None else (30 if args.dry_run else 180)
    driver = None
    if args.weights:
        driver = M.PolicyDriver(args.weights, args.obs_lib or M.default_obs_lib(), co["szs"], det=args.det,
                                seed=args.seed)
    run_root = f"{M.CACHE}/mkw_demo_{name}"
    dol = M.DolphinRunner(run_root, rksys, backend=backend, adapter=args.adapter, dump_xfb=dump)
    filt = M.FieldFilter()
    si, cur = 0, (0, 0, 0)
    race_start = finish_field = ghost_fin = ghost_T = player_T = None
    res = {}
    menu_limit = b["sched"][-1][0] + 2400 if b["sched"] else 9000
    t0 = time.time()
    try:
        while True:
            vals = filt(dol.recv())
            f = dol.frame
            stage, T = vals[M.F["stage"]], vals[M.F["race_timer"]]
            if race_start is None and stage == 1 and T <= 2:
                race_start = f - T
                pruned = dol.prune_pngs() if dump else 0
                types = [M.PLAYER_TYPE.get(vals[M.F[f'rc_type{k}']], '?') for k in range(2)]
                print(f"[dolphin] race_start field={race_start} mode={M.GAME_MODE.get(vals[M.F['rc_mode']])} "
                      f"course=0x{vals[M.F['rc_course']]:02x} player types={types} menu_pngs_deleted={pruned} "
                      f"({time.time() - t0:.1f}s)", flush=True)
            if race_start is None:
                if dump and f % 300 == 0:
                    dol.prune_pngs()  # menus: keep disk use flat
                while si < len(sched_of(b)) and sched_of(b)[si][0] <= f:
                    cur = sched_of(b)[si][1:]
                    si += 1
                pad = cur
            else:
                if ghost_fin is None and vals[M.F["p1_rmp_flags"]] & 2:
                    ghost_fin = M.times(vals, "p1_")["official"]
                    ghost_T = T
                    print(f"[dolphin] ghost crossed the line at race_timer {T}", flush=True)
                if finish_field is None and stage == 4:
                    finish_field = f
                    player_T = T
                    res = M.times(vals)
                    print(f"[dolphin] PLAYER FINISHED race_timer={T} official={res['official']} "
                          f"(L1={res['L1']} L2={res['L2']} L3={res['L3']})", flush=True)
                if finish_field is not None:
                    pad = (0, 0, 0)
                elif pads is not None:
                    pad = pads.get(T, (0, 0, 0))
                else:
                    pad = driver.step(vals) if stage >= 1 else (0, 0, 0)
                if T % 600 == 0 and finish_field is None and stage >= 1 and T != getattr(main, "_lastp", -1):
                    main._lastp = T
                    print(f"[progress] T={T} player comp={M.u2f(vals[M.F['race_completion']]):.3f} "
                          f"ghost comp={M.u2f(vals[M.F['p1_completion']]):.3f}", flush=True)
            if finish_field is not None and f - finish_field >= post_finish:
                break
            if race_start is not None and f - race_start > args.frames:
                print(f"[dolphin] stopping at --frames {args.frames}", flush=True)
                break
            if race_start is None and f > menu_limit:
                print(f"[dolphin] no countdown by field {f} (menu ends at {b['sched'][-1][0]}): giving up", flush=True)
                break
            dol.go(*pad)
        if ghost_fin is not None:
            ghost_fin = M.times(vals, "p1_")["official"]  # settled value, read after the post-finish window
    finally:
        dol.close()
        if driver:
            driver.close()
    print(f"[dolphin] {dol.frame} fields in {time.time() - t0:.1f}s", flush=True)
    if race_start is None:
        print("[result] FAIL: Dolphin never reached the countdown (ghost rejected or route desync)", flush=True)
    if res:
        # winner by the frame each kart crossed the line (the ghost's RaceManagerPlayer
        # finish word reads ~11 ms above its .rkg time even on identical inputs, so it
        # is printed for reference only)
        if ghost_T is None or player_T < ghost_T:
            verdict = "PLAYER WINS"
        elif player_T == ghost_T:
            verdict = "same finish frame (dead heat)"
        else:
            verdict = "GHOST WINS"
        gtxt = f"ghost .rkg time {M.fmt_mst(ghost_h['time'])}, " if ghost_h else ""
        print(f"[result] player {res['official']} (race_timer {player_T}) vs ghost race_timer "
              f"{ghost_T if ghost_T is not None else 'not finished'} ({gtxt}ghost RAM word {ghost_fin}): {verdict}",
              flush=True)
    if dump:
        pngs = dol.race_pngs()
        if pngs:
            M.encode_mp4(dol.tex_dir, pngs, args.out_full)
            print(f"[video] wrote {args.out_full} ({len(pngs)} frames, {os.path.getsize(args.out_full) / 1e6:.2f} MB)",
                  flush=True)
    shutil.rmtree(run_root, ignore_errors=True)


def sched_of(b):
    return b["sched"]


if __name__ == "__main__":
    main()

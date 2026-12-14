"""Live 12-racer 150cc Grand Prix in Dolphin, player 0 driven closed-loop by an
MkwPolicy; reports live placement, item pickups/uses, official times and cup
points (15-12-10-8-7-6-5-4-3-2-1-0).

The policy's input width and button count are read from the .bin size: a
248-dim solo policy (1,719,808 floats at h=512) uses libmkw_live_obs_ego.so; a
290-dim 12-player GP policy (1,741,312 floats, 5 buttons; 1,741,824 floats,
6 buttons with 5 = A+R+L 0x0160) uses libmkw_live_obs_gp12.so
(MKW_OBS_LIB_GP12, else MKW_POLICY_ROOT/build/mkw/), fed every frame with the
11 opponents' position / velocity / race completion / placement from
MemoryWatcher. Item trailing is inferred from player 0's own pad (L bit), so
A+L and A+R+L both hold a trailed item.

  python dolphin_gp_150cc.py --cup mushroom --combo funky_flame_runner \
      --weights best.bin --obs-lib libmkw_live_obs_ego.so --races 4 --out-full gp_mushroom.mp4
  python dolphin_gp_150cc.py --cup star --boot-only            # route check in boot_pgo4 (~5 s, no GPU)
  python dolphin_gp_150cc.py --cup star --weights best.bin --dry-run --frames 600   # Null backend smoke

Route (verified in boot_pgo4 RaceConfig): Single Player -> Grand Prix (top
item) -> engine page (DOWN x2 = 150cc) -> character -> vehicle -> drift ->
cup (2 x 4 grid) -> OK. Race 1 loads with 12 players (slot 0 local, 11 CPU).
Between races the script taps A (3 of every 40 fields) through the results
until the next countdown, switches the live-obs course from RaceConfig's
course id and resets the policy (MinGRU state, has_prev, prev, RNG).
Verified end to end on Null Dolphin: Star Cup race 1 Daisy Circuit ->
race 2 Koopa Cape with the gen26 ego_obs=1 generalist (h=512) finishing both.
Player 0's finish = RaceManagerPlayer flag 2 (or stage 4).
Placement = RaceManagerPlayer[0] +0x20 byte 0 (position_word), official
times from RaceManagerPlayer +0x3C/+0x40 Timer words. --out-full writes one
MP4 per race (<stem>_race<N>.mp4 when --races > 1).
"""
import argparse
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mkw_demo_common as M  # noqa: E402

ORD = {1: "st", 2: "nd", 3: "rd"}


def place(p):
    return f"{p}{ORD.get(p if p < 20 else p % 10, 'th')}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cup", required=True, choices=M.CUPS)
    ap.add_argument("--engine", default="150cc", choices=["50cc", "100cc", "150cc"])
    ap.add_argument("--combo", choices=sorted(M.COMBOS), default=None)
    ap.add_argument("--driver", default="funky_kong")
    ap.add_argument("--vehicle", default="flame_runner")
    ap.add_argument("--drift", default="manual")
    d = ap.add_mutually_exclusive_group()
    d.add_argument("--weights", help="MkwPolicy .bin (closed loop)")
    d.add_argument("--tape", help="raw pad tape for race 1 only (open loop)")
    ap.add_argument("--obs-lib", default=None,
                    help="default by policy width: libmkw_live_obs_ego.so (248) / libmkw_live_obs_gp12.so (290)")
    ap.add_argument("--hidden", type=int, default=None, help="override inferred hidden size")
    ap.add_argument("--layers", type=int, default=None, help="override inferred MinGRU layers")
    ap.add_argument("--det", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--races", type=int, default=1, choices=[1, 2, 3, 4])
    ap.add_argument("--frames", type=int, default=9000, help="per-race cap on race frames")
    ap.add_argument("--post-finish", type=int, default=None)
    ap.add_argument("--out-full", default="")
    ap.add_argument("--adapter", type=int, default=1, choices=[1, 2])
    ap.add_argument("--dry-run", action="store_true", help="Null backend (no GPU, no video)")
    ap.add_argument("--boot-only", action="store_true")
    ap.add_argument("--direct", action="store_true", help="drive Dolphin menus without a separate recompile")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    if args.combo:
        ch, veh, auto = M.COMBOS[args.combo]
    else:
        ch, veh, auto = M.char_lookup(args.driver), M.vehicle_lookup(args.vehicle), M.parse_drift(args.drift)
    cup = M.CUPS.index(args.cup)
    engine = ["50cc", "100cc", "150cc"].index(args.engine)
    if not (args.weights or args.tape or args.boot_only):
        raise SystemExit("player 0 needs --weights (or --tape for race 1), or use --boot-only")
    name = args.name or f"gp_{args.cup}_{os.getpid()}"
    print(f"[combo] {args.engine} Grand Prix, {args.cup} cup: driver={M.CHARACTERS[ch][0]}({ch}) "
          f"vehicle={M.VEHICLES[veh]}({veh}) drift={'auto' if auto else 'manual'}", flush=True)

    rksys = M.allcups_rksys()
    if args.direct:
        # Field numbers include the safety screen, license and main menu transitions.
        schedule = [(620, M.A, 0, 0), (623, 0, 0, 0), (860, M.A, 0, 0), (863, 0, 0, 0)]
        for line in M.gp_route(ch, veh, auto, cup, engine).splitlines():
            start, duration, key = line.split()
            start = {1: 980, 240: 1100, 360: 1500, 480: 1850}.get(int(start), int(start) + 1400)
            schedule.extend([(int(start), getattr(M, key), 0, 0),
                             (int(start) + int(duration), 0, 0, 0)])
        b = {"sched": schedule}
        rc = {"course": M.COURSES[cup * 4][1]}
    else:
        b = M.boot_route(name, M.gp_route(ch, veh, auto, cup, engine), rksys, secs=40)
        print(f"[route] boot_pgo4 {b['elapsed']:.1f}s, {len(b['sched'])} pad transitions, race 1 szs={b['szs'][:1]}",
              flush=True)
        for ln in b["race"]:
            if ln.startswith("[race] xfb") or "countdown start" in ln:
                print(f"[route]   {ln}", flush=True)
        print(f"[route] {M.describe_rc(b['rc'])}", flush=True)
        rc = b["rc"]
        ok = (rc is not None and rc["mode"] == 0 and rc["engine"] == engine and len(rc["players"]) == 12
              and rc["players"][0]["type"] == "local" and rc["players"][0]["character"] == ch
              and rc["players"][0]["vehicle"] == veh and all(p["type"] == "cpu" for p in rc["players"][1:])
              and M.COURSE_BY_ID.get(rc["course"]) == M.COURSES[cup * 4][0])
        shutil.rmtree(b["dir"], ignore_errors=True)
        if not ok:
            raise SystemExit("[route] FAIL: expected a 12-player Grand Prix (1 local + 11 CPU) on race 1 of the cup")
        print(f"[route] PASS: {args.engine} Grand Prix race 1 ({M.COURSES[cup * 4][0]}) with 12 racers "
              f"(player 0 local + 11 CPU)", flush=True)
        if args.boot_only:
            return

    backend = "Null" if args.dry_run or args.boot_only else "Vulkan"
    dump = not args.dry_run and bool(args.out_full)
    post_finish = args.post_finish if args.post_finish is not None else (30 if args.dry_run else 180)
    first_szs = M.COURSE_BY_ID[rc["course"]]
    driver = pads = None
    if args.weights:
        driver = M.PolicyDriver(args.weights, args.obs_lib, first_szs, det=args.det,
                                seed=args.seed, hidden=args.hidden, layers=args.layers)
        print(f"[policy] {driver.describe()}", flush=True)
        bad = driver.bridge.check_action_pad(driver.n_buttons)
        n_act = 15 * 15 * driver.n_buttons * 3
        if bad:
            raise SystemExit(f"[policy] FAIL: action_pad disagrees with mkw_pad.h on {bad}/{n_act} actions "
                             f"({driver.n_buttons} buttons; rebuild the obs lib for A+R+L)")
        if bad is not None:
            print(f"[policy] action_pad == mkw_pad.h on all {n_act} actions ({driver.n_buttons} buttons"
                  f"{', 5 = A+R+L 0x%04x' % M.action_pad(7, 7, 5, 0)[0] if driver.n_buttons == 6 else ''})",
                  flush=True)
    elif args.tape:
        _, pads = M.read_tape(args.tape)
    run_root = f"{M.CACHE}/mkw_demo_{name}"
    dol = M.DolphinRunner(run_root, rksys, backend=backend, adapter=args.adapter, dump_xfb=dump)
    filt = M.FieldFilter()
    sched = b["sched"]
    si, cur = 0, (0, 0, 0)
    race_no = 0
    race_start = finish_field = None
    between = False          # after a finish: tapping A through results
    results = []
    cup_pts = 0
    item = (M.ITEM_NONE, 0)      # player 0 item slot last frame
    items = {"pickups": 0, "uses": 0}
    last_place = None
    mw_checked = False
    menu_limit = sched[-1][0] + 2400
    t0 = time.time()
    try:
        while True:
            vals = filt(dol.recv())
            f = dol.frame
            stage, T = vals[M.F["stage"]], vals[M.F["race_timer"]]
            if race_start is None and stage == 1 and T <= 2 and (race_no == 0 or between):
                race_no += 1
                between = False
                race_start = f - T
                finish_field = None
                szs = M.COURSE_BY_ID.get(vals[M.F["rc_course"]], "?")
                n_players = sum(1 for k in range(12) if vals[M.F[f"rc_type{k}"]] != 5)
                types = [M.PLAYER_TYPE.get(vals[M.F[f"rc_type{k}"]], "?") for k in range(12)]
                if args.direct and race_no == 1:
                    actual = tuple(vals[M.F["rc_" + k]] for k in ("mode", "engine", "character", "vehicle", "course"))
                    expected = (0, engine, ch, veh, rc["course"])
                    if actual != expected or types.count("cpu") != 11 or types[0] != "local":
                        raise SystemExit(f"wrong live race: {actual} vs {expected}, {types}")
                    print(f"[route] PASS live Dolphin {szs} 12 racers", flush=True)
                    if args.boot_only:
                        return
                pruned = dol.prune_pngs(keep_last=0) if dump else 0
                print(f"[race {race_no}] countdown field={race_start} course={szs} "
                      f"mode={M.GAME_MODE.get(vals[M.F['rc_mode']])} engine={M.ENGINE.get(vals[M.F['rc_engine']])} "
                      f"racers={n_players} types={types.count('local')} local + {types.count('cpu')} cpu "
                      f"pngs_deleted={pruned} ({time.time() - t0:.1f}s)", flush=True)
                item, items, last_place = (M.ITEM_NONE, 0), {"pickups": 0, "uses": 0}, None
                if driver:
                    driver.bridge.switch(szs)
                    driver.reset()
                    hs = float(sum(abs(x).sum() for x in driver.h))
                    gp = (f" gp12 draft={driver.bridge.draft} item_boxes={driver.bridge.n_boxes}"
                          if driver.gp12 else "")
                    print(f"[policy] reset for race {race_no}: obs course={driver.bridge.szs} "
                          f"(mkwlo id {driver.bridge.course_id}) MinGRU |h|={hs:.1f} has_prev={driver.has_prev} "
                          f"prev={driver.prev_act.tolist()}{gp}", flush=True)
            if race_start is None:
                if dump and f % 300 == 0:
                    dol.prune_pngs()  # menus / results screens: keep disk use flat
                if race_no == 0:
                    while si < len(sched) and sched[si][0] <= f:
                        cur = sched[si][1:]
                        si += 1
                    pad = cur
                    if f > menu_limit:
                        print(f"[dolphin] no countdown by field {f}: route desync", flush=True)
                        break
                else:
                    pad = (M.A, 0, 0) if (f % 40) < 3 else (0, 0, 0)   # tap A through results
                    if f % 600 == 0:
                        print(f"[menu] field={f} stage={stage} T={T} rc_course=0x{vals[M.F['rc_course']]:02x} "
                              f"null_root_fields={filt.bad}", flush=True)
            else:
                rel = f - race_start
                if not mw_checked and T >= 300:
                    mw_checked = True
                    sp, px = M.u2f(vals[M.F["speed"]]), M.u2f(vals[M.F["pos_x"]])
                    good = stage == 2 and abs(px) < 1e6 and 0 < sp < 200
                    print(f"[mw] player0 MemoryWatcher live: stage={stage} race_timer={T} "
                          f"pos=({px:.1f},{M.u2f(vals[M.F['pos_y']]):.1f},{M.u2f(vals[M.F['pos_z']]):.1f}) "
                          f"speed={sp:.2f} position={vals[M.F['position_word']] >> 24} "
                          f"lap={vals[M.F['lap_word']] >> 16} -> {'VALID' if good else 'SUSPECT'}", flush=True)
                    opp = M.gp_opponents(vals)
                    n_live = sum(1 for r in opp if any(r))
                    print(f"[mw] opponents live: {n_live}/11 rows non-zero", flush=True)
                    for p, r in zip(M.GP_OPPONENTS, opp):
                        print(f"[mw]   p{p:<2d} pos=({r[0]:.1f},{r[1]:.1f},{r[2]:.1f}) vel=({r[3]:.2f},{r[4]:.2f}) "
                              f"comp={r[5]:.3f} place={int(r[6])}", flush=True)
                    if driver and driver.gp12:
                        o = driver.bridge.out
                        print(f"[mw] gp12 obs extras[248:290] nonzero={int((o[248:] != 0).sum())}/42 "
                              f"draft={driver.bridge.draft} trailing={driver.trailing}", flush=True)
                if finish_field is None and 1 <= stage <= 3:
                    cur_item = M.item_slot(vals)
                    if cur_item != item:
                        (pid, pn), (cid, cn) = item, cur_item
                        if pid == M.ITEM_NONE and cid != M.ITEM_NONE:
                            items["pickups"] += 1
                            what = "pickup"
                        elif cid == pid and cn < pn or (cid == M.ITEM_NONE and pid != M.ITEM_NONE):
                            items["uses"] += 1
                            what = "use"
                        else:
                            what = "change"
                        print(f"[item] race {race_no} T={T} {what}: {M.ITEM_NAMES.get(pid)}x{pn} -> "
                              f"{M.ITEM_NAMES.get(cid)}x{cn} place={place(vals[M.F['position_word']] >> 24)}",
                              flush=True)
                        item = cur_item
                    pl = vals[M.F["position_word"]] >> 24
                    if stage == 2 and pl != last_place and 1 <= pl <= 12:
                        if last_place is not None:
                            print(f"[place] race {race_no} T={T} {place(last_place)} -> {place(pl)}", flush=True)
                        last_place = pl
                # player 0 finished: RaceManagerPlayer flag 2 (the global stage only
                # reaches 4 once the race itself ends, which in a GP can lag the player)
                if finish_field is None and (stage == 4 or vals[M.F["rmp_flags"]] & 2):
                    finish_field = f
                    t = M.times(vals)
                    pos = vals[M.F["position_word"]] >> 24
                    results.append([race_no, M.COURSE_BY_ID.get(vals[M.F["rc_course"]], "?"), pos, t["official"]])
                    print(f"[race {race_no}] FINISHED {place(pos)} of 12 (+{M.GP_POINTS[pos - 1] if 1 <= pos <= 12 else 0} pts) "
                          f"items: {items['pickups']} pickups {items['uses']} uses  official={t['official']} "
                          f"(L1={t['L1']} L2={t['L2']} L3={t['L3']}) stage={stage} rmp_flags={vals[M.F['rmp_flags']]} "
                          f"T={T} decisions={driver.decisions if driver else 0} ({time.time() - t0:.1f}s)", flush=True)
                if finish_field is not None:
                    pad = (0, 0, 0)
                elif driver:
                    pad = driver.step(vals) if 1 <= stage <= 3 else (0, 0, 0)
                else:
                    pad = pads.get(T, (0, 0, 0)) if race_no == 1 else (0, 0, 0)
                if T % 600 == 0 and finish_field is None and stage >= 1 and T != getattr(main, "_lp", -1):
                    main._lp = T
                    print(f"[race {race_no}] T={T} place={place(vals[M.F['position_word']] >> 24)} "
                          f"lap={vals[M.F['lap_word']] >> 16} comp={M.u2f(vals[M.F['race_completion']]):.3f} "
                          f"speed={M.u2f(vals[M.F['speed']]):.1f}", flush=True)
                end_race = (finish_field is not None and f - finish_field >= post_finish) or rel > args.frames
                if end_race:
                    if finish_field is not None:
                        # re-read placement/time after the finish settled
                        t = M.times(vals)
                        pos = vals[M.F["position_word"]] >> 24
                        if [pos, t["official"]] != results[-1][2:]:
                            print(f"[race {race_no}] settled: {place(pos)} official={t['official']}", flush=True)
                        results[-1][2:] = [pos, t["official"]]
                    else:
                        pos = vals[M.F["position_word"]] >> 24
                        results.append([race_no, M.COURSE_BY_ID.get(vals[M.F["rc_course"]], "?"), pos, "DNF"])
                        print(f"[race {race_no}] frame cap {args.frames} hit: running {place(pos)}, no finish",
                              flush=True)
                    if dump:
                        encode_race(dol, args.out_full, race_no, args.races)
                    if race_no >= args.races or finish_field is None:
                        break
                    race_start = None
                    between = True
                    menu_limit = f + 6000
            if between and f > menu_limit:
                print(f"[dolphin] next race never started by field {f}", flush=True)
                break
            dol.go(*pad)
    finally:
        dol.close()
        if args.boot_only:
            shutil.rmtree(run_root, ignore_errors=True)
        if driver:
            driver.close()
    print(f"[dolphin] {dol.frame} fields in {time.time() - t0:.1f}s", flush=True)
    if driver:
        print(f"[policy] usage: {driver.usage()}", flush=True)
    for r, szs, pos, tm in results:
        pts = M.GP_POINTS[pos - 1] if tm != "DNF" and 1 <= pos <= 12 else 0
        cup_pts += pts
        print(f"[result] race {r} {szs}: {place(pos)} of 12, {tm}, +{pts} pts (cup total {cup_pts})", flush=True)
    if results:
        print(f"[cup] {args.cup} {args.engine}: {cup_pts} points after {len(results)} race(s)", flush=True)
    shutil.rmtree(run_root, ignore_errors=True)
    if len(results) != args.races:
        raise SystemExit("Dolphin did not complete the requested evaluation")


def encode_race(dol, out, race_no, n_races):
    pngs = dol.race_pngs()
    if not pngs:
        return
    stem, ext = os.path.splitext(out)
    path = out if n_races == 1 else f"{stem}_race{race_no}{ext or '.mp4'}"
    M.encode_mp4(dol.tex_dir, pngs, path)
    print(f"[video] wrote {path} ({len(pngs)} frames, {os.path.getsize(path) / 1e6:.2f} MB)", flush=True)
    dol.prune_pngs(keep_last=0)


if __name__ == "__main__":
    main()

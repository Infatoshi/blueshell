"""Closed-loop MkwPolicy in a live Dolphin solo Time Trial on any course.

  python dolphin_policy_tt.py --course senior_course --combo funky_flame_runner \
      --weights runs/gen26_fr_chaos_v1/latest.bin --det --dry-run          # Null backend, no GPU
  python dolphin_policy_tt.py --course kc --combo funky_flame_runner --weights best.bin --det \
      --adapter 1 --out-full kc_full.mp4 --out-highlight kc_hl.mp4         # Vulkan 60 fps MP4

Route: the verified Solo Time Trial menu route (mkw_demo_common.tt_route) is
booted once in the recompile (boot_pgo4, ~5 s, no GPU) to get the pad
schedule and check RaceConfig (mode, course, character, vehicle); Dolphin
replays it by VI field, then PolicyDriver drives player 0 one decision per
race_timer value from the first countdown field (the same alignment as the
cleanroom env: obs(raw at timer T) -> pad read by the frame T -> T+1).
With libmkw_live_obs_ego.so the observation is the exact 248-float ego obs
of eval_matrix.py (blind to absolute position, lap and timer).
Reports Dolphin's official finish and lap times (RaceManagerPlayer
+0x3C/+0x40). --trace writes every decision (raw words, has_prev, prev,
obs, action) to an .npz for the parity check (check_policy_parity.py).
--out-highlight writes the last --highlight-secs of the race (finish line).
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
    ap.add_argument("--course", required=True, help="szs name, id or alias (dc, kc, rds, rgv2, ...)")
    ap.add_argument("--combo", choices=sorted(M.COMBOS), default=None)
    ap.add_argument("--driver", default="funky_kong")
    ap.add_argument("--vehicle", default="flame_runner")
    ap.add_argument("--drift", default="manual")
    ap.add_argument("--weights", required=True, help="MkwPolicy .bin")
    ap.add_argument("--obs-lib", default=None, help="default: libmkw_live_obs_ego.so (mkwlo ABI)")
    ap.add_argument("--hidden", type=int, default=None, help="override inferred hidden size")
    ap.add_argument("--layers", type=int, default=None, help="override inferred MinGRU layers")
    ap.add_argument("--det", action="store_true", help="argmax actions")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--frames", type=int, default=12000, help="cap on race frames (from the countdown)")
    ap.add_argument("--post-finish", type=int, default=None, help="fields kept after the finish line")
    ap.add_argument("--out-full", default="", help="MP4 of the whole race (Vulkan XFB dump, 60 fps)")
    ap.add_argument("--out-highlight", default="", help="MP4 of the last --highlight-secs + post-finish")
    ap.add_argument("--highlight-secs", type=float, default=12.0)
    ap.add_argument("--adapter", type=int, default=1, choices=[1, 2])
    ap.add_argument("--dry-run", action="store_true", help="Null backend: no GPU, no video")
    ap.add_argument("--progress", type=int, default=600, help="print progress every N race frames (0 = off)")
    ap.add_argument("--trace", default="", help="write per-decision raw/obs/action .npz here")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    co = M.course_lookup(args.course)
    if args.combo:
        ch, veh, auto = M.COMBOS[args.combo]
    else:
        ch, veh, auto = M.char_lookup(args.driver), M.vehicle_lookup(args.vehicle), M.parse_drift(args.drift)
    name = args.name or f"policy_tt_{co['szs']}_{os.getpid()}"
    backend = "Null" if args.dry_run else "Vulkan"
    want_video = bool(args.out_full or args.out_highlight)
    dump = backend != "Null" and want_video
    if args.dry_run and want_video:
        print("[video] --dry-run uses the Null backend: no frames, --out-* ignored", flush=True)
    post_finish = args.post_finish if args.post_finish is not None else (30 if args.dry_run else 180)
    print(f"[combo] Solo Time Trial course={co['szs']} (0x{co['id']:02x}, {co['cup_name']} cup track {co['track']}) "
          f"driver={M.CHARACTERS[ch][0]}({ch}) vehicle={M.VEHICLES[veh]}({veh}) drift={'auto' if auto else 'manual'} "
          f"backend={backend}{'' if backend == 'Null' else ' adapter=' + str(args.adapter)}", flush=True)

    driver = M.PolicyDriver(args.weights, args.obs_lib, co["szs"], det=args.det,
                            seed=args.seed, hidden=args.hidden, layers=args.layers, trace=bool(args.trace))
    print(f"[policy] {driver.describe()}", flush=True)
    bad = driver.bridge.check_action_pad(driver.n_buttons)
    if bad is not None:
        print(f"[policy] action_pad vs mkwlo_factored_pad: {bad} mismatches over "
              f"{15 * 15 * driver.n_buttons * 3} actions", flush=True)
        if bad:
            raise SystemExit("[policy] FAIL: Python action_pad disagrees with mkw_pad.h")

    rksys = M.allcups_rksys()
    b = M.boot_route(name, M.tt_route(ch, veh, auto, co["szs"]), rksys)
    rc = b["rc"]
    print(f"[route] boot_pgo4 {b['elapsed']:.1f}s, {len(b['sched'])} pad transitions, szs={b['szs'][:1]}", flush=True)
    print(f"[route] {M.describe_rc(rc)}", flush=True)
    shutil.rmtree(b["dir"], ignore_errors=True)
    if (not rc or rc["mode"] != 2 or rc["course"] != co["id"] or rc["players"][0]["type"] != "local"
            or rc["players"][0]["character"] != ch or rc["players"][0]["vehicle"] != veh):
        raise SystemExit("[route] FAIL: recompile RaceConfig is not a Time Trial on the requested course/combo")
    sched = b["sched"]

    run_root = f"{M.CACHE}/mkw_demo_{name}"
    os.makedirs(M.CACHE, exist_ok=True)
    dol = M.DolphinRunner(run_root, rksys, backend=backend, adapter=args.adapter, dump_xfb=dump)
    filt = M.FieldFilter()
    si, cur = 0, (0, 0, 0)
    race_start = finish_field = None
    result = {}
    last = {}
    t0 = time.time()
    exit_code = 0
    try:
        while True:
            vals = filt(dol.recv())
            f = dol.frame
            stage, T = vals[M.F["stage"]], vals[M.F["race_timer"]]
            if race_start is None and stage == 1 and T <= 2:
                race_start = f - T
                pruned = dol.prune_pngs(keep_last=0) if dump else 0
                driver.reset()
                print(f"[dolphin] countdown field={race_start} timer={T} mode={M.GAME_MODE.get(vals[M.F['rc_mode']])} "
                      f"course=0x{vals[M.F['rc_course']]:02x} char={vals[M.F['rc_character']]} "
                      f"veh={vals[M.F['rc_vehicle']]} menu_pngs_deleted={pruned} ({time.time() - t0:.1f}s)",
                      flush=True)
            if race_start is None:
                if dump and f % 300 == 0:
                    dol.prune_pngs()  # menus: keep disk use flat
                while si < len(sched) and sched[si][0] <= f:
                    cur = sched[si][1:]
                    si += 1
                pad = cur
                if f > sched[-1][0] + 2400:
                    print(f"[dolphin] no countdown by field {f}: route desync, giving up", flush=True)
                    exit_code = 5
                    break
            else:
                if finish_field is None and stage == 4:
                    finish_field = f
                    result = M.times(vals)
                    result["finish_T"] = T
                    print(f"[dolphin] FINISHED field={f} race_timer={T} official={result['official']} "
                          f"(L1={result['L1']} L2={result['L2']} L3={result['L3']}) "
                          f"decisions={driver.decisions} ({time.time() - t0:.1f}s)", flush=True)
                if args.progress and T % args.progress == 0 and finish_field is None and stage >= 1 \
                        and last.get("T") != T:
                    last["T"] = T
                    lw = vals[M.F["lap_word"]]
                    print(f"[progress] T={T} stage={stage} lap={lw >> 16} cp={vals[M.F['checkpoint_word']] & 0xFFFF} "
                          f"comp={M.u2f(vals[M.F['race_completion']]):.3f} speed={M.u2f(vals[M.F['speed']]):.1f} "
                          f"act={driver.act} ({time.time() - t0:.0f}s)", flush=True)
                pad = driver.step(vals) if (finish_field is None and 1 <= stage <= 3) else (0, 0, 0)
                if finish_field is not None and f - finish_field >= post_finish:
                    break
                if f - race_start > args.frames:
                    print(f"[dolphin] stopping at --frames {args.frames} (stage={stage} timer={T} "
                          f"lap={vals[M.F['lap_word']] >> 16} comp={M.u2f(vals[M.F['race_completion']]):.3f})",
                          flush=True)
                    break
            dol.go(*pad)
    finally:
        dol.close()
        driver.close()
    print(f"[dolphin] {dol.frame} fields in {time.time() - t0:.1f}s, null-root fields {filt.bad}, "
          f"policy decisions {driver.decisions}", flush=True)
    if args.trace:
        driver.save_trace(args.trace)
        print(f"[trace] wrote {args.trace} ({len(driver.trace)} decisions)", flush=True)
    if result:
        print(f"[result] {co['szs']} {M.CHARACTERS[ch][0]}/{M.VEHICLES[veh]}: official={result['official']} "
              f"L1={result['L1']} L2={result['L2']} L3={result['L3']} finish_race_timer={result['finish_T']}",
              flush=True)
    else:
        print("[result] DNF: no finish within the frame budget", flush=True)
        exit_code = exit_code or 4
    if dump:
        pngs = dol.race_pngs()
        print(f"[video] {len(pngs)} race PNGs", flush=True)
        if pngs and args.out_full:
            M.encode_mp4(dol.tex_dir, pngs, args.out_full)
            print(f"[video] wrote {args.out_full} ({os.path.getsize(args.out_full) / 1e6:.2f} MB)", flush=True)
        if pngs and args.out_highlight:
            n = int(args.highlight_secs * 60) + post_finish
            M.encode_mp4(dol.tex_dir, pngs[-n:], args.out_highlight)
            print(f"[video] wrote {args.out_highlight} ({os.path.getsize(args.out_highlight) / 1e6:.2f} MB)",
                  flush=True)
    shutil.rmtree(run_root, ignore_errors=True)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()

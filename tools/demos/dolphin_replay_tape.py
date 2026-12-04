"""Bit-exact raw pad tape -> live Dolphin Time Trial (optionally a 60 fps Vulkan MP4).

  python dolphin_replay_tape.py --tape best_tape.txt --out-full out.mp4 [--adapter 1|2]
  python dolphin_replay_tape.py --rkg rgv2-rta-0-49-992.rkg --dry-run    # Null backend, no GPU
  python dolphin_replay_tape.py --tape t.txt --dry-run --frames 600       # quick partial check

Tape format (cuda/mkw_search --out-tape):
  # course=<szs|alias> driver=<id|name> vehicle=<id|name> drift=<0|1|auto|manual> ...
  <frame> <button_hex> <stick_x s8> <stick_y s8>
Row i is read by the game frame that advances race_timer i -> i+1 (rows
0..239 = countdown, 240.. = race); this is mkw_search's
'frame=race_timer_before_step' and RKG frame indexing (Kinoko-checked: a
ghost replays bit-exact against its .krkg with this alignment). Missing rows
are neutral. --shift S offsets the mapping. --rkg converts a ghost on the fly.
GC pads cannot reach some diagonal stick levels that Wii Remote / Classic
ghosts use (PAD_ClampCircle); such ghosts are flagged and cannot replay exact.

Flow: the course/combo menu route is built from verified cursor tables,
booted once in the recompile (boot_pgo4, ~5 s, no GPU) to get the pad
schedule and to check RaceConfig (course, character, vehicle), then Dolphin
replays the schedule by VI field and the tape by race timer in lockstep.
Every race frame is checked against the game's own input words: race
buttons (accel/brake/item), the raw GC button word (D-pad, B, R, ...) and
both stick floats must equal the PADStatus model (mktraj) for the tape pad.
Prints Dolphin's official L1/L2/L3 and finish time. RKG ghosts are gated on
the official time; search tapes on the finish race_timer (finish_frame),
since their header time is a (frames-240)/59.94 estimate.
The game's trick input is a D-pad press edge: holding D-Up does not re-trick
or restart a wheelie (tapes from a held-level sim must release for a frame).
"""
import argparse
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mkw_demo_common as M  # noqa: E402


def resolve_combo(meta, args):
    course = args.course or meta.get("course")
    drv = args.driver or meta.get("driver")
    veh = args.vehicle or meta.get("vehicle")
    drift = args.drift if args.drift is not None else meta.get("drift", "0")
    if course is None or drv is None or veh is None:
        raise SystemExit("tape header lacks course/driver/vehicle; pass --course/--driver/--vehicle")
    return M.course_lookup(course), M.char_lookup(drv), M.vehicle_lookup(veh), M.parse_drift(drift)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--tape", help="text pad tape from cuda/mkw_search")
    src.add_argument("--rkg", help="RKG ghost to convert and replay")
    ap.add_argument("--course")
    ap.add_argument("--driver")
    ap.add_argument("--vehicle")
    ap.add_argument("--drift")
    ap.add_argument("--shift", type=int, default=0)
    ap.add_argument("--frames", type=int, default=12000, help="stop after N race frames")
    ap.add_argument("--post-finish", type=int, default=None, help="fields kept after the finish line")
    ap.add_argument("--out-full", default="", help="MP4 path (Vulkan XFB dump at 60 fps)")
    ap.add_argument("--adapter", type=int, default=1, choices=[1, 2])
    ap.add_argument("--backend", default=None, help="override (default Vulkan, or Null with --dry-run)")
    ap.add_argument("--dry-run", action="store_true", help="Null backend, no frame dump, no GPU")
    ap.add_argument("--name", default=None)
    ap.add_argument("--save-out", default="", help="copy Dolphin's rksys.dat here at the end")
    ap.add_argument("--mash-a", type=int, default=0, help="after the finish, tap A every N fields")
    ap.add_argument("--write-tape", default="", help="with --rkg: also write the converted tape here")
    ap.add_argument("--progress", type=int, default=0, help="print lap/completion every N race frames")
    ap.add_argument("--krkg", default="", help="Kinoko .krkg reference: check Dolphin pos words per player frame "
                    "(auto-picked next to --rkg)")
    args = ap.parse_args()

    expected_time = None
    if args.rkg:
        meta, pads, h = M.rkg_to_tape(args.rkg)
        expected_time = meta["time"]
        splits = [M.fmt_mst(s) for s in h["splits"]]
        print(f"[tape] rkg {args.rkg}: time={expected_time} splits={splits} frames={len(pads)}", flush=True)
        if args.write_tape:
            M.write_tape(args.write_tape, meta, pads)
            print(f"[tape] wrote {args.write_tape}", flush=True)
    else:
        meta, pads = M.read_tape(args.tape)
        expected_time = meta.get("time")
        print(f"[tape] {args.tape}: {len(pads)} rows, frames {min(pads)}..{max(pads)} meta={meta}", flush=True)
        if meta.get("frame", "race_timer_before_step") != "race_timer_before_step":
            print(f"[tape] WARNING: header frame={meta['frame']}; this replayer assumes race_timer_before_step",
                  flush=True)
    if args.rkg:
        bad = M.rkg_unreachable(args.rkg)
        if bad:
            print(f"[tape] WARNING: {len(bad)} ghost frames use stick levels a GC pad cannot produce "
                  f"(first {bad[:3]}); the replay will diverge there", flush=True)
    co, ch, veh, auto = resolve_combo(meta, args)
    name = args.name or f"replay_{co['szs']}_{os.getpid()}"
    backend = args.backend or ("Null" if args.dry_run else "Vulkan")
    dump = backend != "Null" and bool(args.out_full) and not args.dry_run
    post_finish = args.post_finish if args.post_finish is not None else (30 if args.dry_run else 160)
    last_frame = max(pads)
    print(f"[combo] course={co['szs']} (cup {co['cup_name']} track {co['track']}) "
          f"driver={M.CHARACTERS[ch][0]}({ch}) vehicle={M.VEHICLES[veh]}({veh}) drift={'auto' if auto else 'manual'} "
          f"backend={backend}{' adapter=' + str(args.adapter) if backend != 'Null' else ''}", flush=True)

    rksys = M.allcups_rksys()
    route = M.tt_route(ch, veh, auto, co["szs"])
    b = M.boot_route(name, route, rksys)
    print(f"[route] boot_pgo4 {b['elapsed']:.1f}s, {len(b['sched'])} pad transitions, szs={b['szs'][:1]}", flush=True)
    print(f"[route] {M.describe_rc(b['rc'])}", flush=True)
    rc = b["rc"]
    if not rc or rc["course"] != co["id"] or rc["players"][0]["character"] != ch or rc["players"][0]["vehicle"] != veh:
        raise SystemExit("[route] FAIL: recompile RaceConfig does not match the requested course/combo")
    shutil.rmtree(b["dir"], ignore_errors=True)
    sched = b["sched"]

    run_root = f"{M.CACHE}/mkw_demo_{name}"
    os.makedirs(M.CACHE, exist_ok=True)
    dol = M.DolphinRunner(run_root, rksys, backend=backend, adapter=args.adapter, dump_xfb=dump)
    filt = M.FieldFilter()
    si, cur = 0, (0, 0, 0)
    race_start = finish_field = None
    chk = {"n": 0, "btn_bad": 0, "stick_bad": 0, "first": []}
    krkg_path = args.krkg or (args.rkg[:-4] + ".krkg" if args.rkg and os.path.exists(args.rkg[:-4] + ".krkg") else "")
    ref = M.krkg_positions(krkg_path) if krkg_path else None
    pchk = {"n": 0, "first_bad": None, "exact_run": 0}
    if ref:
        print(f"[krkg] reference {krkg_path}: {len(ref)} kart frames", flush=True)
    result = {}
    t0 = time.time()
    exit_code = 0
    try:
        while True:
            vals = filt(dol.recv())
            f = dol.frame
            stage, T = vals[M.F["stage"]], vals[M.F["race_timer"]]
            if ref is not None and stage <= 4 and (race_start is not None or stage == 0):
                pf = vals[M.F["player_frame"]]
                if 0 < pf < len(ref) and vals[M.F["rc_mode"]] == 2 and finish_field is None:
                    got = (vals[M.F["pos_x"]], vals[M.F["pos_y"]], vals[M.F["pos_z"]])
                    pchk["n"] += 1
                    if got == ref[pf]:
                        if pchk["first_bad"] is None:
                            pchk["exact_run"] = pf
                    elif pchk["first_bad"] is None:
                        pchk["first_bad"] = pf
                        print(f"[krkg] FIRST POSITION DIVERGENCE player_frame={pf} race_timer={T} "
                              f"dolphin=({M.u2f(got[0]):.3f},{M.u2f(got[1]):.3f},{M.u2f(got[2]):.3f}) "
                              f"kinoko=({M.u2f(ref[pf][0]):.3f},{M.u2f(ref[pf][1]):.3f},{M.u2f(ref[pf][2]):.3f})",
                              flush=True)
            if race_start is None and stage == 1 and T <= 2:
                race_start = f - T
                pruned = dol.prune_pngs() if dump else 0
                print(f"[dolphin] race_start field={race_start} timer={T} veh={vals[M.F['rc_vehicle']]} "
                      f"char={vals[M.F['rc_character']]} course=0x{vals[M.F['rc_course']]:02x} "
                      f"menu_pngs_deleted={pruned} ({time.time() - t0:.1f}s)", flush=True)
            if race_start is None:
                if dump and f % 300 == 0:
                    dol.prune_pngs()  # menus: keep disk use flat
                while si < len(sched) and sched[si][0] <= f:
                    cur = sched[si][1:]
                    si += 1
                pad = cur
            else:
                # verify the frame that just ran (race_timer T) against tape row T-1
                if 1 <= stage <= 3 and finish_field is None and 1 <= T <= last_frame + 1:
                    want = pads.get(T - 1 + args.shift, (0, 0, 0))
                    got_b = (vals[M.F["input_word"]] >> 16) & 0x7
                    got_raw = vals[M.F["input_word"]] & 0xFFFF  # raw GC buttons incl. D-pad / B / R
                    gx, gy = f"{vals[M.F['stick_x']]:08x}", f"{vals[M.F['stick_y']]:08x}"
                    ex, ey = M.expected_stick_words(want[1], want[2])
                    chk["n"] += 1
                    bb = got_b != M.race_bits(want[0]) or got_raw != want[0]
                    sb = (gx, gy) != (ex, ey)
                    chk["btn_bad"] += bb
                    chk["stick_bad"] += sb
                    if (bb or sb) and len(chk["first"]) < 5:
                        chk["first"].append(f"T={T} want=({want[0]:04x},{want[1]},{want[2]})"
                                            f"->bits {M.race_bits(want[0])} stick {ex},{ey} "
                                            f"got bits {got_b} raw {got_raw:04x} stick {gx},{gy}")
                if args.progress and T % args.progress == 0 and finish_field is None and stage >= 1:
                    lw = vals[M.F["lap_word"]]
                    print(f"[progress] T={T} stage={stage} lap={lw >> 16} cp={vals[M.F['checkpoint_word']] & 0xFFFF} "
                          f"comp={M.u2f(vals[M.F['race_completion']]):.3f} speed={M.u2f(vals[M.F['speed']]):.1f} "
                          f"pos=({M.u2f(vals[M.F['pos_x']]):.0f},{M.u2f(vals[M.F['pos_z']]):.0f})", flush=True)
                if finish_field is None and stage == 4:
                    finish_field = f
                    result = M.times(vals)
                    result["finish_T"] = T
                    print(f"[dolphin] FINISHED field={f} race_timer={T} official={result['official']} "
                          f"(L1={result['L1']} L2={result['L2']} L3={result['L3']})", flush=True)
                # the pad set now is read by the next frame (race_timer T+1) = tape row T
                pad = pads.get(T + args.shift, (0, 0, 0)) if finish_field is None else (0, 0, 0)
                if finish_field is not None and args.mash_a:
                    k = (f - finish_field) % args.mash_a
                    pad = (M.A, 0, 0) if k < 3 else (0, 0, 0)
            if finish_field is not None and f - finish_field >= post_finish:
                break
            if race_start is not None and f - race_start > args.frames:
                print(f"[dolphin] stopping at --frames {args.frames} (stage={stage} timer={T})", flush=True)
                break
            if race_start is None and f > sched[-1][0] + 2400:
                print(f"[dolphin] no countdown by field {f}: route desync, giving up", flush=True)
                break
            dol.go(*pad)
    finally:
        dol.close()
        if args.save_out:
            shutil.copy(dol.save_path, args.save_out)
    el = time.time() - t0
    print(f"[dolphin] {dol.frame} fields in {el:.1f}s, null-root fields {filt.bad}", flush=True)
    print(f"[check] {chk['n']} race frames checked: button mismatches {chk['btn_bad']}, "
          f"stick-float mismatches {chk['stick_bad']}", flush=True)
    if ref is not None:
        print(f"[krkg] {pchk['n']} kart frames compared; bit-exact through player_frame {pchk['exact_run']}"
              f"{'' if pchk['first_bad'] is None else ', first divergence at ' + str(pchk['first_bad'])}", flush=True)
    for s in chk["first"]:
        print(f"[check]   {s}", flush=True)
    if chk["btn_bad"] or chk["stick_bad"]:
        exit_code = 2
    if result:
        if not args.rkg and meta.get("finish_frame"):
            # mkw_search headers carry time=(finish_frame-240)/59.94; the game's official
            # time interpolates the line crossing inside the frame, so gate on the frame.
            want_T = int(meta["finish_frame"])
            ok = result["finish_T"] == want_T
            print(f"[result] finish race_timer {result['finish_T']} vs tape finish_frame {want_T}: "
                  f"{'MATCH' if ok else 'MISMATCH'} (official {result['official']}, "
                  f"tape header estimate {expected_time})", flush=True)
            exit_code = exit_code or (0 if ok else 3)
        elif expected_time:
            ok = result["official"] == expected_time
            print(f"[result] official {result['official']} vs tape {expected_time}: {'MATCH' if ok else 'MISMATCH'}",
                  flush=True)
            exit_code = exit_code or (0 if ok else 3)
    else:
        print("[result] no finish within the frame budget", flush=True)
        exit_code = exit_code or (0 if args.frames < last_frame else 4)
    if dump:
        pngs = dol.race_pngs()
        print(f"[video] {len(pngs)} race PNGs", flush=True)
        if pngs:
            M.encode_mp4(dol.tex_dir, pngs, args.out_full)
            print(f"[video] wrote {args.out_full} ({os.path.getsize(args.out_full) / 1e6:.2f} MB)", flush=True)
    shutil.rmtree(run_root, ignore_errors=True)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()

"""Gate: PolicyDriver (live Dolphin) vs eval_matrix.py, decision by decision.

  python check_policy_parity.py --trace dc_trace.npz --weights latest.bin

Takes a --trace written by dolphin_policy_tt.py (the raw MemoryWatcher words
Dolphin produced each race frame plus the has_prev / prev / obs / action
PolicyDriver used) and recomputes every decision with eval_matrix.py's own
LiveLib (mkwlo_obs_batch with mirrored=0, has_prev, prev[4]) and an MkwPolicy
built and loaded the way eval_matrix.main does, carrying the MinGRU state
and RNG through the whole trace. Checks: obs bit-identical (all 248 floats),
action identical, has_prev / prev identical to eval_cell's update rule.
Exit 0 only if every decision matches.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mkw_demo_common as M  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--so", default=None)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()

    root = M.need("MKW_POLICY_ROOT")
    if root not in sys.path:
        sys.path.insert(0, root)
    import torch
    from ocean.mkw import eval_matrix as E
    from ocean.mkw.diagnose_policy import ACT_SIZES, MkwPolicy, load_bin_into_policy

    t = np.load(args.trace)
    raw, obs_live, act_live = t["raw"], t["obs"], t["act"]
    hp_live, prev_live = t["has_prev"], t["prev"]
    det, seed, course = bool(t["det"]), int(t["seed"]), str(t["course"])
    hidden, layers = int(t["hidden"]), int(t["layers"])
    n = len(raw)
    if "weights_sha256" in t.files:
        import hashlib
        got = hashlib.sha256(open(args.weights, "rb").read()).hexdigest()
        if got != str(t["weights_sha256"]):
            raise SystemExit(f"[parity] weights sha256 {got[:16]} != trace {str(t['weights_sha256'])[:16]} "
                             f"(latest.bin rewritten by training? pass the snapshot)")

    torch.set_num_threads(args.threads)
    lib = E.LiveLib(args.so or E.DEFAULT_SO)
    L = lib.L
    assert lib.nf == raw.shape[1] == M.N_RAW, (lib.nf, raw.shape, M.N_RAW)
    policy = MkwPolicy(obs_dim=E.OBS, hidden_size=hidden, num_layers=layers, act_sizes=ACT_SIZES)
    load_bin_into_policy(policy, args.weights)
    policy.eval()
    cid = lib.course_id(course)
    lo = L.mkwlo_open(E.DEFAULT_DISC.encode(), cid, 1)
    print(f"[parity] trace {args.trace}: {n} decisions, course={course} (mkwlo id {cid}), "
          f"hidden={hidden} layers={layers} {'det' if det else f'stochastic seed={seed}'}", flush=True)

    # eval_cell state for one lockstep episode
    raws = np.zeros((1, lib.nf), np.uint32)
    mir = np.zeros(1, np.int32)
    has_prev = np.zeros(1, np.int32)
    prev = np.zeros((1, 4), np.int32)
    obs = np.zeros((1, E.OBS), np.float32)
    gen = torch.Generator().manual_seed(seed)
    state = policy.initial_state(1, torch.device("cpu"))
    bad_obs = bad_act = bad_prev = 0
    first = []
    for k in range(n):
        raws[0] = raw[k]
        if has_prev[0] != hp_live[k] or not np.array_equal(prev[0], prev_live[k]):
            bad_prev += 1
        L.mkwlo_obs_batch(lo, raws.ctypes.data, 1, mir.ctypes.data, has_prev.ctypes.data,
                          prev.ctypes.data, obs.ctypes.data)
        heads, _, state = policy.step(torch.from_numpy(obs), state)
        if det:
            a = torch.stack([h.argmax(-1) for h in heads], 1)
        else:
            a = torch.stack([torch.multinomial(torch.softmax(h, -1), 1, generator=gen)[:, 0] for h in heads], 1)
        act = a.numpy().astype(np.int32)
        ob = not np.array_equal(obs[0].view(np.uint32), obs_live[k].view(np.uint32))
        ab = not np.array_equal(act[0], act_live[k])
        bad_obs += ob
        bad_act += ab
        if (ob or ab) and len(first) < 5:
            d = np.nonzero(obs[0].view(np.uint32) != obs_live[k].view(np.uint32))[0]
            first.append(f"decision {k} timer={int(t['timer'][k])}: obs channels differ {d[:8].tolist()} "
                         f"act eval={act[0].tolist()} live={act_live[k].tolist()}")
        prev[:] = act
        has_prev[:] = 1
    L.mkwlo_close(lo)
    nz = int((obs_live[:, 66:210] != 0).any(axis=1).sum())
    print(f"[parity] obs mismatches {bad_obs}/{n} (248 floats each, bitwise), action mismatches {bad_act}/{n}, "
          f"has_prev/prev mismatches {bad_prev}/{n}; decisions with nonzero kcl rays {nz}/{n}", flush=True)
    k = min(n - 1, 600)
    print(f"[parity] sample decision {k} timer={int(t['timer'][k])}: act={act_live[k].tolist()} "
          f"obs[0:6]={np.round(obs_live[k][:6], 4).tolist()} prev_onehot_sum={float(obs_live[k][210:].sum())}",
          flush=True)
    for s in first:
        print(f"[parity]   {s}", flush=True)
    ok = bad_obs == 0 and bad_act == 0 and bad_prev == 0
    print(f"[parity] {'PASS' if ok else 'FAIL'}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

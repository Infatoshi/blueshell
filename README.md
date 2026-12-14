# blueshell

Mario Kart Wii's Time Trial physics rewritten in C11 and CUDA, exact against the real game. Kart physics, KCL
collision, KMP checkpoints and the course objects that touch the kart all run in one flat, pointer-free struct per kart
(`sizeof(MkwKart)` = 7,720 bytes, zero allocations per step), and the same source compiles for the CPU and the GPU.

<p align="center">
  <img src="docs/demo.gif" width="960" alt="One 6.6 MB blind policy trained purely in blueshell driving four unseen courses on four unseen vehicles across all three Mario Kart Wii physics classes live in Dolphin">
</p>
<p align="center"><i>One 6.6 MB blind policy trained only in blueshell, dropped cold into live Dolphin on four unseen courses and four unseen vehicles spanning all three physics classes (outside kart, light inside bike, auto bike, medium inside bike). Still: <a href="docs/demo.png">docs/demo.png</a>.</i></p>

- **Exact.** All 56 reference ghosts across all 32 retail courses replay with every one of 48 game-state words equal to
  the real game, every frame: 346,967 of 346,967 frames at 0 ULP. The eight hand-recorded oracle tapes match too
  (16,289 of 16,289 frames).
- **Same on the GPU.** The CUDA build steps the same source and matches the CPU bit for bit (0 mismatched bits over
  235,872 words on two tapes), with `-ftz=true` and a PTX audit that proves no division was folded into an inexact
  reciprocal.
- **Fast.** 156.8 million kart-steps per second on one RTX PRO 6000 Blackwell (65,536 karts), and a GPU search engine
  (`cuda/mkw_search`) whose tapes replay frame-exact on the real game in Dolphin.
- **12-player Grand Prix (`MkwRace12`).** Cleanroom-approximated 12-racer races on top of the exact per-kart engine:
  Tier 1 adds the 12-kart grid, weight-weighted kart collisions, slipstream drafting and live 1st to 12th rankings;
  Tier 2 adds KMP `0x065` course item boxes, runtime `ItemSlot.bin` rank tables from your disc, shells, bananas,
  bob-ombs, Star, Mega Mushroom, Bullet Bill, Lightning shock dodges, POW and mushrooms. Runs at ~18M agent-steps/s on
  CPU (44 threads) with a byte-identical CUDA kernel (`cuda/race12_gpu`). Only solo Time Trial is 0-ULP verified
  against retail; GP collision, drafting and item constants are cleanroom approximations.

You need your own copy of the game. No Nintendo files are in this repo: no disc images (`.wbfs`, `.iso`), no course
archives (`.szs`), no ghosts (`.rkg`), no save data and no traces recorded from the game (`.mkbin`). Dump the files of
your own NTSC-U disc (`RMCE01`) and point `MKW_DISC_DIR` at its `DATA/files` directory.

## Quickstart

```bash
make                                  # CPU engine, ./verify, and ./test_race12 (C11, 0 warnings)
make cuda                             # cuda/mkw_bench, cuda/mkw_search, cuda/race12_gpu, and PTX audit (sm_120 default)

export MKW_DISC_DIR=/path/to/RMCE01/DATA/files
export MKW_SAMPLES_DIR=/path/to/samples      # .rkg ghosts with matching .krkg traces (Kinoko test-case format)
export MKW_ORACLE_DIR=/path/to/oracle        # .mkbin oracle tapes, if you recorded them

./verify --all-courses                # every ghost pair in MKW_SAMPLES_DIR, 48 words per frame
./verify --check-math --check-assets --tier 3 --groups   # oracle tapes
./verify --all                        # both; exits 0 only if every frame is exact

./cuda/mkw_bench --parity             # GPU vs CPU, all 48 words, t01 and t06 tapes
./cuda/mkw_bench --skip-parity        # throughput sweep, 1K to 128K karts
./cuda/mkw_search --mode beam --course old_obake_sfc --out gv2.txt
./cuda/mkw_search --mode polish --warm-tape gv2.txt --out gv2_polished.txt
./cuda/mkw_search --mode goexplore --course truck_course
./cuda/mkw_search --mode verify --warm-tape gv2.txt   # CPU vs GPU replay of a tape, 0 ULP or fail
./test_race12                         # 12-player Tier 1 + Tier 2 suite across all 32 courses
./cuda/race12_gpu --races 32 --frames 600 --verify    # 12-player GPU vs CPU byte-exact check
```

Every data path is an environment variable or a flag (`--disc`, `--oracle`, `--samples`); the defaults are
`./data/files`, `./oracle` and `./samples`, and a missing one is reported by name. `ARCH=sm_89 make cuda` builds for
another GPU. Other targets: `make bench`, `make search`, `make ptx-audit`, `make test_race12`, `make test`, `make clean`.

## What is checked

The reference is the real game. A frame matches when all 48 words the game exposes through Dolphin's MemoryWatcher
(`include/mkw_obs_fields.def`: race timer and stage, checkpoint, lap and completion, input, position, velocity,
rotation quaternion, speed, drift and mini-turbo state, boost timers, the four `KartState` bitfields, airtime, item)
are equal bit for bit. Floats are compared as raw 32-bit words, so 0 ULP means identical, not close.

| check | result |
|---|---|
| 56 ghosts, 32 courses (`./verify --all-courses`) | 346,967 / 346,967 frames exact, 56/56 ghosts, 32/32 courses, 1.4 s on one CPU core |
| 8 oracle tapes (manual, superslide WR, fuzzing) | 16,289 / 16,289 frames exact, 8/8 tapes |
| GPU vs CPU, t01 + t06 (`mkw_bench --parity`) | 0 mismatched words, 0 mismatched bits |
| GPU vs CPU, GV2 search tape (`mkw_search --mode verify`) | 170,160 words, 0 mismatched |
| PTX audit (`make ptx-audit`) | 94 multiply-by-literal constants, all present in the IEEE build |

The ghosts cover all three physics classes (karts, outside-drift bikes, inside-drift bikes), manual and automatic
drift, and world-record runs that lean on glitches such as superslides, so the engine has to get the edge cases right,
not just the common path.

## Search results, replayed live on the real game

`cuda/mkw_search` finds pad tapes with no human demonstrations. Each tape below was replayed on retail `RMCE01` in
Dolphin with `tools/demos/dolphin_replay_tape.py`: every race frame's buttons and stick floats matched the tape, and
the game finished on the exact frame the simulator predicted. Times are the game's own timer. Funky Kong on the
Flame Runner, manual drift.

| course | blueshell search (Dolphin) | Fast Staff Ghost | human non-shortcut WR | non-glitch TAS | unrestricted WR |
|---|---|---|---|---|---|
| Luigi Circuit | 1'12"939 | 1'19"419 | 1'08"733 | 1'06"059 | 1'02"926 |
| SNES Ghost Valley 2 | 0'55"136 | 0'58"907 | 0'52"682 | 0'51"791 | 0'49"574 |
| DS Yoshi Falls | 1'03"571 | 1'09"175 | 0'58"631 | 0'57"572 | 0'58"631 |

Human records are from mkwrs.com as of December 2026; Yoshi Falls has no shortcut, so its two human records are the
same run. The search beats every Fast Staff Ghost and is 2.5 to 5 seconds off the human non-shortcut records. Lap splits
on Ghost Valley 2 were 18.459, 19.058 and 17.619 seconds. The simulator's own finish estimate reads 1 to 9 ms
higher than the game's timer (`0'55"138`, `1'12"940`, `1'03"580`) because the game interpolates the finish-line
crossing inside the last frame; the finish frame itself matched on every tape.

Search throughput on these runs was about 54 million kart-steps per second (real branching rollouts on a full
course); the 156.8 Mfps figure is `mkw_bench`'s fixed-input batch.

## Reinforcement learning

Build the standalone runner on Linux with a C++17 compiler, OpenMP, libyaml development files,
CUDA and cuBLAS. Use `make runtime ARCH=sm_89` for a different GPU architecture. The default is
`sm_120`. The CPU verifier still builds with plain `make`.

```bash
make -j8 runtime
bs=out/bin/blueshell
$bs setup --iso /path/to/RMCE01.wbfs
$bs gate
$bs train configs/luigi.yaml out/run /path/to/six-button.bin
$bs score configs/luigi.yaml out/run/model.bin out/run/race.rec
$bs replay configs/luigi.yaml out/run/race.rec
```

Setup uses Wiimms ISO Tools (`wit`) and accepts ISO or WBFS. Use `setup --files /path/to/DATA/files`
to link an extracted directory instead. Setup keeps local assets under ignored `out/data`.
The gate also needs the paired ghost samples and oracle recordings described above. Those are
separate from the game disc. With only a disc, run `make test-runtime` after setup to exercise
training, scoring, replay, episode resets and rejection of malformed inputs.

Training and scoring use the C simulator, a CUDA MinGRU policy and full-batch recurrent PPO.
The CPU builds observations, steps each race, samples actions and computes advantages.
CUDA handles the model, backpropagation and Adam. The simulator reuses the course geometry it
already loaded for ray casts. The training loop has no Python or PufferLib dependency.

- `configs/time_trial.yaml` uses solo driving, 248 inputs and five buttons.
- `configs/tier1.yaml` adds collisions and drafting with 12 simultaneous drivers.
- `configs/gp12.yaml` adds items, six buttons, mirroring and random perturbations over 26 courses.
- `configs/clean.yaml` and `configs/luigi.yaml` run a single full Luigi Circuit race with five
  and six buttons respectively. `configs/smoke.yaml` caps evaluation at 360 frames.

The examples use short training budgets to exercise the workflow. Omit the initial weights to
start from scratch. For a warm start, supply a flat float32 checkpoint with matching input width,
hidden size and layer count. A five-button checkpoint can initialize a six-button policy. The
added decoder row starts at zero. The run directory must be new. It receives a copy of the YAML
and an atomically updated `model.bin` with weights only. A warm start resets optimizer and race
state. This trainer uses a different optimizer and sampling schedule from the original runs.

The YAML has three sections. In `sim`, `tier` is 0, 1 or 2, `courses` is a comma-separated list
of numeric course IDs, and `frames` caps a race. `policy` sets network shape. Each training update
collects `races × drivers × horizon` decisions, then reuses the batch for `epochs` passes.
Scoring runs each listed course once with greedy actions and no augmentation. It records actions,
48 raw state words per kart per frame and the additional GP race fields. Replay checks these
fields at every step and fails on divergence, truncation or trailing data. Finishing a replay
exactly says nothing about whether the driver finished a race. Check `player0_finish` and
`finishers` in the score output.

### Live checks

```bash
$bs gate --dolphin
$bs dolphin --cup mushroom --weights out/run/model.bin --det --dry-run
$bs replay configs/luigi.yaml out/run/race.rec --dolphin --dry-run
```

The live gate adds a headless check of the actual Mushroom Cup starting grid and race settings.
The second command drives from fresh observations against 11 retail CPUs. The last command
checks the simulator recording first and sends only the recorded player-zero controls to Dolphin.
It supports the Luigi Circuit GP configuration. Opponents and item outcomes can change, so a
fixed input recording can go off course. Use the live policy for driving demonstrations.
Replace `--dry-run` with `--out-full race.mp4` to render with Vulkan on an available adapter.
The Dolphin adapter uses uv and NumPy. See the requirements below.

### Historical results

These results come from earlier training runs with the original PufferLib environment:

- Trained on solo Time Trials, a policy entered a live 12-player 150cc Star Cup race on Daisy Circuit, a course it
  never trained on: 2nd of 12 in 2'10"048 (Null backend), and 6th of 12 in 2'04"658 on a Vulkan run in which it led
  lap 1.
- One 6.6 MB multi-vehicle policy finished four unseen course and vehicle pairs across all three physics classes in
  Dolphin: Daisy Circuit on the Standard Kart M (2'10"534), Koopa Cape on the Quacker (3'12"932), DS Delfino Square
  on the Wario Bike with automatic drift (3'01"336), and Ghost Valley 2 on the Mach Bike (1'43"345).
- Training all 12 racers simultaneously in `MkwRace12` (290-float observations, 26 training courses, 6 held out,
  warm-started from the solo generalist) lifted live 12-player 150cc retail Dolphin Grand Prix scoring across three
  full cups (Mushroom, Star, Shell; Null backend, deterministic) from 8 points (solo Time Trial baseline) to 43 points
  (Tier 1 contact + slipstream), 55 points (Tier 1 to clean Tier 2 curriculum, including 1st of 12 on Ghost Valley 2 in
  1'26"545 with 5 pickups and 9 item uses), and 51 points with chaos kept on (`chaos_prob=0.10`) and a 6-button action
  head (`A+R+L` for drift-trailing: 20 pts Mushroom, 8 pts on held-out Star Cup Daisy Circuit in 2'08"286, 23 pts Shell).
  In a live 60 fps Vulkan 150cc Shell Cup capture, the clean Tier 2 curriculum policy won 1st of 12 on DS Yoshi Falls
  (1'30"781) after holding Lightning for 29 seconds into Lap 3 and passing 7 karts in 12.6 seconds.

## Live Dolphin demos

`tools/demos/` drives the real game in Dolphin, one emulated frame per step, and reads the same 48 words every frame.

| script | what it does |
|---|---|
| `dolphin_replay_tape.py` | replays a `mkw_search` tape or an `.rkg` ghost and checks every frame's input words |
| `dolphin_ghost_race.py` | a tape or a policy head to head with an `.rkg` ghost or the staff ghost |
| `dolphin_gp_150cc.py` | a policy through a 12-racer 150cc Grand Prix cup |
| `dolphin_policy_tt.py` | a policy in solo Time Trial on any course |
| `check_policy_parity.py` | a live run's policy decisions recomputed offline, decision by decision |
| `render_launch_visuals.py` | a search-swarm video cut into the Dolphin run, and a synced mosaic |

```bash
python3 tools/demos/dolphin_replay_tape.py --tape gv2.txt --dry-run          # Null backend, no GPU
python3 tools/demos/dolphin_replay_tape.py --tape gv2.txt --out-full gv2.mp4 # Vulkan, 60 fps MP4
```

They need things this repo cannot ship, each named by an environment variable:

| variable | what |
|---|---|
| `MKW_DOLPHIN_BIN` | `dolphin-emu-nogui` built with a frame-lockstep patch (`DOLPHIN_LOCKSTEP`) |
| `MKW_WBFS` | your disc image |
| `MKW_DISC_DIR` | your disc's `DATA/files` |
| `MKW_TEMPLATE_DIR` | a Dolphin user directory (config, NAND, a pipe-input GameCube pad) |
| `MKW_SAVE_UNLOCK` | a save directory with an unlocked `rksys.dat` |
| `MKW_RECOMP_DIR`, `MKW_DEMO_BOOT` | a headless build for legacy menu checks. The Grand Prix CLI drives menus directly and checks race settings in Dolphin. |
| `MKW_POLICY_ROOT`, `MKW_OBS_LIB`, `MKW_OBS_LIB_GP12` | optional legacy overrides for individual scripts. The CLI uses `out/lib/libblueshell.so` and local NumPy inference. |
| `MKW_VULKAN_DENY` | Vulkan adapters never to use, e.g. `0,3` (optional) |

A script stops with the variable's name and this section's title when one it needs is missing.

## Layout

`include/` the public API (`mkw_sim.h`), the 12-player Grand Prix API (`mkw_race12.h`), the flat state types
(`mkw_types.h`), the `.szs` reader (`mkw_arc.h`) and the 48-word field table. `src/` the engine: Broadway float math
(`math.c`), KCL collision (`kcl.c`, `collide.c`), rigid body and suspension (`dynamics.c`, `susp.c`), kart movement,
drift, boosts and tricks (`move.c`), race state, checkpoints, items and course objects (`race.c`), 12-player GP
collisions, slipstream and items (`race12.c`, `test_race12.c`), asset loading (`assets.c`, `arc.c`) and the verifier
(`verify.c`). `cuda/` the GPU build of the same sources (`mkw_cuda.cu`), the parity and throughput bench
(`mkw_bench.cu`), the search engine (`mkw_search.cu`) and the 12-player GPU runner (`race12_cuda.cu`). `tools/demos/`
the live Dolphin scripts. `rl/` contains the shared observation library, native trainer, scoring and
replay code. `configs/` holds YAML examples. `out/` holds local assets, executables and run outputs.

Every engine function is `MK_HD` (host and device), so `src/` compiles under both `gcc -O3 -ffp-contract=off` and
`nvcc --fmad=false`. The CUDA Makefile generates device copies of `src/*.c` that differ only in `__noinline__` hints
and a guard on literal divisors (`mkw_ftz.cuh`).

The engine follows Kinoko, the open-source C++ reimplementation of Mario Kart Wii physics, for structure and names
(`KartMove`, `KartCollide`, `KColData`), and Gekko/Broadway hardware behaviour (`fres`, `frsqrte`, single-precision
rounding) for the math.

## License

MIT. Mario Kart Wii is a trademark of Nintendo; this project is not affiliated with or endorsed by Nintendo.

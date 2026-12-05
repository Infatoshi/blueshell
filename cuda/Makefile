NVCC ?= $(shell command -v nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
ARCH ?= sm_120
# -ftz=true: GPU f32 ops flush subnormal inputs/results like the host FTZ+DAZ
# step (Gekko/Dolphin). Literal divisors are hidden behind MKW_CDIV (see
# mkw_ftz.cuh) because -ftz=true otherwise folds `x / C` into an inexact
# reciprocal multiply. `make ptx_audit` proves no such fold survives.
FTZ_FLAGS := -ftz=true -prec-div=true -prec-sqrt=true
BASE_NVCC := -O3 --fmad=false -arch=$(ARCH) -diag-suppress 20091 -I../include $(EXTRA_NVCC_FLAGS)
NVCC_FLAGS := $(BASE_NVCC) $(FTZ_FLAGS)

CPU_OBJS := ../build/math.o ../build/kcl.o ../build/dynamics.o ../build/susp.o ../build/collide.o ../build/move.o ../build/race.o ../build/assets.o ../build/arc.o

# Rewrite every literal float divisor `/ 7.0f` -> `/ MKW_CDIV(7.0f)` (skips preprocessor lines).
CDIV := sed -E -e '/^[[:space:]]*\#/!s@/([[:space:]]*)([0-9]+\.[0-9]*f)@/\1MKW_CDIV(\2)@g'

.PHONY: all clean ptx_audit cpu_objs

all: mkw_bench mkw_search race12_gpu

build:
	@mkdir -p build

# The CPU objects come from the top-level Makefile.
cpu_objs:
	$(MAKE) -C .. verify build/race12.o

# race12 (12-player GP layer) under nvcc: unity build + GPU vs CPU state parity.
build/race12_cuda.c: ../src/race12.c Makefile | build
	sed 's/^static const int8_t R12_GRID_/static __device__ const int8_t R12_GRID_/' $< | $(CDIV) > $@

build/race12_cuda.o: race12_cuda.cu mkw_ftz.cuh $(CUDA_GEN_SRCS) build/race12_cuda.c ../include/mkw_types.h ../include/mkw_sim.h ../include/mkw_race12.h | build
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

race12_gpu: build/race12_cuda.o cpu_objs
	$(NVCC) $(NVCC_FLAGS) build/race12_cuda.o $(CPU_OBJS) ../build/race12.o -o $@ -lm

CUDA_GEN_SRCS := build/math_cuda.c build/kcl_cuda.c build/dynamics_cuda.c build/susp_cuda.c build/collide_cuda.c build/move_cuda.c build/race_cuda.c

build/math_cuda.c: ../src/math.c Makefile | build
	sed 's/^static const \(MkwBaseDec\|MkwSinCosEntry\|MkwAtanEntry\)/static __device__ const \1/' $< | $(CDIV) > $@

build/kcl_cuda.c: ../src/kcl.c Makefile | build
	$(CDIV) $< > $@

build/dynamics_cuda.c: ../src/dynamics.c Makefile | build
	sed 's/^MK_HD void mkw_dyn_calc(/__noinline__ MK_HD void mkw_dyn_calc(/' $< | $(CDIV) > $@

build/susp_cuda.c: ../src/susp.c Makefile | build
	sed 's/^MK_HD void mkw_susp_calc_all(/__noinline__ MK_HD void mkw_susp_calc_all(/' $< | $(CDIV) > $@

build/collide_cuda.c: ../src/collide.c Makefile | build
	sed -e 's/^static MK_HD void calc_rebound(/static __noinline__ MK_HD void calc_rebound(/' \
	    -e 's/^MK_HD void \(mkw_collide_calc\|mkw_collide_post_susp\)(/__noinline__ MK_HD void \1(/' $< | $(CDIV) > $@

build/move_cuda.c: ../src/move.c Makefile | build
	sed -e 's/^static MK_HD void \(move_enter_cannon\|move_calc_cannon\)(/static __noinline__ MK_HD void \1(/' \
	    -e 's/^MK_HD void \(mkw_state_calc\|mkw_move_calc\)(/__noinline__ MK_HD void \1(/' $< | $(CDIV) > $@

build/race_cuda.c: ../src/race.c Makefile | build
	sed -e 's/^static MK_HD void \(race_player_calc\|item_director_calc\|calc_object_collision\|trigger_respawn\|calc_moving_obj\|pull_path_calc\|calc_moving_water\)(/static __noinline__ MK_HD void \1(/' \
	    -e 's/^MK_HD void \(mkw_init_kart\|mkw_step_kart\)(/__noinline__ MK_HD void \1(/' $< | $(CDIV) > $@

build/mkw_cuda.o: mkw_cuda.cu mkw_ftz.cuh $(CUDA_GEN_SRCS) ../include/mkw_types.h ../include/mkw_sim.h | build
	$(NVCC) $(NVCC_FLAGS) -Xptxas -v -c $< -o $@

build/mkw_bench.o: mkw_bench.cu ../include/mkw_types.h ../include/mkw_sim.h | build
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

mkw_bench: build/mkw_cuda.o build/mkw_bench.o cpu_objs
	$(NVCC) $(NVCC_FLAGS) build/mkw_cuda.o build/mkw_bench.o $(CPU_OBJS) -o $@ -lm

# mkw_search: per-thread race_timer/player_frame slots (kcl.c keeps one __device__
# global, which races when thousands of karts at different frames step at once).
build/kcl_search.c: ../src/kcl.c Makefile | build
	sed -e 's/^static __device__ uint32_t s_kcl_race_timer_dev = 0;/static __shared__ uint32_t s_kcl_race_timer_arr[MKW_SEARCH_BLOCK];\n#define s_kcl_race_timer_dev s_kcl_race_timer_arr[threadIdx.x]/' \
	    -e 's/^static __device__ uint32_t s_kcl_player_frame_dev = 0;/static __shared__ uint32_t s_kcl_player_frame_arr[MKW_SEARCH_BLOCK];\n#define s_kcl_player_frame_dev s_kcl_player_frame_arr[threadIdx.x]/' $< | $(CDIV) > $@
	@grep -q 's_kcl_race_timer_arr\[MKW_SEARCH_BLOCK\]' $@ && grep -q 's_kcl_player_frame_arr\[MKW_SEARCH_BLOCK\]' $@ || (echo "kcl_search.c rewrite failed" && rm -f $@ && false)

build/mkw_search.o: mkw_search.cu mkw_ftz.cuh $(CUDA_GEN_SRCS) build/kcl_search.c ../include/mkw_types.h ../include/mkw_sim.h | build
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

mkw_search: build/mkw_search.o cpu_objs
	$(NVCC) $(NVCC_FLAGS) build/mkw_search.o $(CPU_OBJS) -o $@ -lm

# PTX audit: every f32 multiply-by-literal in the -ftz=true build must also exist
# in an IEEE (-ftz=false) build of the same sources, i.e. no `x / C` was folded
# into `x * (1/C)`. Prints the offending constants and fails if any.
ptx_audit: $(CUDA_GEN_SRCS) mkw_ftz.cuh | build
	$(NVCC) $(NVCC_FLAGS) -ptx mkw_cuda.cu -o build/audit_ftz.ptx
	$(NVCC) $(BASE_NVCC) -ftz=false -ptx mkw_cuda.cu -o build/audit_ieee.ptx
	grep -oE 'mul\.rn\.ftz\.f32[^;]*0f[0-9A-F]{8}' build/audit_ftz.ptx | grep -oE '0f[0-9A-F]{8}' | sort -u > build/audit_ftz.consts
	grep -oE 'mul\.rn\.f32[^;]*0f[0-9A-F]{8}' build/audit_ieee.ptx | grep -oE '0f[0-9A-F]{8}' | sort -u > build/audit_ieee.consts
	@echo "div.rn literal-free: ftz=$$(grep -c 'div\.rn\.ftz\.f32' build/audit_ftz.ptx) ieee=$$(grep -c 'div\.rn\.f32' build/audit_ieee.ptx)"
	@extra=$$(comm -23 build/audit_ftz.consts build/audit_ieee.consts); \
	if [ -n "$$extra" ]; then echo "PTX_AUDIT FAIL: folded reciprocal constants: $$extra"; exit 1; \
	else echo "PTX_AUDIT PASS: no literal-divisor reciprocal folds ($$(wc -l < build/audit_ftz.consts) mul-by-literal constants, all present in IEEE build)"; fi

clean:
	rm -rf build mkw_bench mkw_search race12_gpu

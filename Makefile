CC ?= gcc
CFLAGS := -O3 -flto=auto -ffp-contract=off -Wall -Wextra -Wno-unused-parameter -std=c11 -Iinclude
LDFLAGS := -lm

SRCS := src/math.c src/arc.c src/assets.c src/kcl.c src/dynamics.c src/susp.c src/collide.c src/move.c src/race.c src/verify.c
OBJS := $(patsubst src/%.c,build/%.o,$(SRCS))
HDRS := include/mkw_types.h include/mkw_sim.h include/mkw_arc.h include/mkw_race12.h

# 12-player GP layer (race12.c) + its test/benchmark driver. The TT objects are
# shared unchanged; only race12.o and test_race12.o are added.
SIM_OBJS := $(filter-out build/verify.o,$(OBJS))
R12_OBJS := build/race12.o build/test_race12.o

.PHONY: all verify test test_race12 cuda bench search ptx-audit clean check_kcl_osc

all: verify test_race12 out/bin/blueshell

include rl/runtime.mk

build:
	@mkdir -p build

build/%.o: src/%.c $(HDRS) | build
	$(CC) $(CFLAGS) -c $< -o $@

build/test_race12.o: src/test_race12.c $(HDRS) | build
	$(CC) $(CFLAGS) -fopenmp -c $< -o $@

verify: $(OBJS)
	$(CC) $(CFLAGS) $(OBJS) -o $@ $(LDFLAGS)

test_race12: $(SIM_OBJS) $(R12_OBJS)
	$(CC) $(CFLAGS) -fopenmp $(SIM_OBJS) $(R12_OBJS) -o $@ $(LDFLAGS)

test: verify
	./verify --check-math --check-assets --tier 3 --groups

# Closed-form object state machines in kcl.c vs the loops they replaced.
check_kcl_osc: tools/check_kcl_osc.c $(SIM_OBJS)
	$(CC) $(CFLAGS) tools/check_kcl_osc.c $(SIM_OBJS) -o build/check_kcl_osc $(LDFLAGS)
	./build/check_kcl_osc

cuda: verify
	$(MAKE) -C cuda mkw_bench mkw_search ptx_audit race12_gpu

bench: verify
	$(MAKE) -C cuda mkw_bench

search: verify
	$(MAKE) -C cuda mkw_search

ptx-audit:
	$(MAKE) -C cuda ptx_audit

clean:
	rm -rf build verify test_race12 out/bin out/lib
	$(MAKE) -C cuda clean

CC ?= gcc
CFLAGS := -O3 -flto=auto -ffp-contract=off -Wall -Wextra -Wno-unused-parameter -std=c11 -Iinclude
LDFLAGS := -lm

SRCS := src/math.c src/arc.c src/assets.c src/kcl.c src/dynamics.c src/susp.c src/collide.c src/move.c src/race.c src/verify.c
OBJS := $(patsubst src/%.c,build/%.o,$(SRCS))
HDRS := include/mkw_types.h include/mkw_sim.h include/mkw_arc.h

.PHONY: all verify test cuda bench search ptx-audit clean

all: verify

build:
	@mkdir -p build

build/%.o: src/%.c $(HDRS) | build
	$(CC) $(CFLAGS) -c $< -o $@

verify: $(OBJS)
	$(CC) $(CFLAGS) $(OBJS) -o $@ $(LDFLAGS)

test: verify
	./verify --check-math --check-assets --tier 3 --groups

cuda: verify
	$(MAKE) -C cuda mkw_bench mkw_search ptx_audit

bench: verify
	$(MAKE) -C cuda mkw_bench

search: verify
	$(MAKE) -C cuda mkw_search

ptx-audit:
	$(MAKE) -C cuda ptx_audit

clean:
	rm -rf build verify
	$(MAKE) -C cuda clean

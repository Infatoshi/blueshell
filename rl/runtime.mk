RL_CFLAGS := $(filter-out -flto=auto,$(CFLAGS)) -fPIC -Irl
RL_SRC := $(filter-out src/verify.c,$(SRCS)) src/race12.c $(wildcard rl/*.c)
RL_OBJ := $(patsubst %.c,build/runtime/%.o,$(RL_SRC))
build/runtime/%.o: %.c $(HDRS) $(wildcard rl/*.h) rl/runtime.mk
	@mkdir -p $(@D)
	$(CC) $(RL_CFLAGS) -c $< -o $@

out/lib/libblueshell.so: $(RL_OBJ)
	@mkdir -p $(@D)
	$(CC) -shared -Wl,-z,defs $^ -lm -o $@

out/bin/blueshell: rl/blueshell
	@mkdir -p $(@D)
	install -m755 $< $@

.PHONY: runtime
runtime: all out/bin/driver

ARCH ?= sm_120
NVCC ?= nvcc
YAML_LIB := $(or $(wildcard out/deps/usr/lib/x86_64-linux-gnu/libyaml.a),-lyaml)
out/bin/driver: rl/driver.cpp $(wildcard rl/*.hpp rl/*.h) build/runtime/policy.o out/lib/libblueshell.so rl/runtime.mk
	@mkdir -p $(@D)
	$(CXX) -std=c++17 -O3 -Wall -Wextra -ffp-contract=off -fopenmp -Iinclude -Iout/deps/usr/include $< build/runtime/policy.o -Lout/lib -lblueshell -Wl,-rpath,'$$ORIGIN/../lib' $(YAML_LIB) -L$(dir $(shell command -v $(NVCC)))../lib64 -lcudart -lcublas -o $@

build/runtime/policy.o: rl/policy.cu rl/policy.hpp
	@mkdir -p $(@D)
	$(NVCC) -std=c++17 -arch=$(ARCH) -O3 -c $< -o $@

.PHONY: test-runtime
test-runtime: runtime
	bash rl/test-runtime.sh

"""Optional migration test. Replay the same actions in an archived GP library."""
import ctypes as C
import os
import sys

ptr, integer = C.c_void_p, C.c_int


def bind(path):
    lib = C.CDLL(path)
    for name, result, args in (
        ("open", ptr, [C.c_char_p, integer, integer]),
        ("close", None, [ptr]),
        ("race_new", ptr, [ptr, C.c_char_p, ptr, integer, integer, C.c_uint32]),
        ("race_obs", None, [ptr, ptr, integer, ptr, ptr, ptr]),
        ("race_step", None, [ptr, ptr, ptr, ptr]),
        ("race_free", None, [ptr]),
    ):
        fn = getattr(lib, "mkwlo_gp12_" + name)
        fn.restype, fn.argtypes = result, args
    return lib


def sample(lib, course):
    root = os.fsencode(os.environ.get("MKW_DISC_DIR", "out/data/files"))
    track = lib.mkwlo_gp12_open(root, course, 1)
    if not track:
        raise RuntimeError(course)
    vehicles = (C.c_uint32 * 36)(*([22, 23, 0] * 12))
    race = lib.mkwlo_gp12_race_new(track, root, vehicles, 2, 4, 101)
    if not race:
        raise RuntimeError(course)
    try:
        out = (C.c_float * (290 * 12))()
        prev = (integer * 12)(*([1] * 12))
        actions = (integer * 48)()
        for f in range(601):
            if f % 50 == 0:
                lib.mkwlo_gp12_race_obs(track, race, (f // 50) % 2, prev if f else None, actions, out)
                yield bytes(out)
            for p in range(12):
                actions[p*4:p*4+4] = (5 + (p + f // 31) % 5, 7, 5 if f % 97 == 0 else 1, 0)
            lib.mkwlo_gp12_race_step(track, race, actions, None)
    finally:
        lib.mkwlo_gp12_race_free(race)
        lib.mkwlo_gp12_close(track)


if __name__ == "__main__":
    old, new = bind(sys.argv[1]), bind("out/lib/libblueshell.so")
    count = 0
    for course in range(32):
        for i, (a, b) in enumerate(zip(sample(old, course), sample(new, course), strict=True)):
            if a != b:
                k = next(k for k, pair in enumerate(zip(a, b)) if pair[0] != pair[1]) // 4
                raise ValueError(f"course={course} frame={50*i} kart={k//290} feature={k%290}")
            count += len(a) // 4
    print(f"32 courses, {count} observation floats bit-identical")

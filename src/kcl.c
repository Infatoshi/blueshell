#include "mkw_sim.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

/* Bit-exact KCL octree + prism sphere collision.
 * Reference: Kinoko game/field/KColData, CourseColMgr, CollisionInfo */

#define KCL_SOFT_WALL_MASK     0x8000u
#define KCL_MASK_DIRECTIONAL   0x05070000u
#define KCL_MASK_SOLID_SURFACE 0xF0F8FFFFu
#define KCL_MASK_FLOOR         0x20E80FFFu
#define KCL_MASK_WALL          0xD010F000u
#define KCL_TYPE_WALL2         0x0Fu
#define KCL_F_PI               3.1415927f

#ifdef __CUDACC__
static __device__ uint32_t s_kcl_race_timer_dev = 0;
static __device__ uint32_t s_kcl_player_frame_dev = 0;
#endif
/* Thread-local so independent races can be stepped from OpenMP threads. */
#if defined(__cplusplus)
#define MKW_HOST_TLS thread_local
#else
#define MKW_HOST_TLS _Thread_local
#endif
static MKW_HOST_TLS uint32_t s_kcl_race_timer_host = 0;
static MKW_HOST_TLS uint32_t s_kcl_player_frame_host = 0;

MK_HD void mkw_kcl_set_time(uint32_t race_timer, uint32_t player_frame) {
#ifdef __CUDA_ARCH__
    s_kcl_race_timer_dev = race_timer;
    s_kcl_player_frame_dev = player_frame;
#else
    s_kcl_race_timer_host = race_timer;
    s_kcl_player_frame_host = player_frame;
#endif
}

MK_HD static inline uint32_t kcl_get_race_timer(void) {
#ifdef __CUDA_ARCH__
    return s_kcl_race_timer_dev;
#else
    return s_kcl_race_timer_host;
#endif
}

MK_HD static inline uint32_t kcl_get_player_frame(void) {
#ifdef __CUDA_ARCH__
    return s_kcl_player_frame_dev;
#else
    return s_kcl_player_frame_host;
#endif
}

/* Closed forms of two per-frame object state machines that used to be
 * replayed with a loop of player_frame iterations on every collision query
 * (O(race time) per query, which made long races on Toad's Factory slow).
 * Both are exact: tools/check_kcl_osc.c compares them with the original
 * loops exhaustively.
 *
 * Oscillator with a dwell at period/2 (GOBJ 0x1f5), original loop:
 *   for each step: if (wait == 0) ++osc;  if (osc == period/2) ++wait;
 *                  if (wait > wait_dur) wait = 0;  if (osc > period) osc = 0;
 * From (0, 0) the cycle has length period + 1 + wait_dur: osc = r below
 * period/2, holds period/2 for wait_dur + 1 steps, then osc = r - wait_dur. */
MK_HD uint32_t mkw_kcl_osc_after(uint32_t period, uint32_t wait_dur, uint32_t osc0, uint32_t steps) {
    uint64_t h = period / 2u, d = wait_dur;
    uint64_t len = (uint64_t)period + 1u + d;
    uint64_t r;
    if (steps == 0u) return osc0;
    if (osc0 > period) {
        r = (uint64_t)(steps - 1u) % len; /* first step wraps osc to 0 */
    } else {
        uint64_t r0 = (osc0 < h) ? osc0 : ((osc0 == h) ? h + d : (uint64_t)osc0 + d);
        r = (r0 + steps) % len;
    }
    if (r < h) return (uint32_t)r;
    if (r <= h + d) return (uint32_t)h;
    return (uint32_t)(r - d);
}

/* Wrapping counter (GOBJ 0x1fb): each step `if (c++ > per) c = 0`. */
MK_HD uint32_t mkw_kcl_wrap_after(uint32_t per, uint32_t c0, uint32_t steps) {
    uint64_t len = (uint64_t)per + 2u;
    if (steps == 0u) return c0;
    if ((uint64_t)c0 > (uint64_t)per + 1u) return (uint32_t)((uint64_t)(steps - 1u) % len);
    return (uint32_t)(((uint64_t)c0 + steps) % len);
}

MK_HD static inline uint16_t kcl_le16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

MK_HD static inline uint32_t kcl_le32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

MK_HD static inline float kcl_fmaf(float x, float y, float z) {
    return (float)((double)x * (double)y + (double)z);
}

MK_HD static inline float kcl_fmsf(float x, float y, float z) {
    return (float)((double)x * (double)y - (double)z);
}

typedef struct {
    float sinVal, cosVal, sinDt, cosDt;
} KclSinCosEntry;

#ifdef __CUDACC__
static __device__ const KclSinCosEntry kcl_sincos_tbl[257] = {
#else
static const KclSinCosEntry kcl_sincos_tbl[257] = {
#endif
    {0.000000f, 1.000000f, 0.024541f, -0.000301f},
    {0.024541f, 0.999699f, 0.024526f, -0.000903f},
    {0.049068f, 0.998795f, 0.024497f, -0.001505f},
    {0.073565f, 0.997290f, 0.024453f, -0.002106f},
    {0.098017f, 0.995185f, 0.024394f, -0.002705f},
    {0.122411f, 0.992480f, 0.024320f, -0.003303f},
    {0.146730f, 0.989177f, 0.024231f, -0.003899f},
    {0.170962f, 0.985278f, 0.024128f, -0.004492f},
    {0.195090f, 0.980785f, 0.024011f, -0.005083f},
    {0.219101f, 0.975702f, 0.023879f, -0.005671f},
    {0.242980f, 0.970031f, 0.023733f, -0.006255f},
    {0.266713f, 0.963776f, 0.023572f, -0.006836f},
    {0.290285f, 0.956940f, 0.023397f, -0.007412f},
    {0.313682f, 0.949528f, 0.023208f, -0.007984f},
    {0.336890f, 0.941544f, 0.023005f, -0.008551f},
    {0.359895f, 0.932993f, 0.022788f, -0.009113f},
    {0.382683f, 0.923880f, 0.022558f, -0.009670f},
    {0.405241f, 0.914210f, 0.022314f, -0.010220f},
    {0.427555f, 0.903989f, 0.022056f, -0.010765f},
    {0.449611f, 0.893224f, 0.021785f, -0.011303f},
    {0.471397f, 0.881921f, 0.021501f, -0.011834f},
    {0.492898f, 0.870087f, 0.021205f, -0.012358f},
    {0.514103f, 0.857729f, 0.020895f, -0.012875f},
    {0.534998f, 0.844854f, 0.020573f, -0.013384f},
    {0.555570f, 0.831470f, 0.020238f, -0.013885f},
    {0.575808f, 0.817585f, 0.019891f, -0.014377f},
    {0.595699f, 0.803208f, 0.019532f, -0.014861f},
    {0.615232f, 0.788346f, 0.019162f, -0.015336f},
    {0.634393f, 0.773010f, 0.018780f, -0.015802f},
    {0.653173f, 0.757209f, 0.018386f, -0.016258f},
    {0.671559f, 0.740951f, 0.017982f, -0.016704f},
    {0.689541f, 0.724247f, 0.017566f, -0.017140f},
    {0.707107f, 0.707107f, 0.017140f, -0.017566f},
    {0.724247f, 0.689541f, 0.016704f, -0.017982f},
    {0.740951f, 0.671559f, 0.016258f, -0.018386f},
    {0.757209f, 0.653173f, 0.015802f, -0.018780f},
    {0.773010f, 0.634393f, 0.015336f, -0.019162f},
    {0.788346f, 0.615232f, 0.014861f, -0.019532f},
    {0.803208f, 0.595699f, 0.014377f, -0.019891f},
    {0.817585f, 0.575808f, 0.013885f, -0.020238f},
    {0.831470f, 0.555570f, 0.013384f, -0.020573f},
    {0.844854f, 0.534998f, 0.012875f, -0.020895f},
    {0.857729f, 0.514103f, 0.012358f, -0.021205f},
    {0.870087f, 0.492898f, 0.011834f, -0.021501f},
    {0.881921f, 0.471397f, 0.011303f, -0.021785f},
    {0.893224f, 0.449611f, 0.010765f, -0.022056f},
    {0.903989f, 0.427555f, 0.010220f, -0.022314f},
    {0.914210f, 0.405241f, 0.009670f, -0.022558f},
    {0.923880f, 0.382683f, 0.009113f, -0.022788f},
    {0.932993f, 0.359895f, 0.008551f, -0.023005f},
    {0.941544f, 0.336890f, 0.007984f, -0.023208f},
    {0.949528f, 0.313682f, 0.007412f, -0.023397f},
    {0.956940f, 0.290285f, 0.006836f, -0.023572f},
    {0.963776f, 0.266713f, 0.006255f, -0.023733f},
    {0.970031f, 0.242980f, 0.005671f, -0.023879f},
    {0.975702f, 0.219101f, 0.005083f, -0.024011f},
    {0.980785f, 0.195090f, 0.004492f, -0.024128f},
    {0.985278f, 0.170962f, 0.003899f, -0.024231f},
    {0.989177f, 0.146730f, 0.003303f, -0.024320f},
    {0.992480f, 0.122411f, 0.002705f, -0.024394f},
    {0.995185f, 0.098017f, 0.002106f, -0.024453f},
    {0.997290f, 0.073565f, 0.001505f, -0.024497f},
    {0.998795f, 0.049068f, 0.000903f, -0.024526f},
    {0.999699f, 0.024541f, 0.000301f, -0.024541f},
    {1.000000f, 0.000000f, -0.000301f, -0.024541f},
    {0.999699f, -0.024541f, -0.000903f, -0.024526f},
    {0.998795f, -0.049068f, -0.001505f, -0.024497f},
    {0.997290f, -0.073565f, -0.002106f, -0.024453f},
    {0.995185f, -0.098017f, -0.002705f, -0.024394f},
    {0.992480f, -0.122411f, -0.003303f, -0.024320f},
    {0.989177f, -0.146730f, -0.003899f, -0.024231f},
    {0.985278f, -0.170962f, -0.004492f, -0.024128f},
    {0.980785f, -0.195090f, -0.005083f, -0.024011f},
    {0.975702f, -0.219101f, -0.005671f, -0.023879f},
    {0.970031f, -0.242980f, -0.006255f, -0.023733f},
    {0.963776f, -0.266713f, -0.006836f, -0.023572f},
    {0.956940f, -0.290285f, -0.007412f, -0.023397f},
    {0.949528f, -0.313682f, -0.007984f, -0.023208f},
    {0.941544f, -0.336890f, -0.008551f, -0.023005f},
    {0.932993f, -0.359895f, -0.009113f, -0.022788f},
    {0.923880f, -0.382683f, -0.009670f, -0.022558f},
    {0.914210f, -0.405241f, -0.010220f, -0.022314f},
    {0.903989f, -0.427555f, -0.010765f, -0.022056f},
    {0.893224f, -0.449611f, -0.011303f, -0.021785f},
    {0.881921f, -0.471397f, -0.011834f, -0.021501f},
    {0.870087f, -0.492898f, -0.012358f, -0.021205f},
    {0.857729f, -0.514103f, -0.012875f, -0.020895f},
    {0.844854f, -0.534998f, -0.013384f, -0.020573f},
    {0.831470f, -0.555570f, -0.013885f, -0.020238f},
    {0.817585f, -0.575808f, -0.014377f, -0.019891f},
    {0.803208f, -0.595699f, -0.014861f, -0.019532f},
    {0.788346f, -0.615232f, -0.015336f, -0.019162f},
    {0.773010f, -0.634393f, -0.015802f, -0.018780f},
    {0.757209f, -0.653173f, -0.016258f, -0.018386f},
    {0.740951f, -0.671559f, -0.016704f, -0.017982f},
    {0.724247f, -0.689541f, -0.017140f, -0.017566f},
    {0.707107f, -0.707107f, -0.017566f, -0.017140f},
    {0.689541f, -0.724247f, -0.017982f, -0.016704f},
    {0.671559f, -0.740951f, -0.018386f, -0.016258f},
    {0.653173f, -0.757209f, -0.018780f, -0.015802f},
    {0.634393f, -0.773010f, -0.019162f, -0.015336f},
    {0.615232f, -0.788346f, -0.019532f, -0.014861f},
    {0.595699f, -0.803208f, -0.019891f, -0.014377f},
    {0.575808f, -0.817585f, -0.020238f, -0.013885f},
    {0.555570f, -0.831470f, -0.020573f, -0.013384f},
    {0.534998f, -0.844854f, -0.020895f, -0.012875f},
    {0.514103f, -0.857729f, -0.021205f, -0.012358f},
    {0.492898f, -0.870087f, -0.021501f, -0.011834f},
    {0.471397f, -0.881921f, -0.021785f, -0.011303f},
    {0.449611f, -0.893224f, -0.022056f, -0.010765f},
    {0.427555f, -0.903989f, -0.022314f, -0.010220f},
    {0.405241f, -0.914210f, -0.022558f, -0.009670f},
    {0.382683f, -0.923880f, -0.022788f, -0.009113f},
    {0.359895f, -0.932993f, -0.023005f, -0.008551f},
    {0.336890f, -0.941544f, -0.023208f, -0.007984f},
    {0.313682f, -0.949528f, -0.023397f, -0.007412f},
    {0.290285f, -0.956940f, -0.023572f, -0.006836f},
    {0.266713f, -0.963776f, -0.023733f, -0.006255f},
    {0.242980f, -0.970031f, -0.023879f, -0.005671f},
    {0.219101f, -0.975702f, -0.024011f, -0.005083f},
    {0.195090f, -0.980785f, -0.024128f, -0.004492f},
    {0.170962f, -0.985278f, -0.024231f, -0.003899f},
    {0.146730f, -0.989177f, -0.024320f, -0.003303f},
    {0.122411f, -0.992480f, -0.024394f, -0.002705f},
    {0.098017f, -0.995185f, -0.024453f, -0.002106f},
    {0.073565f, -0.997290f, -0.024497f, -0.001505f},
    {0.049068f, -0.998795f, -0.024526f, -0.000903f},
    {0.024541f, -0.999699f, -0.024541f, -0.000301f},
    {0.000000f, -1.000000f, -0.024541f, 0.000301f},
    {-0.024541f, -0.999699f, -0.024526f, 0.000903f},
    {-0.049068f, -0.998795f, -0.024497f, 0.001505f},
    {-0.073565f, -0.997290f, -0.024453f, 0.002106f},
    {-0.098017f, -0.995185f, -0.024394f, 0.002705f},
    {-0.122411f, -0.992480f, -0.024320f, 0.003303f},
    {-0.146730f, -0.989177f, -0.024231f, 0.003899f},
    {-0.170962f, -0.985278f, -0.024128f, 0.004492f},
    {-0.195090f, -0.980785f, -0.024011f, 0.005083f},
    {-0.219101f, -0.975702f, -0.023879f, 0.005671f},
    {-0.242980f, -0.970031f, -0.023733f, 0.006255f},
    {-0.266713f, -0.963776f, -0.023572f, 0.006836f},
    {-0.290285f, -0.956940f, -0.023397f, 0.007412f},
    {-0.313682f, -0.949528f, -0.023208f, 0.007984f},
    {-0.336890f, -0.941544f, -0.023005f, 0.008551f},
    {-0.359895f, -0.932993f, -0.022788f, 0.009113f},
    {-0.382683f, -0.923880f, -0.022558f, 0.009670f},
    {-0.405241f, -0.914210f, -0.022314f, 0.010220f},
    {-0.427555f, -0.903989f, -0.022056f, 0.010765f},
    {-0.449611f, -0.893224f, -0.021785f, 0.011303f},
    {-0.471397f, -0.881921f, -0.021501f, 0.011834f},
    {-0.492898f, -0.870087f, -0.021205f, 0.012358f},
    {-0.514103f, -0.857729f, -0.020895f, 0.012875f},
    {-0.534998f, -0.844854f, -0.020573f, 0.013384f},
    {-0.555570f, -0.831470f, -0.020238f, 0.013885f},
    {-0.575808f, -0.817585f, -0.019891f, 0.014377f},
    {-0.595699f, -0.803208f, -0.019532f, 0.014861f},
    {-0.615232f, -0.788346f, -0.019162f, 0.015336f},
    {-0.634393f, -0.773010f, -0.018780f, 0.015802f},
    {-0.653173f, -0.757209f, -0.018386f, 0.016258f},
    {-0.671559f, -0.740951f, -0.017982f, 0.016704f},
    {-0.689541f, -0.724247f, -0.017566f, 0.017140f},
    {-0.707107f, -0.707107f, -0.017140f, 0.017566f},
    {-0.724247f, -0.689541f, -0.016704f, 0.017982f},
    {-0.740951f, -0.671559f, -0.016258f, 0.018386f},
    {-0.757209f, -0.653173f, -0.015802f, 0.018780f},
    {-0.773010f, -0.634393f, -0.015336f, 0.019162f},
    {-0.788346f, -0.615232f, -0.014861f, 0.019532f},
    {-0.803208f, -0.595699f, -0.014377f, 0.019891f},
    {-0.817585f, -0.575808f, -0.013885f, 0.020238f},
    {-0.831470f, -0.555570f, -0.013384f, 0.020573f},
    {-0.844854f, -0.534998f, -0.012875f, 0.020895f},
    {-0.857729f, -0.514103f, -0.012358f, 0.021205f},
    {-0.870087f, -0.492898f, -0.011834f, 0.021501f},
    {-0.881921f, -0.471397f, -0.011303f, 0.021785f},
    {-0.893224f, -0.449611f, -0.010765f, 0.022056f},
    {-0.903989f, -0.427555f, -0.010220f, 0.022314f},
    {-0.914210f, -0.405241f, -0.009670f, 0.022558f},
    {-0.923880f, -0.382683f, -0.009113f, 0.022788f},
    {-0.932993f, -0.359895f, -0.008551f, 0.023005f},
    {-0.941544f, -0.336890f, -0.007984f, 0.023208f},
    {-0.949528f, -0.313682f, -0.007412f, 0.023397f},
    {-0.956940f, -0.290285f, -0.006836f, 0.023572f},
    {-0.963776f, -0.266713f, -0.006255f, 0.023733f},
    {-0.970031f, -0.242980f, -0.005671f, 0.023879f},
    {-0.975702f, -0.219101f, -0.005083f, 0.024011f},
    {-0.980785f, -0.195090f, -0.004492f, 0.024128f},
    {-0.985278f, -0.170962f, -0.003899f, 0.024231f},
    {-0.989177f, -0.146730f, -0.003303f, 0.024320f},
    {-0.992480f, -0.122411f, -0.002705f, 0.024394f},
    {-0.995185f, -0.098017f, -0.002106f, 0.024453f},
    {-0.997290f, -0.073565f, -0.001505f, 0.024497f},
    {-0.998795f, -0.049068f, -0.000903f, 0.024526f},
    {-0.999699f, -0.024541f, -0.000301f, 0.024541f},
    {-1.000000f, -0.000000f, 0.000301f, 0.024541f},
    {-0.999699f, 0.024541f, 0.000903f, 0.024526f},
    {-0.998795f, 0.049068f, 0.001505f, 0.024497f},
    {-0.997290f, 0.073565f, 0.002106f, 0.024453f},
    {-0.995185f, 0.098017f, 0.002705f, 0.024394f},
    {-0.992480f, 0.122411f, 0.003303f, 0.024320f},
    {-0.989177f, 0.146730f, 0.003899f, 0.024231f},
    {-0.985278f, 0.170962f, 0.004492f, 0.024128f},
    {-0.980785f, 0.195090f, 0.005083f, 0.024011f},
    {-0.975702f, 0.219101f, 0.005671f, 0.023879f},
    {-0.970031f, 0.242980f, 0.006255f, 0.023733f},
    {-0.963776f, 0.266713f, 0.006836f, 0.023572f},
    {-0.956940f, 0.290285f, 0.007412f, 0.023397f},
    {-0.949528f, 0.313682f, 0.007984f, 0.023208f},
    {-0.941544f, 0.336890f, 0.008551f, 0.023005f},
    {-0.932993f, 0.359895f, 0.009113f, 0.022788f},
    {-0.923880f, 0.382683f, 0.009670f, 0.022558f},
    {-0.914210f, 0.405241f, 0.010220f, 0.022314f},
    {-0.903989f, 0.427555f, 0.010765f, 0.022056f},
    {-0.893224f, 0.449611f, 0.011303f, 0.021785f},
    {-0.881921f, 0.471397f, 0.011834f, 0.021501f},
    {-0.870087f, 0.492898f, 0.012358f, 0.021205f},
    {-0.857729f, 0.514103f, 0.012875f, 0.020895f},
    {-0.844854f, 0.534998f, 0.013384f, 0.020573f},
    {-0.831470f, 0.555570f, 0.013885f, 0.020238f},
    {-0.817585f, 0.575808f, 0.014377f, 0.019891f},
    {-0.803208f, 0.595699f, 0.014861f, 0.019532f},
    {-0.788346f, 0.615232f, 0.015336f, 0.019162f},
    {-0.773010f, 0.634393f, 0.015802f, 0.018780f},
    {-0.757209f, 0.653173f, 0.016258f, 0.018386f},
    {-0.740951f, 0.671559f, 0.016704f, 0.017982f},
    {-0.724247f, 0.689541f, 0.017140f, 0.017566f},
    {-0.707107f, 0.707107f, 0.017566f, 0.017140f},
    {-0.689541f, 0.724247f, 0.017982f, 0.016704f},
    {-0.671559f, 0.740951f, 0.018386f, 0.016258f},
    {-0.653173f, 0.757209f, 0.018780f, 0.015802f},
    {-0.634393f, 0.773010f, 0.019162f, 0.015336f},
    {-0.615232f, 0.788346f, 0.019532f, 0.014861f},
    {-0.595699f, 0.803208f, 0.019891f, 0.014377f},
    {-0.575808f, 0.817585f, 0.020238f, 0.013885f},
    {-0.555570f, 0.831470f, 0.020573f, 0.013384f},
    {-0.534998f, 0.844854f, 0.020895f, 0.012875f},
    {-0.514103f, 0.857729f, 0.021205f, 0.012358f},
    {-0.492898f, 0.870087f, 0.021501f, 0.011834f},
    {-0.471397f, 0.881921f, 0.021785f, 0.011303f},
    {-0.449611f, 0.893224f, 0.022056f, 0.010765f},
    {-0.427555f, 0.903989f, 0.022314f, 0.010220f},
    {-0.405241f, 0.914210f, 0.022558f, 0.009670f},
    {-0.382683f, 0.923880f, 0.022788f, 0.009113f},
    {-0.359895f, 0.932993f, 0.023005f, 0.008551f},
    {-0.336890f, 0.941544f, 0.023208f, 0.007984f},
    {-0.313682f, 0.949528f, 0.023397f, 0.007412f},
    {-0.290285f, 0.956940f, 0.023572f, 0.006836f},
    {-0.266713f, 0.963776f, 0.023733f, 0.006255f},
    {-0.242980f, 0.970031f, 0.023879f, 0.005671f},
    {-0.219101f, 0.975702f, 0.024011f, 0.005083f},
    {-0.195090f, 0.980785f, 0.024128f, 0.004492f},
    {-0.170962f, 0.985278f, 0.024231f, 0.003899f},
    {-0.146730f, 0.989177f, 0.024320f, 0.003303f},
    {-0.122411f, 0.992480f, 0.024394f, 0.002705f},
    {-0.098017f, 0.995185f, 0.024453f, 0.002106f},
    {-0.073565f, 0.997290f, 0.024497f, 0.001505f},
    {-0.049068f, 0.998795f, 0.024526f, 0.000903f},
    {-0.024541f, 0.999699f, 0.024541f, 0.000301f},
    {-0.000000f, 1.000000f, 0.024541f, -0.000301f},
};

MK_HD static inline void kcl_sincos_fidx(float rad, float *out_sin, float *out_cos) {
    float fidx = (128.0f / KCL_F_PI) * rad;
    float abs_fidx = fabsf(fidx);
    while (abs_fidx >= 65536.0f) {
        abs_fidx -= 65536.0f;
    }
    uint16_t idx = (uint16_t)abs_fidx;
    float r = abs_fidx - (float)idx;
    idx &= 0xFFu;
    float cs = fmaf(kcl_sincos_tbl[idx].cosDt, r, kcl_sincos_tbl[idx].cosVal);
    float sn = fmaf(kcl_sincos_tbl[idx].sinDt, r, kcl_sincos_tbl[idx].sinVal);
    if (fidx < 0.0f) sn = -sn;
    *out_sin = sn;
    *out_cos = cs;
}

MK_HD static inline float kcl_finv(float x) {
    float inv = mkw_fres(x);
    float inv_double = inv + inv;
    float inv_sq = inv * inv;
    return -kcl_fmsf(x, inv_sq, inv_double);
}

MK_HD static inline void kcl_m34_make_rt(MkwMat34 *out, MkwVec3 r, MkwVec3 t) {
    float sx = mkw_sinf(r.x), sy = mkw_sinf(r.y), sz = mkw_sinf(r.z);
    float cx = mkw_cosf(r.x), cy = mkw_cosf(r.y), cz = mkw_cosf(r.z);
    float c0_c2 = cx * cz;
    float s0_s1 = sx * sy;
    float c0_s2 = cx * sz;

    out->m[0][0] = cy * cz;
    out->m[1][0] = cy * sz;
    out->m[2][0] = -sy;

    out->m[0][1] = (s0_s1 * cz) - c0_s2;
    out->m[1][1] = (s0_s1 * sz) + c0_c2;
    out->m[2][1] = sx * cy;

    out->m[0][2] = (c0_c2 * sy) + (sx * sz);
    out->m[1][2] = (c0_s2 * sy) - (sx * cz);
    out->m[2][2] = cx * cy;

    out->m[0][3] = t.x;
    out->m[1][3] = t.y;
    out->m[2][3] = t.z;
}

MK_HD static inline bool kcl_m34_ps_inverse(const MkwMat34 *in, MkwMat34 *out) {
    float f14 = kcl_fmsf(in->m[0][1], in->m[1][2], in->m[1][1] * in->m[0][2]);
    float f15 = kcl_fmsf(in->m[1][1], in->m[2][2], in->m[2][1] * in->m[1][2]);
    float f13 = kcl_fmsf(in->m[2][1], in->m[0][2], in->m[0][1] * in->m[2][2]);
    float det = kcl_fmaf(in->m[2][0], f14, kcl_fmaf(in->m[1][0], f13, in->m[0][0] * f15));
    if (det == 0.0f) return false;
    float inv_det = kcl_finv(det);

    out->m[0][0] = f15 * inv_det;
    out->m[0][1] = f13 * inv_det;
    out->m[0][2] = f14 * inv_det;
    out->m[1][0] = kcl_fmsf(in->m[1][2], in->m[2][0], in->m[2][2] * in->m[1][0]) * inv_det;
    out->m[1][1] = kcl_fmsf(in->m[2][2], in->m[0][0], in->m[0][2] * in->m[2][0]) * inv_det;
    out->m[1][2] = kcl_fmsf(in->m[0][2], in->m[1][0], in->m[1][2] * in->m[0][0]) * inv_det;
    out->m[2][0] = kcl_fmsf(in->m[1][0], in->m[2][1], in->m[1][1] * in->m[2][0]) * inv_det;
    out->m[2][1] = kcl_fmsf(in->m[0][1], in->m[2][0], in->m[0][0] * in->m[2][1]) * inv_det;
    out->m[2][2] = kcl_fmsf(in->m[0][0], in->m[1][1], in->m[0][1] * in->m[1][0]) * inv_det;

    out->m[0][3] = -kcl_fmaf(out->m[0][2], in->m[2][3], kcl_fmaf(out->m[0][1], in->m[1][3], out->m[0][0] * in->m[0][3]));
    out->m[1][3] = -kcl_fmaf(out->m[1][2], in->m[2][3], kcl_fmaf(out->m[1][1], in->m[1][3], out->m[1][0] * in->m[0][3]));
    out->m[2][3] = -kcl_fmaf(out->m[2][2], in->m[2][3], kcl_fmaf(out->m[2][1], in->m[1][3], out->m[2][0] * in->m[0][3]));
    return true;
}

MK_HD static inline MkwVec3 kcl_m34_mul_pos(const MkwMat34 *m, MkwVec3 v) {
    return (MkwVec3){
        kcl_fmaf(m->m[0][2], v.z, m->m[0][0] * v.x) + kcl_fmaf(m->m[0][3], 1.0f, m->m[0][1] * v.y),
        kcl_fmaf(m->m[1][2], v.z, m->m[1][0] * v.x) + kcl_fmaf(m->m[1][3], 1.0f, m->m[1][1] * v.y),
        kcl_fmaf(m->m[2][2], v.z, m->m[2][0] * v.x) + kcl_fmaf(m->m[2][3], 1.0f, m->m[2][1] * v.y)
    };
}

MK_HD static inline MkwVec3 kcl_m34_mul_vec(const MkwMat34 *m, MkwVec3 v) {
    return (MkwVec3){
        kcl_fmaf(m->m[0][2], v.z, kcl_fmaf(m->m[0][1], v.y, m->m[0][0] * v.x)),
        kcl_fmaf(m->m[1][2], v.z, kcl_fmaf(m->m[1][1], v.y, m->m[1][0] * v.x)),
        kcl_fmaf(m->m[2][2], v.z, kcl_fmaf(m->m[2][1], v.y, m->m[2][0] * v.x))
    };
}

MK_HD static inline float kcl_ps_dot(MkwVec3 a, MkwVec3 b) {
    float y_ = a.y * b.y;
    float xy = kcl_fmaf(a.x, b.x, y_);
    return xy + a.z * b.z;
}

MK_HD static inline float kcl_ps_sqmag(MkwVec3 a) {
    float x_ = a.x * a.x;
    float zx = kcl_fmaf(a.z, a.z, x_);
    return zx + a.y * a.y;
}

MK_HD static inline MkwVec3 kcl_v3_min(MkwVec3 a, MkwVec3 b) {
    return (MkwVec3){
        a.x < b.x ? a.x : b.x,
        a.y < b.y ? a.y : b.y,
        a.z < b.z ? a.z : b.z
    };
}

MK_HD static inline MkwVec3 kcl_v3_max(MkwVec3 a, MkwVec3 b) {
    return (MkwVec3){
        a.x > b.x ? a.x : b.x,
        a.y > b.y ? a.y : b.y,
        a.z > b.z ? a.z : b.z
    };
}

MK_HD static const uint8_t *kcl_search_block(const MkwKcl *kcl, MkwVec3 pos) {
    int32_t x = (int32_t)(pos.x - kcl->min_pos.x);
    int32_t y = (int32_t)(pos.y - kcl->min_pos.y);
    int32_t z = (int32_t)(pos.z - kcl->min_pos.z);

    if (((uint32_t)x & kcl->x_mask) ||
        ((uint32_t)y & kcl->y_mask) ||
        ((uint32_t)z & kcl->z_mask)) {
        return NULL;
    }

    uint32_t shift = kcl->coord_shift;
    const uint8_t *cur_block = kcl->octree;
    uint32_t index = 4u * ((((uint32_t)z >> shift) << kcl->z_shift) |
                           (((uint32_t)y >> shift) << kcl->y_shift) |
                           ((uint32_t)x >> shift));
    uint32_t offset;

    for (;;) {
        offset = kcl_le32(cur_block + index);
        if ((offset & 0x80000000u) != 0u) {
            break;
        }

        shift--;
        cur_block += offset;

        uint32_t x_shift = (1u * ((uint32_t)x >> shift)) & 1u;
        uint32_t y_shift = (2u * ((uint32_t)y >> shift)) & 2u;
        uint32_t z_shift = (4u * ((uint32_t)z >> shift)) & 4u;
        index = 4u * (x_shift | y_shift | z_shift);
    }

    return cur_block + (offset & ~0x80000000u);
}

MK_HD static bool kcl_check_sphere_prism(const MkwKcl *kcl, uint16_t prism_idx,
                                         MkwVec3 pos, MkwVec3 movement,
                                         float radius, uint32_t type_mask,
                                         bool is_movement,
                                         float *out_dist, MkwVec3 *out_fnrm,
                                         uint16_t *out_attr) {
    if (prism_idx == 0 || prism_idx > kcl->num_prisms) {
        return false;
    }

    uint16_t attribute;
    uint32_t attr_mask;
    MkwVec3 vtx, fnrm, enrm1, enrm2, enrm3;
    float height;

#ifndef __CUDA_ARCH__
    if (kcl->prisms_fast) {
        const MkwKclPrismFast *pf = &kcl->prisms_fast[prism_idx];
        attribute = pf->attribute;
        attr_mask = 1u << (attribute & 0x1Fu);
        if ((attr_mask & type_mask) == 0u) {
            return false;
        }
        vtx    = pf->vtx;
        fnrm   = pf->fnrm;
        enrm1  = pf->enrm1;
        enrm2  = pf->enrm2;
        enrm3  = pf->enrm3;
        height = pf->len;
    } else
#endif
    {
        const MkwKclPrism *pr = &kcl->prisms[prism_idx];
        attribute = pr->attribute;
        attr_mask = 1u << (attribute & 0x1Fu);
        if ((attr_mask & type_mask) == 0u) {
            return false;
        }
        vtx    = kcl->pos[pr->pos_idx];
        fnrm   = kcl->nrm[pr->fnrm_idx];
        enrm1  = kcl->nrm[pr->enrm1_idx];
        enrm2  = kcl->nrm[pr->enrm2_idx];
        enrm3  = kcl->nrm[pr->enrm3_idx];
        height = pr->len;
    }

    MkwVec3 rel = mkw_v3_sub(pos, vtx);

    float plane_dist = kcl_ps_dot(rel, fnrm);
    float dist_in_plane = radius - plane_dist;
    if (dist_in_plane <= 0.0f) {
        return false;
    }

    float dist_ca = kcl_ps_dot(rel, enrm1);
    if (radius <= dist_ca) {
        return false;
    }

    float dist_ab = kcl_ps_dot(rel, enrm2);
    if (radius <= dist_ab) {
        return false;
    }

    float dist_bc = kcl_ps_dot(rel, enrm3) - height;
    if (radius <= dist_bc) {
        return false;
    }

    if (dist_in_plane >= kcl->prism_thickness) {
        return false;
    }

    if (is_movement && (attr_mask & KCL_MASK_DIRECTIONAL) != 0u &&
        mkw_v3_dot(movement, fnrm) > 0.0f) {
        return false;
    }

    if (dist_ab <= 0.0f && dist_bc <= 0.0f && dist_ca <= 0.0f) {
        if (is_movement) {
            MkwVec3 last_pos = mkw_v3_sub(rel, movement);
            if (plane_dist < 0.0f && kcl_ps_dot(last_pos, fnrm) < 0.0f) {
                return false;
            }
        }
        *out_dist = dist_in_plane;
        *out_fnrm = fnrm;
        *out_attr = attribute;
        return true;
    }

    MkwVec3 edge_nor, other_edge_nor;
    float edge_dist, other_edge_dist;
    bool swap = false;
    bool swap_norms = false;

    if (dist_ab >= dist_ca && dist_ab > dist_bc) {
        edge_nor = enrm2;
        edge_dist = dist_ab;
        if (dist_ca >= dist_bc) {
            other_edge_nor = enrm1;
            other_edge_dist = dist_ca;
            swap_norms = true;
        } else {
            other_edge_nor = enrm3;
            other_edge_dist = dist_bc;
            swap = true;
        }
    } else if (dist_bc >= dist_ca) {
        edge_nor = enrm3;
        edge_dist = dist_bc;
        if (dist_ab >= dist_ca) {
            other_edge_nor = enrm2;
            other_edge_dist = dist_ab;
            swap_norms = true;
        } else {
            other_edge_nor = enrm1;
            other_edge_dist = dist_ca;
            swap = true;
        }
    } else {
        edge_nor = enrm1;
        edge_dist = dist_ca;
        if (dist_bc >= dist_ab) {
            other_edge_nor = enrm3;
            other_edge_dist = dist_bc;
            swap_norms = true;
        } else {
            other_edge_nor = enrm2;
            other_edge_dist = dist_ab;
            swap = true;
        }
    }

    float cos_v = kcl_ps_dot(edge_nor, other_edge_nor);
    float sq_dist;
    if (cos_v * edge_dist > other_edge_dist) {
        if (!is_movement && edge_dist > plane_dist) {
            return false;
        }
        sq_dist = radius * radius - edge_dist * edge_dist;
    } else {
        float sq_sin = cos_v * cos_v - 1.0f;
        if (swap) {
            float tmp = edge_dist;
            edge_dist = other_edge_dist;
            other_edge_dist = tmp;
        }
        if (swap_norms) {
            MkwVec3 tmp = edge_nor;
            edge_nor = other_edge_nor;
            other_edge_nor = tmp;
        }
        float t = (cos_v * edge_dist - other_edge_dist) / sq_sin;
        float s = edge_dist - t * cos_v;
        MkwVec3 corner_pos = mkw_v3_add(mkw_v3_scale(edge_nor, t),
                                        mkw_v3_scale(other_edge_nor, s));
        float corner_dot = kcl_ps_sqmag(corner_pos);
        if (!is_movement && corner_dot > plane_dist * plane_dist) {
            return false;
        }
        sq_dist = radius * radius - corner_dot;
    }

    if (sq_dist < plane_dist * plane_dist || sq_dist <= 0.0f) {
        return false;
    }

    float dist = mkw_sqrtf(sq_dist) - plane_dist;
    if (dist <= 0.0f) {
        return false;
    }

    if (is_movement) {
        MkwVec3 last_pos = mkw_v3_sub(rel, movement);
        if (kcl_ps_dot(last_pos, fnrm) < 0.0f) {
            return false;
        }
    }

    *out_dist = dist;
    *out_fnrm = fnrm;
    *out_attr = attribute;
    return true;
}

/* Exact Kinoko ObjectCollisionBase::check for sphere vs ObjectCollisionBox (used by obake_block). */
typedef struct {
    uint32_t flags;
    uint32_t idx;
    uint32_t mask;
    uint32_t candidate_mask;
    MkwVec3  min_diff[4];
    MkwVec3  support1[4];
    MkwVec3  support2[4];
    float    scales[16][4];
    float    dot_cache[4][4];
} KclGJKState;

static MK_HD MkwVec3 kcl_gjk_box_support(const MkwVec3 pts[8], MkwVec3 v) {
    uint32_t best = 0;
    float max_dot = mkw_v3_dot(v, pts[0]);
    for (uint32_t i = 1; i < 8; i++) {
        float d = mkw_v3_dot(v, pts[i]);
        if (max_dot < d) {
            max_dot = d;
            best = i;
        }
    }
    return pts[best];
}

static MK_HD void kcl_gjk_calc_simplex(KclGJKState *st) {
    uint32_t idx = st->idx;
    for (uint32_t i = 0, m = 1; i < 4; i++, m <<= 1) {
        if ((st->flags & m) == 0) continue;
        float res = mkw_v3_dot(st->min_diff[i], st->min_diff[idx]);
        st->dot_cache[idx][i] = res;
        st->dot_cache[i][idx] = res;
    }
    st->scales[st->mask][idx] = 1.0f;
    st->dot_cache[idx][idx] = mkw_v3_sqlen(st->min_diff[idx]);

    for (uint32_t i = 0, im = 1; i < 4; i++, im <<= 1) {
        if ((st->flags & im) == 0) continue;
        uint32_t ism = im | st->mask;
        st->scales[ism][i] = st->dot_cache[idx][idx] - st->dot_cache[idx][i];
        st->scales[ism][idx] = st->dot_cache[i][i] - st->dot_cache[i][idx];
        for (uint32_t j = 0, jm = 1; j < i; j++, jm <<= 1) {
            if ((st->flags & jm) == 0) continue;
            uint32_t jism = jm | ism;
            uint32_t jsm = jm | st->mask;
            st->scales[jism][j] =
                st->scales[ism][i] * (st->dot_cache[i][i] - st->dot_cache[i][j]) +
                st->scales[ism][idx] * (st->dot_cache[idx][i] - st->dot_cache[idx][j]);
            st->scales[jism][i] =
                st->scales[jsm][j] * (st->dot_cache[j][j] - st->dot_cache[i][j]) +
                st->scales[jsm][idx] * (st->dot_cache[idx][j] - st->dot_cache[idx][i]);
            st->scales[jism][idx] =
                st->scales[jm | im][j] * (st->dot_cache[j][j] - st->dot_cache[j][idx]) +
                st->scales[jm | im][i] * (st->dot_cache[i][j] - st->dot_cache[i][idx]);
        }
    }

    if (st->candidate_mask != 15u) return;

    float _1_1 = st->dot_cache[0][0] - st->dot_cache[0][1];
    float _2_2 = st->dot_cache[0][0] - st->dot_cache[0][2];
    float _3_2 = st->dot_cache[0][0] - st->dot_cache[0][3];
    float _0_2 = st->dot_cache[1][1] - st->dot_cache[1][0];
    float _0_3 = st->dot_cache[2][1] - st->dot_cache[2][0];
    float _1_2 = st->dot_cache[3][0] - st->dot_cache[3][1];
    float _1_3 = st->dot_cache[2][0] - st->dot_cache[2][1];
    float _2_1 = st->dot_cache[3][0] - st->dot_cache[3][2];
    float _0_1 = st->dot_cache[3][1] - st->dot_cache[3][0];
    float _2_3 = st->dot_cache[1][0] - st->dot_cache[1][2];
    float _3_1 = st->dot_cache[2][0] - st->dot_cache[2][3];
    float _3_3 = st->dot_cache[1][0] - st->dot_cache[1][3];

    st->scales[15][0] = _0_1 * st->scales[14][3] + (_0_2 * st->scales[14][1] + _0_3 * st->scales[14][2]);
    st->scales[15][1] = _1_2 * st->scales[13][3] + (_1_1 * st->scales[13][0] + _1_3 * st->scales[13][2]);
    st->scales[15][2] = _2_1 * st->scales[11][3] + (_2_2 * st->scales[11][0] + _2_3 * st->scales[11][1]);
    st->scales[15][3] = _3_1 * st->scales[7][2]  + (_3_2 * st->scales[7][0]  + _3_3 * st->scales[7][1]);
}

static MK_HD bool kcl_gjk_encloses_origin(const KclGJKState *st, uint32_t idx) {
    for (uint32_t i = 0, m = 1; i < 4; i++, m <<= 1) {
        if ((idx & m) && st->scales[idx][i] <= 0.0f) return false;
    }
    return true;
}

static MK_HD bool kcl_gjk_is_valid_simplex(const KclGJKState *st, uint32_t idx) {
    for (uint32_t i = 0, m = 1; i < 4; i++, m <<= 1) {
        if ((st->candidate_mask & m) == 0) continue;
        if (idx & m) {
            if (st->scales[idx][i] <= 0.0f) return false;
        } else if (st->scales[idx | m][i] > 0.0f) {
            return false;
        }
    }
    return true;
}

static MK_HD MkwVec3 kcl_gjk_nearest_point(const KclGJKState *st, uint32_t idx) {
    MkwVec3 v = {0.0f, 0.0f, 0.0f};
    float sum = 0.0f;
    for (uint32_t i = 0, m = 1; i < 4; i++, m <<= 1) {
        if ((idx & m) == 0) continue;
        sum += st->scales[idx][i];
        v = mkw_v3_add(v, mkw_v3_scale(st->min_diff[i], st->scales[idx][i]));
    }
    return mkw_v3_scale(v, 1.0f / sum);
}

static MK_HD void kcl_gjk_nearest_points(const KclGJKState *st, uint32_t idx, MkwVec3 *v0, MkwVec3 *v1) {
    *v0 = (MkwVec3){0.0f, 0.0f, 0.0f};
    *v1 = (MkwVec3){0.0f, 0.0f, 0.0f};
    float sum = 0.0f;
    for (uint32_t i = 0, m = 1; i < 4; i++, m <<= 1) {
        if ((idx & m) == 0) continue;
        sum += st->scales[idx][i];
        *v0 = mkw_v3_add(*v0, mkw_v3_scale(st->support1[i], st->scales[idx][i]));
        *v1 = mkw_v3_add(*v1, mkw_v3_scale(st->support2[i], st->scales[idx][i]));
    }
    float inv = 1.0f / sum;
    *v0 = mkw_v3_scale(*v0, inv);
    *v1 = mkw_v3_scale(*v1, inv);
}

static MK_HD bool kcl_gjk_get_nearest_simplex(KclGJKState *st, MkwVec3 *v) {
    kcl_gjk_calc_simplex(st);
    for (uint32_t i = st->flags; i != 0; i--) {
        if (i != (i & st->flags) || !kcl_gjk_is_valid_simplex(st, i | st->mask)) continue;
        st->flags = i | st->mask;
        *v = kcl_gjk_nearest_point(st, st->flags);
        return true;
    }
    if (kcl_gjk_is_valid_simplex(st, st->mask)) {
        st->flags = st->mask;
        *v = st->min_diff[st->idx];
        return true;
    }
    return false;
}

static MK_HD void kcl_gjk_find_nearest_enclosing(KclGJKState *st, MkwVec3 *v) {
    float best = 3.402823466e+38f;
    for (uint32_t m = st->candidate_mask; m != 0; m--) {
        if (m != (m & st->candidate_mask) || !kcl_gjk_encloses_origin(st, m)) continue;
        MkwVec3 tmp = kcl_gjk_nearest_point(st, m);
        float sq = mkw_v3_sqlen(tmp);
        if (sq < best) {
            st->flags = m;
            *v = tmp;
            best = sq;
        }
    }
}

static MK_HD void kcl_gjk_calc_separation(const KclGJKState *st, float r0, float r1,
                                          MkwVec3 dir, float dir_len, MkwVec3 *dist) {
    MkwVec3 v0, v1;
    kcl_gjk_nearest_points(st, st->flags, &v0, &v1);
    v0 = mkw_v3_sub(v0, mkw_v3_scale(dir, r0 / dir_len));
    v1 = mkw_v3_add(v1, mkw_v3_scale(dir, r1 / dir_len));
    *dist = mkw_v3_sub(v1, v0);
}

static MK_HD bool kcl_gjk_sphere_box(MkwVec3 spos, float srad, MkwVec3 bpos,
                                     float hx, float hy, float hz, float brad, MkwVec3 *dist) {
    MkwVec3 pts[8] = {
        {bpos.x + hx, bpos.y + hy, bpos.z + hz},
        {bpos.x + hx, bpos.y + hy, bpos.z - hz},
        {bpos.x + hx, bpos.y - hy, bpos.z + hz},
        {bpos.x - hx, bpos.y + hy, bpos.z + hz},
        {bpos.x + hx, bpos.y - hy, bpos.z - hz},
        {bpos.x - hx, bpos.y + hy, bpos.z - hz},
        {bpos.x - hx, bpos.y - hy, bpos.z + hz},
        {bpos.x - hx, bpos.y - hy, bpos.z - hz},
    };
    const float init_max = 1.1529215e+19f;
    const float conv_tol = 0.000001f;
    const float eps = 1.1920928955078125e-7f;

    float rsum = srad + brad;
    float rsum_sq = rsum * rsum;
    float dir_len = init_max;
    MkwVec3 dir = {0.0f, 0.0f, 0.0f};
    KclGJKState st;
    memset(&st, 0, sizeof(st));

    do {
        st.idx = 0;
        while ((st.flags & (1u << st.idx)) != 0) st.idx++;
        st.mask = 1u << st.idx;

        st.support1[st.idx] = spos;
        st.support2[st.idx] = kcl_gjk_box_support(pts, dir);

        MkwVec3 min_diff = mkw_v3_sub(st.support1[st.idx], st.support2[st.idx]);
        float dir_len_sq = dir_len * dir_len;
        float dot = mkw_v3_dot(dir, min_diff);

        if (dot > 0.0f && dot * dot > rsum_sq * dir_len_sq) return false;

        bool in_s = false;
        for (uint32_t i = 0, m = 1; i < 4; i++, m <<= 1) {
            if ((st.candidate_mask & m) &&
                st.min_diff[i].x == min_diff.x &&
                st.min_diff[i].y == min_diff.y &&
                st.min_diff[i].z == min_diff.z) {
                in_s = true;
                break;
            }
        }
        if (in_s || (dir_len_sq - dot) < dir_len_sq * conv_tol) {
            kcl_gjk_calc_separation(&st, srad, brad, dir, dir_len, dist);
            return true;
        }

        st.min_diff[st.idx] = min_diff;
        st.candidate_mask = st.flags | st.mask;

        if (!kcl_gjk_get_nearest_simplex(&st, &dir)) {
            kcl_gjk_calc_separation(&st, srad, brad, dir, dir_len, dist);
            return true;
        }

        dir_len = mkw_v3_len(dir);
        if (dir_len_sq - dir_len * dir_len <= eps * dir_len_sq) {
            kcl_gjk_find_nearest_enclosing(&st, &dir);
            kcl_gjk_calc_separation(&st, srad, brad, dir, mkw_v3_len(dir), dist);
            return true;
        }
    } while (st.flags < 15u && dir_len > eps);

    return false;
}

MK_HD static void kcl_check_sphere_full_push_bbox(const MkwKcl *kcl, MkwVec3 pos, MkwVec3 prev_pos,
                                                 float radius, uint32_t type_mask,
                                                 MkwVec3 cache_pos, float cache_radius,
                                                 MkwVec3 *out_push, MkwColInfo *out_info,
                                                 float *out_perp,
                                                 MkwVec3 *out_bbox_min, MkwVec3 *out_bbox_max,
                                                 MkwVec3 *out_nb_min, MkwVec3 *out_nb_max) {
    MkwColInfo info;
    memset(&info, 0, sizeof(info));
    MkwVec3 push = {0.0f, 0.0f, 0.0f};
    float perp = 0.0f;

    if (!kcl || !kcl->octree || !kcl->prisms || !kcl->pos || !kcl->nrm || type_mask == 0u) {
        if (out_push) *out_push = push;
        if (out_info) *out_info = info;
        if (out_perp) *out_perp = perp;
        return;
    }

    MkwVec3 search_pos = pos;
    bool use_cached = false;
    if (cache_radius > 0.0f) {
        MkwVec3 d = mkw_v3_sub(pos, cache_pos);
        float dist = mkw_sqrtf(mkw_v3_sqlen(d));
        if (dist + radius <= cache_radius) {
            search_pos = cache_pos;
            use_cached = true;
        }
    }

    const uint8_t *leaf = kcl_search_block(kcl, search_pos);
    if (!leaf) {
        if (out_push) *out_push = push;
        if (out_info) *out_info = info;
        if (out_perp) *out_perp = perp;
        return;
    }

    float r = use_cached ? radius : ((radius < kcl->sphere_radius) ? radius : kcl->sphere_radius);
    bool is_movement = isfinite(prev_pos.y) && fabsf(prev_pos.y) < 1e9f;
    MkwVec3 movement = mkw_v3_sub(pos, prev_pos);

    MkwVec3 bbox_min = {0.0f, 0.0f, 0.0f};
    MkwVec3 bbox_max = {0.0f, 0.0f, 0.0f};
    MkwVec3 nb_bbox_min = {0.0f, 0.0f, 0.0f};
    MkwVec3 nb_bbox_max = {0.0f, 0.0f, 0.0f};
    bool has_nb = false;
    float best_floor_dist = -1.17549435e-38f;
    float best_wall_dist  = -1.17549435e-38f;
    float best_wall3_dist = -1.17549435e-38f;
    float best_soft_dist  = -1.17549435e-38f;
    bool has_col = false;

    /* Leaf offset points 2 bytes before the first u16 prism index (Kinoko *++m_prismIter). */
    const uint8_t *p_iter = leaf + 2;
    for (;;) {
        uint16_t prism_idx = kcl_le16(p_iter);
        p_iter += 2;
        if (prism_idx == 0u) {
            break;
        }

        float dist = 0.0f;
        MkwVec3 fnrm = {0.0f, 0.0f, 0.0f};
        uint16_t attr = 0;
        if (!kcl_check_sphere_prism(kcl, prism_idx, pos, movement, r, type_mask,
                                    is_movement, &dist, &fnrm, &attr)) {
            continue;
        }

        if (type_mask == 0x4A109000u && (attr & KCL_SOFT_WALL_MASK) != 0u) {
            info.hit_soft_wall = 1;
            continue;
        }
        if (type_mask == 0xEAF8BDFFu && (attr & KCL_SOFT_WALL_MASK) != 0u) {
            has_nb = true;
            MkwVec3 offset = mkw_v3_scale(fnrm, dist);
            nb_bbox_min = kcl_v3_min(nb_bbox_min, offset);
            nb_bbox_max = kcl_v3_max(nb_bbox_max, offset);
            if (dist > best_soft_dist) {
                best_soft_dist = dist;
                info.soft_wall_nrm = fnrm;
                info.hit_soft_wall = 1;
            }
            continue;
        }
        has_col = true;
        uint32_t base_type = attr & 0x1Fu;
        uint32_t attr_bit = 1u << base_type;
        info.surface_flags |= attr_bit;

        if ((attr_bit & KCL_MASK_SOLID_SURFACE) != 0u) {
            MkwVec3 offset = mkw_v3_scale(fnrm, dist);
            bbox_min = kcl_v3_min(bbox_min, offset);
            bbox_max = kcl_v3_max(bbox_max, offset);

            if ((attr_bit & KCL_MASK_FLOOR) != 0u) {
                if (dist > best_floor_dist) {
                    best_floor_dist = dist;
                    info.floor_dist = dist;
                    info.floor_nrm = fnrm;
                    info.floor_attr = attr;
                    info.hit_floor = 1;
                }
            } else if ((attr_bit & KCL_MASK_WALL) != 0u) {
                if (best_wall_dist > -1.17549435e-38f) {
                    float dot = 1.0f - kcl_ps_dot(info.wall_nrm, fnrm);
                    if (dot > perp) {
                        perp = (dot < 1.0f) ? dot : 1.0f;
                    }
                }
                if (dist > best_wall_dist) {
                    best_wall_dist = dist;
                    info.wall_dist = dist;
                    info.wall_nrm = fnrm;
                    info.wall_attr = attr;
                    info.hit_wall = 1;
                }
                if (base_type == KCL_TYPE_WALL2 && dist > best_wall3_dist) {
                    best_wall3_dist = dist;
                    info.wall3_dist = dist;
                    info.wall3_nrm = fnrm;
                    info.hit_wall3 = 1;
                }
                if ((attr & KCL_SOFT_WALL_MASK) != 0u && dist > best_soft_dist) {
                    best_soft_dist = dist;
                    info.soft_wall_nrm = fnrm;
                    info.hit_soft_wall = 1;
                }
            }
        } else if ((type_mask & KCL_MASK_SOLID_SURFACE) == 0u) {
            if (dist > best_floor_dist) {
                best_floor_dist = dist;
                info.floor_dist = dist;
                info.floor_attr = attr;
            }
        }
    }

    if (kcl->is_course_kcl == 0x4D4B5743u) {
        const MkwCourse *c = (const MkwCourse *)kcl;
        if (c->num_obake_blocks > 0u && (type_mask & ((1u << 30) | 1u)) != 0u) {
            int32_t sx_idx = (int32_t)((pos.x - (-30647.498f) + 162.5f) / 325.0f);
            int32_t sz_idx = (int32_t)((pos.z - (-21092.5f) + 162.5f) / 325.0f);
            uint32_t rt = kcl_get_race_timer();
            for (int32_t gz = sz_idx - 1; gz <= sz_idx + 1; ++gz) {
                if (gz < 0 || gz >= 116) continue;
                for (int32_t gx = sx_idx - 1; gx <= sx_idx + 1; ++gx) {
                    if (gx < 0 || gx >= 122) continue;
                    int16_t bidx = c->obake_grid[gz][gx];
                    if (bidx < 0) continue;
                    const MkwObakeBlock *b = &c->obake_blocks[bidx];
                    MkwVec3 bpos = b->init_pos;
                    if (b->fall_frame > 0 && (int32_t)rt >= b->fall_frame) {
                        int32_t ff = (int32_t)rt - b->fall_frame;
                        if (ff > 255) ff = 255;
                        float f_ff = (float)ff;
                        if (b->y_rot == 0.0f) bpos.z -= 2.0f * f_ff;
                        else if (b->y_rot == 90.0f) bpos.x -= 2.0f * f_ff;
                        else if (b->y_rot == 180.0f) bpos.z += 2.0f * f_ff;
                        else if (b->y_rot == -90.0f) bpos.x += 2.0f * f_ff;
                        bpos.y -= (0.5f * f_ff) * (0.5f * f_ff);
                    }
                    float hxz = 195.00002f - 85.0f;
                    if (type_mask & (1u << 30)) {
                        float hy = 2.0f * (130.0f * 1.1f - 85.0f);
                        MkwVec3 off;
                        if (kcl_gjk_sphere_box(pos, radius, bpos, hxz, hy, hxz, 85.0f, &off)) {
                            MkwVec3 dn = mkw_v3_norm(off, NULL);
                            if (dn.y >= 0.0f && dn.y <= 0.9f) {
                                float dlen = mkw_v3_len(off);
                                has_col = true;
                                info.surface_flags |= (1u << 30);
                                bbox_min = kcl_v3_min(bbox_min, off);
                                bbox_max = kcl_v3_max(bbox_max, off);
                                if (best_wall_dist > -1.17549435e-38f) {
                                    float dot = 1.0f - kcl_ps_dot(info.wall_nrm, dn);
                                    if (dot > perp) {
                                        perp = (dot < 1.0f) ? dot : 1.0f;
                                    }
                                }
                                if (dlen > best_wall_dist) {
                                    best_wall_dist = dlen;
                                    info.wall_dist = dlen;
                                    info.wall_nrm = dn;
                                    info.wall_attr = 30u | (2u << 5);
                                    info.hit_wall = 1;
                                }
                            }
                        }
                    }
                    if (type_mask & 1u) {
                        float hy = 2.0f * (130.0f * 0.95f - 85.0f);
                        MkwVec3 off;
                        if (kcl_gjk_sphere_box(pos, radius, bpos, hxz, hy, hxz, 85.0f, &off)) {
                            MkwVec3 dn = mkw_v3_norm(off, NULL);
                            if (dn.y > 0.9f) {
                                float dlen = mkw_v3_len(off);
                                has_col = true;
                                info.surface_flags |= 1u;
                                bbox_min = kcl_v3_min(bbox_min, off);
                                bbox_max = kcl_v3_max(bbox_max, off);
                                if (dlen > best_floor_dist) {
                                    best_floor_dist = dlen;
                                    info.floor_dist = dlen;
                                    info.floor_nrm = dn;
                                    info.floor_attr = 0u;
                                    info.hit_floor = 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        for (uint32_t i = 0; i < c->num_gobjs; ++i) {
            const MkwGobj *g = &c->gobjs[i];
            if (g->id == 0x1feu) { /* ObjectTwistedWay */
                MkwVec3 rel = mkw_v3_sub(pos, g->pos);
                float ax = rel.x < 0.0f ? -rel.x : rel.x;
                float az = rel.z < 0.0f ? -rel.z : rel.z;
                if (az > 7500.0f || ax > 4000.0f) continue;

                bool is_in_race = (kcl_get_race_timer() >= 240u);
                uint32_t frame_count = is_in_race ? kcl_get_race_timer() : (1000u + kcl_get_player_frame());
                uint32_t tw_t = (frame_count % 120u) * 2u;
                float zp = -rel.z / 7500.0f;
                float angle = 0.0f;
                if (is_in_race) {
                    float w_sin = mkw_sinf((float)tw_t * KCL_F_PI / 120.0f + 4.0f * zp);
                    float lo = zp - 1.0f, hi = zp + 1.0f;
                    angle = 0.2f * (hi * (hi * (lo * (lo * w_sin))));
                }
                float sn = 0.0f, cs = 0.0f;
                kcl_sincos_fidx(angle, &sn, &cs);

                if (type_mask & (1u << 12)) {
                    float y_proj = sn * (rel.y - 1000.0f);
                    float wdist = radius + (y_proj - cs * (rel.x + 2000.0f));
                    MkwVec3 wbbox = {0.0f, 0.0f, 0.0f}, wnrm = {0.0f, 0.0f, 0.0f};
                    if (wdist <= 0.0f) {
                        wdist = radius - (y_proj - cs * (rel.x - 2000.0f));
                        if (wdist > 0.0f) {
                            wbbox = (MkwVec3){-wdist * cs, wdist * sn, 0.0f};
                            wnrm = (MkwVec3){-cs, sn, 0.0f};
                        }
                    } else {
                        wbbox = (MkwVec3){wdist * cs, wdist * sn, 0.0f};
                        wnrm = (MkwVec3){cs, sn, 0.0f};
                    }
                    if (wdist <= 0.0f) {
                        float w_sin0 = mkw_sinf((float)tw_t * KCL_F_PI / 120.0f);
                        float ang0 = 0.2f * w_sin0;
                        float s0 = 0.0f, c0 = 0.0f;
                        kcl_sincos_fidx(ang0, &s0, &c0);
                        MkwVec3 pivot = {0.0f, 1000.0f, 0.0f};
                        MkwVec3 sc = {s0, c0, 0.0f};
                        MkwVec3 rp = mkw_v3_sub(rel, pivot);
                        MkwVec3 pw = mkw_v3_sub(rel, mkw_v3_add(mkw_v3_scale(sc, mkw_v3_dot(rp, sc)), pivot));
                        float diff = 227.0f + radius - mkw_v3_len(pw);
                        if (diff > 0.0f) {
                            wnrm = mkw_v3_norm(pw, NULL);
                            wbbox = mkw_v3_scale(wnrm, diff);
                            wdist = diff;
                        }
                    }
                    if (wdist > 0.0f) {
                        has_col = true;
                        info.surface_flags |= (1u << 12);
                        bbox_min = kcl_v3_min(bbox_min, wbbox);
                        bbox_max = kcl_v3_max(bbox_max, wbbox);
                        if (best_wall_dist > -1.17549435e-38f) {
                            float dot = 1.0f - kcl_ps_dot(info.wall_nrm, wnrm);
                            if (dot > perp) {
                                perp = (dot < 1.0f) ? dot : 1.0f;
                            }
                        }
                        if (wdist > best_wall_dist) {
                            best_wall_dist = wdist;
                            info.wall_dist = wdist;
                            info.wall_nrm = wnrm;
                            info.wall_attr = 12u;
                            info.hit_wall = 1;
                        }
                    }
                }
                if (type_mask & 1u) {
                    float qw = -1000.0f;
                    float fdist = qw + ((radius + -rel.x * sn) + cs * (-rel.y - qw));
                    if (fdist > 0.0f) {
                        has_col = true;
                        info.surface_flags |= 1u;
                        MkwVec3 fbbox = {0.0f, fdist, 0.0f};
                        bbox_min = kcl_v3_min(bbox_min, fbbox);
                        bbox_max = kcl_v3_max(bbox_max, fbbox);
                        if (fdist > best_floor_dist) {
                            best_floor_dist = fdist;
                            info.floor_dist = fdist;
                            info.floor_nrm = (MkwVec3){sn, cs, 0.0f};
                            uint16_t attr = (2u << 5);
                            if (az < 7500.0f * 0.6f) attr |= (1u << 13);
                            info.floor_attr = attr;
                            info.hit_floor = 1;
                        }
                    }
                }
                continue;
            }
            if (g->id == 0x202u) { /* ObjectTuribashi */
                if ((type_mask & 1u) == 0u) continue;
                MkwVec3 delta = mkw_v3_sub(pos, g->pos);
                float ax = delta.x < 0.0f ? -delta.x : delta.x;
                float az = delta.z < 0.0f ? -delta.z : delta.z;
                if (az > 7243.3198f || ax > (413.872f * 2.0f)) continue;
                float angle = 0.0f;
                if (kcl_get_race_timer() >= 240u) {
                    float ph = -delta.z / 7243.3198f;
                    float lo = ph - 1.0f, hi = 1.0f + ph;
                    uint32_t t = kcl_get_race_timer() % 160u;
                    float sn_w = mkw_sinf(KCL_F_PI * (float)(t * 2u) / 160.0f + 0.7f * ph);
                    angle = 0.12f * (hi * (hi * (lo * (lo * sn_w))));
                }
                float sn = 0.0f, cs = 0.0f;
                kcl_sincos_fidx(angle, &sn, &cs);
                float phase = delta.z / 7243.3198f;
                float c_bump = mkw_cosf(0.5f * (KCL_F_PI * (37.0f * phase)));
                float abs_bump = (30.0f * c_bump < 0.0f) ? -(30.0f * c_bump) : (30.0f * c_bump);
                float base = -1000.0f;
                float dist = base + (cs * (-delta.y - base) +
                                     (-delta.x * sn + ((radius + (abs_bump + 25.0f)) + 0.156f * delta.z)));
                if (0.0f >= dist || dist >= 600.0f) continue;
                if (300.0f < dist) dist *= 0.2f;
                has_col = true;
                info.surface_flags |= 1u;
                MkwVec3 fbbox = {0.0f, dist, 0.0f};
                bbox_min = kcl_v3_min(bbox_min, fbbox);
                bbox_max = kcl_v3_max(bbox_max, fbbox);
                if (dist > best_floor_dist) {
                    best_floor_dist = dist;
                    info.floor_dist = dist;
                    info.floor_nrm = (MkwVec3){sn, cs, 0.0f};
                    info.floor_attr = (4u << 5);
                    info.hit_floor = 1;
                }
                continue;
            }
            if (g->id == 0x204u) { /* ObjectAurora */
                if ((type_mask & KCL_MASK_FLOOR) == 0u) continue;
                MkwVec3 rel = mkw_v3_sub(pos, g->pos);
                float ax = rel.x < 0.0f ? -rel.x : rel.x;
                if (rel.z < 0.0f || rel.z > 15000.0f || ax > 2000.0f) continue;
                uint32_t t = kcl_get_race_timer();
                float mins = ((float)t / 60.0f - 30.0f) / 60.0f;
                float tf = 1.0f + mins * mins;
                if (tf > 4.0f) tf = 4.0f;
                float ph = (KCL_F_PI * (2.0f * rel.z)) / 15000.0f;
                float h = ph * 80.0f * mkw_sinf(ph * tf + KCL_F_PI * (float)t / 50.0f);
                float dist = radius - (rel.y - h);
                if (dist <= 0.0f || dist >= 600.0f) continue;
                if (dist > 300.0f) dist *= 0.2f;
                has_col = true;
                info.surface_flags |= (1u << 23) | ((rel.z > 12600.0f) ? (1u << 7) : 0u);
                MkwVec3 fbbox = {0.0f, dist, 0.0f};
                bbox_min = kcl_v3_min(bbox_min, fbbox);
                bbox_max = kcl_v3_max(bbox_max, fbbox);
                if (dist > best_floor_dist) {
                    best_floor_dist = dist;
                    info.floor_dist = dist;
                    info.floor_nrm = (MkwVec3){0.0f, 1.0f, 0.0f};
                    uint32_t aurora_var = (type_mask & (1u << 23)) ? 7u : 0u;
                    info.floor_attr = 23u | (aurora_var << 5) | (1u << 13);
                    info.hit_floor = 1;
                }
                continue;
            }
            if (g->id == 0x20eu) { /* ObjectAmi */
                if ((type_mask & KCL_MASK_FLOOR) == 0u) continue;
                MkwVec3 delta = mkw_v3_sub(pos, g->pos);
                delta.z = -delta.z;
                float ax = delta.x < 0.0f ? -delta.x : delta.x;
                if (delta.z < 0.0f || delta.z > 13800.0f || ax > 2600.0f) continue;
                uint32_t t = kcl_get_race_timer();
                float z_ph = KCL_F_PI * (2.0f * delta.z) / 13800.0f;
                float h = (550.0f * mkw_sinf(z_ph * 0.5f)) * mkw_sinf(KCL_F_PI * (float)t / 35.0f) - 910.0f * z_ph;
                float depth = radius - (delta.y - h);
                if (depth <= 0.0f || depth >= 600.0f) continue;
                if (depth >= 300.0f) depth *= 0.2f;
                MkwVec3 fnrm = mkw_v3_norm((MkwVec3){0.0f, 1.5f, -0.5f}, NULL);
                MkwVec3 fbbox = mkw_v3_scale(fnrm, depth);
                has_col = true;
                info.surface_flags |= (1u << 29);
                bbox_min = kcl_v3_min(bbox_min, fbbox);
                bbox_max = kcl_v3_max(bbox_max, fbbox);
                if (depth > best_floor_dist) {
                    best_floor_dist = depth;
                    info.floor_dist = depth;
                    info.floor_nrm = fnrm;
                    info.floor_attr = 29u | (1u << 13);
                    info.hit_floor = 1;
                }
                continue;
            }
            if (g->obj_kcl_idx < 0) continue;

            MkwVec3 gpos = g->pos;
            MkwVec3 gcenter = g->obj_center;
            MkwVec3 rot_rad = {
                g->rot_deg.x * 0.017453292f,
                g->rot_deg.y * 0.017453292f,
                g->rot_deg.z * 0.017453292f
            };
            int16_t okcl_idx = g->obj_kcl_idx;
            float s = (g->scale.y != 0.0f) ? g->scale.y : 1.0f;

            if (g->id == 0x142u) {
                uint32_t pf = kcl_get_player_frame();
                uint32_t pulse = 1u;
                if (pf > 0u) {
                    uint32_t m = (pf - 1u) % 52u;
                    if (m < 39u) pulse = m + 2u;
                    else if (m < 50u) pulse = 40u;
                    else if (m == 50u) pulse = 0u;
                    else pulse = 1u;
                }
                float amp = 0.0008f * (float)(40u - pulse);
                s *= (amp * mkw_sinf((6.0f * KCL_F_PI / 40.0f) * (float)pulse) + 1.0f);
            } else if (g->id == 0x1f5u) {
                uint32_t pf = kcl_get_player_frame();
                uint32_t period = (g->settings[2] > 2u) ? (uint32_t)g->settings[2] : 2u;
                uint32_t wait_dur = (uint32_t)g->settings[4];
                float osc_amp = (float)g->settings[1];
                float ang_freq = (2.0f * KCL_F_PI) / (float)period;
                uint32_t steps = (pf > 0u) ? (pf - 1u) : 0u;
                uint32_t osc_f = mkw_kcl_osc_after(period, wait_dur, (uint32_t)g->settings[3], steps);
                float ny = g->pos.y + osc_amp * (mkw_cosf(ang_freq * (float)osc_f) + 1.0f) * 0.5f;
                gcenter.y += (ny - gpos.y);
                gpos.y = ny;
            } else if (g->id == 0x1fdu) {
                uint32_t t = kcl_get_race_timer();
                uint32_t extra_cyc = (uint32_t)g->settings[0];
                uint32_t init_delay = (uint32_t)g->settings[1];
                float max_s = (float)(int16_t)g->settings[2];
                float fscale = 1.0f;
                if (t >= init_delay) {
                    int32_t cyc = (int32_t)((t - init_delay) % (extra_cyc + 540u));
                    float s_rate = (max_s - 1.0f) / 138.0f;
                    if (cyc >= 538) {
                        fscale = 1.0f;
                    } else if (cyc >= 353) {
                        fscale = max_s - s_rate * 46.0f - s_rate * (float)(cyc - 353);
                        if (fscale < 1.0f) fscale = 1.0f;
                    } else if (cyc >= 261) {
                        int32_t ff = cyc - 261;
                        fscale = (ff > 46) ? (max_s - s_rate * (float)(ff - 46)) : max_s;
                    } else if (cyc >= 138) {
                        fscale = max_s;
                    } else if (cyc >= 0) {
                        fscale = s_rate * (float)cyc + 1.0f;
                        if (fscale > max_s) fscale = max_s;
                    }
                }
                MkwVec3 off = mkw_v3_sub(gcenter, gpos);
                gcenter = mkw_v3_add(gpos, mkw_v3_scale(off, fscale / s));
                s = fscale;
            } else if (g->id == 0x1f6u) {
                uint32_t pf = kcl_get_player_frame();
                uint32_t period = (g->settings[2] > 2u) ? (uint32_t)g->settings[2] : 2u;
                float amp = (float)(int16_t)g->settings[1] * 0.017453292f;
                float ang_freq = (2.0f * KCL_F_PI) / (float)period;
                if (pf > 0u) {
                    uint32_t cf = ((uint32_t)g->settings[3] + pf - 1u) % period;
                    float sv = mkw_sinf(ang_freq * (float)cf);
                    MkwVec3 r = {rot_rad.x, rot_rad.y, rot_rad.z + sv * amp};
                    MkwMat34 tm;
                    kcl_m34_make_rt(&tm, rot_rad, (MkwVec3){0.0f, 0.0f, 0.0f});
                    rot_rad = kcl_m34_mul_vec(&tm, r);
                }
            } else if (g->id == 0x25eu) {
                if (pos.y <= g->pos.y + 87.5f || pos.y >= g->pos.y + 1750.0f) {
                    continue;
                }
                int32_t t = (int32_t)kcl_get_race_timer();
                int32_t st0 = (int32_t)g->settings[2] * 60;
                int32_t st1 = (int32_t)g->settings[4] * 60;
                float stop0 = (float)st0 - 240.0f, stop1 = (float)st1 - 240.0f;
                float start0 = (float)st0 + 50.0f, start1 = (float)st1 + 50.0f;
                float full0 = 240.0f + start0, full1 = 240.0f + start1;
                int32_t mid_dur = (int32_t)(stop1 - full0);
                float sp0 = 0.15f * (float)(int16_t)g->settings[1] / 100.0f;
                float sp1 = 0.15f * (float)(int16_t)g->settings[3] / 100.0f;
                float sp2 = 0.15f * (float)(int16_t)g->settings[5] / 100.0f;

                int32_t dt_stop0 = (int32_t)((float)t - stop0);
                int32_t dt_stop1 = (int32_t)((float)t - stop1);
                int32_t dt_start0 = (int32_t)((float)t - start0);
                int32_t dt_start1 = (int32_t)((float)t - start1);
                int32_t dt_full0 = (int32_t)((float)t - full0);
                int32_t dt_full1 = (int32_t)((float)t - full1);

                int32_t c0 = t < 0 ? 0 : (t > (int32_t)stop0 ? (int32_t)stop0 : t);
                double d0 = (double)((float)c0 * sp0);
                int32_t c1 = dt_stop0 < 0 ? 0 : (dt_stop0 > 240 ? 240 : dt_stop0);
                double t1 = (double)c1;
                double d1 = 0.5 * t1 * ((double)sp0 + (double)sp0 * (1.0 - t1 / 240.0));
                int32_t c2 = dt_start0 < 0 ? 0 : (dt_start0 > 240 ? 240 : dt_start0);
                double t2 = (double)c2;
                double d2 = t2 * (0.5 * t2 * (double)sp1) / 240.0;
                int32_t c3 = dt_full0 < 0 ? 0 : (dt_full0 > mid_dur ? mid_dur : dt_full0);
                double d3 = (double)((float)c3 * sp1);
                int32_t c4 = dt_stop1 < 0 ? 0 : (dt_stop1 > 240 ? 240 : dt_stop1);
                double t4 = (double)(float)c4;
                double d4 = 0.5 * t4 * ((double)sp1 + (double)sp1 * (1.0 - t4 / 240.0));
                int32_t c5 = dt_start1 < 0 ? 0 : (dt_start1 > 240 ? 240 : dt_start1);
                double t5 = (double)c5;
                double d5 = (t5 * (0.5 * t5 * (double)sp2) / 240.0);
                double d6 = (double)(dt_full1 > 0 ? dt_full1 : 0) * (double)sp2;

                double total_dist = d6 + d5 + d4 + d3 + d2 + d0 + d1;
                int32_t res = (int32_t)(10.0f * (float)total_dist);
                float fin = (float)(res % 200);
                if (fin < 0.0f) fin += 200.0f;
                float wrapped = fin / 10.0f;
                MkwMat34 esc_mtx;
                kcl_m34_make_rt(&esc_mtx, rot_rad, (MkwVec3){0.0f, 0.0f, 0.0f});
                MkwVec3 step_dims = kcl_m34_mul_vec(&esc_mtx, (MkwVec3){0.0f, 10.0f, -30.0f});
                MkwVec3 off = mkw_v3_scale(step_dims, wrapped);
                gpos = mkw_v3_add(gpos, off);
                gcenter = mkw_v3_add(gcenter, off);
            } else if (g->id == 0x1ffu) {
                uint32_t t = kcl_get_race_timer();
                uint32_t raised_angle = g->settings[0];
                uint32_t pivot = g->settings[1];
                uint32_t raised_f = g->settings[2];
                uint32_t lowered_f = g->settings[3];
                uint32_t full = pivot * 2u + lowered_f + raised_f;
                if (full > 0u) {
                    uint32_t af = t % full;
                    float sign = (g->rot_deg.y < 0.0f) ? -1.0f : 1.0f;
                    float angle = 0.0f;
                    if (af < pivot && pivot > 0u) {
                        angle = (float)raised_angle * ((float)(int32_t)af * sign) / (float)pivot;
                    } else if (af < pivot + raised_f) {
                        angle = (float)raised_angle * sign;
                    } else if (af < pivot * 2u + raised_f && pivot > 0u) {
                        uint32_t r = pivot - (af - (pivot + raised_f));
                        angle = (float)raised_angle * (sign * (float)(int32_t)r) / (float)pivot;
                    }
                    if (angle < -45.0f) angle = -45.0f;
                    if (angle > 45.0f) angle = 45.0f;
                    float abs_ang = (angle < 0.0f) ? -angle : angle;
                    if (abs_ang > 30.0f && g->obj_kcl_alts[1] >= 0) {
                        okcl_idx = g->obj_kcl_alts[1];
                    } else if (abs_ang > 10.0f && g->obj_kcl_alts[0] >= 0) {
                        okcl_idx = g->obj_kcl_alts[0];
                    }
                    rot_rad.z = KCL_F_PI * angle / 180.0f;
                }
            } else if (g->id == 0x1f7u) {
                uint32_t t = kcl_get_race_timer();
                int32_t z_per = (int16_t)g->settings[1] > 2 ? (int32_t)(int16_t)g->settings[1] : 2;
                int32_t y_per = (int16_t)g->settings[4] > 2 ? (int32_t)(int16_t)g->settings[4] : 2;
                float z_amp = (float)(int16_t)g->settings[2];
                float y_amp = (float)(int16_t)g->settings[5];
                int32_t phase = (int16_t)g->settings[3];
                float tz = (float)(((int32_t)t + phase) % z_per);
                float ty = (float)((int32_t)t % y_per);
                float z_off = mkw_cosf((2.0f * KCL_F_PI / (float)z_per) * tz) * z_amp;
                float y_off = mkw_cosf((2.0f * KCL_F_PI / (float)y_per) * ty) * y_amp;
                MkwMat34 tm;
                kcl_m34_make_rt(&tm, rot_rad, (MkwVec3){0.0f, 0.0f, 0.0f});
                MkwVec3 disp = kcl_m34_mul_vec(&tm, (MkwVec3){0.0f, y_off, z_off});
                gpos = mkw_v3_add(gpos, disp);
                gcenter = mkw_v3_add(gcenter, disp);
            } else if (g->id == 0x1fcu) {
                uint32_t t = kcl_get_race_timer();
                uint32_t rest_end = (uint32_t)g->settings[1] * 60u;
                uint32_t shake_end = rest_end + (uint32_t)g->settings[2] * 60u;
                uint32_t quake_end = shake_end + (uint32_t)g->settings[7] + 1u;
                float dy = 0.0f;
                if (t >= rest_end && t < shake_end) {
                    int32_t step = (int32_t)(t - rest_end) % 8 + 1;
                    if (step > 4) step = 4 - step;
                    dy = 5.0f * (float)step;
                } else if (t >= quake_end && t < quake_end + 100u) {
                    dy = -10.0f * (float)(t - quake_end);
                }
                gpos.y += dy;
                if (t < quake_end + 100u) {
                    gcenter.y += dy;
                }
            } else if (g->id == 0x209u) {
                float flow_rate = (float)g->settings[0] / 100.0f;
                float final_h = (float)g->settings[1];
                uint32_t start_f = (uint32_t)g->settings[2];
                uint32_t dur = (flow_rate > 0.0f) ? (uint32_t)(uint16_t)(final_h / flow_rate) : 0u;
                uint32_t t = kcl_get_race_timer();
                float dy = 0.0f;
                if (t > start_f + dur) dy = (float)dur * flow_rate;
                else if (t > start_f) dy = (float)(t - start_f) * flow_rate;
                gpos.y += dy;
                gcenter.y += dy;
            } else if (g->id == 0x0cbu) {
                uint32_t rate = (uint32_t)g->settings[2];
                if (rate > 0u) {
                    int32_t ext_dur = (int32_t)g->settings[1];
                    int32_t move_dur = (int32_t)(g->settings[3] / rate);
                    int32_t start_f = (int32_t)g->settings[4];
                    int32_t hid_dur = (int32_t)g->settings[0];
                    int32_t ext_f = hid_dur + move_dur;
                    int32_t ret_f = ext_f + ext_dur;
                    int32_t cyc_dur = ret_f + move_dur;
                    if (cyc_dur > 0) {
                        int32_t rt = (int32_t)kcl_get_race_timer();
                        uint32_t ut = (rt < start_f) ? 0u : (uint32_t)(rt - start_f);
                        int32_t tm = (int32_t)(ut % (uint32_t)cyc_dur);
                        float frac = 0.0f;
                        if (tm < hid_dur) frac = 0.0f;
                        else if (tm < ext_f) frac = (float)(tm - hid_dur) / (float)move_dur;
                        else if (tm < ret_f) frac = 1.0f;
                        else frac = 1.0f - (float)(tm - ret_f) / (float)move_dur;
                        MkwVec3 fwd = mkw_q_rotate(g->obj_q, (MkwVec3){0.0f, 0.0f, -1.0f});
                        MkwVec3 disp = mkw_v3_scale(fwd, frac * (float)g->settings[3]);
                        gpos = mkw_v3_add(gpos, disp);
                        gcenter = mkw_v3_add(gcenter, disp);
                    }
                }
            } else if (g->id == 0x1f8u || g->id == 0x1f9u) {
                uint32_t t_off = (uint32_t)g->settings[3] * 2u;
                uint32_t per = (g->settings[2] > 2u) ? (uint32_t)g->settings[2] : 2u;
                uint32_t rest = (uint32_t)g->settings[4];
                uint32_t full_per = per + rest * 2u;
                uint32_t half_per = full_per / 2u;
                uint32_t ph = (t_off + kcl_get_race_timer()) % full_per;
                if (ph >= half_per - rest) {
                    if (ph < half_per) ph = per / 2u;
                    else if (ph < full_per - rest) ph -= rest;
                    else ph = per;
                }
                float ang_freq = (2.0f * KCL_F_PI) / (float)per;
                float off_x = (float)g->settings[1] * (1.0f + mkw_cosf(ang_freq * (float)ph)) * 0.5f;
                if (g->id == 0x1f9u) off_x = -off_x;
                gpos.x += off_x;
                gcenter.x += off_x;
            } else if (g->id == 0x1fbu) {
                uint32_t pf = kcl_get_player_frame();
                uint32_t steps = (pf > 0u) ? (pf - 1u) : 0u;
                uint32_t x_per = (g->settings[1] > 2u) ? (uint32_t)g->settings[1] : 2u;
                uint32_t y_per = (g->settings[4] > 2u) ? (uint32_t)g->settings[4] : 2u;
                uint32_t xt = mkw_kcl_wrap_after(x_per, g->settings[3], steps);
                uint32_t yt = mkw_kcl_wrap_after(y_per, 0u, steps);
                float xd = mkw_cosf((2.0f * KCL_F_PI / (float)x_per) * (float)xt) * (float)g->settings[2];
                float yd = mkw_cosf((2.0f * KCL_F_PI / (float)y_per) * (float)yt) * (float)g->settings[5];
                MkwVec3 disp = mkw_q_rotate(g->obj_q, (MkwVec3){xd, yd, 0.0f});
                gpos = mkw_v3_add(gpos, disp);
                gcenter = mkw_v3_add(gcenter, disp);
            } else if (g->id == 0x25eu) {
                if (pos.y <= g->pos.y + 87.5f || pos.y >= g->pos.y + 1750.0f) {
                    continue;
                }
                int32_t t = (int32_t)kcl_get_race_timer();
                int32_t still0 = (int32_t)g->settings[2] * 60;
                int32_t still1 = (int32_t)g->settings[4] * 60;
                float stop0 = (float)still0 - 240.0f;
                float stop1 = (float)still1 - 240.0f;
                float start0 = (float)still0 + 50.0f;
                float start1 = (float)still1 + 50.0f;
                float full0 = 240.0f + start0;
                float full1 = 240.0f + start1;
                float mid_dur = stop1 - full0;
                float sp0 = 0.15f * (float)(int16_t)g->settings[1] / 100.0f;
                float sp1 = 0.15f * (float)(int16_t)g->settings[3] / 100.0f;
                float sp2 = 0.15f * (float)(int16_t)g->settings[5] / 100.0f;

                int32_t dt_stop0 = (int32_t)((float)t - stop0);
                int32_t dt_stop1 = (int32_t)((float)t - stop1);
                int32_t dt_start0 = (int32_t)((float)t - start0);
                int32_t dt_start1 = (int32_t)((float)t - start1);
                int32_t dt_full0 = (int32_t)((float)t - full0);
                int32_t dt_full1 = (int32_t)((float)t - full1);

                int32_t c_t0 = t < 0 ? 0 : (t > (int32_t)stop0 ? (int32_t)stop0 : t);
                double d0 = (double)((float)c_t0 * sp0);

                int32_t c_s0 = dt_stop0 < 0 ? 0 : (dt_stop0 > 240 ? 240 : dt_stop0);
                double ds0 = (double)c_s0;
                double d1 = 0.5 * ds0 * ((double)sp0 + (double)sp0 * (1.0 - ds0 / 240.0));

                int32_t c_a0 = dt_start0 < 0 ? 0 : (dt_start0 > 240 ? 240 : dt_start0);
                double da0 = (double)c_a0;
                double d2 = da0 * (0.5 * da0 * (double)sp1) / 240.0;

                int32_t c_f0 = dt_full0 < 0 ? 0 : (dt_full0 > (int32_t)mid_dur ? (int32_t)mid_dur : dt_full0);
                double d3 = (double)((float)c_f0 * sp1);

                int32_t c_s1 = dt_stop1 < 0 ? 0 : (dt_stop1 > 240 ? 240 : dt_stop1);
                double ds1 = (double)(float)c_s1;
                double d4 = 0.5 * ds1 * ((double)sp1 + (double)sp1 * (1.0 - ds1 / 240.0));

                int32_t c_a1 = dt_start1 < 0 ? 0 : (dt_start1 > 240 ? 240 : dt_start1);
                double da1 = (double)c_a1;
                double d5 = da1 * (0.5 * da1 * (double)sp2) / 240.0;

                double df1 = (double)(dt_full1 > 0 ? dt_full1 : 0);
                double d6 = df1 * (double)sp2;

                double total_dist = d6 + d5 + d4 + d3 + d2 + d0 + d1;
                int32_t res = (int32_t)(10.0f * (float)total_dist);
                float fin = (float)(res % 200);
                if (fin < 0.0f) fin += 200.0f;
                float wrapped = fin / 10.0f;

                MkwMat34 esc_mtx;
                kcl_m34_make_rt(&esc_mtx, rot_rad, (MkwVec3){0.0f, 0.0f, 0.0f});
                MkwVec3 step_dims = kcl_m34_mul_vec(&esc_mtx, (MkwVec3){0.0f, 10.0f, -30.0f});
                MkwVec3 disp = mkw_v3_scale(step_dims, wrapped);
                gpos = mkw_v3_add(gpos, disp);
                gcenter = mkw_v3_add(gcenter, disp);
            }

            MkwVec3 d = mkw_v3_sub(pos, gcenter);
            float max_r = g->obj_radius + radius + 250.0f;
            if (mkw_v3_sqlen(d) > max_r * max_r) continue;

            int num_passes = 1;
            int16_t pass_kcl[3] = {okcl_idx, -1, -1};
            MkwVec3 pass_rot[3] = {rot_rad, rot_rad, rot_rad};
            if (g->id == 0x208u && g->obj_kcl_alts[0] >= 0) {
                uint32_t t = kcl_get_race_timer();
                uint32_t fall_start = (uint32_t)g->settings[0];
                float target_rot = KCL_F_PI * (float)(int16_t)g->settings[1] / 180.0f;
                if (t > fall_start) {
                    int32_t dt = (int32_t)t - (int32_t)fall_start;
                    float cur_rot = (dt <= 1290) ? (rot_rad.x + 1e-7f * (float)(dt * dt * dt)) : target_rot;
                    if (cur_rot >= target_rot) {
                        int32_t dt_last = (int32_t)cbrtf((target_rot - rot_rad.x) * 1e7f);
                        if (dt_last < 0) dt_last = 0;
                        while (dt_last > 0 && rot_rad.x + 1e-7f * (float)(dt_last * dt_last * dt_last) >= target_rot) {
                            dt_last--;
                        }
                        while (rot_rad.x + 1e-7f * (float)((dt_last + 1) * (dt_last + 1) * (dt_last + 1)) < target_rot) {
                            dt_last++;
                        }
                        float last_rot = rot_rad.x + 1e-7f * (float)(dt_last * dt_last * dt_last);
                        pass_kcl[1] = g->obj_kcl_alts[0];
                        pass_rot[1] = (MkwVec3){last_rot, rot_rad.y, rot_rad.z};
                        num_passes = 2;
                    }
                }
            } else if (g->id == 0x1fcu) {
                uint32_t t = kcl_get_race_timer();
                uint32_t rest_end = (uint32_t)g->settings[1] * 60u;
                uint32_t shake_end = rest_end + (uint32_t)g->settings[2] * 60u;
                uint32_t quake_end = shake_end + (uint32_t)g->settings[7] + 1u;
                if (t >= quake_end + 100u) {
                    num_passes = 0;
                    if (g->obj_kcl_alts[1] >= 0) {
                        pass_kcl[0] = g->obj_kcl_alts[1];
                        num_passes = 1;
                    }
                } else if (t >= rest_end) {
                    if (g->obj_kcl_alts[0] >= 0) {
                        pass_kcl[num_passes] = g->obj_kcl_alts[0];
                        pass_rot[num_passes] = rot_rad;
                        num_passes++;
                    }
                    if (g->obj_kcl_alts[1] >= 0) {
                        pass_kcl[num_passes] = g->obj_kcl_alts[1];
                        pass_rot[num_passes] = rot_rad;
                        num_passes++;
                    }
                }
            }

            for (int pass = 0; pass < num_passes; ++pass) {
                MkwVec3 pass_pos = (g->id == 0x1fcu && pass_kcl[pass] == g->obj_kcl_alts[1])
                                   ? g->pos : gpos;
                MkwMat34 obj_mtx, obj_inv_mtx;
                kcl_m34_make_rt(&obj_mtx, pass_rot[pass], pass_pos);
                if (!kcl_m34_ps_inverse(&obj_mtx, &obj_inv_mtx)) continue;

                float inv_s = 1.0f / s;
                MkwVec3 lp = mkw_v3_scale(kcl_m34_mul_pos(&obj_inv_mtx, pos), inv_s);
                MkwVec3 lprev = (prev_pos.y > 1e29f) ? prev_pos :
                                mkw_v3_scale(kcl_m34_mul_pos(&obj_inv_mtx, prev_pos), inv_s);
                MkwVec3 opush = {0.0f, 0.0f, 0.0f};
                MkwVec3 obmin = {0.0f, 0.0f, 0.0f};
                MkwVec3 obmax = {0.0f, 0.0f, 0.0f};
                MkwVec3 onbmin = {0.0f, 0.0f, 0.0f};
                MkwVec3 onbmax = {0.0f, 0.0f, 0.0f};
                MkwColInfo oinfo;
                float operp = 0.0f;
                kcl_check_sphere_full_push_bbox(&c->obj_kcls[pass_kcl[pass]], lp, lprev,
                                                radius * inv_s, type_mask,
                                                (MkwVec3){0.0f, 0.0f, 0.0f}, 0.0f,
                                                &opush, &oinfo, &operp, &obmin, &obmax, &onbmin, &onbmax);
                if (oinfo.surface_flags == 0 && !oinfo.hit_floor && !oinfo.hit_wall &&
                    !oinfo.hit_wall3 && !oinfo.hit_soft_wall) {
                    continue;
                }
                if (oinfo.surface_flags != 0 || oinfo.hit_floor || oinfo.hit_wall || oinfo.hit_wall3) {
                    has_col = true;
                    info.surface_flags |= oinfo.surface_flags;
                    MkwVec3 wmin = kcl_m34_mul_vec(&obj_mtx, mkw_v3_scale(obmin, s));
                    MkwVec3 wmax = kcl_m34_mul_vec(&obj_mtx, mkw_v3_scale(obmax, s));
                    bbox_min = kcl_v3_min(bbox_min, kcl_v3_min(wmin, wmax));
                    bbox_max = kcl_v3_max(bbox_max, kcl_v3_max(wmin, wmax));
                }
                if (oinfo.hit_soft_wall) {
                    if (type_mask == 0xEAF8BDFFu) {
                        has_nb = true;
                        MkwVec3 wnmin = kcl_m34_mul_vec(&obj_mtx, mkw_v3_scale(onbmin, s));
                        MkwVec3 wnmax = kcl_m34_mul_vec(&obj_mtx, mkw_v3_scale(onbmax, s));
                        nb_bbox_min = kcl_v3_min(nb_bbox_min, kcl_v3_min(wnmin, wnmax));
                        nb_bbox_max = kcl_v3_max(nb_bbox_max, kcl_v3_max(wnmin, wnmax));
                    }
                    info.soft_wall_nrm = kcl_m34_mul_vec(&obj_mtx, oinfo.soft_wall_nrm);
                    info.hit_soft_wall = 1;
                }
                if (operp > perp) perp = operp;

                if (oinfo.hit_floor && oinfo.floor_dist * s > best_floor_dist) {
                    best_floor_dist = oinfo.floor_dist * s;
                    info.floor_dist = best_floor_dist;
                    info.floor_nrm = kcl_m34_mul_vec(&obj_mtx, oinfo.floor_nrm);
                    info.floor_attr = oinfo.floor_attr;
                    if (g->id == 0x1fdu && s > 2.0f) {
                        info.floor_attr |= (1u << 13);
                    }
                    info.hit_floor = 1;
                }
                if (oinfo.hit_wall && oinfo.wall_dist * s > best_wall_dist) {
                    best_wall_dist = oinfo.wall_dist * s;
                    info.wall_dist = best_wall_dist;
                    info.wall_nrm = kcl_m34_mul_vec(&obj_mtx, oinfo.wall_nrm);
                    info.wall_attr = oinfo.wall_attr;
                    info.hit_wall = 1;
                }
                if (oinfo.hit_wall3 && oinfo.wall3_dist * s > best_wall3_dist) {
                    best_wall3_dist = oinfo.wall3_dist * s;
                    info.wall3_dist = best_wall3_dist;
                    info.wall3_nrm = kcl_m34_mul_vec(&obj_mtx, oinfo.wall3_nrm);
                    info.hit_wall3 = 1;
                }
                if (g->id == 0x1fcu) break;
            }
        }
    }

    if (has_col) {
        push = mkw_v3_add(bbox_min, bbox_max);
    }
    if (has_nb) {
        push = mkw_v3_add(push, mkw_v3_add(nb_bbox_min, nb_bbox_max));
    }
    if (has_col || has_nb) {
        info.tangent_off = push;
    }

    if (out_push) *out_push = push;
    if (out_info) *out_info = info;
    if (out_perp) *out_perp = perp;
    if (out_bbox_min) *out_bbox_min = bbox_min;
    if (out_bbox_max) *out_bbox_max = bbox_max;
    if (out_nb_min) *out_nb_min = nb_bbox_min;
    if (out_nb_max) *out_nb_max = nb_bbox_max;
}

MK_HD void mkw_kcl_check_sphere_full_push_cached(const MkwKcl *kcl, MkwVec3 pos, MkwVec3 prev_pos,
                                                  float radius, uint32_t type_mask,
                                                  MkwVec3 cache_pos, float cache_radius,
                                                  MkwVec3 *out_push, MkwColInfo *out_info,
                                                  float *out_perp) {
    kcl_check_sphere_full_push_bbox(kcl, pos, prev_pos, radius, type_mask,
                                    cache_pos, cache_radius,
                                    out_push, out_info, out_perp, NULL, NULL, NULL, NULL);
}

MK_HD void mkw_kcl_check_sphere_full_push(const MkwKcl *kcl, MkwVec3 pos, MkwVec3 prev_pos,
                                          float radius, uint32_t type_mask,
                                          MkwVec3 *out_push, MkwColInfo *out_info) {
    mkw_kcl_check_sphere_full_push_cached(kcl, pos, prev_pos, radius, type_mask,
                                          (MkwVec3){0.0f, 0.0f, 0.0f}, 0.0f,
                                          out_push, out_info, NULL);
}

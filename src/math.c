#include "mkw_sim.h"
#include <math.h>
#include <stdio.h>

/* PowerPC Gekko fres / frsqrte exact lookup tables + Kinoko EGG::Mathf / Vector3f / Quatf / Matrix34f.
 * References:
 *   - Gekko/Broadway fres, frsqrte and 25-bit frC multiply semantics
 *   - Kinoko egg/math/{Math,Vector,Quat,Matrix}.hh
 */

#define MKW_F_PI       3.1415927f
#define MKW_F_TAU      6.2831855f
#define MKW_DEG2RAD    0.017453292f
#define MKW_RAD2FIDX   (128.0f / MKW_F_PI)
#define MKW_FIDX2RAD   (MKW_F_PI / 128.0f)
#define MKW_FLT_EPS    1.1920929e-7f

static inline MK_HD uint64_t mkw_d2u(double d) {
    uint64_t u;
    __builtin_memcpy(&u, &d, 8);
    return u;
}

static inline MK_HD double mkw_u2d(uint64_t u) {
    double d;
    __builtin_memcpy(&d, &u, 8);
    return d;
}

static inline MK_HD int mkw_clz64(uint64_t x) {
#ifdef __CUDA_ARCH__
    return __clzll((long long)x);
#else
    return __builtin_clzll(x);
#endif
}

static inline MK_HD double mkw_force25bit(double x) {
    uint64_t v = mkw_d2u(x);
    uint64_t ex = v & 0x7FF0000000000000ULL;
    uint64_t fr = v & 0x000FFFFFFFFFFFFFULL;
    if (ex == 0 && fr != 0) {
        int64_t keep = (int64_t)0xFFFFFFFFF8000000LL;
        uint64_t rnd = 0x8000000ULL;
        uint32_t sh = (uint32_t)mkw_clz64(fr) - (63u - 52u);
        keep >>= sh;
        rnd >>= sh;
        v = (v & (uint64_t)keep) + (v & rnd);
    } else {
        v = (v & 0xFFFFFFFFF8000000ULL) + (v & 0x8000000ULL);
    }
    return mkw_u2d(v);
}

/* ---- PowerPC Gekko fres & frsqrte tables ---- */

typedef struct {
    uint32_t base;
    int32_t  dec;
} MkwBaseDec32;

typedef struct {
    uint64_t base;
    int64_t  dec;
} MkwBaseDec64;

static const MkwBaseDec64 s_rsqrte_tbl[32] = {
    {0x69fa000000000ULL, -0x15a0000000LL},
    {0x5f2e000000000ULL, -0x13cc000000LL},
    {0x554a000000000ULL, -0x1234000000LL},
    {0x4c30000000000ULL, -0x10d4000000LL},
    {0x43c8000000000ULL, -0x0f9c000000LL},
    {0x3bfc000000000ULL, -0x0e88000000LL},
    {0x34b8000000000ULL, -0x0d94000000LL},
    {0x2df0000000000ULL, -0x0cb8000000LL},
    {0x2794000000000ULL, -0x0bf0000000LL},
    {0x219c000000000ULL, -0x0b40000000LL},
    {0x1bfc000000000ULL, -0x0aa0000000LL},
    {0x16ae000000000ULL, -0x0a0c000000LL},
    {0x11a8000000000ULL, -0x0984000000LL},
    {0x0ce6000000000ULL, -0x090c000000LL},
    {0x0862000000000ULL, -0x0898000000LL},
    {0x0416000000000ULL, -0x082c000000LL},
    {0xffe8000000000ULL, -0x1e90000000LL},
    {0xf0a4000000000ULL, -0x1c00000000LL},
    {0xe2a8000000000ULL, -0x19c0000000LL},
    {0xd5c8000000000ULL, -0x17c8000000LL},
    {0xc9e4000000000ULL, -0x1610000000LL},
    {0xbedc000000000ULL, -0x1490000000LL},
    {0xb498000000000ULL, -0x1330000000LL},
    {0xab00000000000ULL, -0x11f8000000LL},
    {0xa204000000000ULL, -0x10e8000000LL},
    {0x9994000000000ULL, -0x0fe8000000LL},
    {0x91a0000000000ULL, -0x0f08000000LL},
    {0x8a1c000000000ULL, -0x0e38000000LL},
    {0x8304000000000ULL, -0x0d78000000LL},
    {0x7c48000000000ULL, -0x0cc8000000LL},
    {0x75e4000000000ULL, -0x0c28000000LL},
    {0x6fd0000000000ULL, -0x0b98000000LL},
};

static const MkwBaseDec32 s_fres_tbl[32] = {
    {0x00fff000U, -0x3e1},
    {0x00f07000U, -0x3a7},
    {0x00e1d400U, -0x371},
    {0x00d41000U, -0x340},
    {0x00c71000U, -0x313},
    {0x00bac400U, -0x2ea},
    {0x00af2000U, -0x2c4},
    {0x00a41000U, -0x2a0},
    {0x00999000U, -0x27f},
    {0x008f9400U, -0x261},
    {0x00861000U, -0x245},
    {0x007d0000U, -0x22a},
    {0x00745800U, -0x212},
    {0x006c1000U, -0x1fb},
    {0x00642800U, -0x1e5},
    {0x005c9400U, -0x1d1},
    {0x00555000U, -0x1be},
    {0x004e5800U, -0x1ac},
    {0x0047ac00U, -0x19b},
    {0x00413c00U, -0x18b},
    {0x003b1000U, -0x17c},
    {0x00352000U, -0x16e},
    {0x002f5c00U, -0x15b},
    {0x0029f000U, -0x15b},
    {0x00248800U, -0x143},
    {0x001f7c00U, -0x143},
    {0x001a7000U, -0x12d},
    {0x0015bc00U, -0x12d},
    {0x00110800U, -0x11a},
    {0x000ca000U, -0x11a},
    {0x00083800U, -0x108},
    {0x00041800U, -0x106},
};

MK_HD float mkw_fres(float val) {
    const uint32_t EXPONENT_SHIFT_F32 = 23u;
    const uint64_t EXPONENT_SHIFT_F64 = 52u;
    const uint32_t EXPONENT_MASK_F32  = 0x7f800000U;
    const uint64_t EXPONENT_MASK_F64  = 0x7ff0000000000000ULL;
    const uint32_t MANTISSA_MASK_F32  = 0x007fffffU;
    const uint32_t SIGN_MASK_F32      = 0x80000000U;
    const uint64_t SIGN_MASK_F64      = 0x8000000000000000ULL;
    const uint64_t QUIET_BIT_F64      = 0x0008000000000000ULL;
    const uint64_t LARGEST_FLOAT_U64  = 0x47d0000000000000ULL;

    uint64_t bits = mkw_d2u((double)val);
    uint32_t mantissa = (uint32_t)(bits >> (EXPONENT_SHIFT_F64 - (uint64_t)EXPONENT_SHIFT_F32)) &
                        MANTISSA_MASK_F32;
    int32_t exponent = (int32_t)((bits & EXPONENT_MASK_F64) >> EXPONENT_SHIFT_F64) - 0x380;
    uint32_t sign = (uint32_t)(bits >> 32) & SIGN_MASK_F32;

    if (exponent < -1) {
        if ((bits & ~SIGN_MASK_F64) != 0) {
            return mkw_u2f(sign | (EXPONENT_MASK_F32 - (1u << EXPONENT_SHIFT_F32)) | MANTISSA_MASK_F32);
        }
        return mkw_u2f(sign | EXPONENT_MASK_F32);
    }

    if ((bits & EXPONENT_MASK_F64) >= LARGEST_FLOAT_U64) {
        if (mantissa == 0 || (bits & EXPONENT_MASK_F64) != EXPONENT_MASK_F64) {
            return mkw_u2f(sign);
        } else if ((bits & QUIET_BIT_F64) != 0) {
            return val;
        } else {
            return mkw_u2f(0x7fc00000U);
        }
    }

    uint32_t key = mantissa >> 18;
    int32_t new_exp = 253 - exponent;
    const MkwBaseDec32 *entry = &s_fres_tbl[key];
    uint32_t pre_shift = (uint32_t)((int32_t)entry->base + entry->dec * (int32_t)((mantissa >> 8) & 0x3ffu));
    uint32_t new_mantissa = pre_shift >> 1;

    if (new_exp <= 0) {
        return mkw_u2f(sign);
    }
    return mkw_u2f(sign | ((uint32_t)new_exp << EXPONENT_SHIFT_F32) | new_mantissa);
}

static inline MK_HD double mkw_frsqrte_f64(double val) {
    const uint64_t EXPONENT_SHIFT_F64 = 52u;
    const uint64_t MANTISSA_MASK_F64  = 0x000fffffffffffffULL;
    const uint64_t EXPONENT_MASK_F64  = 0x7ff0000000000000ULL;
    const uint64_t SIGN_MASK_F64      = 0x8000000000000000ULL;

    uint64_t u = mkw_d2u(val);
    uint64_t mantissa = u & MANTISSA_MASK_F64;
    int64_t  exponent = (int64_t)(u & EXPONENT_MASK_F64);
    int      sign     = (u & SIGN_MASK_F64) != 0;

    if (mantissa == 0 && exponent == 0) {
        return mkw_u2d((u & SIGN_MASK_F64) | EXPONENT_MASK_F64);
    }
    if ((uint64_t)exponent == EXPONENT_MASK_F64) {
        if (mantissa == 0) {
            return sign ? mkw_u2d(0x7ff8000000000000ULL) : 0.0;
        }
        return val;
    }
    if (sign) {
        return mkw_u2d(0x7ff8000000000000ULL);
    }
    if (exponent == 0) {
        uint32_t shift = (uint32_t)mkw_clz64(mantissa) - (uint32_t)(63u - EXPONENT_SHIFT_F64);
        mantissa <<= shift;
        mantissa &= MANTISSA_MASK_F64;
        exponent -= (int64_t)(shift - 1u) << EXPONENT_SHIFT_F64;
    }

    uint32_t key = (uint32_t)(((uint64_t)exponent | mantissa) >> 37);
    uint64_t new_exp = ((uint64_t)((0xbfcLL << EXPONENT_SHIFT_F64) - exponent) >> 1) & EXPONENT_MASK_F64;
    const MkwBaseDec64 *entry = &s_rsqrte_tbl[0x1fU & (key >> 11)];
    uint64_t new_mantissa = (uint64_t)((int64_t)entry->base + entry->dec * (int64_t)(key & 0x7ffU));

    return mkw_u2d(new_exp | new_mantissa);
}

MK_HD float mkw_frsqrte(float x) {
    return (float)mkw_frsqrte_f64((double)x);
}

static inline MK_HD float mkw_frsqrt_raw(float x) {
    double est = mkw_frsqrte_f64((double)x);
    float tmp0 = (float)(est * mkw_force25bit(est));
    float tmp1 = (float)(est * (double)0.5f);
    float tmp2 = (float)((double)3.0f - (double)tmp0 * (double)x);
    return tmp1 * tmp2;
}

MK_HD float mkw_sqrtf(float x) {
    return x > 0.0f ? x * mkw_frsqrt_raw(x) : 0.0f;
}

MK_HD float mkw_inv_sqrtf(float x) {
    return x > 0.0f ? (1.0f / mkw_sqrtf(x)) : 0.0f;
}

/* ---- NW4R / EGG::Mathf Lookup Trig Tables ---- */

typedef struct {
    float sinVal, cosVal, sinDt, cosDt;
} MkwSinCosEntry;

typedef struct {
    float atanVal, atanDt;
} MkwAtanEntry;

static const MkwSinCosEntry s_sincos_tbl[257] = {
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

static const MkwAtanEntry s_arctan_tbl[33] = {
    {0.000000000f, 1.272825321f},
    {1.272825321f, 1.270345790f},
    {2.543171111f, 1.265415586f},
    {3.808586697f, 1.258091595f},
    {5.066678293f, 1.248457103f},
    {6.315135396f, 1.236619467f},
    {7.551754863f, 1.222707202f},
    {8.774462065f, 1.206866624f},
    {9.981328688f, 1.189258212f},
    {11.170586901f, 1.170052841f},
    {12.340639741f, 1.149428034f},
    {13.490067775f, 1.127564381f},
    {14.617632156f, 1.104642222f},
    {15.722274378f, 1.080838675f},
    {16.803113053f, 1.056325088f},
    {17.859438141f, 1.031264918f},
    {18.890703059f, 1.005812061f},
    {19.896515121f, 0.980109621f},
    {20.876624742f, 0.954289072f},
    {21.830913814f, 0.928469801f},
    {22.759383615f, 0.902758952f},
    {23.662142567f, 0.877251558f},
    {24.539394125f, 0.852030871f},
    {25.391424996f, 0.827168886f},
    {26.218593881f, 0.802726967f},
    {27.021320848f, 0.778756582f},
    {27.800077430f, 0.755300081f},
    {28.555377511f, 0.732391496f},
    {29.287769007f, 0.710057351f},
    {29.997826358f, 0.688317453f},
    {30.686143811f, 0.667185647f},
    {31.353329458f, 0.646670542f},
    {32.000000000f, 0.626776175f},
};

static inline MK_HD float mkw_fma(float x, float y, float z) {
    return (float)((double)x * (double)y + (double)z);
}

MK_HD float mkw_sin_fidx(float fidx) {
    float abs_fidx = fabsf(fidx);
    while (abs_fidx >= 65536.0f) {
        abs_fidx -= 65536.0f;
    }
    uint16_t idx = (uint16_t)abs_fidx;
    float r = abs_fidx - (float)idx;
    idx &= 0xFFu;
    float val = s_sincos_tbl[idx].sinVal + r * s_sincos_tbl[idx].sinDt;
    return fidx < 0.0f ? -val : val;
}

static inline MK_HD float mkw_cos_fidx(float fidx) {
    float abs_fidx = fabsf(fidx);
    while (abs_fidx >= 65536.0f) {
        abs_fidx -= 65536.0f;
    }
    uint16_t idx = (uint16_t)abs_fidx;
    float r = abs_fidx - (float)idx;
    idx &= 0xFFu;
    return s_sincos_tbl[idx].cosVal + r * s_sincos_tbl[idx].cosDt;
}

static inline MK_HD float mkw_atan_fidx(float x) {
    x *= 32.0f;
    uint16_t idx = (uint16_t)x;
    float r = x - (float)idx;
    return s_arctan_tbl[idx].atanVal + r * s_arctan_tbl[idx].atanDt;
}

static inline MK_HD float mkw_atan2_fidx(float y, float x) {
    if (x == 0.0f && y == 0.0f) {
        return 0.0f;
    }
    if (x >= 0.0f) {
        if (y >= 0.0f) {
            if (x >= y) {
                return 0.0f + mkw_atan_fidx(y / x);
            } else {
                return 64.0f - mkw_atan_fidx(x / y);
            }
        } else {
            if (x >= -y) {
                return 0.0f - mkw_atan_fidx(-y / x);
            } else {
                return -64.0f + mkw_atan_fidx(x / -y);
            }
        }
    } else {
        if (y >= 0.0f) {
            if (-x >= y) {
                return 128.0f - mkw_atan_fidx(y / -x);
            } else {
                return 64.0f + mkw_atan_fidx(-x / y);
            }
        } else {
            if (-x >= -y) {
                return -128.0f + mkw_atan_fidx(-y / -x);
            } else {
                return -64.0f - mkw_atan_fidx(-x / -y);
            }
        }
    }
}

MK_HD float mkw_sinf(float x) {
    return mkw_sin_fidx(x * MKW_RAD2FIDX);
}

MK_HD float mkw_cosf(float x) {
    return mkw_cos_fidx(x * MKW_RAD2FIDX);
}

MK_HD float mkw_acosf(float x) {
    if (x >= 1.0f) return 0.0f;
    if (x <= -1.0f) return MKW_F_PI;
    return (float)acos((double)x);
}

MK_HD float mkw_atan2f(float y, float x) {
    return mkw_atan2_fidx(y, x) * MKW_FIDX2RAD;
}

/* ---- EGG::Vector3f ---- */

MK_HD MkwVec3 mkw_v3_add(MkwVec3 a, MkwVec3 b) {
    return (MkwVec3){a.x + b.x, a.y + b.y, a.z + b.z};
}

MK_HD MkwVec3 mkw_v3_sub(MkwVec3 a, MkwVec3 b) {
    return (MkwVec3){a.x - b.x, a.y - b.y, a.z - b.z};
}

MK_HD MkwVec3 mkw_v3_scale(MkwVec3 a, float s) {
    return (MkwVec3){a.x * s, a.y * s, a.z * s};
}

MK_HD float mkw_v3_dot(MkwVec3 a, MkwVec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

MK_HD MkwVec3 mkw_v3_cross(MkwVec3 a, MkwVec3 b) {
    return (MkwVec3){
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

MK_HD float mkw_v3_sqlen(MkwVec3 a) {
    return a.x * a.x + a.y * a.y + a.z * a.z;
}

MK_HD float mkw_v3_len(MkwVec3 a) {
    return mkw_sqrtf(mkw_v3_sqlen(a));
}

MK_HD MkwVec3 mkw_v3_norm(MkwVec3 a, float *out_len) {
    float len = 0.0f;
    if (mkw_v3_sqlen(a) > MKW_FLT_EPS) {
        len = mkw_v3_len(a);
        a = mkw_v3_scale(a, 1.0f / len);
    }
    if (out_len) *out_len = len;
    return a;
}

MK_HD MkwVec3 mkw_v3_proj(MkwVec3 a, MkwVec3 onto) {
    return mkw_v3_scale(onto, mkw_v3_dot(onto, a));
}

MK_HD MkwVec3 mkw_v3_rej(MkwVec3 a, MkwVec3 onto) {
    return mkw_v3_sub(a, mkw_v3_proj(a, onto));
}

/* ---- EGG::Quatf ---- */

MK_HD MkwQuat mkw_q_ident(void) {
    return (MkwQuat){0.0f, 0.0f, 0.0f, 1.0f};
}

MK_HD MkwQuat mkw_q_mul(MkwQuat a, MkwQuat b) {
    float _w = a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z;
    float _x = a.y * b.z + (a.x * b.w + a.w * b.x) - a.z * b.y;
    float _y = a.z * b.x + (a.y * b.w + a.w * b.y) - a.x * b.z;
    float _z = a.x * b.y + (a.z * b.w + a.w * b.z) - a.y * b.x;
    return (MkwQuat){_x, _y, _z, _w};
}

MK_HD MkwQuat mkw_q_norm(MkwQuat q) {
    float sq = q.w * q.w + (q.x * q.x + q.y * q.y + q.z * q.z);
    float len = sq > MKW_FLT_EPS ? mkw_sqrtf(sq) : 0.0f;
    if (len != 0.0f) {
        float inv = 1.0f / len;
        return (MkwQuat){q.x * inv, q.y * inv, q.z * inv, q.w * inv};
    }
    return q;
}

MK_HD MkwVec3 mkw_q_rotate(MkwQuat q, MkwVec3 v) {
    MkwVec3 conj_v = {-q.x, -q.y, -q.z};
    float   conj_w = q.w;

    MkwVec3 qv = {q.x, q.y, q.z};
    MkwVec3 cross = mkw_v3_cross(qv, v);
    MkwVec3 scale = mkw_v3_scale(v, q.w);
    MkwVec3 res_v = mkw_v3_add(cross, scale);
    float   res_w = -mkw_v3_dot(qv, v);

    return (MkwVec3){
        (res_v.y * conj_v.z + (res_v.x * conj_w + res_w * conj_v.x)) - res_v.z * conj_v.y,
        (res_v.z * conj_v.x + (res_v.y * conj_w + res_w * conj_v.y)) - res_v.x * conj_v.z,
        (res_v.x * conj_v.y + (res_v.z * conj_w + res_w * conj_v.z)) - res_v.y * conj_v.x
    };
}

MK_HD MkwQuat mkw_q_from_axis_angle(MkwVec3 axis, float rad) {
    float half_angle = rad * 0.5f;
    float c = mkw_cosf(half_angle);
    float s = mkw_sinf(half_angle);
    return (MkwQuat){axis.x * s, axis.y * s, axis.z * s, c};
}

MK_HD MkwQuat mkw_q_from_rpy_deg(MkwVec3 deg) {
    float r = deg.x * MKW_DEG2RAD;
    float p = deg.y * MKW_DEG2RAD;
    float y = deg.z * MKW_DEG2RAD;

    float cy = mkw_cosf(y * 0.5f);
    float cp = mkw_cosf(p * 0.5f);
    float cr = mkw_cosf(r * 0.5f);
    float sy = mkw_sinf(y * 0.5f);
    float sp = mkw_sinf(p * 0.5f);
    float sr = mkw_sinf(r * 0.5f);

    return (MkwQuat){
        cy * cp * sr - sy * sp * cr,
        cy * sp * cr + sy * cp * sr,
        sy * cp * cr - cy * sp * sr,
        cy * cp * cr + sy * sp * sr
    };
}

MK_HD MkwQuat mkw_q_slerp(MkwQuat a, MkwQuat b, float t) {
    float dot = a.w * b.w + (a.x * b.x + a.y * b.y + a.z * b.z);
    if (dot < -1.0f) dot = -1.0f;
    if (dot > 1.0f) dot = 1.0f;
    int bDot = dot < 0.0f;
    dot = fabsf(dot);

    float ac = mkw_acosf(dot);
    float sn = mkw_sinf(ac);

    float s;
    if (fabsf(sn) < 0.00001f) {
        s = 1.0f - t;
    } else {
        float invSin = 1.0f / sn;
        float tmp0 = t * ac;
        s = invSin * mkw_sinf(ac - tmp0);
        t = invSin * mkw_sinf(tmp0);
    }

    if (bDot) {
        t = -t;
    }

    return (MkwQuat){
        s * a.x + t * b.x,
        s * a.y + t * b.y,
        s * a.z + t * b.z,
        s * a.w + t * b.w
    };
}

/* ---- EGG::Matrix34f ---- */

MK_HD void mkw_m34_from_qt(MkwMat34 *m, MkwQuat q, MkwVec3 t) {
    float yy = 2.0f * q.y * q.y;
    float zz = 2.0f * q.z * q.z;
    float xx = 2.0f * q.x * q.x;
    float xy = 2.0f * q.x * q.y;
    float xz = 2.0f * q.x * q.z;
    float yz = 2.0f * q.y * q.z;
    float wz = 2.0f * q.w * q.z;
    float wx = 2.0f * q.w * q.x;
    float wy = 2.0f * q.w * q.y;

    m->m[0][0] = 1.0f - yy - zz;
    m->m[0][1] = xy - wz;
    m->m[0][2] = xz + wy;

    m->m[1][0] = xy + wz;
    m->m[1][1] = 1.0f - xx - zz;
    m->m[1][2] = yz - wx;

    m->m[2][0] = xz - wy;
    m->m[2][1] = yz + wx;
    m->m[2][2] = 1.0f - xx - yy;

    m->m[0][3] = t.x;
    m->m[1][3] = t.y;
    m->m[2][3] = t.z;
}

MK_HD MkwVec3 mkw_m34_mul_pos(const MkwMat34 *m, MkwVec3 v) {
    return (MkwVec3){
        mkw_fma(m->m[0][2], v.z, m->m[0][0] * v.x) + mkw_fma(m->m[0][3], 1.0f, m->m[0][1] * v.y),
        mkw_fma(m->m[1][2], v.z, m->m[1][0] * v.x) + mkw_fma(m->m[1][3], 1.0f, m->m[1][1] * v.y),
        mkw_fma(m->m[2][2], v.z, m->m[2][0] * v.x) + mkw_fma(m->m[2][3], 1.0f, m->m[2][1] * v.y)
    };
}

MK_HD MkwVec3 mkw_m34_mul_vec(const MkwMat34 *m, MkwVec3 v) {
    return (MkwVec3){
        m->m[0][2] * v.z + (m->m[0][0] * v.x + m->m[0][1] * v.y),
        m->m[1][2] * v.z + (m->m[1][0] * v.x + m->m[1][1] * v.y),
        m->m[2][2] * v.z + (m->m[2][0] * v.x + m->m[2][1] * v.y)
    };
}

/* ---- Comprehensive Selftest ---- */

static int check_u32(const char *name, float got, uint32_t expected_u32) {
    uint32_t gu = mkw_f2u(got);
    if (gu != expected_u32) {
        fprintf(stderr, "math selftest FAIL %s: got 0x%08X (%.9g), expected 0x%08X\n",
                name, gu, got, expected_u32);
        return -1;
    }
    return 0;
}

static int check_near(const char *name, float got, float expected, float tol) {
    if (fabsf(got - expected) > tol || isnan(got)) {
        fprintf(stderr, "math selftest FAIL %s: got %.9g, expected %.9g (tol %.3g)\n",
                name, got, expected, tol);
        return -1;
    }
    return 0;
}

int mkw_math_selftest(void) {
    /* 1. Gekko fres exact 0-ULP checks */
    if (check_u32("fres(1.0)",  mkw_fres(1.0f),  0x3f7ff800u)) return -1;
    if (check_u32("fres(2.0)",  mkw_fres(2.0f),  0x3efff800u)) return -1;
    if (check_u32("fres(-4.0)", mkw_fres(-4.0f), 0xbe7ff800u)) return -1;
    if (check_u32("fres(3.5)",  mkw_fres(3.5f),  0x3e924400u)) return -1;
    if (check_u32("fres(0.0)",  mkw_fres(0.0f),  0x7f800000u)) return -1;
    if (check_u32("fres(-0.0)", mkw_fres(-0.0f), 0xff800000u)) return -1;

    /* 2. Gekko frsqrte + sqrtf + inv_sqrtf checks */
    if (check_u32("frsqrte(1.0)", mkw_frsqrte(1.0f), 0x3f7ff400u)) return -1;
    if (check_u32("frsqrte(4.0)", mkw_frsqrte(4.0f), 0x3efff400u)) return -1;
    if (check_u32("frsqrte(0.0)", mkw_frsqrte(0.0f), 0x7f800000u)) return -1;
    if (!isnan(mkw_frsqrte(-1.0f))) {
        fprintf(stderr, "math selftest FAIL frsqrte(-1.0): expected NaN\n");
        return -1;
    }
    if (check_u32("sqrtf(0.0)",      mkw_sqrtf(0.0f),      0x00000000u)) return -1;
    if (check_u32("sqrtf(-4.0)",     mkw_sqrtf(-4.0f),     0x00000000u)) return -1;
    if (check_u32("inv_sqrtf(0.0)",  mkw_inv_sqrtf(0.0f),  0x00000000u)) return -1;
    if (check_u32("inv_sqrtf(-1.0)", mkw_inv_sqrtf(-1.0f), 0x00000000u)) return -1;
    if (check_near("sqrtf(2.0)",     mkw_sqrtf(2.0f),     1.41421356f, 2e-6f)) return -1;
    if (check_near("inv_sqrtf(2.0)", mkw_inv_sqrtf(2.0f), 0.70710678f, 2e-6f)) return -1;
    {
        /* pf=1 dir_z exact 0-ULP check: normalise((0,0,-1)) -> 0xbf800001, then inv_sqrtf(sq) -> 0xbf800001 */
        MkwVec3 d0 = mkw_v3_norm((MkwVec3){0.0f, 0.0f, -1.0f}, NULL);
        if (check_u32("v3_norm(0,0,-1).z", d0.z, 0xbf800001u)) return -1;
        float d1z = d0.z * mkw_inv_sqrtf(mkw_v3_sqlen(d0));
        if (check_u32("perp_norm(d0).z", d1z, 0xbf800001u)) return -1;
    }

    /* 3. NW4R / EGG trig checks */
    if (check_u32("sinf(0.0)", mkw_sinf(0.0f), 0x00000000u)) return -1;
    if (check_u32("cosf(0.0)", mkw_cosf(0.0f), 0x3f800000u)) return -1;
    if (check_near("sinf(pi/2)", mkw_sinf(MKW_F_PI * 0.5f), 1.0f, 1e-5f)) return -1;
    if (check_near("cosf(pi/2)", mkw_cosf(MKW_F_PI * 0.5f), 0.0f, 1e-5f)) return -1;
    if (check_near("sinf(-pi/4)", mkw_sinf(-MKW_F_PI * 0.25f), -0.70710678f, 1e-5f)) return -1;
    if (check_near("cosf(pi)", mkw_cosf(MKW_F_PI), -1.0f, 1e-5f)) return -1;
    if (check_near("sinf(3*pi)", mkw_sinf(3.0f * MKW_F_PI), 0.0f, 1e-4f)) return -1;
    if (check_u32("acosf(1.0)",  mkw_acosf(1.0f),  0x00000000u)) return -1;
    if (check_u32("acosf(-1.0)", mkw_acosf(-1.0f), mkw_f2u(MKW_F_PI))) return -1;
    if (check_near("acosf(0.5)", mkw_acosf(0.5f), MKW_F_PI / 3.0f, 1e-6f)) return -1;
    if (check_u32("atan2f(0,0)", mkw_atan2f(0.0f, 0.0f), 0x00000000u)) return -1;
    if (check_near("atan2f(1,1)",   mkw_atan2f(1.0f, 1.0f),   MKW_F_PI * 0.25f, 1e-4f)) return -1;
    if (check_near("atan2f(1,-1)",  mkw_atan2f(1.0f, -1.0f),  MKW_F_PI * 0.75f, 1e-4f)) return -1;
    if (check_near("atan2f(-1,-1)", mkw_atan2f(-1.0f, -1.0f), -MKW_F_PI * 0.75f, 1e-4f)) return -1;
    if (check_near("atan2f(-1,1)",  mkw_atan2f(-1.0f, 1.0f),  -MKW_F_PI * 0.25f, 1e-4f)) return -1;

    /* 4. Vector3f checks */
    MkwVec3 a = {1.0f, 2.0f, 3.0f};
    MkwVec3 b = {4.0f, -5.0f, 6.0f};
    MkwVec3 c = mkw_v3_cross(a, b);
    if (check_near("cross.x", c.x, 27.0f, 1e-6f)) return -1;
    if (check_near("cross.y", c.y,  6.0f, 1e-6f)) return -1;
    if (check_near("cross.z", c.z, -13.0f, 1e-6f)) return -1;
    float len = 0.0f;
    MkwVec3 n = mkw_v3_norm((MkwVec3){3.0f, 4.0f, 0.0f}, &len);
    if (check_near("norm.len", len, 5.0f, 1e-5f)) return -1;
    if (check_near("norm.x", n.x, 0.6f, 1e-5f)) return -1;
    if (check_near("norm.y", n.y, 0.8f, 1e-5f)) return -1;
    MkwVec3 rej = mkw_v3_rej((MkwVec3){3.0f, 4.0f, 5.0f}, (MkwVec3){0.0f, 1.0f, 0.0f});
    if (check_near("rej.x", rej.x, 3.0f, 1e-6f) ||
        check_near("rej.y", rej.y, 0.0f, 1e-6f) ||
        check_near("rej.z", rej.z, 5.0f, 1e-6f)) return -1;

    /* 5. Quatf::setRPY(0, 180, 0) (Luigi Circuit KTPT spawn) */
    MkwQuat q180 = mkw_q_from_rpy_deg((MkwVec3){0.0f, 180.0f, 0.0f});
    MkwVec3 fwd = mkw_q_rotate(q180, (MkwVec3){0.0f, 0.0f, 1.0f});
    if (check_near("q180.y", q180.y, 1.0f, 1e-4f) ||
        check_near("q180.w", q180.w, 0.0f, 1e-4f) ||
        check_near("rot180.x", fwd.x, 0.0f, 1e-4f) ||
        check_near("rot180.y", fwd.y, 0.0f, 1e-4f) ||
        check_near("rot180.z", fwd.z, -1.0f, 1e-4f)) return -1;

    /* 6. Quatf::mul, slerp, axis_angle */
    MkwQuat q90y = mkw_q_from_axis_angle((MkwVec3){0.0f, 1.0f, 0.0f}, MKW_F_PI * 0.5f);
    MkwQuat qmul = mkw_q_mul(q90y, q90y);
    MkwVec3 rot90 = mkw_q_rotate(q90y, (MkwVec3){0.0f, 0.0f, 1.0f});
    MkwVec3 rot180 = mkw_q_rotate(qmul, (MkwVec3){0.0f, 0.0f, 1.0f});
    if (check_near("rot90.x", rot90.x, 1.0f, 1e-4f) ||
        check_near("rot90.z", rot90.z, 0.0f, 1e-4f) ||
        check_near("rot180mul.z", rot180.z, -1.0f, 1e-4f)) return -1;

    MkwQuat qs = mkw_q_slerp(mkw_q_ident(), q90y, 0.5f);
    MkwVec3 rot45 = mkw_q_rotate(qs, (MkwVec3){0.0f, 0.0f, 1.0f});
    if (check_near("slerp45.x", rot45.x, 0.70710678f, 1e-4f) ||
        check_near("slerp45.z", rot45.z, 0.70710678f, 1e-4f)) return -1;

    /* 7. Matrix34f::makeQT, mul_pos, mul_vec */
    MkwMat34 m;
    mkw_m34_from_qt(&m, q90y, (MkwVec3){10.0f, 20.0f, 30.0f});
    MkwVec3 mp = mkw_m34_mul_pos(&m, (MkwVec3){0.0f, 0.0f, 1.0f});
    MkwVec3 mv = mkw_m34_mul_vec(&m, (MkwVec3){0.0f, 0.0f, 1.0f});
    if (check_near("m34_pos.x", mp.x, 11.0f, 1e-4f) ||
        check_near("m34_pos.y", mp.y, 20.0f, 1e-4f) ||
        check_near("m34_pos.z", mp.z, 30.0f, 1e-4f) ||
        check_near("m34_vec.x", mv.x,  1.0f, 1e-4f) ||
        check_near("m34_vec.z", mv.z,  0.0f, 1e-4f)) return -1;

    return 0;
}

#include <metal_stdlib>
using namespace metal;
#pragma clang diagnostic ignored "-Wunused-variable"
#define CM_TG_DECL threadgroup
static inline float cm_h2f(ushort h) { return float(as_type<half>(h)); }
static inline ushort cm_f2h(float f) { return as_type<ushort>((half)f); }
// telluda softfloat64: IEEE-754 binary64 arithmetic on 64-bit integers.
// Round-to-nearest-even only. The file is valid C++ and valid Metal Shading
// Language, so the CPU test-suite checks the code that the GPU runs.
#ifndef TELLUDA_SOFTFLOAT64_H
#define TELLUDA_SOFTFLOAT64_H

#ifdef __METAL_VERSION__
typedef ulong u64;
typedef long i64;
typedef uint u32;
typedef int i32;
#define SF_INLINE static inline
#define SF_THREAD thread
SF_INLINE u32 sf_clz64(u64 a) { return (u32)clz(a); }
SF_INLINE u32 sf_clz32(u32 a) { return clz(a); }
SF_INLINE u64 sf_mulhi(u64 a, u64 b) { return mulhi(a, b); }
#else
#include <stdint.h>
typedef uint64_t u64;
typedef int64_t i64;
typedef uint32_t u32;
typedef int32_t i32;
#define SF_INLINE static inline
#define SF_THREAD
SF_INLINE u32 sf_clz64(u64 a) { return a ? (u32)__builtin_clzll(a) : 64u; }
SF_INLINE u32 sf_clz32(u32 a) { return a ? (u32)__builtin_clz(a) : 32u; }
SF_INLINE u64 sf_mulhi(u64 a, u64 b) { return (u64)(((unsigned __int128)a * b) >> 64); }
#endif

#define SF_NAN 0x7FF8000000000000ul
#define SF_SIGN 0x8000000000000000ul
#define SF_FRAC 0x000FFFFFFFFFFFFFul
#define SF_HID 0x0010000000000000ul

SF_INLINE bool sf_sign(u64 a) { return (a >> 63) != 0; }
SF_INLINE i32 sf_exp(u64 a) { return (i32)((a >> 52) & 0x7FF); }
SF_INLINE u64 sf_frac(u64 a) { return a & SF_FRAC; }
SF_INLINE u64 sf_pack(bool s, i32 e, u64 sig) { return ((u64)(s ? 1 : 0) << 63) + ((u64)(i64)e << 52) + sig; }
SF_INLINE bool f64_isnan(u64 a) { return (a & ~SF_SIGN) > 0x7FF0000000000000ul; }

SF_INLINE u64 sf_shr_jam(u64 a, u32 d) {
    if (d == 0) return a;
    if (d < 64) return (a >> d) | (((a << (64 - d)) != 0) ? 1ul : 0ul);
    return (a != 0) ? 1ul : 0ul;
}

// sig has its leading bit at bit 62; exp is the biased exponent minus one.
SF_INLINE u64 sf_round_pack(bool sign, i32 exp, u64 sig) {
    u32 rb = (u32)(sig & 0x3FF);
    if (exp < 0 || exp >= 0x7FD) {
        if (exp < 0) {
            sig = sf_shr_jam(sig, (u32)(-exp));
            exp = 0;
            rb = (u32)(sig & 0x3FF);
        } else if (exp > 0x7FD || sig + 0x200 >= 0x8000000000000000ul) {
            return sf_pack(sign, 0x7FF, 0);
        }
    }
    sig = (sig + 0x200) >> 10;
    if (rb == 0x200) sig &= ~1ul;
    if (sig == 0) exp = 0;
    return sf_pack(sign, exp, sig);
}

SF_INLINE u64 sf_norm_round_pack(bool sign, i32 exp, u64 sig) {
    i32 sh = (i32)sf_clz64(sig) - 1;
    exp -= sh;
    if (sh >= 10 && exp >= 0 && exp < 0x7FD) return sf_pack(sign, sig ? exp : 0, sig << (sh - 10));
    return sf_round_pack(sign, exp, sig << sh);
}

SF_INLINE u64 sf_add_mags(u64 a, u64 b, bool sz) {
    i32 ea = sf_exp(a), eb = sf_exp(b);
    u64 sa = sf_frac(a), sb = sf_frac(b), z;
    i32 d = ea - eb, ez;
    if (d == 0) {
        if (ea == 0) return a + sb;
        if (ea == 0x7FF) return (sa | sb) ? SF_NAN : a;
        ez = ea;
        z = (0x0020000000000000ul + sa + sb) << 9;
    } else {
        sa <<= 9;
        sb <<= 9;
        if (d < 0) {
            if (eb == 0x7FF) return sb ? SF_NAN : sf_pack(sz, 0x7FF, 0);
            ez = eb;
            if (ea) sa += 0x2000000000000000ul; else sa <<= 1;
            sa = sf_shr_jam(sa, (u32)(-d));
        } else {
            if (ea == 0x7FF) return sa ? SF_NAN : a;
            ez = ea;
            if (eb) sb += 0x2000000000000000ul; else sb <<= 1;
            sb = sf_shr_jam(sb, (u32)d);
        }
        z = 0x2000000000000000ul + sa + sb;
        if (z < 0x4000000000000000ul) { --ez; z <<= 1; }
    }
    return sf_round_pack(sz, ez, z);
}

SF_INLINE u64 sf_sub_mags(u64 a, u64 b, bool sz) {
    i32 ea = sf_exp(a), eb = sf_exp(b);
    u64 sa = sf_frac(a), sb = sf_frac(b), z;
    i32 d = ea - eb, ez;
    if (d == 0) {
        if (ea == 0x7FF) return SF_NAN;
        i64 sd = (i64)sa - (i64)sb;
        if (sd == 0) return 0;
        if (ea) --ea;
        if (sd < 0) { sz = !sz; sd = -sd; }
        i32 sh = (i32)sf_clz64((u64)sd) - 11;
        ez = ea - sh;
        if (ez < 0) { sh = ea; ez = 0; }
        return sf_pack(sz, ez, (u64)sd << sh);
    }
    sa <<= 10;
    sb <<= 10;
    if (d < 0) {
        sz = !sz;
        if (eb == 0x7FF) return sb ? SF_NAN : sf_pack(sz, 0x7FF, 0);
        sa += ea ? 0x4000000000000000ul : sa;
        sa = sf_shr_jam(sa, (u32)(-d));
        sb |= 0x4000000000000000ul;
        ez = eb;
        z = sb - sa;
    } else {
        if (ea == 0x7FF) return sa ? SF_NAN : a;
        sb += eb ? 0x4000000000000000ul : sb;
        sb = sf_shr_jam(sb, (u32)d);
        sa |= 0x4000000000000000ul;
        ez = ea;
        z = sa - sb;
    }
    return sf_norm_round_pack(sz, ez - 1, z);
}

SF_INLINE u64 f64_add(u64 a, u64 b) {
    bool s = sf_sign(a);
    return (s == sf_sign(b)) ? sf_add_mags(a, b, s) : sf_sub_mags(a, b, s);
}
SF_INLINE u64 f64_sub(u64 a, u64 b) {
    bool s = sf_sign(a);
    return (s == sf_sign(b)) ? sf_sub_mags(a, b, s) : sf_add_mags(a, b, s);
}
SF_INLINE u64 f64_neg(u64 a) { return a ^ SF_SIGN; }
SF_INLINE u64 f64_abs(u64 a) { return a & ~SF_SIGN; }

SF_INLINE u64 f64_mul(u64 a, u64 b) {
    bool sz = sf_sign(a) != sf_sign(b);
    i32 ea = sf_exp(a), eb = sf_exp(b);
    u64 sa = sf_frac(a), sb = sf_frac(b);
    if (ea == 0x7FF) {
        if (sa || (eb == 0x7FF && sb)) return SF_NAN;
        return (eb | (i32)(sb != 0)) ? sf_pack(sz, 0x7FF, 0) : SF_NAN;
    }
    if (eb == 0x7FF) {
        if (sb) return SF_NAN;
        return (ea | (i32)(sa != 0)) ? sf_pack(sz, 0x7FF, 0) : SF_NAN;
    }
    if (ea == 0) {
        if (sa == 0) return sf_pack(sz, 0, 0);
        i32 sh = (i32)sf_clz64(sa) - 11;
        ea = 1 - sh;
        sa <<= sh;
    }
    if (eb == 0) {
        if (sb == 0) return sf_pack(sz, 0, 0);
        i32 sh = (i32)sf_clz64(sb) - 11;
        eb = 1 - sh;
        sb <<= sh;
    }
    i32 ez = ea + eb - 0x3FF;
    sa = (sa | SF_HID) << 10;
    sb = (sb | SF_HID) << 11;
    u64 lo = sa * sb;
    u64 z = sf_mulhi(sa, sb) | ((lo != 0) ? 1ul : 0ul);
    if (z < 0x4000000000000000ul) { --ez; z <<= 1; }
    return sf_round_pack(sz, ez, z);
}

SF_INLINE u64 f64_div(u64 a, u64 b) {
    bool sz = sf_sign(a) != sf_sign(b);
    i32 ea = sf_exp(a), eb = sf_exp(b);
    u64 sa = sf_frac(a), sb = sf_frac(b);
    if (ea == 0x7FF) {
        if (sa) return SF_NAN;
        if (eb == 0x7FF) return SF_NAN;
        return sf_pack(sz, 0x7FF, 0);
    }
    if (eb == 0x7FF) return sb ? SF_NAN : sf_pack(sz, 0, 0);
    if (eb == 0) {
        if (sb == 0) return (ea | (i32)(sa != 0)) ? sf_pack(sz, 0x7FF, 0) : SF_NAN;
        i32 sh = (i32)sf_clz64(sb) - 11;
        eb = 1 - sh;
        sb <<= sh;
    }
    if (ea == 0) {
        if (sa == 0) return sf_pack(sz, 0, 0);
        i32 sh = (i32)sf_clz64(sa) - 11;
        ea = 1 - sh;
        sa <<= sh;
    }
    i32 ez = ea - eb + 0x3FE;
    sa |= SF_HID;
    sb |= SF_HID;
    if (sa < sb) { --ez; sa <<= 1; }
    u64 q = 0, rem = sa;
    for (i32 i = 0; i < 63; ++i) {
        q <<= 1;
        if (rem >= sb) { rem -= sb; q |= 1; }
        rem <<= 1;
    }
    if (rem) q |= 1;
    return sf_round_pack(sz, ez, q);
}

SF_INLINE u64 f64_sqrt(u64 a) {
    i32 ea = sf_exp(a);
    u64 sa = sf_frac(a);
    if (ea == 0x7FF) {
        if (sa) return SF_NAN;
        return sf_sign(a) ? SF_NAN : a;
    }
    if (sf_sign(a)) return (ea | (i32)(sa != 0)) ? SF_NAN : a;
    if (ea == 0) {
        if (sa == 0) return a;
        i32 sh = (i32)sf_clz64(sa) - 11;
        ea = 1 - sh;
        sa <<= sh;
    }
    i32 e = ea - 0x3FF;
    i32 ez = (e >> 1) + 0x3FE;
    sa |= SF_HID;
    if (e & 1) sa <<= 1; // radicand mantissa now 54 bits, even exponent
    u64 root = 0, rem = 0;
    for (i32 i = 0; i < 56; ++i) {
        u64 pair = (i < 27) ? ((sa >> (52 - 2 * i)) & 3ul) : 0ul;
        rem = (rem << 2) | pair;
        u64 t = (root << 2) | 1ul;
        root <<= 1;
        if (rem >= t) { rem -= t; root |= 1; }
    }
    u64 z = (root << 7) | ((rem != 0) ? 1ul : 0ul);
    return sf_round_pack(false, ez, z);
}

// ---- exact fused multiply-add: a*b + c with one rounding ----
SF_INLINE u64 f64_fma(u64 a, u64 b, u64 c) {
    bool sp = sf_sign(a) != sf_sign(b), sc = sf_sign(c);
    i32 ea = sf_exp(a), eb = sf_exp(b), ec = sf_exp(c);
    u64 ma = sf_frac(a), mb = sf_frac(b), mc = sf_frac(c);
    if (f64_isnan(a) || f64_isnan(b) || f64_isnan(c)) return SF_NAN;
    bool pinf = (ea == 0x7FF) || (eb == 0x7FF);
    bool azero = (ea == 0 && ma == 0), bzero = (eb == 0 && mb == 0);
    if (pinf) {
        if (azero || bzero) return SF_NAN;
        if (ec == 0x7FF && sc != sp) return SF_NAN;
        return sf_pack(sp, 0x7FF, 0);
    }
    if (ec == 0x7FF) return c;
    if (azero || bzero) {
        if (ec == 0 && mc == 0) return (sp == sc) ? c : 0ul;
        return c;
    }
    if (ec == 0 && mc == 0) return f64_mul(a, b);
    if (ea == 0) { i32 sh = (i32)sf_clz64(ma) - 11; ea = 1 - sh; ma <<= sh; }
    if (eb == 0) { i32 sh = (i32)sf_clz64(mb) - 11; eb = 1 - sh; mb <<= sh; }
    if (ec == 0) { i32 sh = (i32)sf_clz64(mc) - 11; ec = 1 - sh; mc <<= sh; }
    ma |= SF_HID; mb |= SF_HID; mc |= SF_HID;
    // product P = ma*mb, in [2^104, 2^106); value = P * 2^(ea+eb-2150)
    u64 ph = sf_mulhi(ma, mb), pl = ma * mb;
    i32 ep = ea + eb - 2150;
    // normalise P so the leading bit is bit 125 of (ph,pl)
    u32 psh = sf_clz64(ph) - 2; // 20 or 21
    ph = (ph << psh) | (pl >> (64 - psh));
    pl <<= psh;
    ep -= (i32)psh;
    // C with leading bit at 125: mc << 73
    u64 ch = mc << 9, cl = 0;
    i32 ecx = ec - 1075 - 73;
    // align the smaller exponent to the larger
    i32 d = ep - ecx;
    i32 ez;
    if (d >= 0) {
        ez = ep;
        u32 s = (u32)d;
        if (s >= 128) { ch = 0; cl = 1; }
        else if (s >= 64) { u64 st = (cl != 0 || (s > 64 && (ch << (128 - s)) != 0)) ? 1ul : 0ul; cl = ((s == 64) ? ch : (ch >> (s - 64))) | st; ch = 0; }
        else if (s > 0) { u64 st = ((cl << (64 - s)) != 0) ? 1ul : 0ul; cl = (cl >> s) | (ch << (64 - s)) | st; ch >>= s; }
    } else {
        ez = ecx;
        u32 s = (u32)(-d);
        if (s >= 128) { ph = 0; pl = 1; }
        else if (s >= 64) { u64 st = (pl != 0 || (s > 64 && (ph << (128 - s)) != 0)) ? 1ul : 0ul; pl = ((s == 64) ? ph : (ph >> (s - 64))) | st; ph = 0; }
        else if (s > 0) { u64 st = ((pl << (64 - s)) != 0) ? 1ul : 0ul; pl = (pl >> s) | (ph << (64 - s)) | st; ph >>= s; }
    }
    bool sz = sp;
    u64 zh, zl;
    if (sp == sc) {
        zl = pl + cl;
        zh = ph + ch + ((zl < pl) ? 1ul : 0ul);
    } else {
        bool pge = (ph > ch) || (ph == ch && pl >= cl);
        if (pge) {
            zl = pl - cl;
            zh = ph - ch - ((pl < cl) ? 1ul : 0ul);
        } else {
            zl = cl - pl;
            zh = ch - ph - ((cl < pl) ? 1ul : 0ul);
            sz = sc;
        }
        if ((zh | zl) == 0) return 0;
    }
    // normalise so the leading bit is bit 126 (bit 62 of zh)
    u32 lz = zh ? sf_clz64(zh) : 64 + sf_clz64(zl);
    if (lz == 0) {
        zl = (zl >> 1) | (zh << 63) | (zl & 1ul);
        zh >>= 1;
        ez += 1;
    } else {
        u32 s = lz - 1;
        if (s >= 64) { zh = zl << (s - 64); zl = 0; }
        else if (s > 0) { zh = (zh << s) | (zl >> (64 - s)); zl <<= s; }
        ez -= (i32)s;
    }
    u64 z = zh | ((zl != 0) ? 1ul : 0ul);
    // value = z * 2^(ez+64); round_pack wants exp with value = z * 2^(exp-1084)
    return sf_round_pack(sz, ez + 64 + 1084, z);
}

// ---- comparisons (ordered: false when either operand is NaN) ----
SF_INLINE bool f64_eq(u64 a, u64 b) {
    if (f64_isnan(a) || f64_isnan(b)) return false;
    return a == b || ((a | b) << 1) == 0;
}
SF_INLINE bool f64_lt(u64 a, u64 b) {
    if (f64_isnan(a) || f64_isnan(b)) return false;
    bool sa = sf_sign(a), sb = sf_sign(b);
    if (sa != sb) return sa && (((a | b) << 1) != 0);
    return (a != b) && (sa != (a < b));
}
SF_INLINE bool f64_le(u64 a, u64 b) {
    if (f64_isnan(a) || f64_isnan(b)) return false;
    bool sa = sf_sign(a), sb = sf_sign(b);
    if (sa != sb) return sa || (((a | b) << 1) == 0);
    return (a == b) || (sa != (a < b));
}
SF_INLINE bool f64_unord(u64 a, u64 b) { return f64_isnan(a) || f64_isnan(b); }
SF_INLINE u64 f64_min(u64 a, u64 b) {
    if (f64_isnan(a)) return b;
    if (f64_isnan(b)) return a;
    return (f64_lt(a, b) || (sf_sign(a) && !sf_sign(b))) ? a : b;
}
SF_INLINE u64 f64_max(u64 a, u64 b) {
    if (f64_isnan(a)) return b;
    if (f64_isnan(b)) return a;
    return (f64_lt(b, a) || (!sf_sign(a) && sf_sign(b))) ? a : b;
}

// ---- conversions ----
SF_INLINE u64 f64_from_i64(i64 a) {
    if (a == 0) return 0;
    if ((u64)a == SF_SIGN) return 0xC3E0000000000000ul;
    bool s = a < 0;
    return sf_norm_round_pack(s, 0x43C, (u64)(s ? -a : a));
}
SF_INLINE u64 f64_from_u64(u64 a) {
    if (a == 0) return 0;
    if (a & SF_SIGN) return sf_round_pack(false, 0x43D, sf_shr_jam(a, 1));
    return sf_norm_round_pack(false, 0x43C, a);
}
SF_INLINE u64 f64_from_i32(i32 a) { return f64_from_i64((i64)a); }
SF_INLINE u64 f64_from_u32(u32 a) { return f64_from_u64((u64)a); }

SF_INLINE u64 f64_from_f32bits(u32 a) {
    bool s = (a >> 31) != 0;
    i32 e = (i32)((a >> 23) & 0xFF);
    u64 f = a & 0x7FFFFFu;
    if (e == 0xFF) return f ? SF_NAN : sf_pack(s, 0x7FF, 0);
    if (e == 0) {
        if (f == 0) return sf_pack(s, 0, 0);
        i32 sh = (i32)sf_clz32((u32)f) - 8;
        f <<= sh;
        e = 1 - sh;
        f &= 0x7FFFFFu;
    }
    return sf_pack(s, e + 0x380, f << 29);
}
SF_INLINE u32 f64_to_f32bits(u64 a) {
    bool s = sf_sign(a);
    i32 e = sf_exp(a);
    u64 f = sf_frac(a);
    u32 sb = s ? 0x80000000u : 0u;
    if (e == 0x7FF) return f ? 0x7FC00000u : (sb | 0x7F800000u);
    u32 sig = (u32)sf_shr_jam(f, 22);
    if (!(e | (i32)sig)) return sb;
    // round-pack to f32: sig has leading bit at 30, exp is biased exponent minus one
    i32 ex = e - 0x381;
    sig |= 0x40000000u;
    u32 rb = sig & 0x7F;
    if (ex < 0 || ex >= 0xFD) {
        if (ex < 0) {
            u32 d = (u32)(-ex);
            sig = (d < 31) ? ((sig >> d) | (((sig << (32 - d)) != 0) ? 1u : 0u)) : ((sig != 0) ? 1u : 0u);
            ex = 0;
            rb = sig & 0x7F;
        } else if (ex > 0xFD || sig + 0x40 >= 0x80000000u) {
            return sb | 0x7F800000u;
        }
    }
    sig = (sig + 0x40) >> 7;
    if (rb == 0x40) sig &= ~1u;
    if (sig == 0) ex = 0;
    return sb + ((u32)ex << 23) + sig;
}

// Rounding modes: 0 nearest-even, 1 toward zero, 2 toward -inf, 3 toward +inf.
// Returns the rounded magnitude; *over is set if it does not fit in 64 bits.
SF_INLINE u64 sf_round_mag(u64 a, i32 mode, bool SF_THREAD& over) {
    bool s = sf_sign(a);
    i32 e = sf_exp(a);
    u64 sig = sf_frac(a);
    over = false;
    if (e == 0 && sig == 0) return 0;
    bool up_dir = (mode == 3 && !s) || (mode == 2 && s);
    if (e < 0x3FF) {
        if (mode == 0) return (e == 0x3FE && sig != 0) ? 1ul : 0ul;
        return up_dir ? 1ul : 0ul;
    }
    sig |= SF_HID;
    i32 sh = e - 0x433;
    if (sh >= 0) {
        if (sh > 11) { over = true; return 0xFFFFFFFFFFFFFFFFul; }
        return sig << sh;
    }
    u32 k = (u32)(-sh);
    u64 q = sig >> k, r = sig & ((1ul << k) - 1), h = 1ul << (k - 1);
    if (mode == 0) { if (r > h || (r == h && (q & 1))) ++q; }
    else if (up_dir && r) ++q;
    return q;
}
SF_INLINE i64 f64_to_i64(u64 a, i32 mode) {
    if (f64_isnan(a)) return 0;
    bool over;
    u64 m = sf_round_mag(a, mode, over);
    if (sf_sign(a)) return (over || m > SF_SIGN) ? (i64)SF_SIGN : -(i64)m;
    return (over || m > 0x7FFFFFFFFFFFFFFFul) ? (i64)0x7FFFFFFFFFFFFFFFul : (i64)m;
}
SF_INLINE u64 f64_to_u64(u64 a, i32 mode) {
    if (f64_isnan(a)) return 0;
    bool over;
    u64 m = sf_round_mag(a, mode, over);
    if (sf_sign(a)) return 0;
    return over ? 0xFFFFFFFFFFFFFFFFul : m;
}
SF_INLINE i32 f64_to_i32(u64 a, i32 mode) {
    i64 v = f64_to_i64(a, mode);
    return (v > 2147483647l) ? 2147483647 : ((v < -2147483648l) ? (i32)0x80000000 : (i32)v);
}
SF_INLINE u32 f64_to_u32(u64 a, i32 mode) {
    u64 v = f64_to_u64(a, mode);
    return (v > 0xFFFFFFFFul) ? 0xFFFFFFFFu : (u32)v;
}
// round to an integral value, staying in f64 (rint/trunc/floor/ceil)
SF_INLINE u64 f64_round_int(u64 a, i32 mode) {
    i32 e = sf_exp(a);
    if (e >= 0x433) return f64_isnan(a) ? SF_NAN : a;
    bool over;
    u64 m = sf_round_mag(a, mode, over);
    u64 r = f64_from_u64(m);
    return sf_sign(a) ? (r | SF_SIGN) : r;
}

#endif

static inline float cm_rnd(float f, int m) { return m == 0 ? rint(f) : (m == 1 ? trunc(f) : (m == 2 ? floor(f) : ceil(f))); }
static inline int cm_f2s32(float f) { return isnan(f) ? 0 : (f >= 2147483648.0f ? 2147483647 : (f <= -2147483648.0f ? (int)0x80000000 : (int)f)); }
static inline uint cm_f2u32(float f) { return (isnan(f) || f <= 0.0f) ? 0u : (f >= 4294967296.0f ? 0xFFFFFFFFu : (uint)f); }
static inline long cm_f2s64(float f) { return f64_to_i64(f64_from_f32bits(as_type<uint>(f)), 1); }
static inline ulong cm_f2u64(float f) { return f64_to_u64(f64_from_f32bits(as_type<uint>(f)), 1); }
static inline float cm_s64f(long v) { return as_type<float>(f64_to_f32bits(f64_from_i64(v))); }
static inline float cm_u64f(ulong v) { return as_type<float>(f64_to_f32bits(f64_from_u64(v))); }
// .sat on f32: clamp to [0, 1], NaN becomes 0
static inline float cm_sat(float x) { return isnan(x) ? 0.0f : min(max(x, 0.0f), 1.0f); }
// directed rounding (m: 1 = rz, 2 = rm, 3 = rp) of a round-to-nearest result s with exact error e
// next float from x toward d (bit stepping, as Metal lacks the libm function)
static inline float cm_next(float x, float d) {
  if (isnan(x) || isnan(d) || x == d) return x;
  if (x == 0.0f) return as_type<float>(d > 0.0f ? 1u : 0x80000001u);
  uint b = as_type<uint>(x);
  b = ((x < d) == (x > 0.0f)) ? b + 1u : b - 1u;
  return as_type<float>(b);
}
static inline float cm_dir(float s, float e, int m) {
  if (e == 0.0f || isnan(s) || isinf(s)) return s;
  if (m == 2) return e < 0.0f ? cm_next(s, -INFINITY) : s;
  if (m == 3) return e > 0.0f ? cm_next(s, INFINITY) : s;
  return ((s > 0.0f && e < 0.0f) || (s < 0.0f && e > 0.0f)) ? cm_next(s, 0.0f) : s;
}
static inline float cm_add_r(float a, float b, int m) { float s = a + b; float bb = s - a; float e = (a - (s - bb)) + (b - bb); return cm_dir(s, e, m); }
static inline float cm_mul_r(float a, float b, int m) { float p = a * b; float e = fma(a, b, -p); return cm_dir(p, e, m); }
static inline uint cm_mask32(uint n) { return n >= 32u ? 0xFFFFFFFFu : ((1u << n) - 1u); }
static inline ulong cm_mask64(uint n) { return n >= 64u ? 0xFFFFFFFFFFFFFFFFul : ((1ul << n) - 1ul); }
// bfe (PTX semantics: pos/len taken mod 256, sign bit from the last extracted bit)
static inline uint cm_bfe32(uint a, uint p, uint l, bool s) {
  p &= 0xffu; l &= 0xffu; uint n = p > 31u ? 0u : min(l, 32u - p);
  uint v = n == 0u ? 0u : ((a >> p) & cm_mask32(n));
  if (s && l != 0u && ((a >> min(p + l - 1u, 31u)) & 1u)) v |= ~cm_mask32(n);
  return v;
}
static inline ulong cm_bfe64(ulong a, uint p, uint l, bool s) {
  p &= 0xffu; l &= 0xffu; uint n = p > 63u ? 0u : min(l, 64u - p);
  ulong v = n == 0u ? 0ul : ((a >> p) & cm_mask64(n));
  if (s && l != 0u && ((a >> min(p + l - 1u, 63u)) & 1ul)) v |= ~cm_mask64(n);
  return v;
}
// prmt.b32 default mode: byte i of d = byte (c >> 4i) & 7 of {b,a}, msb of selector replicates sign
static inline uint cm_prmt(uint a, uint b, uint c) {
  ulong x = ((ulong)b << 32) | (ulong)a; uint d = 0u;
  for (uint i = 0u; i < 4u; ++i) { uint sel = (c >> (4u * i)) & 0xfu; uint byte = (uint)(x >> (8u * (sel & 7u))) & 0xffu;
    if (sel & 8u) byte = (byte & 0x80u) ? 0xffu : 0u; d |= byte << (8u * i); }
  return d;
}
static inline int cm_dp4a(uint a, uint b, int c, bool sa, bool sb) {
#ifdef __METAL_VERSION__
  int4 x = sa ? int4(as_type<char4>(a)) : int4(as_type<uchar4>(a));
  int4 y = sb ? int4(as_type<char4>(b)) : int4(as_type<uchar4>(b));
  int4 p = x * y;
  return c + p.x + p.y + p.z + p.w;
#endif
  int acc = c;
  for (uint i = 0u; i < 4u; ++i) { uint ua = (a >> (8u * i)) & 0xffu, ub = (b >> (8u * i)) & 0xffu;
    int xa = sa ? (int)(char)(uchar)ua : (int)ua; int xb = sb ? (int)(char)(uchar)ub : (int)ub; acc += xa * xb; }
  return acc;
}
// SIMD-within-a-word byte ops (plain form: every byte selected, no secondary op)
static inline uint cm_vsub4(uint a, uint b) { uint d = 0u; for (uint i = 0u; i < 4u; ++i) d |= (((a >> (8u*i)) - (b >> (8u*i))) & 0xffu) << (8u*i); return d; }
static inline uint cm_vset4(uint a, uint b, int op, bool sg) { uint d = 0u;
  for (uint i = 0u; i < 4u; ++i) { int x = sg ? (int)(char)(uchar)(a >> (8u*i)) : (int)((a >> (8u*i)) & 0xffu); int y = sg ? (int)(char)(uchar)(b >> (8u*i)) : (int)((b >> (8u*i)) & 0xffu);
    bool r = op == 0 ? x == y : op == 1 ? x != y : op == 2 ? x < y : op == 3 ? x <= y : op == 4 ? x > y : x >= y; d |= (r ? 1u : 0u) << (8u*i); }
  return d; }
// PTX entry: _ZL13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj
kernel void cm_k0(device uchar* H [[buffer(0)]], constant uchar* P [[buffer(1)]], uint3 cm_tid [[thread_position_in_threadgroup]], uint3 cm_ctaid [[threadgroup_position_in_grid]], uint cm_slane [[thread_index_in_simdgroup]]) {
  uint3 cm_ntid = uint3(*(constant uint*)(P), *(constant uint*)(P + 4), *(constant uint*)(P + 8));
  uint3 cm_nctaid = uint3(*(constant uint*)(P + 12), *(constant uint*)(P + 16), *(constant uint*)(P + 20));
  CM_TG_DECL uint cm_sh[32]; threadgroup uchar* SHP = (threadgroup uchar*)cm_sh;
  uint v__s1_low = 0u;
  uint v__s2_high = 0u;
  float v_f0 = 0.0f;
  float v_f1 = 0.0f;
  float v_f10 = 0.0f;
  float v_f11 = 0.0f;
  float v_f12 = 0.0f;
  float v_f13 = 0.0f;
  float v_f14 = 0.0f;
  float v_f15 = 0.0f;
  float v_f16 = 0.0f;
  float v_f17 = 0.0f;
  float v_f18 = 0.0f;
  float v_f19 = 0.0f;
  float v_f2 = 0.0f;
  float v_f20 = 0.0f;
  float v_f21 = 0.0f;
  float v_f22 = 0.0f;
  float v_f23 = 0.0f;
  float v_f24 = 0.0f;
  float v_f3 = 0.0f;
  float v_f4 = 0.0f;
  float v_f5 = 0.0f;
  float v_f6 = 0.0f;
  float v_f7 = 0.0f;
  float v_f8 = 0.0f;
  float v_f9 = 0.0f;
  bool v_p0 = false;
  bool v_p1 = false;
  bool v_p10 = false;
  bool v_p2 = false;
  bool v_p3 = false;
  bool v_p4 = false;
  bool v_p5 = false;
  bool v_p6 = false;
  bool v_p7 = false;
  bool v_p8 = false;
  bool v_p9 = false;
  uint v_r0 = 0u;
  uint v_r1 = 0u;
  uint v_r10 = 0u;
  uint v_r11 = 0u;
  uint v_r12 = 0u;
  uint v_r13 = 0u;
  uint v_r14 = 0u;
  uint v_r15 = 0u;
  uint v_r16 = 0u;
  uint v_r17 = 0u;
  uint v_r18 = 0u;
  uint v_r19 = 0u;
  uint v_r2 = 0u;
  uint v_r20 = 0u;
  uint v_r21 = 0u;
  uint v_r22 = 0u;
  uint v_r23 = 0u;
  uint v_r24 = 0u;
  uint v_r25 = 0u;
  uint v_r26 = 0u;
  uint v_r27 = 0u;
  uint v_r28 = 0u;
  uint v_r29 = 0u;
  uint v_r3 = 0u;
  uint v_r30 = 0u;
  uint v_r31 = 0u;
  uint v_r32 = 0u;
  uint v_r33 = 0u;
  uint v_r34 = 0u;
  uint v_r35 = 0u;
  uint v_r36 = 0u;
  uint v_r37 = 0u;
  uint v_r38 = 0u;
  uint v_r39 = 0u;
  uint v_r4 = 0u;
  uint v_r40 = 0u;
  uint v_r41 = 0u;
  uint v_r42 = 0u;
  uint v_r43 = 0u;
  uint v_r44 = 0u;
  uint v_r45 = 0u;
  uint v_r46 = 0u;
  uint v_r47 = 0u;
  uint v_r48 = 0u;
  uint v_r49 = 0u;
  uint v_r5 = 0u;
  uint v_r50 = 0u;
  uint v_r51 = 0u;
  uint v_r52 = 0u;
  uint v_r53 = 0u;
  uint v_r54 = 0u;
  uint v_r55 = 0u;
  uint v_r56 = 0u;
  uint v_r57 = 0u;
  uint v_r58 = 0u;
  uint v_r59 = 0u;
  uint v_r6 = 0u;
  uint v_r60 = 0u;
  uint v_r61 = 0u;
  uint v_r62 = 0u;
  uint v_r63 = 0u;
  uint v_r64 = 0u;
  uint v_r65 = 0u;
  uint v_r66 = 0u;
  uint v_r67 = 0u;
  uint v_r68 = 0u;
  uint v_r69 = 0u;
  uint v_r7 = 0u;
  uint v_r70 = 0u;
  uint v_r71 = 0u;
  uint v_r72 = 0u;
  uint v_r73 = 0u;
  uint v_r74 = 0u;
  uint v_r75 = 0u;
  uint v_r76 = 0u;
  uint v_r77 = 0u;
  uint v_r78 = 0u;
  uint v_r79 = 0u;
  uint v_r8 = 0u;
  uint v_r80 = 0u;
  uint v_r81 = 0u;
  uint v_r82 = 0u;
  uint v_r83 = 0u;
  uint v_r84 = 0u;
  uint v_r85 = 0u;
  uint v_r86 = 0u;
  uint v_r9 = 0u;
  ulong v_rd0 = 0ul;
  ulong v_rd1 = 0ul;
  ulong v_rd10 = 0ul;
  ulong v_rd11 = 0ul;
  ulong v_rd12 = 0ul;
  ulong v_rd13 = 0ul;
  ulong v_rd14 = 0ul;
  ulong v_rd15 = 0ul;
  ulong v_rd16 = 0ul;
  ulong v_rd17 = 0ul;
  ulong v_rd18 = 0ul;
  ulong v_rd19 = 0ul;
  ulong v_rd2 = 0ul;
  ulong v_rd20 = 0ul;
  ulong v_rd21 = 0ul;
  ulong v_rd22 = 0ul;
  ulong v_rd23 = 0ul;
  ulong v_rd24 = 0ul;
  ulong v_rd25 = 0ul;
  ulong v_rd26 = 0ul;
  ulong v_rd27 = 0ul;
  ulong v_rd28 = 0ul;
  ulong v_rd29 = 0ul;
  ulong v_rd3 = 0ul;
  ulong v_rd30 = 0ul;
  ulong v_rd31 = 0ul;
  ulong v_rd32 = 0ul;
  ulong v_rd33 = 0ul;
  ulong v_rd34 = 0ul;
  ulong v_rd35 = 0ul;
  ulong v_rd36 = 0ul;
  ulong v_rd37 = 0ul;
  ulong v_rd38 = 0ul;
  ulong v_rd39 = 0ul;
  ulong v_rd4 = 0ul;
  ulong v_rd40 = 0ul;
  ulong v_rd41 = 0ul;
  ulong v_rd42 = 0ul;
  ulong v_rd43 = 0ul;
  ulong v_rd44 = 0ul;
  ulong v_rd45 = 0ul;
  ulong v_rd46 = 0ul;
  ulong v_rd47 = 0ul;
  ulong v_rd48 = 0ul;
  ulong v_rd49 = 0ul;
  ulong v_rd5 = 0ul;
  ulong v_rd50 = 0ul;
  ulong v_rd6 = 0ul;
  ulong v_rd7 = 0ul;
  ulong v_rd8 = 0ul;
  ulong v_rd9 = 0ul;
  uint v_rs0 = 0u;
  uint v_rs1 = 0u;
  uint v_rs2 = 0u;
  uint v_rs3 = 0u;
  uint v_rs4 = 0u;
  uint cm_cf = 0u; (void)cm_cf;
  (void)cm_tid; (void)cm_ctaid; (void)cm_ntid; (void)cm_nctaid; (void)H;
  uint cm_br = 0u;
  do { // B1
  do { // B2
  do { // B3
  do { // B4
  do { // B5
  do { // B6
  do { // B7
    v_r25 = (uint)((*(constant uint*)(P + 216))); 
    v_r22 = (uint)((*(constant uint*)(P + 192))); 
    v_rd20 = (ulong)((*(constant ulong*)(P + 48))); 
    v_rd22 = (ulong)((*(constant ulong*)(P + 136))); 
    v_rd4 = (ulong)(v_rd22);
    v_rd5 = (ulong)(v_rd20);
    v_r1 = (uint)((uint)cm_tid.y);
    v_r2 = (uint)((uint)cm_tid.x);
    v_r4 = (uint)((uint)cm_ctaid.x);
    v_r6 = (uint)((uint)cm_ctaid.y);
    v_r7 = (uint)((uint)cm_ctaid.z);
    v_rd23 = (ulong)((ulong)0x0ul);
    v_rd24 = (ulong)(v_rd23);
    v_p1 = ((long)v_rd5 == (long)v_rd24);
    v_r81 = (uint)((uint)0x0u);
    if (v_p1) { cm_br = 5u; break; }
    v_rd25 = (ulong)(((ulong)v_r6 * (ulong)(uint)0x4u));
    v_rd26 = (ulong)((long)((ulong)(long)v_rd5 + (ulong)(long)v_rd25));
    { ulong cm_a = v_rd26; uint cm_v; cm_v = (uint)(*(device uint*)(H + (uint)cm_a)); v_r84 = (uint)(cm_v); } 
    v_p2 = ((int)v_r84 > (int)0xffffffffu);
    if (v_p2) break;
    v_r36 = (uint)((v_r1 | v_r2));
    v_p3 = ((int)v_r36 != (int)0x0u);
    if (v_p3) { cm_br = 6u; break; }
    v_r37 = (uint)((int)((uint)(int)v_r6 * (uint)(int)v_r22 + (uint)(int)v_r4));
    v_r38 = (uint)((int)((uint)(int)v_r7 * (uint)(int)v_r25 + (uint)(int)v_r37));
    v_rd27 = (ulong)(((ulong)v_r38 * (ulong)(uint)0x4u));
    v_rd8 = (ulong)((long)((ulong)(long)v_rd4 + (ulong)(long)v_rd27));
    { ulong cm_a = v_rd8; uint cm_v = v_r81; *(device uint*)(H + (uint)cm_a) = (uint)cm_v; } 
    { cm_br = 6u; break; }
  } while (false); // B7
  if (cm_br != 0u) { if (cm_br == 6u) { cm_br = 0u; break; } break; }
    v_rd21 = (ulong)((ulong)0x94ul);
    v_rd3 = (ulong)(v_rd21);
    v_r28 = (uint)((*(constant uint*)(P + v_rd3 + 0))); 
    v_r29 = (uint)((*(constant uint*)(P + v_rd3 + 4))); 
    v_r30 = (uint)((*(constant uint*)(P + v_rd3 + 8))); 
    v_r31 = (uint)(mulhi(v_r6, v_r28));
    v_r32 = (uint)((int)((uint)(int)v_r31 + (uint)(int)v_r6));
    v_r33 = (uint)(((v_r29 >= 32u) ? (uint)0 : (uint)(v_r32 >> v_r29)));
    v_r34 = (uint)((int)((uint)(int)v_r33 * (uint)(int)v_r30));
    v_r82 = (uint)((int)((uint)(int)v_r6 - (uint)(int)v_r34));
  } while (false); // B6
  if (cm_br != 0u) { if (cm_br == 5u) { cm_br = 0u; break; } break; }
    v_p4 = ((int)v_r84 < (int)0x0u);
    if (v_p4) { cm_br = 1u; break; }
    { cm_br = 4u; break; }
  } while (false); // B5
  if (cm_br != 0u) { if (cm_br == 4u) { cm_br = 0u; break; } break; }
    v_rd19 = (ulong)((ulong)0xacul);
    v_rd2 = (ulong)(v_rd19);
    v_r41 = (uint)((*(constant uint*)(P + v_rd2 + 0))); 
    v_r42 = (uint)((*(constant uint*)(P + v_rd2 + 4))); 
    v_r43 = (uint)(mulhi(v_r6, v_r41));
    v_r44 = (uint)((int)((uint)(int)v_r43 + (uint)(int)v_r6));
    v_r84 = (uint)(((v_r42 >= 32u) ? (uint)0 : (uint)(v_r44 >> v_r42)));
    v_r82 = (uint)(v_r6);
  } while (false); // B4
  if (cm_br != 0u) { if (cm_br == 3u) { cm_br = 0u; break; } break; }
    v_r26 = (uint)((*(constant uint*)(P + 144))); 
    v_r27 = (uint)((uint)(v_r1 << 5u));
    v_r3 = (uint)((int)((uint)(int)v_r27 + (uint)(int)v_r2));
    v_r5 = (uint)((uint)(v_r26 >> 5u));
    v_r47 = (uint)((int)((int)v_r3 >> 31u));
    v_r48 = (uint)((uint)(v_r47 >> 30u));
    v_r49 = (uint)((int)((uint)(int)v_r3 + (uint)(int)v_r48));
    v_r85 = (uint)((int)((int)v_r49 >> 2u));
    v_p5 = ((int)v_r85 >= (int)v_r5);
    v_f23 = as_type<float>(0x0u);
    if (v_p5) break;
    v_r24 = (uint)((*(constant uint*)(P + 212))); 
    v_r23 = (uint)((*(constant uint*)(P + 208))); 
    v_r21 = (uint)((*(constant uint*)(P + 188))); 
    v_r20 = (uint)((*(constant uint*)(P + 184))); 
    v_r19 = (uint)((*(constant uint*)(P + 160))); 
    v_rd16 = (ulong)((*(constant ulong*)(P + 32))); 
    v_rd17 = (ulong)((ulong)0xc4ul);
    v_rd1 = (ulong)(v_rd17);
    v_rd18 = (ulong)((*(constant ulong*)(P + 40))); 
    v_rd6 = (ulong)(v_rd18);
    v_rd7 = (ulong)(v_rd16);
    v_r45 = (uint)((int)((uint)(int)v_r7 * (uint)(int)v_r24));
    v_rd28 = (ulong)(((ulong)v_r45 * (ulong)(uint)0x24u));
    v_rd29 = (ulong)((long)((ulong)(long)v_rd6 + (ulong)(long)v_rd28));
    v_r46 = (uint)((int)((uint)(int)v_r82 * (uint)(int)v_r21));
    v_rd30 = (ulong)(((ulong)v_r46 * (ulong)(uint)0x24u));
    v_rd9 = (ulong)((long)((ulong)(long)v_rd29 + (ulong)(long)v_rd30));
    v_r50 = (uint)((int)((uint)(int)v_r84 * (uint)(int)v_r20));
    v_r51 = (uint)((*(constant uint*)(P + v_rd1 + 0))); 
    v_r52 = (uint)(mulhi(v_r7, v_r51));
    v_r53 = (uint)((int)((uint)(int)v_r52 + (uint)(int)v_r7));
    v_r54 = (uint)((*(constant uint*)(P + v_rd1 + 4))); 
    v_r55 = (uint)(((v_r54 >= 32u) ? (uint)0 : (uint)(v_r53 >> v_r54)));
    v_r56 = (uint)((uint)(v_r85 << 2u));
    v_r57 = (uint)((int)((uint)(int)v_r3 - (uint)(int)v_r56));
    v_r58 = (uint)((uint)(v_r57 << 1u));
    v_r59 = (uint)((uint)(v_r57 << 2u));
    v_rd10 = (ulong)((long)((int)v_r59));
    v_rd11 = (ulong)((long)((int)v_r58));
    v_r60 = (uint)((v_r59 | (uint)0x2u));
    v_rd12 = (ulong)((long)((int)v_r60));
    v_r61 = (uint)((int)((uint)(int)v_r55 * (uint)(int)v_r23 + (uint)(int)v_r50));
    v_r16 = (uint)((int)((uint)(int)v_r4 * (uint)(int)v_r19 + (uint)(int)v_r61));
    v_f23 = as_type<float>(0x0u);
    v_rd36 = (ulong)((ulong)(v_rd11 << 2u));
    v_rd38 = (ulong)((ulong)(v_rd10 << 1u));
    v_rd40 = (ulong)((ulong)(v_rd12 << 1u));
  while (true) { // L8
    v_rd31 = (ulong)(((ulong)v_r85 * (ulong)(uint)0x24u));
    v_rd32 = (ulong)((long)((ulong)(long)v_rd9 + (ulong)(long)v_rd31));
    v_r71 = (uint)((int)((uint)(int)v_r16 + (uint)(int)v_r85));
    v_rd33 = (ulong)(((long)(int)v_r71 * (long)(int)0x22u));
    v_rd34 = (ulong)((long)((ulong)(long)v_rd7 + (ulong)(long)v_rd33));
    v_rd35 = (ulong)((long)((ulong)(long)v_rd34 + (ulong)(long)0x2ul));
    v_rd37 = (ulong)((long)((ulong)(long)v_rd32 + (ulong)(long)v_rd36));
    v_rd39 = (ulong)((long)((ulong)(long)v_rd35 + (ulong)(long)v_rd38));
    { ulong cm_a = v_rd39; ushort cm_v; cm_v = (ushort)((*(device uint*)((H + (uint)cm_a) - (cm_a & 3ul)) >> ((uint)(cm_a & 2ul) * 8u)) & 0xFFFFu); v_r72 = (uint)(cm_v); } 
    { ulong cm_a = (v_rd39 + 0x2ul); ushort cm_v; cm_v = (ushort)((*(device uint*)((H + (uint)cm_a) - (cm_a & 3ul)) >> ((uint)(cm_a & 2ul) * 8u)) & 0xFFFFu); v_r73 = (uint)(cm_v); } 
    v_r74 = (uint)((uint)(v_r73 << 16u));
    v_r64 = (uint)((v_r74 | v_r72));
    { ulong cm_a = (v_rd37 + 0x4ul); uint cm_v; cm_v = (uint)(*(device uint*)(H + (uint)cm_a)); v_r65 = (uint)(cm_v); } 
    v_rd41 = (ulong)((long)((ulong)(long)v_rd35 + (ulong)(long)v_rd40));
    { ulong cm_a = v_rd41; ushort cm_v; cm_v = (ushort)((*(device uint*)((H + (uint)cm_a) - (cm_a & 3ul)) >> ((uint)(cm_a & 2ul) * 8u)) & 0xFFFFu); v_r75 = (uint)(cm_v); } 
    { ulong cm_a = (v_rd41 + 0x2ul); ushort cm_v; cm_v = (ushort)((*(device uint*)((H + (uint)cm_a) - (cm_a & 3ul)) >> ((uint)(cm_a & 2ul) * 8u)) & 0xFFFFu); v_r76 = (uint)(cm_v); } 
    v_r77 = (uint)((uint)(v_r76 << 16u));
    v_r68 = (uint)((v_r77 | v_r75));
    { ulong cm_a = (v_rd37 + 0x8ul); uint cm_v; cm_v = (uint)(*(device uint*)(H + (uint)cm_a)); v_r69 = (uint)(cm_v); } 
    { ulong cm_a = v_rd34; ushort cm_v; cm_v = (ushort)((*(device uint*)((H + (uint)cm_a) - (cm_a & 3ul)) >> ((uint)(cm_a & 2ul) * 8u)) & 0xFFFFu); v_rs1 = (uint)(cm_v); } 
    v_f7 = cm_h2f((ushort)((ushort)v_rs1));
    { ulong cm_a = v_rd32; uint cm_v; cm_v = (uint)(*(device uint*)(H + (uint)cm_a)); v_r62 = (uint)(cm_v); } 
    v__s1_low = (uint)((((uint)v_r62 >> 0) & 0xffff)); v__s2_high = (uint)((((uint)v_r62 >> 16) & 0xffff)); 
    v_rs2 = (uint)((ushort)v__s1_low);
    v_f8 = cm_h2f((ushort)((ushort)v_rs2));
    v_r63 = (uint)(cm_dp4a(v_r64, v_r65, (int)v_r81, true, true));
    v_r67 = (uint)(cm_dp4a(v_r68, v_r69, (int)v_r63, true, true));
    v_f9 = (v_f7 * v_f8);
    v_f10 = (float)((int)v_r67);
    v_f23 = fma(v_f9, v_f10, v_f23);
    v_r85 = (uint)((int)((uint)(int)v_r85 + (uint)(int)0x10u));
    v_p6 = ((int)v_r85 < (int)v_r5);
    if (v_p6) continue;
  break; } // L8
  } while (false); // B3
  if (cm_br != 0u) { if (cm_br == 2u) { cm_br = 0u; break; } break; }
    v_p7 = ((int)v_r1 == (int)0x0u);
    v_rd43 = (ulong)((ulong)0x8000000000000000ul);
    if (v_p7) break;
    v_r78 = (uint)((int)((uint)(int)v_r1 + (uint)(int)0xffffffffu));
    v_rd42 = (ulong)(((ulong)v_r78 * (ulong)(uint)0x80u));
    v_rd44 = (ulong)((long)((ulong)(long)v_rd43 + (ulong)(long)v_rd42));
    v_rd45 = (ulong)(((ulong)v_r2 * (ulong)(uint)0x4u));
    v_rd14 = (ulong)((long)((ulong)(long)v_rd44 + (ulong)(long)v_rd45));
    { ulong cm_a = v_rd14; float cm_v = v_f23; *(threadgroup uint*)(SHP + (cm_a & 0xFFFFFFFFul)) = as_type<uint>(cm_v); } 
  } while (false); // B2
  if (cm_br != 0u) { if (cm_br == 1u) { cm_br = 0u; break; } break; }
    v_p8 = ((int)v_r1 != (int)0x0u);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if (v_p8) break;
    v_rd13 = (ulong)((ulong)(v_r2));
    v_rd46 = (ulong)((ulong)(v_rd13 << 2u));
    v_rd48 = (ulong)((long)((ulong)(long)v_rd43 + (ulong)(long)v_rd46));
    { ulong cm_a = v_rd48; float cm_v; cm_v = as_type<float>(*(threadgroup uint*)(SHP + (cm_a & 0xFFFFFFFFul))); v_f11 = cm_v; } 
    v_f12 = (v_f23 + v_f11);
    { uint cm_l = cm_slane & 31u; uint cm_b = ((uint)0x10u) & 31u; uint cm_c = (uint)0x1fu; uint cm_sg = (cm_c >> 8) & 31u; uint cm_mn = cm_l & cm_sg; uint cm_mx = cm_mn | ((cm_c & 31u) & ~cm_sg); int cm_j; bool cm_p; cm_j = (int)(cm_l ^ cm_b); cm_p = cm_j <= (int)cm_mx; if (!cm_p) cm_j = (int)cm_l; uint cm_sv = simd_shuffle((uint)((uint)as_type<uint>(v_f12)), (ushort)((cm_slane & ~31u) + (uint)cm_j)); v_f13 = as_type<float>((uint)(cm_sv)); }
    v_f14 = (v_f13 + v_f12);
    { uint cm_l = cm_slane & 31u; uint cm_b = ((uint)0x8u) & 31u; uint cm_c = (uint)0x1fu; uint cm_sg = (cm_c >> 8) & 31u; uint cm_mn = cm_l & cm_sg; uint cm_mx = cm_mn | ((cm_c & 31u) & ~cm_sg); int cm_j; bool cm_p; cm_j = (int)(cm_l ^ cm_b); cm_p = cm_j <= (int)cm_mx; if (!cm_p) cm_j = (int)cm_l; uint cm_sv = simd_shuffle((uint)((uint)as_type<uint>(v_f14)), (ushort)((cm_slane & ~31u) + (uint)cm_j)); v_f15 = as_type<float>((uint)(cm_sv)); }
    v_f16 = (v_f14 + v_f15);
    { uint cm_l = cm_slane & 31u; uint cm_b = ((uint)0x4u) & 31u; uint cm_c = (uint)0x1fu; uint cm_sg = (cm_c >> 8) & 31u; uint cm_mn = cm_l & cm_sg; uint cm_mx = cm_mn | ((cm_c & 31u) & ~cm_sg); int cm_j; bool cm_p; cm_j = (int)(cm_l ^ cm_b); cm_p = cm_j <= (int)cm_mx; if (!cm_p) cm_j = (int)cm_l; uint cm_sv = simd_shuffle((uint)((uint)as_type<uint>(v_f16)), (ushort)((cm_slane & ~31u) + (uint)cm_j)); v_f17 = as_type<float>((uint)(cm_sv)); }
    v_f18 = (v_f16 + v_f17);
    { uint cm_l = cm_slane & 31u; uint cm_b = ((uint)0x2u) & 31u; uint cm_c = (uint)0x1fu; uint cm_sg = (cm_c >> 8) & 31u; uint cm_mn = cm_l & cm_sg; uint cm_mx = cm_mn | ((cm_c & 31u) & ~cm_sg); int cm_j; bool cm_p; cm_j = (int)(cm_l ^ cm_b); cm_p = cm_j <= (int)cm_mx; if (!cm_p) cm_j = (int)cm_l; uint cm_sv = simd_shuffle((uint)((uint)as_type<uint>(v_f18)), (ushort)((cm_slane & ~31u) + (uint)cm_j)); v_f19 = as_type<float>((uint)(cm_sv)); }
    v_f20 = (v_f18 + v_f19);
    { uint cm_l = cm_slane & 31u; uint cm_b = ((uint)0x1u) & 31u; uint cm_c = (uint)0x1fu; uint cm_sg = (cm_c >> 8) & 31u; uint cm_mn = cm_l & cm_sg; uint cm_mx = cm_mn | ((cm_c & 31u) & ~cm_sg); int cm_j; bool cm_p; cm_j = (int)(cm_l ^ cm_b); cm_p = cm_j <= (int)cm_mx; if (!cm_p) cm_j = (int)cm_l; uint cm_sv = simd_shuffle((uint)((uint)as_type<uint>(v_f20)), (ushort)((cm_slane & ~31u) + (uint)cm_j)); v_f21 = as_type<float>((uint)(cm_sv)); }
    v_p9 = ((int)v_r2 != (int)0x0u);
    if (v_p9) break;
    v_f4 = (v_f20 + v_f21);
    v_r79 = (uint)((int)((uint)(int)v_r6 * (uint)(int)v_r22 + (uint)(int)v_r4));
    v_r80 = (uint)((int)((uint)(int)v_r7 * (uint)(int)v_r25 + (uint)(int)v_r79));
    v_rd49 = (ulong)(((ulong)v_r80 * (ulong)(uint)0x4u));
    v_rd15 = (ulong)((long)((ulong)(long)v_rd4 + (ulong)(long)v_rd49));
    { ulong cm_a = v_rd15; float cm_v = v_f4; *(device uint*)(H + (uint)cm_a) = as_type<uint>(cm_v); } 
  } while (false); // B1
    return;
}


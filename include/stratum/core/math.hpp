#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#if defined(__x86_64__) || defined(_M_X64) || defined(__SSE2__)
#include <immintrin.h>
#define STRATUM_HAS_X86_SIMD 1
#else
#define STRATUM_HAS_X86_SIMD 0
#endif

#if defined(__AVX2__)
#define STRATUM_HAS_AVX2 1
#else
#define STRATUM_HAS_AVX2 0
#endif

#if defined(__FMA__) || (defined(_MSC_VER) && defined(__AVX2__))
#define STRATUM_HAS_FMA 1
#else
#define STRATUM_HAS_FMA 0
#endif

namespace stratum {

inline constexpr float kPi = 3.14159265358979323846f;
inline constexpr float kTwoPi = 2.0f * kPi;
inline constexpr float kHalfPi = 0.5f * kPi;
inline constexpr float kDegToRad = kPi / 180.0f;
inline constexpr float kRadToDeg = 180.0f / kPi;

[[nodiscard]] constexpr float radians(float deg) noexcept {
    return deg * kDegToRad;
}

[[nodiscard]] constexpr float degrees(float rad) noexcept {
    return rad * kRadToDeg;
}

struct Float2 {
    float x = 0.0f;
    float y = 0.0f;
    constexpr bool operator==(const Float2&) const = default;
};
static_assert(sizeof(Float2) == 8);

struct Float3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    constexpr bool operator==(const Float3&) const = default;
};
static_assert(sizeof(Float3) == 12);

struct Float4 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 0.0f;
    constexpr bool operator==(const Float4&) const = default;
};
static_assert(sizeof(Float4) == 16);

struct alignas(16) Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float _w = 0.0f;

    constexpr Vec3() noexcept = default;
    constexpr explicit Vec3(float s) noexcept : x(s), y(s), z(s), _w(0.0f) {}
    constexpr Vec3(float x_, float y_, float z_) noexcept : x(x_), y(y_), z(z_), _w(0.0f) {}
    constexpr Vec3(Float3 f) noexcept : x(f.x), y(f.y), z(f.z), _w(0.0f) {}

    [[nodiscard]] static constexpr Vec3 zero() noexcept { return Vec3(0.0f, 0.0f, 0.0f); }
    [[nodiscard]] static constexpr Vec3 one() noexcept { return Vec3(1.0f, 1.0f, 1.0f); }
    [[nodiscard]] static constexpr Vec3 unit_x() noexcept { return Vec3(1.0f, 0.0f, 0.0f); }
    [[nodiscard]] static constexpr Vec3 unit_y() noexcept { return Vec3(0.0f, 1.0f, 0.0f); }
    [[nodiscard]] static constexpr Vec3 unit_z() noexcept { return Vec3(0.0f, 0.0f, 1.0f); }

    [[nodiscard]] constexpr Float3 to_float3() const noexcept { return Float3{x, y, z}; }
    [[nodiscard]] constexpr explicit operator Float3() const noexcept { return Float3{x, y, z}; }

    [[nodiscard]] constexpr float& operator[](int i) noexcept {
        return i == 0 ? x : (i == 1 ? y : z);
    }
    [[nodiscard]] constexpr float operator[](int i) const noexcept {
        return i == 0 ? x : (i == 1 ? y : z);
    }

    [[nodiscard]] constexpr Vec3 operator-() const noexcept {
        return Vec3(-x, -y, -z);
    }

    constexpr Vec3& operator+=(Vec3 rhs) noexcept {
        if consteval {
            x += rhs.x; y += rhs.y; z += rhs.z;
        } else {
#if STRATUM_HAS_X86_SIMD
            __m128 a = _mm_load_ps(&x);
            __m128 b = _mm_load_ps(&rhs.x);
            _mm_store_ps(&x, _mm_add_ps(a, b));
            _w = 0.0f;
#else
            x += rhs.x; y += rhs.y; z += rhs.z;
#endif
        }
        return *this;
    }

    constexpr Vec3& operator-=(Vec3 rhs) noexcept {
        if consteval {
            x -= rhs.x; y -= rhs.y; z -= rhs.z;
        } else {
#if STRATUM_HAS_X86_SIMD
            __m128 a = _mm_load_ps(&x);
            __m128 b = _mm_load_ps(&rhs.x);
            _mm_store_ps(&x, _mm_sub_ps(a, b));
            _w = 0.0f;
#else
            x -= rhs.x; y -= rhs.y; z -= rhs.z;
#endif
        }
        return *this;
    }

    constexpr Vec3& operator*=(Vec3 rhs) noexcept {
        if consteval {
            x *= rhs.x; y *= rhs.y; z *= rhs.z;
        } else {
#if STRATUM_HAS_X86_SIMD
            __m128 a = _mm_load_ps(&x);
            __m128 b = _mm_load_ps(&rhs.x);
            _mm_store_ps(&x, _mm_mul_ps(a, b));
            _w = 0.0f;
#else
            x *= rhs.x; y *= rhs.y; z *= rhs.z;
#endif
        }
        return *this;
    }

    constexpr Vec3& operator/=(Vec3 rhs) noexcept {
        if consteval {
            x /= rhs.x; y /= rhs.y; z /= rhs.z;
        } else {
#if STRATUM_HAS_X86_SIMD
            __m128 a = _mm_load_ps(&x);
            __m128 b = _mm_set_ps(1.0f, rhs.z, rhs.y, rhs.x);
            _mm_store_ps(&x, _mm_div_ps(a, b));
            _w = 0.0f;
#else
            x /= rhs.x; y /= rhs.y; z /= rhs.z;
#endif
        }
        return *this;
    }

    constexpr Vec3& operator*=(float s) noexcept {
        if consteval {
            x *= s; y *= s; z *= s;
        } else {
#if STRATUM_HAS_X86_SIMD
            __m128 a = _mm_load_ps(&x);
            __m128 b = _mm_set1_ps(s);
            _mm_store_ps(&x, _mm_mul_ps(a, b));
            _w = 0.0f;
#else
            x *= s; y *= s; z *= s;
#endif
        }
        return *this;
    }

    constexpr Vec3& operator/=(float s) noexcept {
        return (*this) *= (1.0f / s);
    }

    [[nodiscard]] constexpr bool operator==(Vec3 rhs) const noexcept {
        return x == rhs.x && y == rhs.y && z == rhs.z;
    }

    [[nodiscard]] constexpr float dot(Vec3 rhs) const noexcept;
    [[nodiscard]] constexpr Vec3 cross(Vec3 rhs) const noexcept;
    [[nodiscard]] constexpr float length_sq() const noexcept;
    [[nodiscard]] inline float length() const noexcept;
    [[nodiscard]] inline Vec3 normalized() const noexcept;
};
static_assert(sizeof(Vec3) == 16);
static_assert(alignof(Vec3) == 16);

[[nodiscard]] constexpr Vec3 operator+(Vec3 a, Vec3 b) noexcept {
    a += b;
    return a;
}
[[nodiscard]] constexpr Vec3 operator-(Vec3 a, Vec3 b) noexcept {
    a -= b;
    return a;
}
[[nodiscard]] constexpr Vec3 operator*(Vec3 a, Vec3 b) noexcept {
    a *= b;
    return a;
}
[[nodiscard]] constexpr Vec3 operator/(Vec3 a, Vec3 b) noexcept {
    a /= b;
    return a;
}
[[nodiscard]] constexpr Vec3 operator*(Vec3 a, float s) noexcept {
    a *= s;
    return a;
}
[[nodiscard]] constexpr Vec3 operator*(float s, Vec3 a) noexcept {
    a *= s;
    return a;
}
[[nodiscard]] constexpr Vec3 operator/(Vec3 a, float s) noexcept {
    a /= s;
    return a;
}

[[nodiscard]] constexpr float dot(Vec3 a, Vec3 b) noexcept {
    if consteval {
        return a.x * b.x + a.y * b.y + a.z * b.z;
    } else {
#if STRATUM_HAS_X86_SIMD
        __m128 va = _mm_load_ps(&a.x);
        __m128 vb = _mm_load_ps(&b.x);
        __m128 prod = _mm_mul_ps(va, vb);
        // Sum lanes 0, 1, 2
        __m128 shuf1 = _mm_shuffle_ps(prod, prod, _MM_SHUFFLE(3, 3, 2, 1));
        __m128 shuf2 = _mm_shuffle_ps(prod, prod, _MM_SHUFFLE(3, 3, 3, 2));
        __m128 sum = _mm_add_ss(prod, shuf1);
        sum = _mm_add_ss(sum, shuf2);
        return _mm_cvtss_f32(sum);
#else
        return a.x * b.x + a.y * b.y + a.z * b.z;
#endif
    }
}

[[nodiscard]] constexpr Vec3 cross(Vec3 a, Vec3 b) noexcept {
    if consteval {
        return Vec3(
            a.y * b.z - a.z * b.y,
            a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x
        );
    } else {
#if STRATUM_HAS_X86_SIMD
        __m128 va = _mm_load_ps(&a.x);
        __m128 vb = _mm_load_ps(&b.x);
        __m128 a_yzx = _mm_shuffle_ps(va, va, _MM_SHUFFLE(3, 0, 2, 1));
        __m128 b_yzx = _mm_shuffle_ps(vb, vb, _MM_SHUFFLE(3, 0, 2, 1));
        __m128 c = _mm_sub_ps(_mm_mul_ps(va, b_yzx), _mm_mul_ps(a_yzx, vb));
        __m128 res = _mm_shuffle_ps(c, c, _MM_SHUFFLE(3, 0, 2, 1));
        Vec3 out;
        _mm_store_ps(&out.x, res);
        out._w = 0.0f;
        return out;
#else
        return Vec3(
            a.y * b.z - a.z * b.y,
            a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x
        );
#endif
    }
}

[[nodiscard]] constexpr float length_sq(Vec3 v) noexcept {
    return dot(v, v);
}

[[nodiscard]] inline float length(Vec3 v) noexcept {
    return std::sqrt(length_sq(v));
}

[[nodiscard]] inline Vec3 normalize(Vec3 v) noexcept {
    const float len_sq = length_sq(v);
    if (len_sq <= 1e-24f) {
        return Vec3::zero();
    }
    return v * (1.0f / std::sqrt(len_sq));
}

[[nodiscard]] constexpr Vec3 min(Vec3 a, Vec3 b) noexcept {
    if consteval {
        return Vec3(std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z));
    } else {
#if STRATUM_HAS_X86_SIMD
        Vec3 out;
        _mm_store_ps(&out.x, _mm_min_ps(_mm_load_ps(&a.x), _mm_load_ps(&b.x)));
        out._w = 0.0f;
        return out;
#else
        return Vec3(std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z));
#endif
    }
}

[[nodiscard]] constexpr Vec3 max(Vec3 a, Vec3 b) noexcept {
    if consteval {
        return Vec3(std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z));
    } else {
#if STRATUM_HAS_X86_SIMD
        Vec3 out;
        _mm_store_ps(&out.x, _mm_max_ps(_mm_load_ps(&a.x), _mm_load_ps(&b.x)));
        out._w = 0.0f;
        return out;
#else
        return Vec3(std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z));
#endif
    }
}

[[nodiscard]] constexpr Vec3 abs(Vec3 v) noexcept {
    if consteval {
        return Vec3(v.x < 0.0f ? -v.x : v.x, v.y < 0.0f ? -v.y : v.y, v.z < 0.0f ? -v.z : v.z);
    } else {
#if STRATUM_HAS_X86_SIMD
        const __m128 mask = _mm_castsi128_ps(_mm_set1_epi32(0x7fffffff));
        Vec3 out;
        _mm_store_ps(&out.x, _mm_and_ps(_mm_load_ps(&v.x), mask));
        out._w = 0.0f;
        return out;
#else
        return Vec3(std::abs(v.x), std::abs(v.y), std::abs(v.z));
#endif
    }
}

[[nodiscard]] constexpr Vec3 clamp(Vec3 v, Vec3 lo, Vec3 hi) noexcept {
    return min(max(v, lo), hi);
}

[[nodiscard]] constexpr Vec3 lerp(Vec3 a, Vec3 b, float t) noexcept {
    return a + (b - a) * t;
}

[[nodiscard]] constexpr Vec3 fma(Vec3 a, Vec3 b, Vec3 c) noexcept {
    if consteval {
        return Vec3(a.x * b.x + c.x, a.y * b.y + c.y, a.z * b.z + c.z);
    } else {
#if STRATUM_HAS_FMA
        Vec3 out;
        _mm_store_ps(&out.x, _mm_fmadd_ps(_mm_load_ps(&a.x), _mm_load_ps(&b.x), _mm_load_ps(&c.x)));
        out._w = 0.0f;
        return out;
#else
        return a * b + c;
#endif
    }
}

[[nodiscard]] constexpr Vec3 fma(Vec3 a, float s, Vec3 c) noexcept {
    return fma(a, Vec3(s), c);
}

constexpr float Vec3::dot(Vec3 rhs) const noexcept { return stratum::dot(*this, rhs); }
constexpr Vec3 Vec3::cross(Vec3 rhs) const noexcept { return stratum::cross(*this, rhs); }
constexpr float Vec3::length_sq() const noexcept { return stratum::length_sq(*this); }
inline float Vec3::length() const noexcept { return stratum::length(*this); }
inline Vec3 Vec3::normalized() const noexcept { return stratum::normalize(*this); }

struct alignas(16) Vec4 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 0.0f;

    constexpr Vec4() noexcept = default;
    constexpr explicit Vec4(float s) noexcept : x(s), y(s), z(s), w(s) {}
    constexpr Vec4(float x_, float y_, float z_, float w_) noexcept : x(x_), y(y_), z(z_), w(w_) {}
    constexpr Vec4(Vec3 v, float w_) noexcept : x(v.x), y(v.y), z(v.z), w(w_) {}
    constexpr Vec4(Float4 f) noexcept : x(f.x), y(f.y), z(f.z), w(f.w) {}

    [[nodiscard]] static constexpr Vec4 splat(float s) noexcept { return Vec4(s, s, s, s); }
    [[nodiscard]] static constexpr Vec4 zero() noexcept { return Vec4(0.0f, 0.0f, 0.0f, 0.0f); }

    [[nodiscard]] constexpr Vec3 xyz() const noexcept { return Vec3(x, y, z); }
    [[nodiscard]] constexpr Float4 to_float4() const noexcept { return Float4{x, y, z, w}; }
    [[nodiscard]] constexpr explicit operator Float4() const noexcept { return Float4{x, y, z, w}; }

    [[nodiscard]] constexpr float& operator[](int i) noexcept {
        return i == 0 ? x : (i == 1 ? y : (i == 2 ? z : w));
    }
    [[nodiscard]] constexpr float operator[](int i) const noexcept {
        return i == 0 ? x : (i == 1 ? y : (i == 2 ? z : w));
    }

    [[nodiscard]] constexpr Vec4 operator-() const noexcept { return Vec4(-x, -y, -z, -w); }

    constexpr Vec4& operator+=(Vec4 rhs) noexcept {
        if consteval {
            x += rhs.x; y += rhs.y; z += rhs.z; w += rhs.w;
        } else {
#if STRATUM_HAS_X86_SIMD
            _mm_store_ps(&x, _mm_add_ps(_mm_load_ps(&x), _mm_load_ps(&rhs.x)));
#else
            x += rhs.x; y += rhs.y; z += rhs.z; w += rhs.w;
#endif
        }
        return *this;
    }

    constexpr Vec4& operator-=(Vec4 rhs) noexcept {
        if consteval {
            x -= rhs.x; y -= rhs.y; z -= rhs.z; w -= rhs.w;
        } else {
#if STRATUM_HAS_X86_SIMD
            _mm_store_ps(&x, _mm_sub_ps(_mm_load_ps(&x), _mm_load_ps(&rhs.x)));
#else
            x -= rhs.x; y -= rhs.y; z -= rhs.z; w -= rhs.w;
#endif
        }
        return *this;
    }

    constexpr Vec4& operator*=(Vec4 rhs) noexcept {
        if consteval {
            x *= rhs.x; y *= rhs.y; z *= rhs.z; w *= rhs.w;
        } else {
#if STRATUM_HAS_X86_SIMD
            _mm_store_ps(&x, _mm_mul_ps(_mm_load_ps(&x), _mm_load_ps(&rhs.x)));
#else
            x *= rhs.x; y *= rhs.y; z *= rhs.z; w *= rhs.w;
#endif
        }
        return *this;
    }

    constexpr Vec4& operator*=(float s) noexcept {
        if consteval {
            x *= s; y *= s; z *= s; w *= s;
        } else {
#if STRATUM_HAS_X86_SIMD
            _mm_store_ps(&x, _mm_mul_ps(_mm_load_ps(&x), _mm_set1_ps(s)));
#else
            x *= s; y *= s; z *= s; w *= s;
#endif
        }
        return *this;
    }

    constexpr Vec4& operator/=(float s) noexcept {
        return (*this) *= (1.0f / s);
    }

    [[nodiscard]] constexpr bool operator==(Vec4 rhs) const noexcept {
        return x == rhs.x && y == rhs.y && z == rhs.z && w == rhs.w;
    }
};
static_assert(sizeof(Vec4) == 16);
static_assert(alignof(Vec4) == 16);

[[nodiscard]] constexpr Vec4 operator+(Vec4 a, Vec4 b) noexcept { a += b; return a; }
[[nodiscard]] constexpr Vec4 operator-(Vec4 a, Vec4 b) noexcept { a -= b; return a; }
[[nodiscard]] constexpr Vec4 operator*(Vec4 a, Vec4 b) noexcept { a *= b; return a; }
[[nodiscard]] constexpr Vec4 operator*(Vec4 a, float s) noexcept { a *= s; return a; }
[[nodiscard]] constexpr Vec4 operator*(float s, Vec4 a) noexcept { a *= s; return a; }
[[nodiscard]] constexpr Vec4 operator/(Vec4 a, float s) noexcept { a /= s; return a; }

[[nodiscard]] constexpr float dot(Vec4 a, Vec4 b) noexcept {
    if consteval {
        return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    } else {
#if STRATUM_HAS_X86_SIMD
        __m128 prod = _mm_mul_ps(_mm_load_ps(&a.x), _mm_load_ps(&b.x));
        __m128 shuf = _mm_movehdup_ps(prod);
        __m128 sums = _mm_add_ps(prod, shuf);
        shuf = _mm_movehl_ps(shuf, sums);
        sums = _mm_add_ss(sums, shuf);
        return _mm_cvtss_f32(sums);
#else
        return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
#endif
    }
}

[[nodiscard]] constexpr Vec4 lerp(Vec4 a, Vec4 b, float t) noexcept {
    return a + (b - a) * t;
}

[[nodiscard]] constexpr Vec4 min(Vec4 a, Vec4 b) noexcept {
    if consteval {
        return Vec4(std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z), std::min(a.w, b.w));
    } else {
#if STRATUM_HAS_X86_SIMD
        Vec4 out;
        _mm_store_ps(&out.x, _mm_min_ps(_mm_load_ps(&a.x), _mm_load_ps(&b.x)));
        return out;
#else
        return Vec4(std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z), std::min(a.w, b.w));
#endif
    }
}

[[nodiscard]] constexpr Vec4 max(Vec4 a, Vec4 b) noexcept {
    if consteval {
        return Vec4(std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z), std::max(a.w, b.w));
    } else {
#if STRATUM_HAS_X86_SIMD
        Vec4 out;
        _mm_store_ps(&out.x, _mm_max_ps(_mm_load_ps(&a.x), _mm_load_ps(&b.x)));
        return out;
#else
        return Vec4(std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z), std::max(a.w, b.w));
#endif
    }
}

[[nodiscard]] constexpr Vec4 fma(Vec4 a, Vec4 b, Vec4 c) noexcept {
    if consteval {
        return Vec4(a.x * b.x + c.x, a.y * b.y + c.y, a.z * b.z + c.z, a.w * b.w + c.w);
    } else {
#if STRATUM_HAS_FMA
        Vec4 out;
        _mm_store_ps(&out.x, _mm_fmadd_ps(_mm_load_ps(&a.x), _mm_load_ps(&b.x), _mm_load_ps(&c.x)));
        return out;
#else
        return a * b + c;
#endif
    }
}

struct Mat4;

struct alignas(16) Quat {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 1.0f;

    constexpr Quat() noexcept = default;
    constexpr Quat(float x_, float y_, float z_, float w_) noexcept : x(x_), y(y_), z(z_), w(w_) {}

    [[nodiscard]] static constexpr Quat identity() noexcept {
        return Quat(0.0f, 0.0f, 0.0f, 1.0f);
    }

    [[nodiscard]] static inline Quat from_axis_angle(Vec3 axis, float angle_rad) noexcept {
        const Vec3 n = stratum::normalize(axis);
        const float half = angle_rad * 0.5f;
        const float s = std::sin(half);
        const float c = std::cos(half);
        return Quat(n.x * s, n.y * s, n.z * s, c);
    }

    [[nodiscard]] static inline Quat from_euler_xyz(float rx_rad, float ry_rad, float rz_rad) noexcept {
        const float cx = std::cos(rx_rad * 0.5f);
        const float sx = std::sin(rx_rad * 0.5f);
        const float cy = std::cos(ry_rad * 0.5f);
        const float sy = std::sin(ry_rad * 0.5f);
        const float cz = std::cos(rz_rad * 0.5f);
        const float sz = std::sin(rz_rad * 0.5f);

        // q_z * q_y * q_x
        return Quat(
            sx * cy * cz - cx * sy * sz,
            cx * sy * cz + sx * cy * sz,
            cx * cy * sz - sx * sy * cz,
            cx * cy * cz + sx * sy * sz
        );
    }

    [[nodiscard]] static inline Quat from_euler_xyz(Vec3 euler_rad) noexcept {
        return from_euler_xyz(euler_rad.x, euler_rad.y, euler_rad.z);
    }

    inline Quat& normalize() noexcept {
        const float len_sq = x * x + y * y + z * z + w * w;
        if (len_sq <= 1e-24f) {
            *this = identity();
            return *this;
        }
        const float inv = 1.0f / std::sqrt(len_sq);
        x *= inv;
        y *= inv;
        z *= inv;
        w *= inv;
        return *this;
    }

    [[nodiscard]] inline Quat normalized() const noexcept {
        Quat q = *this;
        q.normalize();
        return q;
    }

    [[nodiscard]] constexpr Quat conjugate() const noexcept {
        return Quat(-x, -y, -z, w);
    }

    [[nodiscard]] constexpr Quat operator*(Quat r) const noexcept {
        return Quat(
            w * r.x + x * r.w + y * r.z - z * r.y,
            w * r.y - x * r.z + y * r.w + z * r.x,
            w * r.z + x * r.y - y * r.x + z * r.w,
            w * r.w - x * r.x - y * r.y - z * r.z
        );
    }

    [[nodiscard]] inline Vec3 rotate(Vec3 v) const noexcept {
        const Vec3 qv(x, y, z);
        const Vec3 t = 2.0f * cross(qv, v);
        return v + w * t + cross(qv, t);
    }

    [[nodiscard]] static inline Quat slerp(Quat a, Quat b, float t) noexcept {
        float cos_theta = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        if (cos_theta < 0.0f) {
            b = Quat(-b.x, -b.y, -b.z, -b.w);
            cos_theta = -cos_theta;
        }
        if (cos_theta > 0.9995f) {
            return Quat(
                a.x + (b.x - a.x) * t,
                a.y + (b.y - a.y) * t,
                a.z + (b.z - a.z) * t,
                a.w + (b.w - a.w) * t
            ).normalized();
        }
        cos_theta = std::clamp(cos_theta, -1.0f, 1.0f);
        const float theta = std::acos(cos_theta);
        const float sin_theta = std::sin(theta);
        const float wa = std::sin((1.0f - t) * theta) / sin_theta;
        const float wb = std::sin(t * theta) / sin_theta;
        return Quat(
            wa * a.x + wb * b.x,
            wa * a.y + wb * b.y,
            wa * a.z + wb * b.z,
            wa * a.w + wb * b.w
        );
    }

    [[nodiscard]] inline Mat4 to_mat4() const noexcept;

    [[nodiscard]] constexpr bool operator==(const Quat&) const = default;
};
static_assert(sizeof(Quat) == 16);
static_assert(alignof(Quat) == 16);

[[nodiscard]] inline Quat normalize(Quat q) noexcept {
    return q.normalized();
}

struct alignas(16) Mat4 {
    Vec4 cols[4]{};

    constexpr Mat4() noexcept = default;
    constexpr Mat4(Vec4 c0, Vec4 c1, Vec4 c2, Vec4 c3) noexcept : cols{c0, c1, c2, c3} {}

    [[nodiscard]] static constexpr Mat4 zero() noexcept {
        return Mat4(Vec4::zero(), Vec4::zero(), Vec4::zero(), Vec4::zero());
    }

    [[nodiscard]] static constexpr Mat4 identity() noexcept {
        return Mat4(
            Vec4(1.0f, 0.0f, 0.0f, 0.0f),
            Vec4(0.0f, 1.0f, 0.0f, 0.0f),
            Vec4(0.0f, 0.0f, 1.0f, 0.0f),
            Vec4(0.0f, 0.0f, 0.0f, 1.0f)
        );
    }

    [[nodiscard]] constexpr Vec4& operator[](int col) noexcept { return cols[col]; }
    [[nodiscard]] constexpr const Vec4& operator[](int col) const noexcept { return cols[col]; }
    [[nodiscard]] constexpr float& operator()(int row, int col) noexcept { return cols[col][row]; }
    [[nodiscard]] constexpr float operator()(int row, int col) const noexcept { return cols[col][row]; }

    [[nodiscard]] static constexpr Mat4 mul(const Mat4& a, const Mat4& b) noexcept {
        if consteval {
            Mat4 out;
            for (int c = 0; c < 4; ++c) {
                const Vec4 bc = b.cols[c];
                out.cols[c] = a.cols[0] * bc.x + a.cols[1] * bc.y + a.cols[2] * bc.z + a.cols[3] * bc.w;
            }
            return out;
        } else {
#if STRATUM_HAS_X86_SIMD
            const __m128 a0 = _mm_load_ps(&a.cols[0].x);
            const __m128 a1 = _mm_load_ps(&a.cols[1].x);
            const __m128 a2 = _mm_load_ps(&a.cols[2].x);
            const __m128 a3 = _mm_load_ps(&a.cols[3].x);

            Mat4 out;
            for (int c = 0; c < 4; ++c) {
                const __m128 bc = _mm_load_ps(&b.cols[c].x);
                const __m128 bx = _mm_shuffle_ps(bc, bc, _MM_SHUFFLE(0, 0, 0, 0));
                const __m128 by = _mm_shuffle_ps(bc, bc, _MM_SHUFFLE(1, 1, 1, 1));
                const __m128 bz = _mm_shuffle_ps(bc, bc, _MM_SHUFFLE(2, 2, 2, 2));
                const __m128 bw = _mm_shuffle_ps(bc, bc, _MM_SHUFFLE(3, 3, 3, 3));
#if STRATUM_HAS_FMA
                __m128 res = _mm_mul_ps(a0, bx);
                res = _mm_fmadd_ps(a1, by, res);
                res = _mm_fmadd_ps(a2, bz, res);
                res = _mm_fmadd_ps(a3, bw, res);
#else
                __m128 res = _mm_add_ps(
                    _mm_add_ps(_mm_mul_ps(a0, bx), _mm_mul_ps(a1, by)),
                    _mm_add_ps(_mm_mul_ps(a2, bz), _mm_mul_ps(a3, bw))
                );
#endif
                _mm_store_ps(&out.cols[c].x, res);
            }
            return out;
#else
            Mat4 out;
            for (int c = 0; c < 4; ++c) {
                const Vec4 bc = b.cols[c];
                out.cols[c] = a.cols[0] * bc.x + a.cols[1] * bc.y + a.cols[2] * bc.z + a.cols[3] * bc.w;
            }
            return out;
#endif
        }
    }

    [[nodiscard]] constexpr Mat4 operator*(const Mat4& rhs) const noexcept {
        return mul(*this, rhs);
    }

    [[nodiscard]] constexpr Vec4 operator*(Vec4 v) const noexcept {
        if consteval {
            return cols[0] * v.x + cols[1] * v.y + cols[2] * v.z + cols[3] * v.w;
        } else {
#if STRATUM_HAS_X86_SIMD
            const __m128 vv = _mm_load_ps(&v.x);
            const __m128 vx = _mm_shuffle_ps(vv, vv, _MM_SHUFFLE(0, 0, 0, 0));
            const __m128 vy = _mm_shuffle_ps(vv, vv, _MM_SHUFFLE(1, 1, 1, 1));
            const __m128 vz = _mm_shuffle_ps(vv, vv, _MM_SHUFFLE(2, 2, 2, 2));
            const __m128 vw = _mm_shuffle_ps(vv, vv, _MM_SHUFFLE(3, 3, 3, 3));
#if STRATUM_HAS_FMA
            __m128 res = _mm_mul_ps(_mm_load_ps(&cols[0].x), vx);
            res = _mm_fmadd_ps(_mm_load_ps(&cols[1].x), vy, res);
            res = _mm_fmadd_ps(_mm_load_ps(&cols[2].x), vz, res);
            res = _mm_fmadd_ps(_mm_load_ps(&cols[3].x), vw, res);
#else
            __m128 res = _mm_add_ps(
                _mm_add_ps(_mm_mul_ps(_mm_load_ps(&cols[0].x), vx), _mm_mul_ps(_mm_load_ps(&cols[1].x), vy)),
                _mm_add_ps(_mm_mul_ps(_mm_load_ps(&cols[2].x), vz), _mm_mul_ps(_mm_load_ps(&cols[3].x), vw))
            );
#endif
            Vec4 out;
            _mm_store_ps(&out.x, res);
            return out;
#else
            return cols[0] * v.x + cols[1] * v.y + cols[2] * v.z + cols[3] * v.w;
#endif
        }
    }

    [[nodiscard]] constexpr Vec3 transform_point(Vec3 p) const noexcept {
        const Vec4 r = (*this) * Vec4(p, 1.0f);
        return r.xyz();
    }

    [[nodiscard]] constexpr Vec3 transform_vector(Vec3 v) const noexcept {
        const Vec4 r = (*this) * Vec4(v, 0.0f);
        return r.xyz();
    }

    [[nodiscard]] constexpr Mat4 transpose() const noexcept {
        if consteval {
            return Mat4(
                Vec4(cols[0].x, cols[1].x, cols[2].x, cols[3].x),
                Vec4(cols[0].y, cols[1].y, cols[2].y, cols[3].y),
                Vec4(cols[0].z, cols[1].z, cols[2].z, cols[3].z),
                Vec4(cols[0].w, cols[1].w, cols[2].w, cols[3].w)
            );
        } else {
#if STRATUM_HAS_X86_SIMD
            __m128 c0 = _mm_load_ps(&cols[0].x);
            __m128 c1 = _mm_load_ps(&cols[1].x);
            __m128 c2 = _mm_load_ps(&cols[2].x);
            __m128 c3 = _mm_load_ps(&cols[3].x);
            _MM_TRANSPOSE4_PS(c0, c1, c2, c3);
            Mat4 out;
            _mm_store_ps(&out.cols[0].x, c0);
            _mm_store_ps(&out.cols[1].x, c1);
            _mm_store_ps(&out.cols[2].x, c2);
            _mm_store_ps(&out.cols[3].x, c3);
            return out;
#else
            return Mat4(
                Vec4(cols[0].x, cols[1].x, cols[2].x, cols[3].x),
                Vec4(cols[0].y, cols[1].y, cols[2].y, cols[3].y),
                Vec4(cols[0].z, cols[1].z, cols[2].z, cols[3].z),
                Vec4(cols[0].w, cols[1].w, cols[2].w, cols[3].w)
            );
#endif
        }
    }

    [[nodiscard]] inline Mat4 inverse() const noexcept {
        // General 4x4 matrix inversion via 2x2 sub-determinants
        const float* m = &cols[0].x;
        const float c00 = m[10] * m[15] - m[14] * m[11];
        const float c02 = m[6]  * m[15] - m[14] * m[7];
        const float c03 = m[6]  * m[11] - m[10] * m[7];

        const float c04 = m[9]  * m[15] - m[13] * m[11];
        const float c06 = m[5]  * m[15] - m[13] * m[7];
        const float c07 = m[5]  * m[11] - m[9]  * m[7];

        const float c08 = m[9]  * m[14] - m[13] * m[10];
        const float c10 = m[5]  * m[14] - m[13] * m[6];
        const float c11 = m[5]  * m[10] - m[9]  * m[6];

        const float c12 = m[8]  * m[15] - m[12] * m[11];
        const float c14 = m[4]  * m[15] - m[12] * m[7];
        const float c15 = m[4]  * m[11] - m[8]  * m[7];

        const float c16 = m[8]  * m[14] - m[12] * m[10];
        const float c18 = m[4]  * m[14] - m[12] * m[6];
        const float c19 = m[4]  * m[10] - m[8]  * m[6];

        const float c20 = m[8]  * m[13] - m[12] * m[9];
        const float c22 = m[4]  * m[13] - m[12] * m[5];
        const float c23 = m[4]  * m[9]  - m[8]  * m[5];

        const Vec4 fac0(c00, c00, c02, c03);
        const Vec4 fac1(c04, c04, c06, c07);
        const Vec4 fac2(c08, c08, c10, c11);
        const Vec4 fac3(c12, c12, c14, c15);
        const Vec4 fac4(c16, c16, c18, c19);
        const Vec4 fac5(c20, c20, c22, c23);

        const Vec4 vec0(m[4], m[0], m[0], m[0]);
        const Vec4 vec1(m[5], m[1], m[1], m[1]);
        const Vec4 vec2(m[6], m[2], m[2], m[2]);
        const Vec4 vec3(m[7], m[3], m[3], m[3]);

        const Vec4 inv0 = vec1 * fac0 - vec2 * fac1 + vec3 * fac2;
        const Vec4 inv1 = vec0 * fac0 - vec2 * fac3 + vec3 * fac4;
        const Vec4 inv2 = vec0 * fac1 - vec1 * fac3 + vec3 * fac5;
        const Vec4 inv3 = vec0 * fac2 - vec1 * fac4 + vec2 * fac5;

        const Vec4 sign_a(+1.0f, -1.0f, +1.0f, -1.0f);
        const Vec4 sign_b(-1.0f, +1.0f, -1.0f, +1.0f);
        Mat4 inv(inv0 * sign_a, inv1 * sign_b, inv2 * sign_a, inv3 * sign_b);

        const Vec4 row0(inv.cols[0].x, inv.cols[1].x, inv.cols[2].x, inv.cols[3].x);
        const float det = dot(cols[0], row0);
        if (std::abs(det) <= 1e-24f) {
            return identity();
        }
        const float inv_det = 1.0f / det;
        inv.cols[0] *= inv_det;
        inv.cols[1] *= inv_det;
        inv.cols[2] *= inv_det;
        inv.cols[3] *= inv_det;
        return inv;
    }

    [[nodiscard]] static constexpr Mat4 translate(Vec3 t) noexcept {
        Mat4 out = identity();
        out.cols[3] = Vec4(t, 1.0f);
        return out;
    }

    [[nodiscard]] static constexpr Mat4 scale(Vec3 s) noexcept {
        return Mat4(
            Vec4(s.x, 0.0f, 0.0f, 0.0f),
            Vec4(0.0f, s.y, 0.0f, 0.0f),
            Vec4(0.0f, 0.0f, s.z, 0.0f),
            Vec4(0.0f, 0.0f, 0.0f, 1.0f)
        );
    }

    [[nodiscard]] static inline Mat4 rotate(Quat q) noexcept {
        return q.to_mat4();
    }

    [[nodiscard]] static inline Mat4 trs(Vec3 pos, Quat rot, Vec3 scl) noexcept {
        Mat4 m = rot.to_mat4();
        m.cols[0] *= scl.x;
        m.cols[1] *= scl.y;
        m.cols[2] *= scl.z;
        m.cols[3] = Vec4(pos, 1.0f);
        return m;
    }

    [[nodiscard]] static inline Mat4 look_at(Vec3 eye, Vec3 target,
                                             Vec3 up = Vec3(0.0f, 1.0f, 0.0f)) noexcept {
        const Vec3 f = normalize(target - eye);
        const Vec3 r = normalize(cross(f, up));
        const Vec3 u = cross(r, f);

        return Mat4(
            Vec4(r.x, u.x, -f.x, 0.0f),
            Vec4(r.y, u.y, -f.y, 0.0f),
            Vec4(r.z, u.z, -f.z, 0.0f),
            Vec4(-dot(r, eye), -dot(u, eye), dot(f, eye), 1.0f)
        );
    }

    // Vulkan clip space: right-handed view -> Y-down NDC [-1, 1], depth Z in [0, 1]
    [[nodiscard]] static inline Mat4 perspective_vk(float fov_y_rad, float aspect,
                                                    float near_z, float far_z) noexcept {
        const float f = 1.0f / std::tan(fov_y_rad * 0.5f);
        const float nf = 1.0f / (near_z - far_z);
        return Mat4(
            Vec4(f / aspect, 0.0f, 0.0f, 0.0f),
            Vec4(0.0f, -f, 0.0f, 0.0f),
            Vec4(0.0f, 0.0f, far_z * nf, -1.0f),
            Vec4(0.0f, 0.0f, (near_z * far_z) * nf, 0.0f)
        );
    }

    [[nodiscard]] static constexpr Mat4 ortho_vk(float left, float right,
                                                 float bottom, float top,
                                                 float near_z, float far_z) noexcept {
        const float rl = 1.0f / (right - left);
        const float tb = 1.0f / (top - bottom);
        const float fn = 1.0f / (far_z - near_z);
        return Mat4(
            Vec4(2.0f * rl, 0.0f, 0.0f, 0.0f),
            Vec4(0.0f, -2.0f * tb, 0.0f, 0.0f),
            Vec4(0.0f, 0.0f, -fn, 0.0f),
            Vec4(-(right + left) * rl, (top + bottom) * tb, -near_z * fn, 1.0f)
        );
    }

    [[nodiscard]] constexpr bool operator==(const Mat4&) const = default;
};
static_assert(sizeof(Mat4) == 64);
static_assert(alignof(Mat4) == 16);

inline Mat4 Quat::to_mat4() const noexcept {
    const float xx = x * x;
    const float yy = y * y;
    const float zz = z * z;
    const float xy = x * y;
    const float xz = x * z;
    const float yz = y * z;
    const float wx = w * x;
    const float wy = w * y;
    const float wz = w * z;

    return Mat4(
        Vec4(1.0f - 2.0f * (yy + zz), 2.0f * (xy + wz),        2.0f * (xz - wy),        0.0f),
        Vec4(2.0f * (xy - wz),        1.0f - 2.0f * (xx + zz), 2.0f * (yz + wx),        0.0f),
        Vec4(2.0f * (xz + wy),        2.0f * (yz - wx),        1.0f - 2.0f * (xx + yy), 0.0f),
        Vec4(0.0f,                    0.0f,                    0.0f,                    1.0f)
    );
}

struct AABB {
    Vec3 min{1e30f, 1e30f, 1e30f};
    Vec3 max{-1e30f, -1e30f, -1e30f};

    [[nodiscard]] static constexpr AABB empty() noexcept {
        return AABB{Vec3(1e30f, 1e30f, 1e30f), Vec3(-1e30f, -1e30f, -1e30f)};
    }

    [[nodiscard]] constexpr bool is_empty() const noexcept {
        return min.x > max.x || min.y > max.y || min.z > max.z;
    }

    constexpr void merge(const AABB& other) noexcept {
        min = stratum::min(min, other.min);
        max = stratum::max(max, other.max);
    }

    constexpr void expand(Vec3 p) noexcept {
        min = stratum::min(min, p);
        max = stratum::max(max, p);
    }

    constexpr void expand(float margin) noexcept {
        const Vec3 m(margin);
        min -= m;
        max += m;
    }

    [[nodiscard]] constexpr Vec3 center() const noexcept {
        return (min + max) * 0.5f;
    }

    [[nodiscard]] constexpr Vec3 extents() const noexcept {
        return (max - min) * 0.5f;
    }

    [[nodiscard]] constexpr Vec3 size() const noexcept {
        return max - min;
    }

    [[nodiscard]] constexpr AABB transform(const Mat4& m) const noexcept {
        const Vec3 c = center();
        const Vec3 e = extents();

        const Vec3 new_c = m.transform_point(c);
        const Vec3 col0 = abs(m.cols[0].xyz());
        const Vec3 col1 = abs(m.cols[1].xyz());
        const Vec3 col2 = abs(m.cols[2].xyz());
        const Vec3 new_e = col0 * e.x + col1 * e.y + col2 * e.z;

        return AABB{new_c - new_e, new_c + new_e};
    }

    [[nodiscard]] constexpr bool intersects(const AABB& other) const noexcept {
        return min.x <= other.max.x && max.x >= other.min.x &&
               min.y <= other.max.y && max.y >= other.min.y &&
               min.z <= other.max.z && max.z >= other.min.z;
    }

    [[nodiscard]] constexpr bool contains(Vec3 p) const noexcept {
        return p.x >= min.x && p.x <= max.x &&
               p.y >= min.y && p.y <= max.y &&
               p.z >= min.z && p.z <= max.z;
    }

    [[nodiscard]] constexpr bool operator==(const AABB&) const = default;
};

struct Frustum {
    // Left, Right, Bottom, Top, Near, Far (inward-pointing normals: dot(n, p) + d >= 0 is inside)
    Vec4 planes[6]{};

    [[nodiscard]] static inline Frustum from_view_proj(const Mat4& vp) noexcept {
        const Vec4 r0(vp.cols[0].x, vp.cols[1].x, vp.cols[2].x, vp.cols[3].x);
        const Vec4 r1(vp.cols[0].y, vp.cols[1].y, vp.cols[2].y, vp.cols[3].y);
        const Vec4 r2(vp.cols[0].z, vp.cols[1].z, vp.cols[2].z, vp.cols[3].z);
        const Vec4 r3(vp.cols[0].w, vp.cols[1].w, vp.cols[2].w, vp.cols[3].w);

        Frustum f;
        f.planes[0] = r3 + r0; // Left
        f.planes[1] = r3 - r0; // Right
        f.planes[2] = r3 - r1; // Bottom (Y-down NDC: y <= w)
        f.planes[3] = r3 + r1; // Top (Y-down NDC: y >= -w)
        f.planes[4] = r2;      // Near (Vulkan [0, 1] Z: z >= 0)
        f.planes[5] = r3 - r2; // Far (z <= w)

        for (Vec4& p : f.planes) {
            const float len = length(p.xyz());
            if (len > 1e-24f) {
                p /= len;
            }
        }
        return f;
    }

    [[nodiscard]] constexpr bool intersects_aabb(const AABB& box) const noexcept {
        const Vec3 c = box.center();
        const Vec3 e = box.extents();
        for (const Vec4& p : planes) {
            const Vec3 n = p.xyz();
            const float r = dot(abs(n), e);
            const float dist = dot(n, c) + p.w;
            if (dist + r < 0.0f) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] constexpr bool intersects_sphere(Vec3 center, float radius) const noexcept {
        for (const Vec4& p : planes) {
            const float dist = dot(p.xyz(), center) + p.w;
            if (dist + radius < 0.0f) {
                return false;
            }
        }
        return true;
    }
};

} // namespace stratum

namespace stratum::core {
using stratum::AABB;
using stratum::Float2;
using stratum::Float3;
using stratum::Float4;
using stratum::Frustum;
using stratum::Mat4;
using stratum::Quat;
using stratum::Vec3;
using stratum::Vec4;
using stratum::abs;
using stratum::clamp;
using stratum::cross;
using stratum::degrees;
using stratum::dot;
using stratum::fma;
using stratum::kDegToRad;
using stratum::kHalfPi;
using stratum::kPi;
using stratum::kRadToDeg;
using stratum::kTwoPi;
using stratum::length;
using stratum::length_sq;
using stratum::lerp;
using stratum::max;
using stratum::min;
using stratum::normalize;
using stratum::radians;
} // namespace stratum::core

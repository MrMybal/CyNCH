// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT
//
// Minimal 3D math used by CyNCH (no external dependency). Units: metres, seconds, radians.
// No up axis and no handedness are assumed: gravity is always an input.

#pragma once

#include <cmath>
#include <cstdint>

namespace cynch {

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    constexpr Vec3() noexcept = default;
    constexpr Vec3(float x_, float y_, float z_) noexcept : x(x_), y(y_), z(z_) {}

    constexpr float& operator[](int i) noexcept { return i == 0 ? x : (i == 1 ? y : z); }
    constexpr float operator[](int i) const noexcept { return i == 0 ? x : (i == 1 ? y : z); }

    constexpr Vec3 operator+(const Vec3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
    constexpr Vec3 operator-(const Vec3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
    constexpr Vec3 operator-() const noexcept { return {-x, -y, -z}; }
    constexpr Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
    constexpr Vec3 operator/(float s) const noexcept { return {x / s, y / s, z / s}; }
    constexpr Vec3& operator+=(const Vec3& o) noexcept { x += o.x; y += o.y; z += o.z; return *this; }
    constexpr Vec3& operator-=(const Vec3& o) noexcept { x -= o.x; y -= o.y; z -= o.z; return *this; }
    constexpr Vec3& operator*=(float s) noexcept { x *= s; y *= s; z *= s; return *this; }
};

[[nodiscard]] constexpr Vec3 operator*(float s, const Vec3& v) noexcept { return v * s; }
[[nodiscard]] constexpr float dot(const Vec3& a, const Vec3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
[[nodiscard]] constexpr Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
[[nodiscard]] inline float length(const Vec3& v) noexcept { return std::sqrt(dot(v, v)); }
[[nodiscard]] constexpr float lengthSq(const Vec3& v) noexcept { return dot(v, v); }
[[nodiscard]] inline Vec3 normalizeOr(const Vec3& v, const Vec3& fallback) noexcept {
    const float l2 = dot(v, v);
    if (!(l2 > 1e-24f) || !std::isfinite(l2)) {
        return fallback;
    }
    return v * (1.0f / std::sqrt(l2));
}
[[nodiscard]] inline Vec3 normalize(const Vec3& v) noexcept { return normalizeOr(v, Vec3{0.0f, 0.0f, 0.0f}); }
[[nodiscard]] constexpr Vec3 lerp(const Vec3& a, const Vec3& b, float t) noexcept { return a + (b - a) * t; }
[[nodiscard]] inline bool isFinite(const Vec3& v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

// Unit quaternion (x, y, z, w), w = scalar part. Rotates vectors actively: v' = q v q*.
struct Quat {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 1.0f;

    constexpr Quat() noexcept = default;
    constexpr Quat(float x_, float y_, float z_, float w_) noexcept : x(x_), y(y_), z(z_), w(w_) {}

    [[nodiscard]] static constexpr Quat identity() noexcept { return {0.0f, 0.0f, 0.0f, 1.0f}; }
};

[[nodiscard]] constexpr Quat operator*(const Quat& a, const Quat& b) noexcept {
    return {a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
            a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
}
[[nodiscard]] constexpr Quat conjugate(const Quat& q) noexcept { return {-q.x, -q.y, -q.z, q.w}; }
[[nodiscard]] inline Quat normalize(const Quat& q) noexcept {
    const float l2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    if (!(l2 > 1e-24f) || !std::isfinite(l2)) {
        return Quat::identity();
    }
    const float s = 1.0f / std::sqrt(l2);
    return {q.x * s, q.y * s, q.z * s, q.w * s};
}
// Rotation of `angle` radians about the unit axis `axis`.
[[nodiscard]] inline Quat quatFromAxisAngle(const Vec3& axis, float angle) noexcept {
    const Vec3 a = normalizeOr(axis, Vec3{0.0f, 1.0f, 0.0f});
    const float s = std::sin(0.5f * angle);
    return {a.x * s, a.y * s, a.z * s, std::cos(0.5f * angle)};
}
// v' = q v q* (q unit).
[[nodiscard]] constexpr Vec3 rotate(const Quat& q, const Vec3& v) noexcept {
    const Vec3 u{q.x, q.y, q.z};
    const Vec3 t = cross(u, v) * 2.0f;
    return v + t * q.w + cross(u, t);
}
[[nodiscard]] constexpr Vec3 rotateInv(const Quat& q, const Vec3& v) noexcept { return rotate(conjugate(q), v); }
// Shortest-arc spherical interpolation.
[[nodiscard]] Quat slerp(const Quat& a, const Quat& b, float t) noexcept;
// Rotation vector (axis * angle) of q, angle in [0, pi].
[[nodiscard]] Vec3 quatLog(const Quat& q) noexcept;
// Inverse of quatLog.
[[nodiscard]] Quat quatExp(const Vec3& rotationVector) noexcept;

// Rigid transform: world = rotation * local + translation.
struct Transform {
    Quat rotation{};
    Vec3 translation{};

    [[nodiscard]] constexpr Vec3 apply(const Vec3& local) const noexcept { return rotate(rotation, local) + translation; }
    [[nodiscard]] constexpr Vec3 applyInv(const Vec3& world) const noexcept { return rotateInv(rotation, world - translation); }
    [[nodiscard]] constexpr Vec3 applyDir(const Vec3& local) const noexcept { return rotate(rotation, local); }
    [[nodiscard]] constexpr Vec3 applyDirInv(const Vec3& world) const noexcept { return rotateInv(rotation, world); }
};

[[nodiscard]] constexpr Transform operator*(const Transform& a, const Transform& b) noexcept {
    return {a.rotation * b.rotation, a.apply(b.translation)};
}
[[nodiscard]] Transform interpolate(const Transform& a, const Transform& b, float t) noexcept;

inline constexpr float kPi = 3.14159265358979323846f;

} // namespace cynch

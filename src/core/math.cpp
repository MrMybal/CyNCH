// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT

#include "cynch/core/math.hpp"
#include "cynch/core/types.hpp"

#include <algorithm>

namespace cynch {

Quat slerp(const Quat& a, const Quat& bIn, float t) noexcept {
    Quat b = bIn;
    float c = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    if (c < 0.0f) {
        b = {-b.x, -b.y, -b.z, -b.w};
        c = -c;
    }
    float wa = 1.0f - t;
    float wb = t;
    if (c < 0.9995f) {
        const float theta = std::acos(std::clamp(c, -1.0f, 1.0f));
        const float s = std::sin(theta);
        wa = std::sin((1.0f - t) * theta) / s;
        wb = std::sin(t * theta) / s;
    }
    return normalize(Quat{a.x * wa + b.x * wb, a.y * wa + b.y * wb, a.z * wa + b.z * wb, a.w * wa + b.w * wb});
}

Vec3 quatLog(const Quat& qIn) noexcept {
    Quat q = normalize(qIn);
    if (q.w < 0.0f) {
        q = {-q.x, -q.y, -q.z, -q.w};
    }
    const Vec3 v{q.x, q.y, q.z};
    const float s = length(v);
    if (s < 1e-7f) {
        return v * 2.0f;
    }
    const float angle = 2.0f * std::atan2(s, q.w);
    return v * (angle / s);
}

Quat quatExp(const Vec3& r) noexcept {
    const float angle = length(r);
    if (angle < 1e-7f) {
        return normalize(Quat{0.5f * r.x, 0.5f * r.y, 0.5f * r.z, 1.0f});
    }
    return quatFromAxisAngle(r * (1.0f / angle), angle);
}

Transform interpolate(const Transform& a, const Transform& b, float t) noexcept {
    return {slerp(a.rotation, b.rotation, t), lerp(a.translation, b.translation, t)};
}

void deriveBoneVelocities(std::span<const BoneState> prev, std::span<BoneState> cur, float dt) noexcept {
    const size_t n = std::min(prev.size(), cur.size());
    const float inv = dt > 0.0f ? 1.0f / dt : 0.0f;
    for (size_t i = 0; i < n; ++i) {
        cur[i].linearVelocity = (cur[i].position - prev[i].position) * inv;
        // World angular velocity: q_cur = exp(w dt) q_prev  =>  w = log(q_cur q_prev*) / dt
        cur[i].angularVelocity = quatLog(cur[i].rotation * conjugate(prev[i].rotation)) * inv;
    }
}

} // namespace cynch

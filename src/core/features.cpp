// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT

#include "cynch/core/features.hpp"

#include <algorithm>

namespace cynch {

void computeRawFeatures(std::span<const BoneState> bones, std::span<const BoneState> prevBones,
                        const ExternalForces& forces, float dt, std::span<float> out) noexcept {
    std::fill(out.begin(), out.end(), 0.0f);
    if (bones.empty()) {
        return;
    }
    const BoneState& b0 = bones[0];
    const Quat q0 = normalize(b0.rotation);
    const bool hasPrev = prevBones.size() >= bones.size() && dt > 0.0f;
    const float invDt = dt > 0.0f ? 1.0f / dt : 0.0f;
    size_t o = 0;
    auto put = [&](const Vec3& v) {
        if (o + 3u <= out.size()) {
            out[o] = v.x;
            out[o + 1u] = v.y;
            out[o + 2u] = v.z;
        }
        o += 3u;
    };
    const Vec3 acc = hasPrev ? (b0.linearVelocity - prevBones[0].linearVelocity) * invDt : Vec3{};
    const Vec3 angAcc = hasPrev ? (b0.angularVelocity - prevBones[0].angularVelocity) * invDt : Vec3{};
    put(rotateInv(q0, b0.linearVelocity) * kScaleVelocity);
    put(rotateInv(q0, acc) * kScaleAcceleration);
    put(rotateInv(q0, b0.angularVelocity) * kScaleAngularVelocity);
    put(rotateInv(q0, angAcc) * kScaleAngularAcceleration);
    for (size_t b = 1; b < bones.size(); ++b) {
        const Quat qb = normalize(bones[b].rotation);
        put(rotateInv(q0, rotate(qb, Vec3{0.0f, 1.0f, 0.0f})));
        put(rotateInv(q0, rotate(qb, Vec3{0.0f, 0.0f, 1.0f})));
    }
    put(rotateInv(q0, forces.gravity) * kScaleGravity);
    put(rotateInv(q0, forces.wind - b0.linearVelocity) * kScaleWind); // air velocity relative to the bone
    if (o < out.size()) {
        out[o] = std::clamp(forces.turbulence, 0.0f, 1.0f);
    }
    for (float& v : out) {
        if (!std::isfinite(v)) {
            v = 0.0f;
        }
    }
}

void normalizeFeatures(std::span<const float> raw, std::span<const float> mean, std::span<const float> stdDev,
                       std::span<float> out) noexcept {
    const size_t n = std::min({raw.size(), mean.size(), stdDev.size(), out.size()});
    for (size_t i = 0; i < n; ++i) {
        float v = (raw[i] - mean[i]) / stdDev[i];
        if (!std::isfinite(v)) {
            v = 0.0f;
        }
        out[i] = std::clamp(v, -kFeatureClamp, kFeatureClamp);
    }
}

} // namespace cynch

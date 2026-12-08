// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT

#include "cynch/core/collision.hpp"

#include <cynnl/core/thread_pool.hpp>

#include <algorithm>

namespace cynch {

Vec3 closestPointOnSegment(const Vec3& p, const Vec3& a, const Vec3& b) noexcept {
    const Vec3 ab = b - a;
    const float len2 = dot(ab, ab);
    if (!(len2 > 1e-12f)) {
        return a;
    }
    const float t = std::clamp(dot(p - a, ab) / len2, 0.0f, 1.0f);
    return a + ab * t;
}

float capsuleSignedDistance(const Vec3& p, const Capsule& c) noexcept {
    return length(p - closestPointOnSegment(p, c.a, c.b)) - c.radius;
}

namespace {

bool capsuleFinite(const Capsule& c) noexcept {
    return isFinite(c.a) && isFinite(c.b) && std::isfinite(c.radius) && c.radius >= 0.0f;
}

} // namespace

Vec3 projectOutOfCapsules(const Vec3& pIn, std::span<const Capsule> capsules, float margin, uint32_t passes,
                          const Vec3& fallbackDir) noexcept {
    Vec3 p = pIn;
    if (!isFinite(p)) {
        return p;
    }
    for (uint32_t pass = 0; pass < passes; ++pass) {
        bool moved = false;
        for (const Capsule& c : capsules) {
            if (!capsuleFinite(c)) {
                continue;
            }
            const Vec3 q = closestPointOnSegment(p, c.a, c.b);
            const Vec3 d = p - q;
            const float r = c.radius + margin;
            const float d2 = dot(d, d);
            if (d2 >= r * r) {
                continue;
            }
            const float dist = std::sqrt(d2);
            const Vec3 n = dist > 1e-6f ? d * (1.0f / dist) : normalizeOr(fallbackDir, Vec3{0.0f, 0.0f, 1.0f});
            p = q + n * r;
            moved = true;
        }
        if (!moved) {
            break;
        }
    }
    return p;
}

float maxPenetration(const Vec3& p, std::span<const Capsule> capsules, float margin) noexcept {
    float worst = 0.0f;
    for (const Capsule& c : capsules) {
        if (!capsuleFinite(c)) {
            continue;
        }
        const float d = capsuleSignedDistance(p, c) - margin;
        worst = std::max(worst, -d);
    }
    return worst;
}

void projectPointsOutOfCapsules(std::span<Vec3> points, std::span<const Capsule> capsules, float margin,
                                uint32_t passes) noexcept {
    if (capsules.empty()) {
        return;
    }
    cynnl::parallelFor(static_cast<uint32_t>(points.size()), [&](uint32_t b, uint32_t e, uint32_t) {
        for (uint32_t i = b; i < e; ++i) {
            points[i] = projectOutOfCapsules(points[i], capsules, margin, passes);
        }
    }, 1024u);
}

} // namespace cynch

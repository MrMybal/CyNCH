// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT
//
// Analytic body colliders (capsules / spheres). The same arithmetic runs in
// shaders/public/cynch.slang (cynchProjectPoint), so CPU and GPU projections agree.

#pragma once

#include "cynch/core/types.hpp"

#include <cstdint>
#include <span>

namespace cynch {

inline constexpr uint32_t kDefaultCollisionPasses = 4u;

// Closest point to p on segment [a, b] (a == b: the point a).
[[nodiscard]] Vec3 closestPointOnSegment(const Vec3& p, const Vec3& a, const Vec3& b) noexcept;

// Signed distance from p to the capsule surface (negative inside).
[[nodiscard]] float capsuleSignedDistance(const Vec3& p, const Capsule& c) noexcept;

// Moves p out of every capsule inflated by `margin`, `passes` Gauss-Seidel sweeps over the list.
// A point exactly on a capsule axis is pushed along `fallbackDir` (normalized). Returns the
// projected point; non-finite capsules are ignored.
[[nodiscard]] Vec3 projectOutOfCapsules(const Vec3& p, std::span<const Capsule> capsules, float margin,
                                        uint32_t passes = kDefaultCollisionPasses,
                                        const Vec3& fallbackDir = Vec3{0.0f, 0.0f, 1.0f}) noexcept;

// Largest penetration of p into any capsule inflated by margin (0 when outside all of them).
[[nodiscard]] float maxPenetration(const Vec3& p, std::span<const Capsule> capsules, float margin) noexcept;

// Same projection over a point array (parallel; deterministic).
void projectPointsOutOfCapsules(std::span<Vec3> points, std::span<const Capsule> capsules, float margin,
                                uint32_t passes = kDefaultCollisionPasses) noexcept;

} // namespace cynch

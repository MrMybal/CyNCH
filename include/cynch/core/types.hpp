// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT
//
// Engine-neutral input types of CyNCH. A host maps its skeleton, its wind and its collision proxies
// to these structs; CyNCH never sees a Cyphys / CyKine / Cyveyl type.

#pragma once

#include "cynch/core/math.hpp"

#include <cynnl/core/types.hpp>

#include <cstdint>
#include <span>

namespace cynch {

using cynnl::Result;
using cynnl::Status;
using cynnl::StatusCode;

enum class ModelKind : uint32_t {
    Cloth = 0, // capes, tunics: one deformable surface
    Hair = 1   // guide strands interpolated into many rendered strands
};

[[nodiscard]] constexpr const char* modelKindName(ModelKind kind) noexcept {
    return kind == ModelKind::Cloth ? "cloth" : "hair";
}

// World-space state of one driver bone. Bone 0 is the attachment bone (pelvis / torso for a cape,
// head for hair): the reduced space and every pinned point live in its frame.
struct BoneState {
    Vec3 position{};
    Quat rotation{};
    Vec3 linearVelocity{};  // m/s, world
    Vec3 angularVelocity{}; // rad/s, world
};

// Analytic collider, world space. A sphere is a capsule with a == b.
struct Capsule {
    Vec3 a{};
    Vec3 b{};
    float radius = 0.0f;
};

struct ExternalForces {
    Vec3 wind{};             // m/s, world (velocity of the air)
    float turbulence = 0.0f; // [0, 1]: relative amplitude of the deterministic gust noise
    Vec3 gravity{0.0f, -9.81f, 0.0f}; // m/s^2, world
};

struct FrameInput {
    std::span<const BoneState> bones;   // exactly NchModel::driverBoneCount() bones
    ExternalForces forces{};
    std::span<const Capsule> colliders; // body proxies used by the collision projection
    float dt = 1.0f / 60.0f;
};

// Fills cur[i].linearVelocity / angularVelocity from the pose change prev[i] -> cur[i] over dt
// (backward finite differences). Helper for hosts that only have poses.
void deriveBoneVelocities(std::span<const BoneState> prev, std::span<BoneState> cur, float dt) noexcept;

} // namespace cynch

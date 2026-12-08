// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT
//
// Procedural test character, motion scenarios and the two built-in assets (cape, hair) used by the
// XPBD reference, the baker, the tests and the benchmarks. World: metres, +Y up, character facing
// +Z. Everything is deterministic for a given seed.

#pragma once

#include "cynch/core/math.hpp"
#include "cynch/core/types.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace cynch {

// Bones of the procedural character.
enum class RigBone : uint32_t { Pelvis = 0, LeftLeg = 1, RightLeg = 2, Head = 3, Count = 4 };

// Collider attached to a rig bone, endpoints in that bone's frame.
struct ColliderDef {
    uint32_t bone = 0;
    Vec3 a{};
    Vec3 b{};
    float radius = 0.0f;
};

// Body colliders of the procedural character (torso, shoulders, neck, head, legs).
[[nodiscard]] std::vector<ColliderDef> defaultBodyColliders();

// World transforms of the rig bones at one instant.
struct RigPose {
    Transform bones[static_cast<uint32_t>(RigBone::Count)];
};

[[nodiscard]] std::vector<Capsule> collidersWorld(std::span<const ColliderDef> defs, const RigPose& pose);
[[nodiscard]] RigPose interpolate(const RigPose& a, const RigPose& b, float t) noexcept;

enum class MotionScenario : uint32_t {
    RunAndTurn = 0,  // running with smooth and abrupt (90..180 deg) turns
    GustStorm = 1,   // slow motion, strong changing gusts
    StopAndGo = 2,   // sprints, hard stops, jumps
    Mixed = 3,       // everything, head turns
    Idle = 4         // standing still, light wind (rest reference)
};

struct MotionDesc {
    MotionScenario scenario = MotionScenario::Mixed;
    uint32_t frameCount = 600;
    float dt = 1.0f / 60.0f;
    uint64_t seed = 1;
    float intensity = 1.0f; // scales speeds, turn rates and wind
};

// One animated, wind-driven sequence sampled at dt (frame f is time f * dt).
struct MotionSequence {
    MotionDesc desc{};
    std::vector<RigPose> poses;          // frameCount
    std::vector<ExternalForces> forces;  // frameCount

    [[nodiscard]] uint32_t frameCount() const noexcept { return static_cast<uint32_t>(poses.size()); }
};

[[nodiscard]] MotionSequence generateMotion(const MotionDesc& desc);

// Driver bones of a model kind: Cloth -> {Pelvis, LeftLeg, RightLeg}, Hair -> {Head}.
[[nodiscard]] std::vector<RigBone> driverBonesFor(ModelKind kind);

// Bone states (pose + finite-difference velocities) of the driver bones at frame f.
void driverBoneStates(const MotionSequence& seq, std::span<const RigBone> drivers, uint32_t frame,
                      std::span<BoneState> out);

// ---------------------------------------------------------------------------------------------
// Assets (rest geometry in the frame of driver bone 0)
// ---------------------------------------------------------------------------------------------
struct ClothAssetDesc {
    uint32_t columns = 64;
    uint32_t rows = 64;
    float topWidth = 0.46f;
    float bottomWidth = 0.72f;
    float length = 1.05f;
    float topHeight = 0.50f;   // pelvis frame
    float backOffset = -0.17f; // z of the top edge (behind the torso)
    float massPerArea = 0.35f; // kg / m^2
};

struct ClothAsset {
    ClothAssetDesc desc{};
    std::vector<Vec3> restLocal;       // columns * rows, row-major (row 0 = pinned top edge)
    std::vector<uint32_t> triangles;   // 3 per triangle
    std::vector<uint32_t> pinned;      // indices pinned to bone 0
    std::vector<float> invMass;        // 0 for pinned vertices

    [[nodiscard]] uint32_t vertexCount() const noexcept { return static_cast<uint32_t>(restLocal.size()); }
};

[[nodiscard]] ClothAsset makeCape(const ClothAssetDesc& desc);

struct HairAssetDesc {
    uint32_t rings = 8;          // guide rows from crown to nape
    uint32_t perRing = 16;       // guides per row
    uint32_t pointsPerGuide = 12;
    float headRadius = 0.105f;
    Vec3 headCenter{0.0f, 0.02f, 0.0f}; // head bone frame
    float backLength = 0.32f;    // strand length at the back
    float frontLength = 0.14f;   // strand length at the front
    float pointMass = 0.0015f;   // kg per guide point (a guide is a bundle of hairs)
    float dragWidth = 0.012f;    // effective aerodynamic width of a bundle (m)
};

struct HairAsset {
    HairAssetDesc desc{};
    std::vector<Vec3> restLocal;           // guides * pointsPerGuide, guide-major
    std::vector<Vec3> rootNormals;         // per guide
    std::vector<uint32_t> scalpTriangles;  // 3 guide indices per triangle
    std::vector<uint32_t> pinned;          // points 0 and 1 of every guide
    std::vector<float> invMass;

    [[nodiscard]] uint32_t guideCount() const noexcept { return desc.rings * desc.perRing; }
    [[nodiscard]] uint32_t pointCount() const noexcept { return static_cast<uint32_t>(restLocal.size()); }
};

[[nodiscard]] HairAsset makeHair(const HairAssetDesc& desc);

} // namespace cynch

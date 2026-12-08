// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT
//
// Clean-room XPBD (Extended Position Based Dynamics) reference solver for cloth and hair guides.
//
//   per frame, `substeps` sub-steps of h = dt / substeps:
//     1. external forces: gravity + aerodynamics (cloth: drag + lift per triangle; hair: normal drag
//        per segment), gathered per particle through a CSR (deterministic, no atomics)
//     2. prediction p = x + h v ; pinned particles follow driver bone 0 (interpolated per sub-step)
//     3. `iterations` sweeps over the constraint colours: compliant distance constraints (stretch,
//        shear, bending) and unilateral tethers (long-range attachments of hair); a colour never
//        touches a movable particle twice, so it is solved in parallel without races
//     4. capsule / sphere projection (colliders interpolated per sub-step)
//     5. v = (p - x) / h, damping, friction on contact
//
// The topology (constraints sorted by colour, CSR, pinned data) is shared with the GPU solver
// (cynch::vk::VkXpbdSolver), which runs the same steps, one dispatch per colour.

#pragma once

#include "cynch/core/rig.hpp"
#include "cynch/core/types.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace cynch {

struct XpbdParams {
    uint32_t substeps = 8;
    uint32_t iterations = 2;
    float stretchCompliance = 1e-7f; // m/N
    float shearCompliance = 1e-5f;
    float bendCompliance = 0.05f;
    float damping = 0.25f;           // 1/s
    float collisionMargin = 0.012f;  // m (cloth thickness / hair offset)
    float friction = 0.3f;           // [0, 1]: tangential velocity removed on contact
    float airDensity = 1.225f;       // kg/m^3
    float dragCoefficient = 0.8f;
    float liftCoefficient = 0.25f;
    float maxSpeed = 40.0f;          // m/s, safety clamp
};

[[nodiscard]] XpbdParams defaultClothParams() noexcept;
[[nodiscard]] XpbdParams defaultHairParams() noexcept;

enum class ConstraintType : uint32_t { Distance = 0, Tether = 1 };

// 20 bytes, mirrored by CynchXpbdConstraint (shaders/public/cynch.slang).
struct XpbdConstraint {
    uint32_t i = 0;
    uint32_t j = 0;
    float rest = 0.0f;
    float compliance = 0.0f;
    uint32_t type = 0; // ConstraintType
};
static_assert(sizeof(XpbdConstraint) == 20, "XpbdConstraint must stay 20 bytes (GPU mirror)");

struct XpbdTopology {
    ModelKind kind = ModelKind::Cloth;
    uint32_t particleCount = 0;
    std::vector<float> invMass;           // 0 = pinned to bone 0
    std::vector<Vec3> restLocal;          // bone 0 frame
    std::vector<uint32_t> pinned;
    std::vector<XpbdConstraint> constraints; // sorted by colour
    std::vector<uint32_t> colorOffsets;   // colourCount + 1
    // Aerodynamic elements: triangles (arity 3) or segments (arity 2).
    uint32_t aeroArity = 3;
    float aeroWidth = 0.0f;               // segments: effective width (m)
    std::vector<uint32_t> aeroElements;   // arity per element
    std::vector<uint32_t> particleAeroOffsets; // CSR particle -> elements (particleCount + 1)
    std::vector<uint32_t> particleAeroList;

    [[nodiscard]] uint32_t colorCount() const noexcept {
        return colorOffsets.empty() ? 0u : static_cast<uint32_t>(colorOffsets.size() - 1u);
    }
    [[nodiscard]] uint32_t aeroElementCount() const noexcept {
        return aeroArity == 0u ? 0u : static_cast<uint32_t>(aeroElements.size() / aeroArity);
    }
};

[[nodiscard]] XpbdTopology buildClothTopology(const ClothAsset& asset, const XpbdParams& params);
[[nodiscard]] XpbdTopology buildHairTopology(const HairAsset& asset, const XpbdParams& params);

// Greedy colouring: constraints sharing a movable particle never share a colour (pinned particles,
// invMass == 0, are never written and do not conflict). Sorts `constraints` by colour (stable) and
// returns the colour offsets.
[[nodiscard]] std::vector<uint32_t> colorConstraints(std::vector<XpbdConstraint>& constraints,
                                                     std::span<const float> invMass);

// Deterministic turbulent wind field (same formula as cynchWindAt in cynch.slang).
[[nodiscard]] Vec3 windAt(const ExternalForces& forces, const Vec3& p, float time) noexcept;

class XpbdSolver {
public:
    XpbdSolver() = default;
    static Result<XpbdSolver> create(XpbdTopology topology, const XpbdParams& params);

    // Places every particle at its rest position under `bone0`, zero velocity.
    void reset(const Transform& bone0);

    // Advances one frame from the previous bone 0 / collider state to the current one.
    void step(const Transform& bone0Prev, const Transform& bone0Cur,
              std::span<const Capsule> collidersPrev, std::span<const Capsule> collidersCur,
              const ExternalForces& forces, float time, float dt);

    [[nodiscard]] std::span<const Vec3> positions() const noexcept { return x_; }
    [[nodiscard]] std::span<const Vec3> velocities() const noexcept { return v_; }
    [[nodiscard]] std::span<Vec3> positionsMutable() noexcept { return x_; }
    [[nodiscard]] std::span<Vec3> velocitiesMutable() noexcept { return v_; }
    [[nodiscard]] const XpbdTopology& topology() const noexcept { return topo_; }
    [[nodiscard]] const XpbdParams& params() const noexcept { return params_; }

private:
    void substep(float h, const Transform& bone0, std::span<const Capsule> colliders,
                 const ExternalForces& forces, float time);

    XpbdTopology topo_{};
    XpbdParams params_{};
    std::vector<Vec3> x_, v_, p_, aeroForce_, particleForce_;
    std::vector<float> lambda_;
    std::vector<uint8_t> collided_;
    std::vector<Capsule> collidersScratch_;
};

} // namespace cynch

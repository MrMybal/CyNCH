// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT
//
// CPU reference runtime of a .cynch model (bit-for-bit the same algorithm as cynch::vk::VkNchSession):
//   1. features of the driver bones / wind / gravity, normalised
//   2. recurrent MLP (CyNNL CpuNetwork, EMA weights) -> bounded normalised PCA coefficients
//   3. reconstruction mean + basis (FP16) in the bone 0 frame -> world
//   4. capsule / sphere projection (pinned points are exact and never projected)
//   5. Cloth: area-weighted smooth normals. Hair: guide tangents, then rendered strands
//      (barycentric interpolation on the scalp, clumping, curl, projection, tangents).
// All parallel work goes through cynnl::parallelFor (host executor aware).

#pragma once

#include "cynch/core/format.hpp"
#include "cynch/core/types.hpp"

#include <cynnl/core/host_allocator.hpp>
#include <cynnl/core/network.hpp>

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace cynch {

// Per rendered strand (32 bytes, mirrored by CynchStrandRoot in cynch.slang).
struct StrandRoot {
    uint32_t triangle = 0;   // scalp triangle
    float b1 = 0.0f;         // barycentric weight of corner 1
    float b2 = 0.0f;         // barycentric weight of corner 2 (corner 0: 1 - b1 - b2)
    uint32_t clumpGuide = 0; // guide index the strand clumps toward
    float curlPhase = 0.0f;  // radians
    float curlScale = 1.0f;  // multiplies the model curl radius
    float reserved0 = 0.0f;
    float reserved1 = 0.0f;
};
static_assert(sizeof(StrandRoot) == 32, "StrandRoot must stay 32 bytes (GPU mirror)");

// Deterministic distribution of `count` strands over the scalp (area weighted, hash based).
[[nodiscard]] std::vector<StrandRoot> generateStrandRoots(const NchModel& model, uint32_t count, uint64_t seed);

// Vertex -> triangle CSR (offsets: vertexCount + 1) used for smooth normals.
void buildVertexTriangleCsr(std::span<const uint32_t> triangles, uint32_t vertexCount,
                            std::vector<uint32_t>& offsets, std::vector<uint32_t>& list);

inline constexpr uint32_t kModelDefaultStrands = 0xFFFFFFFFu;

struct CpuSessionDesc {
    uint32_t renderStrandCount = kModelDefaultStrands; // hair: rendered strands (model default when ~0u)
    bool computeStrands = true;                          // hair: interpolate rendered strands
    cynnl::CpuPrecisionMode precision = cynnl::CpuPrecisionMode::Fp32;
    uint32_t collisionPasses = 4;
    uint64_t strandSeed = 1;
};

class CpuNchSession {
public:
    CpuNchSession() = default;
    static Result<CpuNchSession> create(std::shared_ptr<const NchModel> model, const CpuSessionDesc& desc = {});

    // Back to the rest state (z = restState, no bone history).
    void reset();

    // One frame: dynamics + reconstruction (+ strands).
    Status step(const FrameInput& input);

    // Split form (used by tests and the baker): dynamics only, then reconstruction from the current
    // coefficients.
    Status stepDynamics(const FrameInput& input);
    Status reconstruct(const FrameInput& input);

    [[nodiscard]] const NchModel& model() const noexcept { return *model_; }
    [[nodiscard]] std::shared_ptr<const NchModel> modelShared() const noexcept { return model_; }
    [[nodiscard]] std::span<const Vec3> positions() const noexcept { return positions_; }
    [[nodiscard]] std::span<const Vec3> normals() const noexcept { return normals_; }
    [[nodiscard]] std::span<const Vec3> tangents() const noexcept { return tangents_; }
    [[nodiscard]] std::span<const Vec3> strandPositions() const noexcept { return strandPositions_; }
    [[nodiscard]] std::span<const Vec3> strandTangents() const noexcept { return strandTangents_; }
    [[nodiscard]] std::span<const StrandRoot> strandRoots() const noexcept { return strandRoots_; }
    [[nodiscard]] uint32_t strandCount() const noexcept { return static_cast<uint32_t>(strandRoots_.size()); }
    // Normalised (bounded) coefficients c, physical coefficients c * sigma, recurrent state z(t).
    [[nodiscard]] std::span<const float> normalizedCoefficients() const noexcept { return coeffNorm_; }
    [[nodiscard]] std::span<const float> coefficients() const noexcept { return coeff_; }
    [[nodiscard]] std::span<const float> state() const noexcept { return z1_; }
    [[nodiscard]] std::span<const float> lastInput() const noexcept { return input_; }
    [[nodiscard]] uint64_t frameIndex() const noexcept { return frame_; }
    [[nodiscard]] uint32_t nonFiniteResets() const noexcept { return nonFiniteResets_; }

    // Overrides the normalised coefficients (e.g. ground truth replay); z is updated as by stepDynamics.
    void setNormalizedCoefficients(std::span<const float> c);

private:
    Status checkInput(const FrameInput& input) const;
    void interpolateStrands(std::span<const Capsule> colliders);

    std::shared_ptr<const NchModel> model_;
    CpuSessionDesc desc_{};
    cynnl::CpuInferWorkspace ws_;
    std::vector<float> raw_, input_, output_, coeffNorm_, coeff_, z1_, z2_;
    std::vector<BoneState> prevBones_;
    bool hasPrev_ = false;
    uint64_t frame_ = 0;
    uint32_t nonFiniteResets_ = 0;

    cynnl::Vector<float> basis_; // FP16 basis widened to float: [point][k][3]
    std::vector<uint8_t> pinnedMask_;
    std::vector<Vec3> positions_, normals_, tangents_, triNormals_;
    std::vector<uint32_t> vtOffsets_, vtList_;
    std::vector<StrandRoot> strandRoots_;
    cynnl::Vector<Vec3> strandPositions_, strandTangents_;
};

} // namespace cynch

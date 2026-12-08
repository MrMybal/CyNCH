// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT
//
// Input features of the recurrent network and the bounded state update. Shared by the CPU session,
// the baker and (mirrored in shaders/public/cynch.slang) the GPU dynamics kernel.
//
// Raw features (all expressed in the frame of driver bone 0, pre-scaled to O(1)):
//   bone 0      : linear velocity / 5, linear acceleration / 20, angular velocity / 5,
//                 angular acceleration / 50                                         12
//   bone b >= 1 : local Y and Z axes of the bone in the bone-0 frame (full relative orientation) 6 each
//   forces      : gravity / 9.81, (wind - bone velocity) / 10, turbulence            7
// Network input = [ clamp((raw - mean) / std, +-6) , z(t-1) , z(t-2) ]  (featureDim + 2 Z)
// Network output y (K values) -> normalised PCA coefficients c = B tanh(y / B); z(t) = c[0, Z).

#pragma once

#include "cynch/core/types.hpp"

#include <cmath>
#include <cstdint>
#include <span>

namespace cynch {

inline constexpr float kDefaultClampBound = 4.0f;
inline constexpr float kFeatureClamp = 6.0f;
inline constexpr float kStdFloor = 0.1f;
inline constexpr uint32_t kMaxDriverBones = 4u;

inline constexpr float kScaleVelocity = 1.0f / 5.0f;
inline constexpr float kScaleAcceleration = 1.0f / 20.0f;
inline constexpr float kScaleAngularVelocity = 1.0f / 5.0f;
inline constexpr float kScaleAngularAcceleration = 1.0f / 50.0f;
inline constexpr float kScaleGravity = 1.0f / 9.81f;
inline constexpr float kScaleWind = 1.0f / 10.0f;

struct FeatureLayout {
    uint32_t driverBones = 1;
    uint32_t stateDim = 16;

    [[nodiscard]] constexpr uint32_t featureDim() const noexcept { return 12u + 6u * (driverBones - 1u) + 7u; }
    [[nodiscard]] constexpr uint32_t inputDim() const noexcept { return featureDim() + 2u * stateDim; }
};

// Raw (pre-scaled, un-normalised) features. `prevBones` (same count, previous frame) gives the
// accelerations by backward differences; pass an empty span on the first frame (zero acceleration).
void computeRawFeatures(std::span<const BoneState> bones, std::span<const BoneState> prevBones,
                        const ExternalForces& forces, float dt, std::span<float> out) noexcept;

// out = clamp((raw - mean) / std, -kFeatureClamp, kFeatureClamp); non-finite values become 0.
void normalizeFeatures(std::span<const float> raw, std::span<const float> mean, std::span<const float> stdDev,
                       std::span<float> out) noexcept;

[[nodiscard]] inline float softClamp(float y, float bound) noexcept {
    if (!std::isfinite(y)) {
        return 0.0f;
    }
    return bound * std::tanh(y / bound);
}

[[nodiscard]] inline float softClampInverse(float c, float bound) noexcept {
    float u = c / bound;
    u = u > 0.999f ? 0.999f : (u < -0.999f ? -0.999f : u);
    return bound * std::atanh(u);
}

} // namespace cynch

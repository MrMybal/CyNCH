// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT
//
// C++ mirrors of the structures of shaders/public/cynch.slang (scalar layout) and small Vulkan
// buffer helpers shared by VkNchSession, VkXpbdSolver and the GPU baker.

#pragma once

#include "cynch/core/math.hpp"
#include "cynch/core/types.hpp"
#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/context.hpp"

#include <cstdint>
#include <span>

namespace cynch::vk {

inline constexpr uint32_t kGpuMaxFeatures = 64u;
inline constexpr uint32_t kGpuMaxColliders = 16u;
inline constexpr uint32_t kGpuMaxPointsPerGuide = 32u;

struct GpuCapsule {
    float a[3];
    float radius;
    float b[3];
    float pad;
};
static_assert(sizeof(GpuCapsule) == 32, "GpuCapsule must match CynchCapsule");

struct GpuInstanceInput {
    float features[kGpuMaxFeatures];
    float boneRotation[4];
    float bonePosition[4];
    uint32_t colliderCount;
    uint32_t reset;
    uint32_t pad0;
    uint32_t pad1;
    GpuCapsule colliders[kGpuMaxColliders];
};
static_assert(sizeof(GpuInstanceInput) == 816, "GpuInstanceInput must match CynchInstanceInput");

struct GpuXpbdDrive {
    float boneRotation[4];
    float bonePosition[4]; // w = time of the sub-step
    float wind[4];         // w = turbulence
    float gravity[4];
    uint32_t colliderCount;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
    GpuCapsule colliders[kGpuMaxColliders];
};
static_assert(sizeof(GpuXpbdDrive) == 592, "GpuXpbdDrive must match CynchXpbdDrive");

[[nodiscard]] inline GpuCapsule toGpu(const Capsule& c) noexcept {
    return {{c.a.x, c.a.y, c.a.z}, c.radius, {c.b.x, c.b.y, c.b.z}, 0.0f};
}

// Writes up to kGpuMaxColliders capsules; returns the count written.
inline uint32_t packColliders(std::span<const Capsule> in, GpuCapsule (&out)[kGpuMaxColliders]) noexcept {
    const uint32_t n = static_cast<uint32_t>(std::min<size_t>(in.size(), kGpuMaxColliders));
    for (uint32_t i = 0; i < n; ++i) {
        out[i] = toGpu(in[i]);
    }
    return n;
}

// Device-local storage buffer (+ extraUsage) initialised from host data through a staging copy
// (a zero-filled buffer when data is null). Size is rounded up to 16 bytes.
[[nodiscard]] Result<cynnl::vk::GpuBuffer> createDeviceBuffer(const cynnl::vk::VkContext& ctx, VkQueue queue,
                                                              VkCommandPool pool, const void* data, uint64_t bytes,
                                                              VkBufferUsageFlags extraUsage = 0);

// Synchronous read of `bytes` bytes of a device buffer region (staging copy + wait).
[[nodiscard]] Status downloadBuffer(const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool,
                                    const cynnl::vk::BufferSlice& src, void* dst, uint64_t bytes);

} // namespace cynch::vk

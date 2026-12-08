// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT
//
// VkXpbdSolver: GPU counterpart of cynch::XpbdSolver (cynch_xpbd.slang), `maxInstances`
// independent simulations of one topology at once (GPU baking: one instance per sequence;
// benchmarks: one instance per character). Same sub-step order and formulas as the CPU solver;
// results agree within float reordering (the colour sweeps are identical).
//
// Per frame: setFrameDrive(slot, instance, ...) for every instance (host interpolation of the bone and
// colliders per sub-step, exactly XpbdSolver::step), then recordFrame(cmd, slot, instanceCount).
// Up to `driveSlots` frames can be recorded in one command buffer (one slot per frame).

#pragma once

#include "cynch/core/xpbd.hpp"
#include "cynch/vk/gpu_types.hpp"
#include "cynch/vk/shader_source.hpp"
#include "cynnl/vk/compute_kernel.hpp"

#include <memory>

namespace cynch::vk {

struct VkXpbdDesc {
    uint32_t maxInstances = 1;
    uint32_t driveSlots = 1;                            // frames recordable before the host waits
    const IShaderBinarySource* shaderSource = nullptr;
};

class VkXpbdSolver {
public:
    VkXpbdSolver();
    ~VkXpbdSolver();
    VkXpbdSolver(VkXpbdSolver&&) noexcept;
    VkXpbdSolver& operator=(VkXpbdSolver&&) noexcept;
    VkXpbdSolver(const VkXpbdSolver&) = delete;
    VkXpbdSolver& operator=(const VkXpbdSolver&) = delete;

    [[nodiscard]] static Result<VkXpbdSolver> create(const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool,
                                                     const XpbdTopology& topology, const XpbdParams& params,
                                                     const VkXpbdDesc& desc = {});

    // Positions of instances [0, positions.size() / particleCount) (world), zero velocities.
    Status setState(VkQueue queue, VkCommandPool pool, std::span<const Vec3> positions);

    Status setFrameDrive(uint32_t slot, uint32_t instance, const Transform& bone0Prev, const Transform& bone0Cur,
                         std::span<const Capsule> collidersPrev, std::span<const Capsule> collidersCur,
                         const ExternalForces& forces, float time, float dt);

    // Records the `substeps` sub-steps of one frame for instances [0, instanceCount).
    Status recordFrame(VkCommandBuffer cmd, uint32_t slot, uint32_t instanceCount);

    [[nodiscard]] cynnl::vk::BufferSlice positionsBuffer() const noexcept; // [instance][particle][xyz] float32
    [[nodiscard]] uint32_t particleCount() const noexcept;
    [[nodiscard]] uint32_t maxInstances() const noexcept;
    [[nodiscard]] const XpbdParams& params() const noexcept;
    [[nodiscard]] uint32_t dispatchesPerFrame() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cynch::vk

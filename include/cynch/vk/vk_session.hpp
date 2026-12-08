// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT
//
// VkNchSession: GPU runtime of one .cynch model for up to `maxInstances` characters.
// Non-owning: never creates or destroys VkInstance / VkDevice / VkQueue (CyNNL ExternalVkContext).
//
// Per frame (frame slot s in [0, maxFramesInFlight)):
//   for each instance i:  setInput(s, i, FrameInput)          host: features (CPU, exact CpuNchSession
//                                                              code), bone, colliders -> slot s
//   recordStep(cmd, s, instanceCount)                         GPU: recurrent MLP (CyNNL FP16 inline path,
//                                                              one 64-thread group per instance) ->
//                                                              reconstruction -> normals / strands
// The output buffers (positionsBuffer(), normalsBuffer(), ...) are storage + vertex buffers written
// in the compute stage; the host adds its compute -> vertex-input barrier before drawing them.
// Layouts: positions/normals [instance][point][xyz] float32, strands [instance][strand][point][xyz].

#pragma once

#include "cynch/core/collision.hpp"
#include "cynch/core/cpu_session.hpp"
#include "cynch/core/format.hpp"
#include "cynch/vk/gpu_types.hpp"
#include "cynch/vk/shader_source.hpp"
#include "cynnl/vk/compute_kernel.hpp"
#include "cynnl/vk/context.hpp"
#include "cynnl/vk/network.hpp"

#include <memory>
#include <vector>

namespace cynch::vk {

struct VkNchSessionDesc {
    uint32_t maxInstances = 1;
    uint32_t renderStrandCount = kModelDefaultStrands; // hair: rendered strands (~0u = model default)
    bool computeStrands = true;
    uint32_t collisionPasses = kDefaultCollisionPasses;
    uint64_t strandSeed = 1;
    uint32_t maxFramesInFlight = 2;                    // input ring slots
    const IShaderBinarySource* shaderSource = nullptr; // optional (CYNCH_EMBED_SPIRV=OFF)
};

class VkNchSession {
public:
    VkNchSession();
    ~VkNchSession();
    VkNchSession(VkNchSession&&) noexcept;
    VkNchSession& operator=(VkNchSession&&) noexcept;
    VkNchSession(const VkNchSession&) = delete;
    VkNchSession& operator=(const VkNchSession&) = delete;

    // queue / pool are used once, to upload the model (weights, basis, topology).
    [[nodiscard]] static Result<VkNchSession> create(const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool,
                                                     std::shared_ptr<const NchModel> model,
                                                     const VkNchSessionDesc& desc = {});

    // Host side of one instance for the frame recorded with slot `frameSlot`.
    Status setInput(uint32_t frameSlot, uint32_t instance, const FrameInput& in);
    // The next setInput of this instance restarts from the rest state (teleport, respawn).
    void resetInstance(uint32_t instance) noexcept;

    // Records the step of instances [0, instanceCount) with the inputs of `frameSlot`.
    Status recordStep(VkCommandBuffer cmd, uint32_t frameSlot, uint32_t instanceCount);
    // Same, without the reconstruction (network only, e.g. for profiling).
    Status recordDynamicsOnly(VkCommandBuffer cmd, uint32_t frameSlot, uint32_t instanceCount);

    [[nodiscard]] const NchModel& model() const noexcept;
    [[nodiscard]] uint32_t maxInstances() const noexcept;
    [[nodiscard]] uint32_t pointCount() const noexcept;
    [[nodiscard]] uint32_t strandCount() const noexcept;
    [[nodiscard]] uint32_t pointsPerStrand() const noexcept;

    [[nodiscard]] cynnl::vk::BufferSlice positionsBuffer() const noexcept;       // cloth vertices / hair guide points
    [[nodiscard]] cynnl::vk::BufferSlice normalsBuffer() const noexcept;         // cloth
    [[nodiscard]] cynnl::vk::BufferSlice tangentsBuffer() const noexcept;        // hair guides
    [[nodiscard]] cynnl::vk::BufferSlice strandPositionsBuffer() const noexcept; // hair
    [[nodiscard]] cynnl::vk::BufferSlice strandTangentsBuffer() const noexcept;  // hair
    [[nodiscard]] cynnl::vk::BufferSlice coefficientsBuffer() const noexcept;    // [instance][K] normalised
    [[nodiscard]] cynnl::vk::BufferSlice resetCountersBuffer() const noexcept;   // [instance] uint32
    [[nodiscard]] cynnl::vk::BufferSlice positionsOf(uint32_t instance) const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice strandPositionsOf(uint32_t instance) const noexcept;

    [[nodiscard]] const cynnl::vk::VkNetwork& network() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cynch::vk

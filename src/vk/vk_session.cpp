// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT

#include "cynch/vk/vk_session.hpp"

#include "cynch/core/collision.hpp"
#include "cynch/core/features.hpp"
#include "cynnl/vk/inline_eval.hpp"

#include <algorithm>
#include <array>
#include <cstring>

namespace cynch::vk {

// ---------------------------------------------------------------------------------------------
// Buffer helpers (gpu_types.hpp)
// ---------------------------------------------------------------------------------------------
Result<cynnl::vk::GpuBuffer> createDeviceBuffer(const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool,
                                                const void* data, uint64_t bytes, VkBufferUsageFlags extraUsage) {
    const uint64_t size = std::max<uint64_t>((bytes + 15u) & ~uint64_t(15u), 16u);
    auto dev = cynnl::vk::GpuBuffer::create(
        ctx, size,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            extraUsage,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!dev.ok()) {
        return dev.status();
    }
    if (data == nullptr || bytes == 0u) {
        if (Status st = cynnl::vk::submitOneShot(ctx, queue, pool, [&](VkCommandBuffer cmd) {
                ctx.table().vkCmdFillBuffer(cmd, dev.value().handle(), 0u, VK_WHOLE_SIZE, 0u);
                ctx.barrierTransferToCompute(cmd);
            });
            !st.ok()) {
            return st;
        }
        return dev;
    }
    auto stage = cynnl::vk::GpuBuffer::create(ctx, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stage.ok()) {
        return stage.status();
    }
    if (Status st = stage.value().uploadHost(data, bytes); !st.ok()) {
        return st;
    }
    if (Status st = cynnl::vk::submitOneShot(ctx, queue, pool, [&](VkCommandBuffer cmd) {
            const VkBufferCopy copy{0u, 0u, bytes};
            ctx.table().vkCmdCopyBuffer(cmd, stage.value().handle(), dev.value().handle(), 1u, &copy);
            ctx.barrierTransferToCompute(cmd);
        });
        !st.ok()) {
        return st;
    }
    return dev;
}

Status downloadBuffer(const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool,
                      const cynnl::vk::BufferSlice& src, void* dst, uint64_t bytes) {
    if (bytes == 0u) {
        return Status::success();
    }
    if (!src.valid() || bytes > src.size) {
        return Status::error(StatusCode::InvalidArgument, "downloadBuffer: invalid source region");
    }
    auto stage = cynnl::vk::GpuBuffer::create(ctx, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stage.ok()) {
        return stage.status();
    }
    if (Status st = cynnl::vk::submitOneShot(ctx, queue, pool, [&](VkCommandBuffer cmd) {
            ctx.barrierComputeToTransfer(cmd);
            const VkBufferCopy copy{src.offset, 0u, bytes};
            ctx.table().vkCmdCopyBuffer(cmd, src.buffer, stage.value().handle(), 1u, &copy);
            ctx.barrierToHost(cmd);
        });
        !st.ok()) {
        return st;
    }
    return stage.value().downloadHost(dst, bytes);
}

// ---------------------------------------------------------------------------------------------
// VkNchSession
// ---------------------------------------------------------------------------------------------
namespace {

struct DynamicsPC {
    uint32_t instanceCount, featureDim, stateDim, pcaRank;
    float clampBound;
    uint32_t networkId;
};
struct ReconPC {
    uint32_t instanceCount, pointCount, pcaRank, collisionPasses;
    float collisionMargin;
    uint32_t triangleCount;
};
struct HairPC {
    uint32_t instanceCount, guideCount, pointsPerGuide, strandCount, collisionPasses;
    float collisionMargin, curlRadius, curlFrequency, clumpStrength;
    uint32_t pad0;
};
static_assert(sizeof(DynamicsPC) == 24 && sizeof(ReconPC) == 24 && sizeof(HairPC) == 40);

} // namespace

struct VkNchSession::Impl {
    cynnl::vk::VkContext ctx;
    std::shared_ptr<const NchModel> model;
    VkNchSessionDesc desc;
    uint32_t strandCount = 0;

    cynnl::vk::VkNetwork network;
    cynnl::vk::InlineEvalDescBuffer evalDesc;
    cynnl::vk::DescriptorArena arena;

    cynnl::vk::ComputeKernel kDynamics, kReconstruct, kTriNormals, kNormals, kTangents, kStrands;

    cynnl::vk::GpuBuffer inputs; // host-visible ring [slot][instance]
    cynnl::vk::GpuBuffer restState, coeffStd, mean, basis, pinned, triangles, vtOffsets, vtList, roots;
    cynnl::vk::GpuBuffer state, coeffNorm, resets, positions, normals, triNormals, tangents, strandPositions,
        strandTangents;

    // Host-side per-instance history for the features (exactly CpuNchSession's).
    std::vector<std::vector<BoneState>> prevBones;
    std::vector<uint8_t> hasPrev, pendingReset;
    std::vector<float> raw;
    GpuInstanceInput staging{};

    [[nodiscard]] uint64_t pointBytes() const noexcept { return uint64_t(model->meta.pointCount) * 3u * sizeof(float); }
    [[nodiscard]] uint64_t strandBytes() const noexcept {
        return uint64_t(strandCount) * model->meta.pointsPerGuide * 3u * sizeof(float);
    }
};

VkNchSession::VkNchSession() = default;
VkNchSession::~VkNchSession() = default;
VkNchSession::VkNchSession(VkNchSession&&) noexcept = default;
VkNchSession& VkNchSession::operator=(VkNchSession&&) noexcept = default;

Result<VkNchSession> VkNchSession::create(const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool,
                                          std::shared_ptr<const NchModel> model, const VkNchSessionDesc& desc) {
    if (!ctx.valid() || !model) {
        return Status::error(StatusCode::InvalidArgument, "VkNchSession::create: invalid context or model");
    }
    if (Status s = model->validate(); !s.ok()) {
        return s;
    }
    const NchModelMeta& m = model->meta;
    if (desc.maxInstances == 0u || desc.maxFramesInFlight == 0u) {
        return Status::error(StatusCode::InvalidArgument, "VkNchSession: maxInstances and maxFramesInFlight must be >= 1");
    }
    if (m.featureDim > kGpuMaxFeatures || m.stateDim > 32u) {
        return Status::error(StatusCode::Unsupported, "VkNchSession: feature or state dimension too large");
    }
    if (m.kind == ModelKind::Hair && m.pointsPerGuide > kGpuMaxPointsPerGuide) {
        return Status::error(StatusCode::Unsupported, "VkNchSession: more than 32 points per guide");
    }

    auto impl = std::make_unique<Impl>();
    impl->ctx = ctx;
    impl->model = model;
    impl->desc = desc;
    const uint32_t N = desc.maxInstances, P = m.pointCount, K = m.pcaRank, Z = m.stateDim;

    // Network: inference only, FP16 inline evaluation (EMA weights, like CpuNchSession).
    cynnl::vk::VkNetworkCreateInfo nci{};
    nci.config = model->network.config();
    nci.maxBatchSize = std::max(N, 16u);
    nci.maxInferBatchSize = nci.maxBatchSize;
    nci.enableTraining = false;
    nci.inferBackend = cynnl::ExecutionBackend::GpuFp16;
    nci.enableFusedInference = true;
    nci.maxFramesInFlight = 0u; // the session records no VkNetwork dispatch (inline evaluation only)
    auto net = cynnl::vk::VkNetwork::create(ctx, nci);
    if (!net.ok()) {
        return net.status();
    }
    impl->network = std::move(net).value();
    if (Status s = impl->network.uploadFromCpu(queue, pool, model->network); !s.ok()) {
        return s;
    }
    auto ed = cynnl::vk::InlineEvalDescBuffer::create(ctx, impl->network, true);
    if (!ed.ok()) {
        return ed.status();
    }
    impl->evalDesc = std::move(ed).value();

    cynnl::vk::DescriptorArenaDesc ad{};
    ad.frameSlots = std::max(desc.maxFramesInFlight, 2u);
    ad.maxBuffersPerSet = 16u;
    ad.maxImagesPerSet = 1u;
    auto arena = cynnl::vk::DescriptorArena::create(ctx, ad);
    if (!arena.ok()) {
        return arena.status();
    }
    impl->arena = std::move(arena).value();

    const IShaderBinarySource* src = desc.shaderSource;
    auto kernel = [&](std::string_view name, uint32_t bufs, uint32_t pcBytes, cynnl::vk::ComputeKernel& dst) {
        auto k = makeKernel(ctx, src, name, bufs, pcBytes);
        if (!k.ok()) {
            return k.status();
        }
        dst = std::move(k).value();
        return Status::success();
    };
    if (Status s = kernel("cynch_dynamics_step", 14u, sizeof(DynamicsPC), impl->kDynamics); !s.ok()) return s;
    if (Status s = kernel("cynch_cloth_reconstruct", 7u, sizeof(ReconPC), impl->kReconstruct); !s.ok()) return s;
    if (m.kind == ModelKind::Cloth) {
        if (Status s = kernel("cynch_cloth_trinormals", 3u, sizeof(ReconPC), impl->kTriNormals); !s.ok()) return s;
        if (Status s = kernel("cynch_cloth_normals", 5u, sizeof(ReconPC), impl->kNormals); !s.ok()) return s;
    } else {
        if (Status s = kernel("cynch_hair_tangents", 2u, sizeof(HairPC), impl->kTangents); !s.ok()) return s;
        if (Status s = kernel("cynch_hair_strands", 6u, sizeof(HairPC), impl->kStrands); !s.ok()) return s;
    }

    // Input ring (host visible).
    auto in = cynnl::vk::GpuBuffer::create(ctx, uint64_t(desc.maxFramesInFlight) * N * sizeof(GpuInstanceInput),
                                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!in.ok()) {
        return in.status();
    }
    impl->inputs = std::move(in).value();

    auto dev = [&](cynnl::vk::GpuBuffer& dst, const void* data, uint64_t bytes, VkBufferUsageFlags extra = 0) {
        auto b = createDeviceBuffer(ctx, queue, pool, data, bytes, extra);
        if (!b.ok()) {
            return b.status();
        }
        dst = std::move(b).value();
        return Status::success();
    };
    // Model constants.
    std::vector<uint32_t> pinnedMask(P, 0u);
    for (uint32_t i : model->pinned) {
        pinnedMask[i] = 1u;
    }
    if (Status s = dev(impl->restState, model->restState.data(), Z * sizeof(float)); !s.ok()) return s;
    if (Status s = dev(impl->coeffStd, model->coeffStd.data(), K * sizeof(float)); !s.ok()) return s;
    if (Status s = dev(impl->mean, model->mean.data(), uint64_t(P) * 3u * sizeof(float)); !s.ok()) return s;
    if (Status s = dev(impl->basis, model->basisHalf.data(), uint64_t(P) * K * 4u * sizeof(uint16_t)); !s.ok()) return s;
    if (Status s = dev(impl->pinned, pinnedMask.data(), P * sizeof(uint32_t)); !s.ok()) return s;
    if (Status s = dev(impl->triangles, model->triangles.data(), model->triangles.size() * sizeof(uint32_t)); !s.ok()) {
        return s;
    }
    // Recurrent state: every instance at rest.
    std::vector<float> st(size_t(N) * 2u * Z);
    for (uint32_t i = 0; i < N; ++i) {
        std::copy(model->restState.begin(), model->restState.end(), st.begin() + size_t(i) * 2u * Z);
        std::copy(model->restState.begin(), model->restState.end(), st.begin() + size_t(i) * 2u * Z + Z);
    }
    if (Status s = dev(impl->state, st.data(), st.size() * sizeof(float)); !s.ok()) return s;
    std::vector<float> c0(size_t(N) * K, 0.0f);
    for (uint32_t i = 0; i < N; ++i) {
        std::copy(model->restState.begin(), model->restState.end(), c0.begin() + size_t(i) * K);
    }
    if (Status s = dev(impl->coeffNorm, c0.data(), c0.size() * sizeof(float)); !s.ok()) return s;
    if (Status s = dev(impl->resets, nullptr, N * sizeof(uint32_t)); !s.ok()) return s;
    const VkBufferUsageFlags vb = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    if (Status s = dev(impl->positions, nullptr, N * impl->pointBytes(), vb); !s.ok()) return s;

    if (m.kind == ModelKind::Cloth) {
        std::vector<uint32_t> off, list;
        buildVertexTriangleCsr(model->triangles, P, off, list);
        if (Status s = dev(impl->vtOffsets, off.data(), off.size() * sizeof(uint32_t)); !s.ok()) return s;
        if (Status s = dev(impl->vtList, list.data(), list.size() * sizeof(uint32_t)); !s.ok()) return s;
        if (Status s = dev(impl->normals, nullptr, N * impl->pointBytes(), vb); !s.ok()) return s;
        if (Status s = dev(impl->triNormals, nullptr, uint64_t(N) * model->triangleCount() * 3u * sizeof(float)); !s.ok()) {
            return s;
        }
    } else {
        if (Status s = dev(impl->tangents, nullptr, N * impl->pointBytes(), vb); !s.ok()) return s;
        if (desc.computeStrands) {
            const uint32_t count = desc.renderStrandCount == kModelDefaultStrands ? m.renderStrandCount : desc.renderStrandCount;
            const std::vector<StrandRoot> roots = generateStrandRoots(*model, count, desc.strandSeed);
            impl->strandCount = static_cast<uint32_t>(roots.size());
            if (impl->strandCount > 0u) {
                static_assert(sizeof(StrandRoot) == 32, "StrandRoot must match CynchStrandRoot");
                if (Status s = dev(impl->roots, roots.data(), roots.size() * sizeof(StrandRoot)); !s.ok()) return s;
                if (Status s = dev(impl->strandPositions, nullptr, N * impl->strandBytes(), vb); !s.ok()) return s;
                if (Status s = dev(impl->strandTangents, nullptr, N * impl->strandBytes(), vb); !s.ok()) return s;
            }
        }
    }

    impl->prevBones.assign(N, std::vector<BoneState>(m.driverBoneCount));
    impl->hasPrev.assign(N, 0u);
    impl->pendingReset.assign(N, 0u);
    impl->raw.assign(m.featureDim, 0.0f);

    VkNchSession s;
    s.impl_ = std::move(impl);
    return s;
}

Status VkNchSession::setInput(uint32_t frameSlot, uint32_t instance, const FrameInput& in) {
    if (!impl_) {
        return Status::error(StatusCode::InvalidArgument, "VkNchSession: uninitialized");
    }
    Impl& I = *impl_;
    const NchModelMeta& m = I.model->meta;
    if (frameSlot >= I.desc.maxFramesInFlight || instance >= I.desc.maxInstances) {
        return Status::error(StatusCode::OutOfRange, "VkNchSession::setInput: frame slot or instance out of range");
    }
    if (in.bones.size() != m.driverBoneCount) {
        return Status::error(StatusCode::InvalidArgument, "VkNchSession: wrong number of driver bones");
    }
    if (!(in.dt > 0.0f) || !std::isfinite(in.dt)) {
        return Status::error(StatusCode::InvalidArgument, "VkNchSession: dt must be > 0");
    }
    GpuInstanceInput& g = I.staging;
    std::memset(&g, 0, sizeof(g));
    const bool reset = I.pendingReset[instance] != 0u;
    if (reset) {
        I.hasPrev[instance] = 0u;
        I.pendingReset[instance] = 0u;
    }
    computeRawFeatures(in.bones, I.hasPrev[instance] ? std::span<const BoneState>(I.prevBones[instance])
                                                     : std::span<const BoneState>{},
                       in.forces, in.dt, I.raw);
    normalizeFeatures(I.raw, I.model->featureMean, I.model->featureStd, std::span<float>(g.features, m.featureDim));
    const Quat q = normalize(in.bones[0].rotation);
    g.boneRotation[0] = q.x;
    g.boneRotation[1] = q.y;
    g.boneRotation[2] = q.z;
    g.boneRotation[3] = q.w;
    g.bonePosition[0] = in.bones[0].position.x;
    g.bonePosition[1] = in.bones[0].position.y;
    g.bonePosition[2] = in.bones[0].position.z;
    g.colliderCount = packColliders(in.colliders, g.colliders);
    g.reset = reset ? 1u : 0u;
    std::copy(in.bones.begin(), in.bones.end(), I.prevBones[instance].begin());
    I.hasPrev[instance] = 1u;
    const uint64_t off = (uint64_t(frameSlot) * I.desc.maxInstances + instance) * sizeof(GpuInstanceInput);
    return I.inputs.uploadHost(&g, sizeof(g), off);
}

void VkNchSession::resetInstance(uint32_t instance) noexcept {
    if (impl_ && instance < impl_->desc.maxInstances) {
        impl_->pendingReset[instance] = 1u;
    }
}

Status VkNchSession::recordDynamicsOnly(VkCommandBuffer cmd, uint32_t frameSlot, uint32_t instanceCount) {
    if (!impl_) {
        return Status::error(StatusCode::InvalidArgument, "VkNchSession: uninitialized");
    }
    Impl& I = *impl_;
    const NchModelMeta& m = I.model->meta;
    if (frameSlot >= I.desc.maxFramesInFlight || instanceCount == 0u || instanceCount > I.desc.maxInstances) {
        return Status::error(StatusCode::OutOfRange, "VkNchSession::recordStep: frame slot or instance count out of range");
    }
    I.arena.beginFrame(frameSlot);
    const uint64_t inBytes = uint64_t(I.desc.maxInstances) * sizeof(GpuInstanceInput);
    const auto inSlice = I.inputs.slice(uint64_t(frameSlot) * inBytes, inBytes);
    using B = cynnl::vk::InlineBinding;
    const auto nb = cynnl::vk::inlineInferBindings(I.network, true);
    const std::array<cynnl::vk::BufferSlice, 14> bufs{{
        inSlice, I.state.slice(), I.coeffNorm.slice(), I.restState.slice(), I.resets.slice(), I.evalDesc.slice(),
        nb[B::EncodingSlices], nb[B::GridLevels], nb[B::EncodingParamsFp16], nb[B::MlpLayers], nb[B::MlpFp16],
        nb[B::CoopLayers], nb[B::CoopWeights], nb[B::CoopBiases]}};
    const DynamicsPC pc{instanceCount, m.featureDim, m.stateDim, m.pcaRank, m.clampBound, 0u};
    if (Status s = I.kDynamics.bind(cmd, bufs, &pc, sizeof(pc), &I.arena); !s.ok()) {
        return s;
    }
    I.kDynamics.dispatch(cmd, instanceCount); // one 64-thread group per instance (cooperative MLP)
    I.ctx.barrierComputeToCompute(cmd);
    return Status::success();
}

Status VkNchSession::recordStep(VkCommandBuffer cmd, uint32_t frameSlot, uint32_t instanceCount) {
    if (Status s = recordDynamicsOnly(cmd, frameSlot, instanceCount); !s.ok()) {
        return s;
    }
    Impl& I = *impl_;
    const NchModel& md = *I.model;
    const NchModelMeta& m = md.meta;
    const uint64_t inBytes = uint64_t(I.desc.maxInstances) * sizeof(GpuInstanceInput);
    const auto inSlice = I.inputs.slice(uint64_t(frameSlot) * inBytes, inBytes);
    const ReconPC rpc{instanceCount, m.pointCount, m.pcaRank, I.desc.collisionPasses, m.collisionMargin,
                      md.triangleCount()};
    {
        const std::array<cynnl::vk::BufferSlice, 7> bufs{{inSlice, I.coeffNorm.slice(), I.coeffStd.slice(),
                                                          I.mean.slice(), I.basis.slice(), I.pinned.slice(),
                                                          I.positions.slice()}};
        if (Status s = I.kReconstruct.bind(cmd, bufs, &rpc, sizeof(rpc), &I.arena); !s.ok()) {
            return s;
        }
        I.kReconstruct.dispatch(cmd, divUp(m.pointCount, 64u), instanceCount);
        I.ctx.barrierComputeToCompute(cmd);
    }
    if (m.kind == ModelKind::Cloth) {
        const std::array<cynnl::vk::BufferSlice, 3> tb{{I.triangles.slice(), I.positions.slice(), I.triNormals.slice()}};
        if (Status s = I.kTriNormals.bind(cmd, tb, &rpc, sizeof(rpc), &I.arena); !s.ok()) {
            return s;
        }
        I.kTriNormals.dispatch(cmd, divUp(md.triangleCount(), 64u), instanceCount);
        I.ctx.barrierComputeToCompute(cmd);
        const std::array<cynnl::vk::BufferSlice, 5> nbufs{{inSlice, I.vtOffsets.slice(), I.vtList.slice(),
                                                           I.triNormals.slice(), I.normals.slice()}};
        if (Status s = I.kNormals.bind(cmd, nbufs, &rpc, sizeof(rpc), &I.arena); !s.ok()) {
            return s;
        }
        I.kNormals.dispatch(cmd, divUp(m.pointCount, 64u), instanceCount);
    } else {
        const HairPC hpc{instanceCount, m.guideCount, m.pointsPerGuide, I.strandCount, I.desc.collisionPasses,
                         m.collisionMargin, m.curlRadius, m.curlFrequency, m.clumpStrength, 0u};
        const std::array<cynnl::vk::BufferSlice, 2> tb{{I.positions.slice(), I.tangents.slice()}};
        if (Status s = I.kTangents.bind(cmd, tb, &hpc, sizeof(hpc), &I.arena); !s.ok()) {
            return s;
        }
        I.kTangents.dispatch(cmd, divUp(m.pointCount, 64u), instanceCount);
        if (I.strandCount > 0u) {
            const std::array<cynnl::vk::BufferSlice, 6> sb{{inSlice, I.positions.slice(), I.triangles.slice(),
                                                            I.roots.slice(), I.strandPositions.slice(),
                                                            I.strandTangents.slice()}};
            if (Status s = I.kStrands.bind(cmd, sb, &hpc, sizeof(hpc), &I.arena); !s.ok()) {
                return s;
            }
            I.kStrands.dispatch(cmd, divUp(I.strandCount, 64u), instanceCount);
        }
    }
    I.ctx.barrierComputeToCompute(cmd);
    return Status::success();
}

const NchModel& VkNchSession::model() const noexcept { return *impl_->model; }
uint32_t VkNchSession::maxInstances() const noexcept { return impl_->desc.maxInstances; }
uint32_t VkNchSession::pointCount() const noexcept { return impl_->model->meta.pointCount; }
uint32_t VkNchSession::strandCount() const noexcept { return impl_->strandCount; }
uint32_t VkNchSession::pointsPerStrand() const noexcept { return impl_->model->meta.pointsPerGuide; }
cynnl::vk::BufferSlice VkNchSession::positionsBuffer() const noexcept { return impl_->positions.slice(); }
cynnl::vk::BufferSlice VkNchSession::normalsBuffer() const noexcept {
    return impl_->normals.valid() ? impl_->normals.slice() : cynnl::vk::BufferSlice{};
}
cynnl::vk::BufferSlice VkNchSession::tangentsBuffer() const noexcept {
    return impl_->tangents.valid() ? impl_->tangents.slice() : cynnl::vk::BufferSlice{};
}
cynnl::vk::BufferSlice VkNchSession::strandPositionsBuffer() const noexcept {
    return impl_->strandPositions.valid() ? impl_->strandPositions.slice() : cynnl::vk::BufferSlice{};
}
cynnl::vk::BufferSlice VkNchSession::strandTangentsBuffer() const noexcept {
    return impl_->strandTangents.valid() ? impl_->strandTangents.slice() : cynnl::vk::BufferSlice{};
}
cynnl::vk::BufferSlice VkNchSession::coefficientsBuffer() const noexcept { return impl_->coeffNorm.slice(); }
cynnl::vk::BufferSlice VkNchSession::resetCountersBuffer() const noexcept { return impl_->resets.slice(); }
cynnl::vk::BufferSlice VkNchSession::positionsOf(uint32_t instance) const noexcept {
    return impl_->positions.slice(uint64_t(instance) * impl_->pointBytes(), impl_->pointBytes());
}
cynnl::vk::BufferSlice VkNchSession::strandPositionsOf(uint32_t instance) const noexcept {
    if (!impl_->strandPositions.valid()) {
        return {};
    }
    return impl_->strandPositions.slice(uint64_t(instance) * impl_->strandBytes(), impl_->strandBytes());
}
const cynnl::vk::VkNetwork& VkNchSession::network() const noexcept { return impl_->network; }

} // namespace cynch::vk

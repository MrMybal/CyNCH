// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT

#include "cynch/vk/vk_xpbd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace cynch::vk {

namespace {

struct XpbdPC {
    uint32_t instanceCount, particleCount, constraintCount, aeroElementCount, aeroArity, colorBegin, colorCount, driveBase;
    float h, damping, friction, collisionMargin, airDensity, dragCoefficient, liftCoefficient, maxSpeed, aeroWidth;
    uint32_t collisionPasses;
};
static_assert(sizeof(XpbdPC) == 72);

static_assert(sizeof(XpbdConstraint) == 20, "XpbdConstraint must match CynchConstraint");

} // namespace

struct VkXpbdSolver::Impl {
    cynnl::vk::VkContext ctx;
    XpbdParams params;
    VkXpbdDesc desc;
    uint32_t n = 0, C = 0, E = 0, arity = 0;
    float aeroWidth = 0.0f;
    std::vector<uint32_t> colorOffsets;
    bool aero = false;

    cynnl::vk::DescriptorArena arena;
    cynnl::vk::ComputeKernel kAero, kPredict, kSolve, kCollide, kFinalize;
    cynnl::vk::GpuBuffer drives; // host visible [slot][substep][instance]
    cynnl::vk::GpuBuffer invMass, restLocal, constraints, aeroElements, aeroOffsets, aeroList;
    cynnl::vk::GpuBuffer x, v, p, aeroForce, lambda, collided;
    std::vector<GpuXpbdDrive> scratch;
    std::vector<float> slotDt; // frame dt of each drive slot

    [[nodiscard]] std::array<cynnl::vk::BufferSlice, 13> bindings() const {
        return {{drives.slice(), invMass.slice(), restLocal.slice(), constraints.slice(), aeroElements.slice(),
                 aeroOffsets.slice(), aeroList.slice(), x.slice(), v.slice(), p.slice(), aeroForce.slice(),
                 lambda.slice(), collided.slice()}};
    }
};

VkXpbdSolver::VkXpbdSolver() = default;
VkXpbdSolver::~VkXpbdSolver() = default;
VkXpbdSolver::VkXpbdSolver(VkXpbdSolver&&) noexcept = default;
VkXpbdSolver& VkXpbdSolver::operator=(VkXpbdSolver&&) noexcept = default;

Result<VkXpbdSolver> VkXpbdSolver::create(const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool,
                                          const XpbdTopology& t, const XpbdParams& params, const VkXpbdDesc& desc) {
    if (!ctx.valid() || t.particleCount == 0u || desc.maxInstances == 0u || desc.driveSlots == 0u) {
        return Status::error(StatusCode::InvalidArgument, "VkXpbdSolver::create: invalid arguments");
    }
    if (params.substeps == 0u || params.iterations == 0u) {
        return Status::error(StatusCode::InvalidArgument, "VkXpbdSolver::create: substeps and iterations must be >= 1");
    }
    auto impl = std::make_unique<Impl>();
    Impl& I = *impl;
    I.ctx = ctx;
    I.params = params;
    I.desc = desc;
    I.n = t.particleCount;
    I.C = static_cast<uint32_t>(t.constraints.size());
    I.E = t.aeroElementCount();
    I.arity = t.aeroArity;
    I.aeroWidth = t.aeroWidth;
    I.colorOffsets = t.colorOffsets;
    I.aero = I.E > 0u && params.airDensity > 0.0f && (params.dragCoefficient > 0.0f || params.liftCoefficient > 0.0f);
    const uint32_t N = desc.maxInstances;

    cynnl::vk::DescriptorArenaDesc ad{};
    ad.frameSlots = 2u;
    ad.maxBuffersPerSet = 16u;
    ad.maxImagesPerSet = 1u;
    ad.setsPerPool = 4096u;
    auto arena = cynnl::vk::DescriptorArena::create(ctx, ad);
    if (!arena.ok()) {
        return arena.status();
    }
    I.arena = std::move(arena).value();

    const auto src = desc.shaderSource;
    auto kernel = [&](std::string_view name, cynnl::vk::ComputeKernel& dst) {
        auto k = makeKernel(ctx, src, name, 13u, sizeof(XpbdPC));
        if (!k.ok()) {
            return k.status();
        }
        dst = std::move(k).value();
        return Status::success();
    };
    if (Status s = kernel("cynch_xpbd_aero", I.kAero); !s.ok()) return s;
    if (Status s = kernel("cynch_xpbd_predict", I.kPredict); !s.ok()) return s;
    if (Status s = kernel("cynch_xpbd_solve", I.kSolve); !s.ok()) return s;
    if (Status s = kernel("cynch_xpbd_collide", I.kCollide); !s.ok()) return s;
    if (Status s = kernel("cynch_xpbd_finalize", I.kFinalize); !s.ok()) return s;

    auto drv = cynnl::vk::GpuBuffer::create(
        ctx, uint64_t(desc.driveSlots) * params.substeps * N * sizeof(GpuXpbdDrive), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!drv.ok()) {
        return drv.status();
    }
    I.drives = std::move(drv).value();

    auto dev = [&](cynnl::vk::GpuBuffer& dst, const void* data, uint64_t bytes) {
        auto b = createDeviceBuffer(ctx, queue, pool, data, bytes);
        if (!b.ok()) {
            return b.status();
        }
        dst = std::move(b).value();
        return Status::success();
    };
    if (Status s = dev(I.invMass, t.invMass.data(), I.n * sizeof(float)); !s.ok()) return s;
    if (Status s = dev(I.restLocal, t.restLocal.data(), I.n * sizeof(Vec3)); !s.ok()) return s;
    if (Status s = dev(I.constraints, t.constraints.data(), I.C * sizeof(XpbdConstraint)); !s.ok()) return s;
    if (Status s = dev(I.aeroElements, t.aeroElements.data(), t.aeroElements.size() * sizeof(uint32_t)); !s.ok()) return s;
    if (Status s = dev(I.aeroOffsets, t.particleAeroOffsets.data(), t.particleAeroOffsets.size() * sizeof(uint32_t)); !s.ok()) {
        return s;
    }
    if (Status s = dev(I.aeroList, t.particleAeroList.data(), t.particleAeroList.size() * sizeof(uint32_t)); !s.ok()) return s;
    const uint64_t pBytes = uint64_t(N) * I.n * 3u * sizeof(float);
    if (Status s = dev(I.x, nullptr, pBytes); !s.ok()) return s;
    if (Status s = dev(I.v, nullptr, pBytes); !s.ok()) return s;
    if (Status s = dev(I.p, nullptr, pBytes); !s.ok()) return s;
    if (Status s = dev(I.aeroForce, nullptr, uint64_t(N) * std::max(I.E, 1u) * 3u * sizeof(float)); !s.ok()) return s;
    if (Status s = dev(I.lambda, nullptr, uint64_t(N) * std::max(I.C, 1u) * sizeof(float)); !s.ok()) return s;
    if (Status s = dev(I.collided, nullptr, uint64_t(N) * I.n * sizeof(uint32_t)); !s.ok()) return s;
    static_assert(sizeof(Vec3) == 12, "Vec3 must be 3 packed floats");
    I.scratch.resize(params.substeps);
    I.slotDt.assign(desc.driveSlots, 1.0f / 60.0f);

    VkXpbdSolver s;
    s.impl_ = std::move(impl);
    return s;
}

Status VkXpbdSolver::setState(VkQueue queue, VkCommandPool pool, std::span<const Vec3> positions) {
    Impl& I = *impl_;
    if (positions.empty() || positions.size() % I.n != 0u || positions.size() / I.n > I.desc.maxInstances) {
        return Status::error(StatusCode::InvalidArgument, "VkXpbdSolver::setState: size is not instances x particles");
    }
    const uint64_t bytes = positions.size_bytes();
    auto stage = cynnl::vk::GpuBuffer::create(I.ctx, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stage.ok()) {
        return stage.status();
    }
    if (Status s = stage.value().uploadHost(positions.data(), bytes); !s.ok()) {
        return s;
    }
    return cynnl::vk::submitOneShot(I.ctx, queue, pool, [&](VkCommandBuffer cmd) {
        I.ctx.barrierComputeToTransfer(cmd);
        const VkBufferCopy copy{0u, 0u, bytes};
        I.ctx.table().vkCmdCopyBuffer(cmd, stage.value().handle(), I.x.handle(), 1u, &copy);
        I.ctx.table().vkCmdFillBuffer(cmd, I.v.handle(), 0u, VK_WHOLE_SIZE, 0u);
        I.ctx.barrierTransferToCompute(cmd);
    });
}

Status VkXpbdSolver::setFrameDrive(uint32_t slot, uint32_t instance, const Transform& bone0Prev, const Transform& bone0Cur,
                                   std::span<const Capsule> collidersPrev, std::span<const Capsule> collidersCur,
                                   const ExternalForces& forces, float time, float dt) {
    Impl& I = *impl_;
    if (slot >= I.desc.driveSlots || instance >= I.desc.maxInstances) {
        return Status::error(StatusCode::OutOfRange, "VkXpbdSolver::setFrameDrive: slot or instance out of range");
    }
    const uint32_t S = I.params.substeps;
    if (!(dt > 0.0f) || !std::isfinite(dt)) {
        return Status::error(StatusCode::InvalidArgument, "VkXpbdSolver::setFrameDrive: dt must be > 0");
    }
    I.slotDt[slot] = dt;
    const bool lerpColliders = collidersPrev.size() == collidersCur.size();
    for (uint32_t s = 0; s < S; ++s) {
        const float alpha = static_cast<float>(s + 1u) / static_cast<float>(S);
        const Transform bone = interpolate(bone0Prev, bone0Cur, alpha);
        GpuXpbdDrive& d = I.scratch[s];
        d = GpuXpbdDrive{};
        d.boneRotation[0] = bone.rotation.x;
        d.boneRotation[1] = bone.rotation.y;
        d.boneRotation[2] = bone.rotation.z;
        d.boneRotation[3] = bone.rotation.w;
        d.bonePosition[0] = bone.translation.x;
        d.bonePosition[1] = bone.translation.y;
        d.bonePosition[2] = bone.translation.z;
        d.bonePosition[3] = time - dt + alpha * dt;
        d.wind[0] = forces.wind.x;
        d.wind[1] = forces.wind.y;
        d.wind[2] = forces.wind.z;
        d.wind[3] = forces.turbulence;
        d.gravity[0] = forces.gravity.x;
        d.gravity[1] = forces.gravity.y;
        d.gravity[2] = forces.gravity.z;
        const uint32_t nc = static_cast<uint32_t>(std::min<size_t>(collidersCur.size(), kGpuMaxColliders));
        d.colliderCount = nc;
        for (uint32_t c = 0; c < nc; ++c) {
            Capsule cap = collidersCur[c];
            if (lerpColliders) {
                cap = {lerp(collidersPrev[c].a, collidersCur[c].a, alpha), lerp(collidersPrev[c].b, collidersCur[c].b, alpha),
                       collidersPrev[c].radius + (collidersCur[c].radius - collidersPrev[c].radius) * alpha};
            }
            d.colliders[c] = toGpu(cap);
        }
        const uint64_t off = ((uint64_t(slot) * S + s) * I.desc.maxInstances + instance) * sizeof(GpuXpbdDrive);
        if (Status st = I.drives.uploadHost(&d, sizeof(d), off); !st.ok()) {
            return st;
        }
    }
    return Status::success();
}

Status VkXpbdSolver::recordFrame(VkCommandBuffer cmd, uint32_t slot, uint32_t instanceCount) {
    Impl& I = *impl_;
    if (slot >= I.desc.driveSlots || instanceCount == 0u || instanceCount > I.desc.maxInstances) {
        return Status::error(StatusCode::OutOfRange, "VkXpbdSolver::recordFrame: slot or instance count out of range");
    }
    const XpbdParams& P = I.params;
    const uint32_t S = P.substeps;
    const auto bufs = I.bindings();
    XpbdPC pc{};
    pc.instanceCount = instanceCount;
    pc.particleCount = I.n;
    pc.constraintCount = I.C;
    pc.aeroElementCount = I.aero ? I.E : 0u;
    pc.aeroArity = I.arity;
    pc.damping = P.damping;
    pc.friction = P.friction;
    pc.collisionMargin = P.collisionMargin;
    pc.airDensity = P.airDensity;
    pc.dragCoefficient = P.dragCoefficient;
    pc.liftCoefficient = P.liftCoefficient;
    pc.maxSpeed = P.maxSpeed;
    pc.aeroWidth = I.aeroWidth;
    pc.collisionPasses = 2u;
    pc.h = I.slotDt[slot] / static_cast<float>(S);
    auto run = [&](cynnl::vk::ComputeKernel& k, uint32_t count) -> Status {
        if (Status s = k.bind(cmd, bufs, &pc, sizeof(pc), &I.arena); !s.ok()) {
            return s;
        }
        k.dispatch(cmd, divUp(std::max(count, 1u), 64u), instanceCount);
        I.ctx.barrierComputeToCompute(cmd);
        return Status::success();
    };
    for (uint32_t s = 0; s < S; ++s) {
        pc.driveBase = (slot * S + s) * I.desc.maxInstances;
        if (I.aero) {
            if (Status st = run(I.kAero, I.E); !st.ok()) return st;
        }
        if (Status st = run(I.kPredict, I.n); !st.ok()) return st;
        for (uint32_t it = 0; it < P.iterations; ++it) {
            for (size_t c = 0; c + 1u < I.colorOffsets.size(); ++c) {
                pc.colorBegin = I.colorOffsets[c];
                pc.colorCount = I.colorOffsets[c + 1u] - I.colorOffsets[c];
                if (pc.colorCount == 0u) {
                    continue;
                }
                if (Status st = run(I.kSolve, pc.colorCount); !st.ok()) return st;
            }
            if (Status st = run(I.kCollide, I.n); !st.ok()) return st;
        }
        if (Status st = run(I.kFinalize, I.n); !st.ok()) return st;
    }
    return Status::success();
}

cynnl::vk::BufferSlice VkXpbdSolver::positionsBuffer() const noexcept { return impl_->x.slice(); }
uint32_t VkXpbdSolver::particleCount() const noexcept { return impl_->n; }
uint32_t VkXpbdSolver::maxInstances() const noexcept { return impl_->desc.maxInstances; }
const XpbdParams& VkXpbdSolver::params() const noexcept { return impl_->params; }
uint32_t VkXpbdSolver::dispatchesPerFrame() const noexcept {
    const Impl& I = *impl_;
    const uint32_t colors = I.colorOffsets.empty() ? 0u : static_cast<uint32_t>(I.colorOffsets.size() - 1u);
    return I.params.substeps * ((I.aero ? 1u : 0u) + 2u + I.params.iterations * (colors + 1u));
}

} // namespace cynch::vk

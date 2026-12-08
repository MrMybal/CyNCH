// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT

#include "cynch/bake/dataset.hpp"

#include <cynnl/core/thread_pool.hpp>
#include <cynnl/core/types.hpp>

#include <algorithm>

namespace cynch::bake {

Result<BakeAssets> makeClothAssets(const ClothAssetDesc& desc, const XpbdParams& params) {
    BakeAssets a;
    a.kind = ModelKind::Cloth;
    a.cloth = makeCape(desc);
    a.topology = buildClothTopology(a.cloth, params);
    a.drivers = driverBonesFor(ModelKind::Cloth);
    a.colliders = defaultBodyColliders();
    a.settledLocal = a.cloth.restLocal;
    return a;
}

Result<BakeAssets> makeHairAssets(const HairAssetDesc& desc, const XpbdParams& params) {
    BakeAssets a;
    a.kind = ModelKind::Hair;
    a.hair = makeHair(desc);
    a.topology = buildHairTopology(a.hair, params);
    a.drivers = driverBonesFor(ModelKind::Hair);
    a.colliders = defaultBodyColliders();
    a.settledLocal = a.hair.restLocal;
    return a;
}

std::vector<Capsule> sequenceColliders(const BakeAssets& assets, const MotionSequence& motion, uint32_t f) {
    return collidersWorld(assets.colliders, motion.poses[std::min(f, motion.frameCount() - 1u)]);
}

Status settleRest(BakeAssets& assets, const XpbdParams& params, float seconds) {
    XpbdParams p = params;
    p.damping = std::max(params.damping, 3.0f);
    auto solver = XpbdSolver::create(assets.topology, p);
    if (!solver.ok()) {
        return solver.status();
    }
    XpbdSolver& s = solver.value();
    RigPose pose; // identity bones at the origin, offsets of the rig
    {
        MotionDesc md;
        md.scenario = MotionScenario::Idle;
        md.frameCount = 1;
        md.seed = 1;
        MotionSequence m = generateMotion(md);
        // Recentre: pelvis at the origin, identity rotation, children at their rest offsets.
        const Transform inv{conjugate(m.poses[0].bones[0].rotation),
                            rotateInv(m.poses[0].bones[0].rotation, -m.poses[0].bones[0].translation)};
        for (uint32_t b = 0; b < static_cast<uint32_t>(RigBone::Count); ++b) {
            pose.bones[b] = inv * m.poses[0].bones[b];
        }
    }
    const Transform bone0 = pose.bones[static_cast<uint32_t>(assets.drivers[0])];
    const std::vector<Capsule> colliders = collidersWorld(assets.colliders, pose);
    ExternalForces still;
    s.reset(bone0);
    const float dt = 1.0f / 60.0f;
    const uint32_t frames = static_cast<uint32_t>(seconds / dt);
    for (uint32_t f = 0; f < frames; ++f) {
        s.step(bone0, bone0, colliders, colliders, still, static_cast<float>(f) * dt, dt);
    }
    const auto x = s.positions();
    assets.settledLocal.resize(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        assets.settledLocal[i] = bone0.applyInv(x[i]);
    }
    // Pinned points are exactly at their rest position.
    for (uint32_t i : assets.topology.pinned) {
        assets.settledLocal[i] = assets.topology.restLocal[i];
    }
    return Status::success();
}

Vec3 SequenceData::localPoint(const BakeAssets& assets, uint32_t f, uint32_t p) const noexcept {
    const size_t o = (static_cast<size_t>(f) * pointCount + p) * 3u;
    const Vec3& r = assets.settledLocal[p];
    return {r.x + cynnl::halfBitsToFloat(displacement[o]), r.y + cynnl::halfBitsToFloat(displacement[o + 1u]),
            r.z + cynnl::halfBitsToFloat(displacement[o + 2u])};
}

void computeSequenceFeatures(const BakeAssets& assets, SequenceData& seq) {
    const uint32_t frames = seq.frameCount();
    const uint32_t B = static_cast<uint32_t>(assets.drivers.size());
    const FeatureLayout lay{B, 1u};
    seq.featureDim = lay.featureDim();
    seq.rawFeatures.assign(static_cast<size_t>(frames) * seq.featureDim, 0.0f);
    std::vector<BoneState> cur(B), prev(B);
    for (uint32_t f = 0; f < frames; ++f) {
        driverBoneStates(seq.motion, assets.drivers, f, cur);
        computeRawFeatures(cur, f > 0 ? std::span<const BoneState>(prev) : std::span<const BoneState>{},
                           seq.motion.forces[f], seq.motion.desc.dt,
                           std::span<float>(&seq.rawFeatures[static_cast<size_t>(f) * seq.featureDim], seq.featureDim));
        prev = cur;
    }
}

void storeFrame(const BakeAssets& assets, SequenceData& seq, uint32_t frame, std::span<const Vec3> world) {
    const Transform bone0 = seq.motion.poses[frame].bones[static_cast<uint32_t>(assets.drivers[0])];
    const uint32_t P = seq.pointCount;
    uint16_t* dst = &seq.displacement[static_cast<size_t>(frame) * P * 3u];
    for (uint32_t p = 0; p < P; ++p) {
        const Vec3 d = bone0.applyInv(world[p]) - assets.settledLocal[p];
        dst[3u * p] = cynnl::floatToHalfBits(d.x);
        dst[3u * p + 1u] = cynnl::floatToHalfBits(d.y);
        dst[3u * p + 2u] = cynnl::floatToHalfBits(d.z);
    }
}

Result<SequenceData> simulateSequenceCpu(const BakeAssets& assets, const XpbdParams& params, const MotionDesc& md) {
    auto solver = XpbdSolver::create(assets.topology, params);
    if (!solver.ok()) {
        return solver.status();
    }
    XpbdSolver& s = solver.value();
    SequenceData seq;
    seq.motion = generateMotion(md);
    seq.pointCount = assets.pointCount();
    const uint32_t frames = seq.frameCount();
    seq.displacement.assign(static_cast<size_t>(frames) * seq.pointCount * 3u, 0u);
    computeSequenceFeatures(assets, seq);

    const uint32_t b0 = static_cast<uint32_t>(assets.drivers[0]);
    {
        const Transform t0 = seq.motion.poses[0].bones[b0];
        auto x = s.positionsMutable();
        for (uint32_t i = 0; i < seq.pointCount; ++i) {
            x[i] = t0.apply(assets.settledLocal[i]);
        }
        auto v = s.velocitiesMutable();
        std::fill(v.begin(), v.end(), Vec3{});
    }
    storeFrame(assets, seq, 0, s.positions());
    std::vector<Capsule> prevC = sequenceColliders(assets, seq.motion, 0);
    for (uint32_t f = 1; f < frames; ++f) {
        std::vector<Capsule> curC = sequenceColliders(assets, seq.motion, f);
        s.step(seq.motion.poses[f - 1u].bones[b0], seq.motion.poses[f].bones[b0], prevC, curC, seq.motion.forces[f],
               static_cast<float>(f) * md.dt, md.dt);
        storeFrame(assets, seq, f, s.positions());
        prevC.swap(curC);
    }
    return seq;
}

SequencePcaSource::SequencePcaSource(const BakeAssets& assets, std::span<const SequenceData> sequences)
    : assets_(&assets), seqs_(sequences), dim_(assets.pointCount() * 3u) {
    for (uint32_t s = 0; s < sequences.size(); ++s) {
        for (uint32_t f = 0; f < sequences[s].frameCount(); ++f) {
            seqOf_.push_back(s);
            frameOf_.push_back(f);
        }
    }
    count_ = static_cast<uint32_t>(seqOf_.size());
}

void SequencePcaSource::read(uint32_t sample, uint32_t begin, uint32_t end, float* out) const {
    const SequenceData& sq = seqs_[seqOf_[sample]];
    const uint16_t* src = &sq.displacement[static_cast<size_t>(frameOf_[sample]) * dim_];
    for (uint32_t d = begin; d < end; ++d) {
        const Vec3& r = assets_->settledLocal[d / 3u];
        out[d - begin] = r[static_cast<int>(d % 3u)] + cynnl::halfBitsToFloat(src[d]);
    }
}

} // namespace cynch::bake

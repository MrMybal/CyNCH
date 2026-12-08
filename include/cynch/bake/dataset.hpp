// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT
//
// Training data: XPBD simulation of animated, wind-driven sequences of the built-in assets, stored
// compactly (FP16 displacements in the bone 0 frame) with the raw network features of every frame.

#pragma once

#include "cynch/core/features.hpp"
#include "cynch/core/pca.hpp"
#include "cynch/core/rig.hpp"
#include "cynch/core/types.hpp"
#include "cynch/core/xpbd.hpp"

#include <cynnl/core/host_allocator.hpp>

#include <cstdint>
#include <span>
#include <vector>

namespace cynch::bake {

// Asset + simulation topology + rig binding of one model kind.
struct BakeAssets {
    ModelKind kind = ModelKind::Cloth;
    ClothAsset cloth;                 // kind == Cloth
    HairAsset hair;                   // kind == Hair
    XpbdTopology topology;
    std::vector<RigBone> drivers;     // driver bones (bone 0 first)
    std::vector<ColliderDef> colliders;
    std::vector<Vec3> settledLocal;   // rest state after settling, bone 0 frame

    [[nodiscard]] uint32_t pointCount() const noexcept { return topology.particleCount; }
    [[nodiscard]] FeatureLayout layout(uint32_t stateDim) const noexcept {
        return FeatureLayout{static_cast<uint32_t>(drivers.size()), stateDim};
    }
};

[[nodiscard]] Result<BakeAssets> makeClothAssets(const ClothAssetDesc& desc, const XpbdParams& params);
[[nodiscard]] Result<BakeAssets> makeHairAssets(const HairAssetDesc& desc, const XpbdParams& params);

// Simulates `seconds` of a still character in still air and stores the settled positions in
// assets.settledLocal (every sequence starts from this state).
[[nodiscard]] Status settleRest(BakeAssets& assets, const XpbdParams& params, float seconds = 3.0f);

struct SequenceData {
    MotionSequence motion;
    uint32_t pointCount = 0;
    uint32_t featureDim = 0;
    std::vector<float> rawFeatures;          // frames x featureDim
    cynnl::Vector<uint16_t> displacement;    // frames x 3 * pointCount (FP16, local - settledLocal)
    std::vector<float> coeffNorm;            // frames x K (filled after the PCA)

    [[nodiscard]] uint32_t frameCount() const noexcept { return motion.frameCount(); }
    // Local (bone 0 frame) position of point p at frame f.
    [[nodiscard]] Vec3 localPoint(const BakeAssets& assets, uint32_t f, uint32_t p) const noexcept;
};

// Fills raw features of every frame of `seq.motion` (driver bones, wind, gravity).
void computeSequenceFeatures(const BakeAssets& assets, SequenceData& seq);

// Stores the XPBD positions of frame f (world) as FP16 local displacements.
void storeFrame(const BakeAssets& assets, SequenceData& seq, uint32_t frame, std::span<const Vec3> worldPositions);

// Full CPU XPBD simulation of one sequence (features included).
[[nodiscard]] Result<SequenceData> simulateSequenceCpu(const BakeAssets& assets, const XpbdParams& params,
                                                       const MotionDesc& motion);

// World colliders of frame f of a sequence.
[[nodiscard]] std::vector<Capsule> sequenceColliders(const BakeAssets& assets, const MotionSequence& motion, uint32_t f);

// PCA source over every frame of a set of sequences (local positions, float).
class SequencePcaSource final : public IPcaSource {
public:
    SequencePcaSource(const BakeAssets& assets, std::span<const SequenceData> sequences);
    [[nodiscard]] uint32_t dim() const noexcept override { return dim_; }
    [[nodiscard]] uint32_t count() const noexcept override { return count_; }
    void read(uint32_t sample, uint32_t begin, uint32_t end, float* out) const override;

private:
    const BakeAssets* assets_;
    std::span<const SequenceData> seqs_;
    std::vector<uint32_t> seqOf_, frameOf_;
    uint32_t dim_ = 0, count_ = 0;
};

} // namespace cynch::bake

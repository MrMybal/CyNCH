// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT
//
// .cynch model: reduced space (mean + FP16 PCA basis), feature normalisation, topology, training rig
// colliders and the recurrent CyNNL network. Versioned binary format protected by CRC32; no Vulkan.
//
// File layout (little-endian):
//   64-byte header  : magic "CYNCH\0\r\n", formatVersion, flags, sectionCount, headerSize (64),
//                     totalFileSize, payloadCrc32 (bytes [64, total)), headerCrc32 (bytes [0, 36))
//   section table   : sectionCount x 32 bytes {tag, flags, offset, byteSize, crc32, reserved}
//   payloads        : 64-byte aligned, non-overlapping, after the table
// Sections: META (128-byte NchModelMetaPod), NORM, MEAN, BASE, TOPO, RIG , NNET (a .cynnl image).

#pragma once

#include "cynch/core/rig.hpp"
#include "cynch/core/types.hpp"

#include <cynnl/core/host_allocator.hpp>
#include <cynnl/core/network.hpp>

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace cynch {

inline constexpr uint32_t kCynchFormatVersion = 1u;
inline constexpr uint64_t kCynchSectionAlignment = 64ull;
inline constexpr uint64_t kCynchMaxFileSize = 2ull << 30;

struct CynchFileHeader {
    char magic[8];          // "CYNCH\0\r\n"
    uint32_t formatVersion; // kCynchFormatVersion
    uint32_t flags;         // 0
    uint32_t sectionCount;
    uint32_t headerSize;    // 64
    uint64_t totalFileSize;
    uint32_t payloadCrc32;
    uint32_t headerCrc32;
    uint8_t reserved[24];
};
static_assert(sizeof(CynchFileHeader) == 64, "CynchFileHeader must be 64 bytes");

struct CynchSectionEntry {
    char tag[4];
    uint32_t flags;
    uint64_t offset;
    uint64_t byteSize;
    uint32_t crc32;
    uint32_t reserved;
};
static_assert(sizeof(CynchSectionEntry) == 32, "CynchSectionEntry must be 32 bytes");

struct NchModelMeta {
    ModelKind kind = ModelKind::Cloth;
    uint32_t pointCount = 0;      // cloth vertices or guide points (guides * pointsPerGuide)
    uint32_t guideCount = 0;      // hair only
    uint32_t pointsPerGuide = 0;  // hair only
    uint32_t pcaRank = 0;         // K
    uint32_t stateDim = 0;        // Z (<= K)
    uint32_t driverBoneCount = 1;
    uint32_t featureDim = 0;
    uint32_t inputDim = 0;
    uint32_t renderStrandCount = 0; // hair: default number of rendered strands
    uint32_t trainFrames = 0;
    float clampBound = 4.0f;
    float dt = 1.0f / 60.0f;
    float collisionMargin = 0.01f;
    float curlRadius = 0.0f;      // hair: helix radius at the tip (m)
    float curlFrequency = 0.0f;   // hair: helix turns over the strand
    float clumpStrength = 0.0f;   // hair: [0, 1] pull toward the nearest guide at the tip
    float strandJitter = 0.0f;    // hair: root jitter as a fraction of the guide spread
    float validationErrorCm = 0.0f; // mean point error vs XPBD on unseen sequences, at bake time
    float explainedVariance = 0.0f; // PCA explained variance ratio
};

struct NchModel {
    NchModelMeta meta{};
    std::vector<float> featureMean;      // featureDim
    std::vector<float> featureStd;       // featureDim
    std::vector<float> coeffStd;         // K
    std::vector<float> restState;        // Z (normalised coefficients of the settled rest pose)
    cynnl::Vector<float> mean;           // 3 * pointCount, bone 0 frame
    cynnl::Vector<uint16_t> basisHalf;   // pointCount * K * 4 halves: [point][k] = (x, y, z, 0)
    std::vector<uint32_t> triangles;     // cloth triangles, or hair scalp triangles (guide indices)
    std::vector<uint32_t> pinned;        // point indices attached to bone 0
    std::vector<ColliderDef> rigColliders; // colliders of the training rig (reference for hosts)
    cynnl::CpuNetwork network;

    [[nodiscard]] Status validate() const;
    [[nodiscard]] uint32_t triangleCount() const noexcept { return static_cast<uint32_t>(triangles.size() / 3u); }
};

[[nodiscard]] Result<std::vector<uint8_t>> serializeModel(const NchModel& model);
[[nodiscard]] Result<NchModel> deserializeModel(std::span<const uint8_t> bytes);
// Atomic save (temporary file + rename).
[[nodiscard]] Status saveModel(const NchModel& model, const std::filesystem::path& path);
[[nodiscard]] Result<NchModel> loadModel(const std::filesystem::path& path);

} // namespace cynch

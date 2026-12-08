// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT

#include "cynch/core/format.hpp"

#include "cynch/core/features.hpp"

#include <cynnl/core/serializer.hpp>
#include <cynnl/core/types.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <string>

namespace cynch {

static_assert(std::endian::native == std::endian::little, ".cynch requires a little-endian host");

namespace {

constexpr char kMagic[8] = {'C', 'Y', 'N', 'C', 'H', '\0', '\r', '\n'};

struct MetaPod {
    uint32_t kind, pointCount, guideCount, pointsPerGuide, pcaRank, stateDim, driverBoneCount, featureDim,
        inputDim, renderStrandCount, trainFrames, triangleCount, pinnedCount, colliderCount;
    float clampBound, dt, collisionMargin, curlRadius, curlFrequency, clumpStrength, strandJitter,
        validationErrorCm, explainedVariance;
    uint32_t reserved[9];
};
static_assert(sizeof(MetaPod) == 128, "MetaPod must be 128 bytes");

struct ColliderPod {
    uint32_t bone;
    float a[3];
    float b[3];
    float radius;
};
static_assert(sizeof(ColliderPod) == 32, "ColliderPod must be 32 bytes");

constexpr std::array<const char*, 7> kTags = {"META", "NORM", "MEAN", "BASE", "TOPO", "RIG ", "NNET"};

uint32_t crc(std::span<const uint8_t> d) noexcept { return cynnl::crc32(d); }

template <typename T>
void appendPod(std::vector<uint8_t>& out, const T* data, size_t count) {
    const size_t bytes = sizeof(T) * count;
    const size_t at = out.size();
    out.resize(at + bytes);
    if (bytes > 0) {
        std::memcpy(out.data() + at, data, bytes);
    }
}

bool allFinite(std::span<const float> v) noexcept {
    return std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
}

Status invalid(const std::string& m) { return Status::error(StatusCode::InvalidFormat, ".cynch: " + m); }

} // namespace

Status NchModel::validate() const {
    const NchModelMeta& m = meta;
    if (m.kind != ModelKind::Cloth && m.kind != ModelKind::Hair) return invalid("unknown model kind");
    if (m.pointCount == 0 || m.pcaRank == 0 || m.stateDim == 0 || m.stateDim > m.pcaRank) {
        return invalid("invalid point count, rank or state dimension");
    }
    if (m.driverBoneCount == 0 || m.driverBoneCount > kMaxDriverBones) return invalid("invalid driver bone count");
    const FeatureLayout lay{m.driverBoneCount, m.stateDim};
    if (m.featureDim != lay.featureDim() || m.inputDim != lay.inputDim()) return invalid("inconsistent feature dimensions");
    if (m.kind == ModelKind::Hair && (m.guideCount == 0 || m.pointsPerGuide < 3 || m.guideCount * m.pointsPerGuide != m.pointCount)) {
        return invalid("inconsistent hair guide layout");
    }
    if (!(m.clampBound > 0.0f) || !(m.dt > 0.0f) || !std::isfinite(m.collisionMargin) || m.collisionMargin < 0.0f) {
        return invalid("invalid clamp bound, dt or collision margin");
    }
    if (featureMean.size() != m.featureDim || featureStd.size() != m.featureDim || coeffStd.size() != m.pcaRank ||
        restState.size() != m.stateDim) {
        return invalid("NORM section sizes do not match META");
    }
    if (!allFinite(featureMean) || !allFinite(featureStd) || !allFinite(coeffStd) || !allFinite(restState)) {
        return invalid("non-finite normalisation values");
    }
    if (std::any_of(featureStd.begin(), featureStd.end(), [](float s) { return !(s > 0.0f); }) ||
        std::any_of(coeffStd.begin(), coeffStd.end(), [](float s) { return !(s > 0.0f); })) {
        return invalid("standard deviations must be > 0");
    }
    if (mean.size() != static_cast<size_t>(m.pointCount) * 3u) return invalid("MEAN size does not match META");
    if (!allFinite(std::span<const float>(mean.data(), mean.size()))) return invalid("non-finite mean shape");
    if (basisHalf.size() != static_cast<size_t>(m.pointCount) * m.pcaRank * 4u) return invalid("BASE size does not match META");
    if (triangles.size() % 3u != 0u) return invalid("triangle list is not a multiple of 3");
    const uint32_t triLimit = m.kind == ModelKind::Cloth ? m.pointCount : m.guideCount;
    for (uint32_t i : triangles) {
        if (i >= triLimit) return invalid("triangle index out of range");
    }
    for (uint32_t i : pinned) {
        if (i >= m.pointCount) return invalid("pinned index out of range");
    }
    for (const ColliderDef& c : rigColliders) {
        if (c.bone >= static_cast<uint32_t>(RigBone::Count) || !isFinite(c.a) || !isFinite(c.b) || !(c.radius >= 0.0f)) {
            return invalid("invalid rig collider");
        }
    }
    if (network.inputDim() != m.inputDim || network.outputDim() != m.pcaRank || network.networkCount() != 1u) {
        return invalid("network dimensions do not match META");
    }
    return Status::success();
}

Result<std::vector<uint8_t>> serializeModel(const NchModel& model) {
    if (Status s = model.validate(); !s.ok()) {
        return s;
    }
    const NchModelMeta& m = model.meta;
    std::array<std::vector<uint8_t>, kTags.size()> payload;

    MetaPod pod{};
    pod.kind = static_cast<uint32_t>(m.kind);
    pod.pointCount = m.pointCount;
    pod.guideCount = m.guideCount;
    pod.pointsPerGuide = m.pointsPerGuide;
    pod.pcaRank = m.pcaRank;
    pod.stateDim = m.stateDim;
    pod.driverBoneCount = m.driverBoneCount;
    pod.featureDim = m.featureDim;
    pod.inputDim = m.inputDim;
    pod.renderStrandCount = m.renderStrandCount;
    pod.trainFrames = m.trainFrames;
    pod.triangleCount = model.triangleCount();
    pod.pinnedCount = static_cast<uint32_t>(model.pinned.size());
    pod.colliderCount = static_cast<uint32_t>(model.rigColliders.size());
    pod.clampBound = m.clampBound;
    pod.dt = m.dt;
    pod.collisionMargin = m.collisionMargin;
    pod.curlRadius = m.curlRadius;
    pod.curlFrequency = m.curlFrequency;
    pod.clumpStrength = m.clumpStrength;
    pod.strandJitter = m.strandJitter;
    pod.validationErrorCm = m.validationErrorCm;
    pod.explainedVariance = m.explainedVariance;
    appendPod(payload[0], &pod, 1);

    appendPod(payload[1], model.featureMean.data(), model.featureMean.size());
    appendPod(payload[1], model.featureStd.data(), model.featureStd.size());
    appendPod(payload[1], model.coeffStd.data(), model.coeffStd.size());
    appendPod(payload[1], model.restState.data(), model.restState.size());
    appendPod(payload[2], model.mean.data(), model.mean.size());
    appendPod(payload[3], model.basisHalf.data(), model.basisHalf.size());
    appendPod(payload[4], model.triangles.data(), model.triangles.size());
    appendPod(payload[4], model.pinned.data(), model.pinned.size());
    for (const ColliderDef& c : model.rigColliders) {
        const ColliderPod cp{c.bone, {c.a.x, c.a.y, c.a.z}, {c.b.x, c.b.y, c.b.z}, c.radius};
        appendPod(payload[5], &cp, 1);
    }
    auto net = cynnl::serializeNetwork(model.network, cynnl::SaveFlags::Default);
    if (!net.ok()) {
        return net.status();
    }
    payload[6] = std::move(net).value();

    const uint32_t sectionCount = static_cast<uint32_t>(kTags.size());
    uint64_t cursor = cynnl::alignUp64(sizeof(CynchFileHeader) + sectionCount * sizeof(CynchSectionEntry), kCynchSectionAlignment);
    std::array<CynchSectionEntry, kTags.size()> table{};
    for (uint32_t i = 0; i < sectionCount; ++i) {
        std::memcpy(table[i].tag, kTags[i], 4);
        table[i].offset = cursor;
        table[i].byteSize = payload[i].size();
        table[i].crc32 = crc(payload[i]);
        cursor = cynnl::alignUp64(cursor + payload[i].size(), kCynchSectionAlignment);
    }
    const uint64_t total = cursor;
    std::vector<uint8_t> out(total, 0u);
    std::memcpy(out.data() + sizeof(CynchFileHeader), table.data(), sizeof(CynchSectionEntry) * sectionCount);
    for (uint32_t i = 0; i < sectionCount; ++i) {
        if (!payload[i].empty()) {
            std::memcpy(out.data() + table[i].offset, payload[i].data(), payload[i].size());
        }
    }
    CynchFileHeader h{};
    std::memcpy(h.magic, kMagic, 8);
    h.formatVersion = kCynchFormatVersion;
    h.flags = 0;
    h.sectionCount = sectionCount;
    h.headerSize = sizeof(CynchFileHeader);
    h.totalFileSize = total;
    h.payloadCrc32 = crc(std::span<const uint8_t>(out.data() + sizeof(CynchFileHeader), total - sizeof(CynchFileHeader)));
    std::memcpy(out.data(), &h, sizeof(h));
    h.headerCrc32 = crc(std::span<const uint8_t>(out.data(), 36));
    std::memcpy(out.data(), &h, sizeof(h));
    return out;
}

Result<NchModel> deserializeModel(std::span<const uint8_t> bytes) {
    if (bytes.size() < sizeof(CynchFileHeader)) return invalid("file too small");
    CynchFileHeader h{};
    std::memcpy(&h, bytes.data(), sizeof(h));
    if (std::memcmp(h.magic, kMagic, 8) != 0) return invalid("bad magic");
    if (h.formatVersion != kCynchFormatVersion) return invalid("unsupported format version " + std::to_string(h.formatVersion));
    if (h.headerSize != sizeof(CynchFileHeader) || h.totalFileSize != bytes.size() || h.flags != 0u) {
        return invalid("inconsistent header");
    }
    if (std::any_of(std::begin(h.reserved), std::end(h.reserved), [](uint8_t b) { return b != 0u; })) {
        return invalid("non-zero reserved header bytes");
    }
    if (crc(bytes.subspan(0, 36)) != h.headerCrc32) {
        return Status::error(StatusCode::ChecksumMismatch, ".cynch: header CRC32 mismatch");
    }
    if (crc(bytes.subspan(sizeof(CynchFileHeader))) != h.payloadCrc32) {
        return Status::error(StatusCode::ChecksumMismatch, ".cynch: payload CRC32 mismatch");
    }
    if (h.sectionCount != kTags.size()) return invalid("unexpected section count");
    const uint64_t tableEnd = sizeof(CynchFileHeader) + static_cast<uint64_t>(h.sectionCount) * sizeof(CynchSectionEntry);
    if (tableEnd > bytes.size()) return invalid("section table out of bounds");
    std::array<std::span<const uint8_t>, kTags.size()> sec;
    std::array<bool, kTags.size()> seen{};
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    for (uint32_t i = 0; i < h.sectionCount; ++i) {
        CynchSectionEntry e{};
        std::memcpy(&e, bytes.data() + sizeof(CynchFileHeader) + i * sizeof(CynchSectionEntry), sizeof(e));
        int idx = -1;
        for (size_t t = 0; t < kTags.size(); ++t) {
            if (std::memcmp(e.tag, kTags[t], 4) == 0) idx = static_cast<int>(t);
        }
        if (idx < 0) return invalid("unknown section tag");
        if (seen[static_cast<size_t>(idx)]) return invalid("duplicate section");
        if (e.flags != 0u || e.reserved != 0u) return invalid("non-zero section flags");
        if (e.offset % kCynchSectionAlignment != 0u || e.offset < tableEnd || e.byteSize > bytes.size() ||
            e.offset > bytes.size() - e.byteSize) {
            return invalid("section out of bounds or misaligned");
        }
        for (const auto& r : ranges) {
            if (e.byteSize > 0 && r.second > 0 && e.offset < r.first + r.second && r.first < e.offset + e.byteSize) {
                return invalid("overlapping sections");
            }
        }
        ranges.emplace_back(e.offset, e.byteSize);
        sec[static_cast<size_t>(idx)] = bytes.subspan(e.offset, e.byteSize);
        if (crc(sec[static_cast<size_t>(idx)]) != e.crc32) {
            return Status::error(StatusCode::ChecksumMismatch, std::string(".cynch: section CRC32 mismatch (") +
                                                                   std::string(e.tag, 4) + ")");
        }
        seen[static_cast<size_t>(idx)] = true;
    }

    if (sec[0].size() != sizeof(MetaPod)) return invalid("META size");
    MetaPod pod{};
    std::memcpy(&pod, sec[0].data(), sizeof(pod));
    if (std::any_of(std::begin(pod.reserved), std::end(pod.reserved), [](uint32_t r) { return r != 0u; })) {
        return invalid("non-zero META reserved fields");
    }
    if (pod.featureDim > 1024u || pod.pcaRank > 1024u || pod.stateDim > 1024u || pod.pointCount > (1u << 26) ||
        pod.triangleCount > (1u << 26) || pod.pinnedCount > (1u << 26) || pod.colliderCount > 4096u) {
        return invalid("META dimensions out of range");
    }

    NchModel m;
    NchModelMeta& meta = m.meta;
    meta.kind = static_cast<ModelKind>(pod.kind);
    meta.pointCount = pod.pointCount;
    meta.guideCount = pod.guideCount;
    meta.pointsPerGuide = pod.pointsPerGuide;
    meta.pcaRank = pod.pcaRank;
    meta.stateDim = pod.stateDim;
    meta.driverBoneCount = pod.driverBoneCount;
    meta.featureDim = pod.featureDim;
    meta.inputDim = pod.inputDim;
    meta.renderStrandCount = pod.renderStrandCount;
    meta.trainFrames = pod.trainFrames;
    meta.clampBound = pod.clampBound;
    meta.dt = pod.dt;
    meta.collisionMargin = pod.collisionMargin;
    meta.curlRadius = pod.curlRadius;
    meta.curlFrequency = pod.curlFrequency;
    meta.clumpStrength = pod.clumpStrength;
    meta.strandJitter = pod.strandJitter;
    meta.validationErrorCm = pod.validationErrorCm;
    meta.explainedVariance = pod.explainedVariance;

    const size_t F = pod.featureDim, K = pod.pcaRank, Z = pod.stateDim;
    if (sec[1].size() != sizeof(float) * (2u * F + K + Z)) return invalid("NORM size");
    const float* nf = reinterpret_cast<const float*>(sec[1].data());
    std::vector<float> norm(nf, nf + (2u * F + K + Z));
    m.featureMean.assign(norm.begin(), norm.begin() + static_cast<ptrdiff_t>(F));
    m.featureStd.assign(norm.begin() + static_cast<ptrdiff_t>(F), norm.begin() + static_cast<ptrdiff_t>(2u * F));
    m.coeffStd.assign(norm.begin() + static_cast<ptrdiff_t>(2u * F), norm.begin() + static_cast<ptrdiff_t>(2u * F + K));
    m.restState.assign(norm.begin() + static_cast<ptrdiff_t>(2u * F + K), norm.end());

    if (sec[2].size() != sizeof(float) * 3u * pod.pointCount) return invalid("MEAN size");
    m.mean.resize(static_cast<size_t>(pod.pointCount) * 3u);
    std::memcpy(m.mean.data(), sec[2].data(), sec[2].size());

    if (sec[3].size() != sizeof(uint16_t) * 4u * static_cast<size_t>(pod.pointCount) * K) return invalid("BASE size");
    m.basisHalf.resize(static_cast<size_t>(pod.pointCount) * K * 4u);
    std::memcpy(m.basisHalf.data(), sec[3].data(), sec[3].size());

    if (sec[4].size() != sizeof(uint32_t) * (3u * static_cast<size_t>(pod.triangleCount) + pod.pinnedCount)) {
        return invalid("TOPO size");
    }
    m.triangles.resize(3u * static_cast<size_t>(pod.triangleCount));
    m.pinned.resize(pod.pinnedCount);
    std::memcpy(m.triangles.data(), sec[4].data(), m.triangles.size() * sizeof(uint32_t));
    std::memcpy(m.pinned.data(), sec[4].data() + m.triangles.size() * sizeof(uint32_t), m.pinned.size() * sizeof(uint32_t));

    if (sec[5].size() != sizeof(ColliderPod) * pod.colliderCount) return invalid("RIG size");
    for (uint32_t i = 0; i < pod.colliderCount; ++i) {
        ColliderPod cp{};
        std::memcpy(&cp, sec[5].data() + i * sizeof(ColliderPod), sizeof(cp));
        m.rigColliders.push_back({cp.bone, {cp.a[0], cp.a[1], cp.a[2]}, {cp.b[0], cp.b[1], cp.b[2]}, cp.radius});
    }

    auto net = cynnl::deserializeNetwork(sec[6]);
    if (!net.ok()) {
        return Status::error(net.status().code, ".cynch: NNET: " + net.status().message);
    }
    m.network = std::move(net).value();
    if (Status s = m.validate(); !s.ok()) {
        return s;
    }
    return m;
}

Status saveModel(const NchModel& model, const std::filesystem::path& path) {
    auto bytes = serializeModel(model);
    if (!bytes.ok()) {
        return bytes.status();
    }
    std::filesystem::path tmp = path;
    tmp += ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) {
            return Status::error(StatusCode::IoError, "saveModel: cannot open " + tmp.string());
        }
        f.write(reinterpret_cast<const char*>(bytes.value().data()), static_cast<std::streamsize>(bytes.value().size()));
        f.close();
        if (!f) {
            return Status::error(StatusCode::IoError, "saveModel: write failed " + tmp.string());
        }
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(path, ec);
        std::filesystem::rename(tmp, path, ec);
        if (ec) {
            return Status::error(StatusCode::IoError, "saveModel: rename failed: " + ec.message());
        }
    }
    return Status::success();
}

Result<NchModel> loadModel(const std::filesystem::path& path) {
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    if (ec) {
        return Status::error(StatusCode::IoError, "loadModel: cannot stat " + path.string());
    }
    if (size > kCynchMaxFileSize) {
        return Status::error(StatusCode::OutOfRange, "loadModel: file too large");
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return Status::error(StatusCode::IoError, "loadModel: cannot open " + path.string());
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    f.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
    if (!f) {
        return Status::error(StatusCode::IoError, "loadModel: read failed " + path.string());
    }
    return deserializeModel(bytes);
}

} // namespace cynch

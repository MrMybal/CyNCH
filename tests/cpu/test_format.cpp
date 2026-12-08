// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT

#include "test_common.hpp"

#include "cynch/core/format.hpp"

#include <cynnl/core/types.hpp>

#include <cstring>
#include <filesystem>

using namespace cynch;

TEST_CASE("format: CRC32 is IEEE 802.3") {
    const char* s = "123456789";
    CHECK(cynnl::crc32(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(s), 9)) == 0xCBF43926u);
}

TEST_CASE("format: .cynch round trip (cloth and hair) is exact") {
    for (ModelKind kind : {ModelKind::Cloth, ModelKind::Hair}) {
        auto m = test::untrainedModel(kind);
        auto bytes = serializeModel(*m);
        REQUIRE(bytes.ok());
        auto back = deserializeModel(bytes.value());
        REQUIRE_MESSAGE(back.ok(), back.status().message);
        const NchModel& b = back.value();
        CHECK(b.meta.kind == kind);
        CHECK(b.meta.pointCount == m->meta.pointCount);
        CHECK(b.meta.pcaRank == m->meta.pcaRank);
        CHECK(b.meta.renderStrandCount == m->meta.renderStrandCount);
        CHECK(std::equal(b.mean.begin(), b.mean.end(), m->mean.begin()));
        CHECK(std::equal(b.basisHalf.begin(), b.basisHalf.end(), m->basisHalf.begin()));
        CHECK(b.triangles == m->triangles);
        CHECK(b.pinned == m->pinned);
        CHECK(b.featureStd == m->featureStd);
        CHECK(b.restState == m->restState);
        CHECK(b.rigColliders.size() == m->rigColliders.size());
        // Same network output.
        std::vector<float> in(m->meta.inputDim, 0.3f), o1(m->meta.pcaRank), o2(m->meta.pcaRank);
        m->network.infer(in, o1, 1);
        b.network.infer(in, o2, 1);
        CHECK(o1 == o2);
        // Re-serialisation is byte identical.
        auto bytes2 = serializeModel(b);
        REQUIRE(bytes2.ok());
        CHECK(bytes2.value() == bytes.value());
    }
}

TEST_CASE("format: corruption, truncation and bad headers are rejected") {
    auto m = test::untrainedModel(ModelKind::Cloth);
    auto bytesR = serializeModel(*m);
    REQUIRE(bytesR.ok());
    const std::vector<uint8_t>& bytes = bytesR.value();

    for (size_t pos : {size_t(100), bytes.size() / 2, bytes.size() - 70}) {
        std::vector<uint8_t> bad = bytes;
        bad[pos] ^= 0x5Au;
        auto r = deserializeModel(bad);
        CHECK_FALSE(r.ok());
        CHECK(r.status().code == StatusCode::ChecksumMismatch);
    }
    {
        std::vector<uint8_t> bad(bytes.begin(), bytes.begin() + static_cast<ptrdiff_t>(bytes.size() - 64));
        CHECK_FALSE(deserializeModel(bad).ok());
    }
    {
        std::vector<uint8_t> bad = bytes;
        bad[0] = 'X';
        auto r = deserializeModel(bad);
        CHECK_FALSE(r.ok());
        CHECK(r.status().code == StatusCode::InvalidFormat);
    }
    {
        std::vector<uint8_t> bad = bytes;
        uint32_t v = 99;
        std::memcpy(bad.data() + 8, &v, 4);
        CHECK_FALSE(deserializeModel(bad).ok());
    }
    CHECK_FALSE(deserializeModel(std::span<const uint8_t>(bytes.data(), 10)).ok());
}

TEST_CASE("format: save / load through a file") {
    auto m = test::untrainedModel(ModelKind::Hair);
    const auto path = std::filesystem::temp_directory_path() / "cynch_test_roundtrip.cynch";
    REQUIRE(saveModel(*m, path).ok());
    auto back = loadModel(path);
    REQUIRE_MESSAGE(back.ok(), back.status().message);
    CHECK(back.value().meta.guideCount == m->meta.guideCount);
    std::filesystem::remove(path);
    CHECK_FALSE(loadModel(path).ok());
}

TEST_CASE("format: validate rejects inconsistent models") {
    auto m = test::untrainedModel(ModelKind::Cloth);
    CHECK(m->validate().ok());
    NchModel& bad = *m;
    bad.pinned.push_back(bad.meta.pointCount + 5u);
    CHECK_FALSE(bad.validate().ok());
    bad.pinned.pop_back();
    bad.featureStd[0] = 0.0f;
    CHECK_FALSE(bad.validate().ok());
    CHECK_FALSE(serializeModel(bad).ok());
}

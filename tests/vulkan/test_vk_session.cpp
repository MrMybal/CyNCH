// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT
//
// VkNchSession against the CPU reference (CpuNchSession with the FP16-emulated network, the
// precision of the GPU inline evaluator): coefficients, cape vertices / normals, hair guides /
// strands, multi-instance batching, instance reset and non-finite inputs.

#include "vk_test_helpers.hpp"

#include <cmath>
#include <limits>

using namespace cynch;
using namespace cynch::vk_test;

namespace {

struct Pair {
    CpuNchSession cpu;
    cynch::vk::VkNchSession gpu;
};

Pair makePair(const cynnl::vk::HeadlessHost& h, std::shared_ptr<const NchModel> model, uint32_t instances = 1,
              uint32_t strands = 4096) {
    CpuSessionDesc cd{};
    cd.precision = cynnl::CpuPrecisionMode::Fp16Emulated;
    cd.renderStrandCount = strands;
    auto cpu = CpuNchSession::create(model, cd);
    REQUIRE_MESSAGE(cpu.ok(), cpu.status().message);
    cynch::vk::VkNchSessionDesc gd{};
    gd.maxInstances = instances;
    gd.renderStrandCount = strands;
    auto gpu = cynch::vk::VkNchSession::create(h.ctx(), h.queue(), h.commandPool(), model, gd);
    REQUIRE_MESSAGE(gpu.ok(), gpu.status().message);
    return Pair{std::move(cpu).value(), std::move(gpu).value()};
}

} // namespace

TEST_CASE("vk session: cape on the GPU matches the CPU reference") {
    CYNCH_REQUIRE_GPU();
    const bake::BakeResult& r = gpuCiBake(ModelKind::Cloth);
    auto model = cloneModel(r.model);
    Pair p = makePair(*gpuHost, model);
    const uint32_t P = p.gpu.pointCount();
    const uint32_t K = model->meta.pcaRank;
    REQUIRE(P == r.assets.pointCount());
    const bake::SequenceData& seq = r.validation[0];
    const uint32_t frames = std::min<uint32_t>(seq.frameCount(), 180u);
    double sumMean = 0.0, worst = 0.0, firstCoeff = 0.0, worstCoeff = 0.0;
    for (uint32_t f = 0; f < frames; ++f) {
        SequenceFrame fr;
        fr.set(r.assets, seq, f);
        REQUIRE(p.cpu.step(fr.input).ok());
        stepGpu(*gpuHost, p.gpu, 0, r.assets, seq, f);
        const auto c = readFloats(*gpuHost, p.gpu.coefficientsBuffer(), K);
        double dc = 0.0;
        for (uint32_t k = 0; k < K; ++k) {
            dc = std::max(dc, static_cast<double>(std::fabs(c[k] - p.cpu.normalizedCoefficients()[k])));
        }
        if (f == 0) {
            firstCoeff = dc;
        }
        worstCoeff = std::max(worstCoeff, dc);
        const auto pos = readVec3(*gpuHost, p.gpu.positionsBuffer(), P);
        const Diff d = compare(pos, p.cpu.positions());
        REQUIRE(d.finite);
        sumMean += d.mean;
        worst = std::max(worst, d.max);
    }
    const auto pos = readVec3(*gpuHost, p.gpu.positionsBuffer(), P);
    const auto nrm = readVec3(*gpuHost, p.gpu.normalsBuffer(), P);
    double minDot = 1.0, meanDot = 0.0;
    for (uint32_t i = 0; i < P; ++i) {
        const double d = dot(nrm[i], p.cpu.normals()[i]);
        minDot = std::min(minDot, d);
        meanDot += d;
        CHECK(std::fabs(length(nrm[i]) - 1.0f) < 1e-3f);
    }
    meanDot /= P;
    for (uint32_t i : model->pinned) {
        CHECK(length(pos[i] - p.cpu.positions()[i]) < 1e-5f); // pinned points: exact bone transform
    }
    INFO("coefficients: first frame " << firstCoeff << ", worst " << worstCoeff);
    INFO("positions: mean " << 100.0 * sumMean / frames << " cm, worst " << 100.0 * worst << " cm");
    INFO("normals: mean dot " << meanDot << ", min dot " << minDot);
    MESSAGE("cape CPU/GPU: coeff first " << firstCoeff << " worst " << worstCoeff << ", positions mean "
                                        << 100.0 * sumMean / frames << " cm worst " << 100.0 * worst << " cm, normals mean dot "
                                        << meanDot);
    CHECK(firstCoeff < 2e-2);            // CyNNL parityTolerance(GpuFp16) vs Fp16Emulated
    CHECK(sumMean / frames < 0.005);     // 5 mm mean over the rollout
    CHECK(worst < 0.05);                 // 5 cm worst point over 180 frames
    CHECK(meanDot > 0.99);
}

TEST_CASE("vk session: hair guides and rendered strands on the GPU match the CPU reference") {
    CYNCH_REQUIRE_GPU();
    const bake::BakeResult& r = gpuCiBake(ModelKind::Hair);
    auto model = cloneModel(r.model);
    Pair p = makePair(*gpuHost, model, 1, 4096);
    const uint32_t P = p.gpu.pointCount();
    const uint32_t S = p.gpu.strandCount(), L = p.gpu.pointsPerStrand();
    REQUIRE(S == p.cpu.strandCount());
    REQUIRE(S == 4096u);
    const bake::SequenceData& seq = r.validation[1];
    const uint32_t frames = std::min<uint32_t>(seq.frameCount(), 180u);
    double sumGuide = 0.0, worstGuide = 0.0;
    for (uint32_t f = 0; f < frames; ++f) {
        SequenceFrame fr;
        fr.set(r.assets, seq, f);
        REQUIRE(p.cpu.step(fr.input).ok());
        stepGpu(*gpuHost, p.gpu, 0, r.assets, seq, f);
        const Diff d = compare(readVec3(*gpuHost, p.gpu.positionsBuffer(), P), p.cpu.positions());
        REQUIRE(d.finite);
        sumGuide += d.mean;
        worstGuide = std::max(worstGuide, d.max);
    }
    const auto strands = readVec3(*gpuHost, p.gpu.strandPositionsBuffer(), size_t(S) * L);
    const auto tangents = readVec3(*gpuHost, p.gpu.strandTangentsBuffer(), size_t(S) * L);
    const auto guideTangents = readVec3(*gpuHost, p.gpu.tangentsBuffer(), P);
    const Diff ds = compare(strands, p.cpu.strandPositions());
    REQUIRE(ds.finite);
    double meanDot = 0.0;
    for (size_t i = 0; i < tangents.size(); ++i) {
        meanDot += dot(tangents[i], p.cpu.strandTangents()[i]);
        CHECK(std::fabs(length(tangents[i]) - 1.0f) < 1e-3f);
    }
    meanDot /= static_cast<double>(tangents.size());
    double guideDot = 0.0;
    for (uint32_t i = 0; i < P; ++i) {
        guideDot += dot(guideTangents[i], p.cpu.tangents()[i]);
    }
    guideDot /= P;
    MESSAGE("hair CPU/GPU: guides mean " << 100.0 * sumGuide / frames << " cm worst " << 100.0 * worstGuide
                                         << " cm, strands mean " << 100.0 * ds.mean << " cm worst " << 100.0 * ds.max
                                         << " cm, strand tangent dot " << meanDot << ", guide tangent dot " << guideDot);
    CHECK(sumGuide / frames < 0.003);
    CHECK(worstGuide < 0.03);
    CHECK(ds.mean < 0.005);
    CHECK(meanDot > 0.98);
    CHECK(guideDot > 0.99);
}

TEST_CASE("vk session: batched instances equal single-instance sessions, reset restarts from rest") {
    CYNCH_REQUIRE_GPU();
    const bake::BakeResult& r = gpuCiBake(ModelKind::Cloth);
    auto model = cloneModel(r.model);
    const uint32_t N = static_cast<uint32_t>(std::min<size_t>(r.validation.size(), 4u));
    REQUIRE(N >= 2u);
    cynch::vk::VkNchSessionDesc gd{};
    gd.maxInstances = 8; // more slots than used
    auto multiR = cynch::vk::VkNchSession::create(gpuHost->ctx(), gpuHost->queue(), gpuHost->commandPool(), model, gd);
    REQUIRE(multiR.ok());
    cynch::vk::VkNchSession& multi = multiR.value();
    const uint32_t P = multi.pointCount();
    const uint32_t frames = 60;
    for (uint32_t f = 0; f < frames; ++f) {
        std::vector<SequenceFrame> fr(N);
        for (uint32_t i = 0; i < N; ++i) {
            fr[i].set(r.assets, r.validation[i], f);
            REQUIRE(multi.setInput(f % 2u, i, fr[i].input).ok());
        }
        Status rec = Status::success();
        REQUIRE(gpuHost->submitAndWait([&](VkCommandBuffer cmd) { rec = multi.recordStep(cmd, f % 2u, N); }).ok());
        REQUIRE(rec.ok());
    }
    for (uint32_t i = 0; i < N; ++i) {
        auto single = cynch::vk::VkNchSession::create(gpuHost->ctx(), gpuHost->queue(), gpuHost->commandPool(), model, {});
        REQUIRE(single.ok());
        for (uint32_t f = 0; f < frames; ++f) {
            stepGpu(*gpuHost, single.value(), 0, r.assets, r.validation[i], f);
        }
        const auto a = readVec3(*gpuHost, multi.positionsOf(i), P);
        const auto b = readVec3(*gpuHost, single.value().positionsOf(0), P);
        uint32_t mismatches = 0;
        for (uint32_t k = 0; k < P; ++k) {
            mismatches += (a[k].x != b[k].x || a[k].y != b[k].y || a[k].z != b[k].z) ? 1u : 0u;
        }
        CHECK_MESSAGE(mismatches == 0u, "instance " << i << ": " << mismatches << " points differ");
    }

    // Reset: instance 0 runs sequence 1 after a reset -> identical to a fresh session on sequence 1.
    multi.resetInstance(0);
    auto fresh = cynch::vk::VkNchSession::create(gpuHost->ctx(), gpuHost->queue(), gpuHost->commandPool(), model, {});
    REQUIRE(fresh.ok());
    for (uint32_t f = 0; f < 30; ++f) {
        stepGpu(*gpuHost, multi, 0, r.assets, r.validation[1], f);
        stepGpu(*gpuHost, fresh.value(), 0, r.assets, r.validation[1], f);
    }
    const auto a = readVec3(*gpuHost, multi.positionsOf(0), P);
    const auto b = readVec3(*gpuHost, fresh.value().positionsOf(0), P);
    const Diff d = compare(a, b);
    CHECK(d.max == 0.0);
}

TEST_CASE("vk session: non-finite and extreme inputs never reach the GPU outputs") {
    CYNCH_REQUIRE_GPU();
    const bake::BakeResult& r = gpuCiBake(ModelKind::Hair);
    auto model = cloneModel(r.model);
    cynch::vk::VkNchSessionDesc gd{};
    gd.renderStrandCount = 1024;
    auto sR = cynch::vk::VkNchSession::create(gpuHost->ctx(), gpuHost->queue(), gpuHost->commandPool(), model, gd);
    REQUIRE(sR.ok());
    cynch::vk::VkNchSession& s = sR.value();
    const bake::SequenceData& seq = r.validation[0];
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (uint32_t f = 0; f < 200; ++f) {
        SequenceFrame fr;
        fr.set(r.assets, seq, f % seq.frameCount());
        ExternalForces forces = fr.input.forces;
        if (f % 37 == 5) {
            forces.wind = {nan, 1e30f, -nan};
            forces.turbulence = nan;
        }
        if (f % 53 == 7) {
            fr.bones[0].linearVelocity = {1e7f, -1e7f, 1e7f};
            fr.bones[0].angularVelocity = {nan, 0.0f, 1e9f};
        }
        fr.input.forces = forces;
        REQUIRE(s.setInput(f % 2u, 0, fr.input).ok());
        Status rec = Status::success();
        REQUIRE(gpuHost->submitAndWait([&](VkCommandBuffer cmd) { rec = s.recordStep(cmd, f % 2u, 1); }).ok());
        REQUIRE(rec.ok());
        if (f % 10 == 9) {
            const auto g = readVec3(*gpuHost, s.positionsBuffer(), s.pointCount());
            const auto st = readVec3(*gpuHost, s.strandPositionsBuffer(), size_t(s.strandCount()) * s.pointsPerStrand());
            for (const Vec3& v : g) {
                REQUIRE((std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z)));
            }
            for (const Vec3& v : st) {
                REQUIRE((std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z)));
            }
        }
    }
    const auto c = readFloats(*gpuHost, s.coefficientsBuffer(), model->meta.pcaRank);
    for (float v : c) {
        CHECK(std::fabs(v) <= model->meta.clampBound + 1e-4f);
    }
}

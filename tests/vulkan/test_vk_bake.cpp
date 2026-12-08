// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT
//
// GPU bake (VkXpbdSolver sequences + GPU rollout training): accuracy against XPBD on unseen
// sequences, agreement of the GPU-simulated data with the CPU simulator, and the wind response of
// the baked model running on the GPU session.

#include "vk_test_helpers.hpp"

#include <cstring>
#include <string>

using namespace cynch;
using namespace cynch::bake;
using namespace cynch::vk_test;

TEST_CASE("vk bake: GPU-baked models beat the rigid rest pose against XPBD on unseen sequences") {
    CYNCH_REQUIRE_GPU();
    for (ModelKind kind : {ModelKind::Cloth, ModelKind::Hair}) {
        const BakeResult& r = gpuCiBake(kind);
        const BakeReport& rep = r.report;
        INFO(std::string(modelKindName(kind)));
        CHECK(std::strcmp(rep.simulationBackend, "gpu") == 0);
        CHECK(std::strcmp(rep.trainingBackend, "gpu") == 0);
        CHECK(std::isfinite(rep.train.finalLoss));
        CHECK(rep.train.finalLoss < rep.train.firstLoss);
        CHECK(rep.eval.pcaFloorCm <= rep.eval.meanErrorCm);
        CHECK(r.model.meta.validationErrorCm == doctest::Approx(rep.eval.meanErrorCm));
        if (!softwareDevice()) {
            // Same thresholds as the CPU bake (tests/cpu/test_bake.cpp).
            CHECK(rep.explainedVariance > (kind == ModelKind::Cloth ? 0.95f : 0.7f));
            CHECK(rep.eval.meanErrorCm < rep.eval.restBaselineCm * (kind == ModelKind::Cloth ? 0.75f : 0.85f));
            CHECK(rep.eval.meanErrorCm < (kind == ModelKind::Cloth ? 16.0f : 4.5f));
        }
    }
}

TEST_CASE("vk bake: GPU-simulated training data agrees with the CPU simulator") {
    CYNCH_REQUIRE_GPU();
    const BakeResult& r = gpuCiBake(ModelKind::Cloth);
    const BakeConfig cfg = makeBakeConfig(ModelKind::Cloth, Preset::Ci);
    const SequenceData& g = r.validation[0];
    auto c = simulateSequenceCpu(r.assets, cfg.xpbd, g.motion.desc);
    REQUIRE(c.ok());
    REQUIRE(c.value().frameCount() == g.frameCount());
    const uint32_t P = r.assets.pointCount();
    double sum = 0.0, early = 0.0;
    for (uint32_t f = 0; f < g.frameCount(); ++f) {
        double frameMean = 0.0;
        for (uint32_t p = 0; p < P; ++p) {
            const double e = length(g.localPoint(r.assets, f, p) - c.value().localPoint(r.assets, f, p));
            frameMean += e;
            if (f <= 10) {
                early = std::max(early, e);
            }
        }
        sum += frameMean / P;
    }
    const double mean = sum / g.frameCount();
    MESSAGE("GPU vs CPU XPBD data: first 10 frames max " << 1000.0 * early << " mm, mean " << 100.0 * mean << " cm");
    CHECK(early < 2e-3); // FP16 storage (~0.5 mm at 1 m) + float reordering
    CHECK(mean < 0.03);
    CHECK(c.value().rawFeatures == g.rawFeatures);
}

TEST_CASE("vk bake: the GPU-baked cape reacts to the wind direction like XPBD, on the GPU session") {
    CYNCH_REQUIRE_GPU();
    if (softwareDevice()) {
        return;
    }
    const BakeResult& r = gpuCiBake(ModelKind::Cloth);
    auto model = cloneModel(r.model);
    const Transform pelvis{Quat::identity(), {0.0f, 0.95f, 0.0f}};
    auto runModel = [&](const Vec3& wind) {
        auto sR = cynch::vk::VkNchSession::create(gpuHost->ctx(), gpuHost->queue(), gpuHost->commandPool(), model, {});
        REQUIRE(sR.ok());
        cynch::vk::VkNchSession& s = sR.value();
        std::vector<BoneState> bones(model->meta.driverBoneCount);
        for (auto& b : bones) {
            b.rotation = Quat::identity();
            b.position = pelvis.translation;
        }
        ExternalForces f;
        f.wind = wind;
        f.turbulence = 0.0f;
        for (uint32_t k = 0; k < 180; ++k) {
            REQUIRE(s.setInput(k % 2u, 0, FrameInput{bones, f, {}, 1.0f / 60.0f}).ok());
            Status rec = Status::success();
            REQUIRE(gpuHost->submitAndWait([&](VkCommandBuffer cmd) { rec = s.recordStep(cmd, k % 2u, 1); }).ok());
            REQUIRE(rec.ok());
        }
        const auto pos = readVec3(*gpuHost, s.positionsBuffer(), s.pointCount());
        Vec3 c{};
        for (const Vec3& p : pos) c += p;
        return c * (1.0f / static_cast<float>(pos.size()));
    };
    auto runXpbd = [&](const Vec3& wind) {
        const BakeConfig cfg = makeBakeConfig(ModelKind::Cloth, Preset::Ci);
        auto sR = XpbdSolver::create(r.assets.topology, cfg.xpbd);
        REQUIRE(sR.ok());
        XpbdSolver& s = sR.value();
        auto x = s.positionsMutable();
        for (uint32_t i = 0; i < x.size(); ++i) x[i] = pelvis.apply(r.assets.settledLocal[i]);
        ExternalForces f;
        f.wind = wind;
        f.turbulence = 0.0f;
        for (int k = 0; k < 180; ++k) s.step(pelvis, pelvis, {}, {}, f, k / 60.0f, 1.0f / 60.0f);
        Vec3 c{};
        for (const Vec3& p : s.positions()) c += p;
        return c * (1.0f / static_cast<float>(s.positions().size()));
    };
    const Vec3 wind{6.0f, 0.0f, 0.0f};
    const Vec3 dModel = runModel(wind) - runModel(-wind);
    const Vec3 dXpbd = runXpbd(wind) - runXpbd(-wind);
    MESSAGE("side shift: GPU model " << dModel.x << " m, XPBD " << dXpbd.x << " m");
    CHECK(dXpbd.x > 0.0f);
    CHECK(dModel.x * dXpbd.x > 0.0f);
}

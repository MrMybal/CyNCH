// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT

#include "test_common.hpp"

#include "cynch/core/xpbd.hpp"

#include <cmath>

using namespace cynch;
using namespace cynch::bake;

TEST_CASE("bake (CPU, ci preset): cape and hair learn the XPBD dynamics on unseen sequences") {
    for (ModelKind kind : {ModelKind::Cloth, ModelKind::Hair}) {
        const BakeResult& r = test::ciBake(kind);
        const BakeReport& rep = r.report;
        INFO(std::string(modelKindName(kind)) << ": error " << rep.eval.meanErrorCm << " cm, floor " << rep.eval.pcaFloorCm
                                 << " cm, rest " << rep.eval.restBaselineCm << " cm");
        CHECK(std::string(rep.simulationBackend) == "cpu");
        CHECK(std::string(rep.trainingBackend) == "cpu");
        CHECK(rep.train.finalLoss < rep.train.firstLoss);
        CHECK(rep.eval.nonFiniteValues == 0u);
        CHECK(rep.eval.frames > 0u);
        CHECK(rep.eval.pcaFloorCm < rep.eval.meanErrorCm + 1e-3f); // lower bound of the reduced space
        CHECK(r.model.meta.validationErrorCm == doctest::Approx(rep.eval.meanErrorCm));
        if (test::kAccuracyChecks) {
            CHECK(rep.explainedVariance > (kind == ModelKind::Cloth ? 0.95f : 0.7f));
            // The learned free-running dynamics must clearly beat the rigidly attached rest pose
            // (measured on the ci preset, 4 unseen sequences: cape 12.8 vs 22.0 cm, hair 3.6 vs 5.2 cm).
            CHECK(rep.eval.meanErrorCm < rep.eval.restBaselineCm * (kind == ModelKind::Cloth ? 0.75f : 0.85f));
            CHECK(rep.eval.meanErrorCm < (kind == ModelKind::Cloth ? 16.0f : 4.5f));
        }
    }
}

TEST_CASE("bake: a saved and reloaded model gives identical session outputs") {
    const BakeResult& r = test::ciBake(ModelKind::Cloth);
    auto a = test::cloneModel(r.model);
    auto b = test::cloneModel(*a);
    auto sa = CpuNchSession::create(a);
    auto sb = CpuNchSession::create(b);
    REQUIRE(sa.ok());
    REQUIRE(sb.ok());
    const SequenceData& seq = r.validation[0];
    std::vector<BoneState> bones(r.assets.drivers.size());
    for (uint32_t f = 0; f < 60; ++f) {
        driverBoneStates(seq.motion, r.assets.drivers, f, bones);
        const auto col = sequenceColliders(r.assets, seq.motion, f);
        FrameInput in{bones, seq.motion.forces[f], col, seq.motion.desc.dt};
        REQUIRE(sa.value().step(in).ok());
        REQUIRE(sb.value().step(in).ok());
    }
    const auto pa = sa.value().positions(), pb = sb.value().positions();
    for (size_t i = 0; i < pa.size(); ++i) {
        CHECK(pa[i].x == pb[i].x);
        CHECK(pa[i].y == pb[i].y);
        CHECK(pa[i].z == pb[i].z);
    }
}

TEST_CASE("bake: the model reacts to a change of wind direction like XPBD") {
    if (!test::kAccuracyChecks) {
        return;
    }
    const BakeResult& r = test::ciBake(ModelKind::Cloth);
    auto model = test::cloneModel(r.model);
    // Standing character, steady side wind (no turbulence), 3 s: centroid of the cape.
    const Transform pelvis{Quat::identity(), {0.0f, 0.95f, 0.0f}};
    auto runModel = [&](const Vec3& wind) {
        auto s = CpuNchSession::create(model);
        REQUIRE(s.ok());
        std::vector<BoneState> bones(3);
        for (auto& b : bones) {
            b.rotation = Quat::identity();
            b.position = pelvis.translation;
        }
        ExternalForces f;
        f.wind = wind;
        f.turbulence = 0.0f;
        for (int k = 0; k < 180; ++k) {
            FrameInput in{bones, f, {}, 1.0f / 60.0f};
            REQUIRE(s.value().step(in).ok());
        }
        Vec3 c{};
        for (const Vec3& p : s.value().positions()) c += p;
        return c * (1.0f / static_cast<float>(s.value().positions().size()));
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
    INFO("side shift model " << dModel.x << " m, XPBD " << dXpbd.x << " m");
    CHECK(dXpbd.x > 0.0f);
    CHECK(dModel.x * dXpbd.x > 0.0f);
}

TEST_CASE("bake: gpu backend request without Vulkan is refused cleanly") {
    if (gpuBakeAvailable()) {
        return;
    }
    BakeConfig cfg = makeBakeConfig(ModelKind::Cloth, Preset::Ci);
    cfg.backend = Backend::Gpu;
    auto r = cynch::bake::bake(cfg);
    CHECK_FALSE(r.ok());
    CHECK(r.status().code == StatusCode::Unsupported);
}

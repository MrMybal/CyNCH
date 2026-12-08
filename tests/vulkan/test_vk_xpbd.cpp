// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT
//
// VkXpbdSolver (cynch_xpbd.slang) against the CPU XpbdSolver: same sub-steps, colours and formulas,
// so the trajectories agree up to float reordering (they slowly drift apart in chaotic motion);
// the physical invariants (pins, tethers, collisions) hold exactly as on the CPU.

#include "vk_test_helpers.hpp"

#include "cynch/core/collision.hpp"
#include "cynch/vk/vk_xpbd.hpp"

#include <string>

using namespace cynch;
using namespace cynch::bake;
using namespace cynch::vk_test;

TEST_CASE("vk xpbd: GPU solver matches the CPU solver, two independent instances, invariants hold") {
    CYNCH_REQUIRE_GPU();
    for (ModelKind kind : {ModelKind::Cloth, ModelKind::Hair}) {
        BakeConfig cfg = makeBakeConfig(kind, Preset::Ci);
        const XpbdParams p = cfg.xpbd;
        auto aR = kind == ModelKind::Cloth ? makeClothAssets(cfg.cloth, p) : makeHairAssets(cfg.hair, p);
        REQUIRE(aR.ok());
        BakeAssets a = std::move(aR).value();
        REQUIRE(settleRest(a, p).ok());
        const XpbdTopology& t = a.topology;
        const uint32_t n = t.particleCount;
        const uint32_t b0 = static_cast<uint32_t>(a.drivers[0]);

        MotionDesc mdA;
        mdA.scenario = MotionScenario::RunAndTurn;
        mdA.frameCount = 180;
        mdA.seed = 77;
        mdA.intensity = 1.2f;
        MotionDesc mdB = mdA;
        mdB.scenario = MotionScenario::Mixed;
        mdB.seed = 5;
        const MotionSequence mA = generateMotion(mdA), mB = generateMotion(mdB);
        const MotionSequence* motions[2] = {&mA, &mB};

        std::vector<XpbdSolver> cpu;
        std::vector<Vec3> init(size_t(2) * n);
        for (uint32_t j = 0; j < 2; ++j) {
            auto sR = XpbdSolver::create(t, p);
            REQUIRE(sR.ok());
            cpu.push_back(std::move(sR).value());
            auto x = cpu[j].positionsMutable();
            for (uint32_t i = 0; i < n; ++i) {
                x[i] = motions[j]->poses[0].bones[b0].apply(a.settledLocal[i]);
                init[size_t(j) * n + i] = x[i];
            }
        }
        cynch::vk::VkXpbdDesc xd{};
        xd.maxInstances = 2;
        auto gR = cynch::vk::VkXpbdSolver::create(gpuHost->ctx(), gpuHost->queue(), gpuHost->commandPool(), t, p, xd);
        REQUIRE_MESSAGE(gR.ok(), gR.status().message);
        cynch::vk::VkXpbdSolver& gpu = gR.value();
        REQUIRE(gpu.setState(gpuHost->queue(), gpuHost->commandPool(), init).ok());

        double early = 0.0, meanLate = 0.0;
        float worstPin = 0.0f, worstPen = 0.0f, worstTether = 0.0f;
        uint32_t lateFrames = 0;
        for (uint32_t f = 1; f < mdA.frameCount; ++f) {
            for (uint32_t j = 0; j < 2; ++j) {
                const MotionSequence& m = *motions[j];
                const auto prevC = sequenceColliders(a, m, f - 1u);
                const auto curC = sequenceColliders(a, m, f);
                cpu[j].step(m.poses[f - 1].bones[b0], m.poses[f].bones[b0], prevC, curC, m.forces[f], f * mdA.dt, mdA.dt);
                REQUIRE(gpu.setFrameDrive(0, j, m.poses[f - 1].bones[b0], m.poses[f].bones[b0], prevC, curC, m.forces[f],
                                          f * mdA.dt, mdA.dt)
                            .ok());
            }
            Status rec = Status::success();
            REQUIRE(gpuHost->submitAndWait([&](VkCommandBuffer cmd) { rec = gpu.recordFrame(cmd, 0, 2); }).ok());
            REQUIRE(rec.ok());
            const auto all = readVec3(*gpuHost, gpu.positionsBuffer(), size_t(2) * n);
            for (uint32_t j = 0; j < 2; ++j) {
                const std::span<const Vec3> x(&all[size_t(j) * n], n);
                const Diff d = compare(x, cpu[j].positions());
                REQUIRE(d.finite);
                if (f <= 10) {
                    early = std::max(early, d.max);
                } else {
                    meanLate += d.mean;
                    ++lateFrames;
                }
                const MotionSequence& m = *motions[j];
                for (uint32_t i : t.pinned) {
                    worstPin = std::max(worstPin, length(x[i] - m.poses[f].bones[b0].apply(t.restLocal[i])));
                }
                for (const XpbdConstraint& c : t.constraints) {
                    if (c.type == static_cast<uint32_t>(ConstraintType::Tether)) {
                        worstTether = std::max(worstTether, (length(x[c.i] - x[c.j]) - c.rest) / c.rest);
                    }
                }
                const auto curC = sequenceColliders(a, m, f);
                for (uint32_t i = 0; i < n; ++i) {
                    worstPen = std::max(worstPen, maxPenetration(x[i], curC, 0.0f));
                }
            }
        }
        meanLate /= std::max(lateFrames, 1u);
        MESSAGE(std::string(modelKindName(kind)) << " GPU/CPU XPBD: first 10 frames max " << 1000.0 * early
                                                 << " mm, then mean " << 100.0 * meanLate << " cm; pin " << worstPin
                                                 << " tether excess " << worstTether << " penetration " << worstPen);
        CHECK(early < 1e-3);      // 1 mm after 10 frames: same algorithm, float reordering only
        CHECK(meanLate < 0.03);   // chaotic drift stays small on average
        CHECK(worstPin < 1e-5f);
        CHECK(worstTether < 0.06f);
        CHECK(worstPen < 1e-4f);
    }
}

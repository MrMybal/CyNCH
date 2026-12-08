// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT

#include "cynch/bake/baker.hpp"
#include "cynch/core/collision.hpp"
#include "cynch/core/xpbd.hpp"

#include <cynnl/core/thread_pool.hpp>

#include <doctest/doctest.h>

#include <cmath>
#include <set>

using namespace cynch;
using namespace cynch::bake;

namespace {

BakeAssets ciAssets(ModelKind kind, XpbdParams& params) {
    BakeConfig cfg = makeBakeConfig(kind, Preset::Ci);
    params = cfg.xpbd;
    auto a = kind == ModelKind::Cloth ? makeClothAssets(cfg.cloth, cfg.xpbd) : makeHairAssets(cfg.hair, cfg.xpbd);
    REQUIRE(a.ok());
    return std::move(a).value();
}

} // namespace

TEST_CASE("xpbd: constraint colouring never shares a movable particle inside a colour") {
    for (ModelKind kind : {ModelKind::Cloth, ModelKind::Hair}) {
        XpbdParams p;
        BakeAssets a = ciAssets(kind, p);
        const XpbdTopology& t = a.topology;
        REQUIRE(t.colorCount() > 0u);
        CHECK(t.colorCount() < 64u);
        CHECK(t.colorOffsets.back() == t.constraints.size());
        for (uint32_t c = 0; c < t.colorCount(); ++c) {
            std::set<uint32_t> used;
            for (uint32_t i = t.colorOffsets[c]; i < t.colorOffsets[c + 1]; ++i) {
                for (uint32_t q : {t.constraints[i].i, t.constraints[i].j}) {
                    if (t.invMass[q] > 0.0f) {
                        CHECK(used.insert(q).second);
                    }
                }
            }
        }
    }
}

TEST_CASE("xpbd: pinned points follow the bone exactly, lengths are kept, no penetration, finite") {
    for (ModelKind kind : {ModelKind::Cloth, ModelKind::Hair}) {
        XpbdParams p;
        BakeAssets a = ciAssets(kind, p);
        REQUIRE(settleRest(a, p).ok());
        MotionDesc md;
        md.scenario = MotionScenario::RunAndTurn; // 90-180 degree turns in 0.25-0.45 s while running
        md.frameCount = 240;
        md.seed = 77;
        md.intensity = 1.2f;
        const MotionSequence m = generateMotion(md);
        auto sR = XpbdSolver::create(a.topology, p);
        REQUIRE(sR.ok());
        XpbdSolver& s = sR.value();
        const uint32_t b0 = static_cast<uint32_t>(a.drivers[0]);
        {
            auto x = s.positionsMutable();
            for (uint32_t i = 0; i < x.size(); ++i) x[i] = m.poses[0].bones[b0].apply(a.settledLocal[i]);
        }
        const XpbdTopology& t = a.topology;
        double stretchSum = 0.0;
        uint64_t stretchCount = 0;
        float worstStretch = 0.0f, worstTether = 0.0f, worstPen = 0.0f, worstPin = 0.0f;
        bool finite = true;
        std::vector<Capsule> prevC = sequenceColliders(a, m, 0);
        for (uint32_t f = 1; f < m.poses.size(); ++f) {
            std::vector<Capsule> curC = sequenceColliders(a, m, f);
            s.step(m.poses[f - 1].bones[b0], m.poses[f].bones[b0], prevC, curC, m.forces[f], f * md.dt, md.dt);
            prevC = curC;
            const auto x = s.positions();
            for (const Vec3& q : x) finite = finite && isFinite(q);
            for (uint32_t i : t.pinned) {
                worstPin = std::max(worstPin, length(x[i] - m.poses[f].bones[b0].apply(t.restLocal[i])));
            }
            for (const XpbdConstraint& c : t.constraints) {
                const float e = (length(x[c.i] - x[c.j]) - c.rest) / c.rest;
                if (c.type == static_cast<uint32_t>(ConstraintType::Tether)) {
                    worstTether = std::max(worstTether, e);
                } else if (c.compliance <= p.stretchCompliance) {
                    stretchSum += std::fabs(e);
                    ++stretchCount;
                    worstStretch = std::max(worstStretch, std::fabs(e));
                }
            }
            for (uint32_t i = 0; i < x.size(); ++i) {
                worstPen = std::max(worstPen, maxPenetration(x[i], curC, 0.0f));
            }
        }
        const double meanStretch = stretchSum / static_cast<double>(stretchCount);
        INFO(std::string(modelKindName(kind)) << ": mean stretch " << meanStretch << " worst " << worstStretch << " tether excess "
                                              << worstTether << " penetration " << worstPen << " pin " << worstPin);
        CHECK(finite);
        CHECK(worstPin < 1e-5f);
        CHECK(meanStretch < 0.02);
        CHECK(worstStretch < 0.45f); // local spikes when the cape flips over its curved pinned edge
        CHECK(worstTether < 0.06f);  // long-range attachments bound the global elongation
        CHECK(worstPen < 1e-4f);
    }
}

TEST_CASE("xpbd: bit-identical results whatever the thread count") {
    XpbdParams p;
    BakeAssets a = ciAssets(ModelKind::Cloth, p);
    MotionDesc md;
    md.scenario = MotionScenario::GustStorm;
    md.frameCount = 60;
    md.seed = 5;
    cynnl::setThreadCount(1);
    auto s1 = simulateSequenceCpu(a, p, md);
    cynnl::setThreadCount(0);
    auto s2 = simulateSequenceCpu(a, p, md);
    REQUIRE(s1.ok());
    REQUIRE(s2.ok());
    CHECK(std::equal(s1.value().displacement.begin(), s1.value().displacement.end(), s2.value().displacement.begin()));
}

TEST_CASE("xpbd: the wind moves the cloth along its direction") {
    XpbdParams p;
    BakeAssets a = ciAssets(ModelKind::Cloth, p);
    REQUIRE(settleRest(a, p).ok());
    auto run = [&](const Vec3& wind) {
        auto sR = XpbdSolver::create(a.topology, p);
        REQUIRE(sR.ok());
        XpbdSolver& s = sR.value();
        const Transform bone0{};
        s.reset(bone0);
        auto x = s.positionsMutable();
        for (uint32_t i = 0; i < x.size(); ++i) x[i] = a.settledLocal[i];
        ExternalForces f;
        f.wind = wind;
        for (int k = 0; k < 90; ++k) s.step(bone0, bone0, {}, {}, f, k / 60.0f, 1.0f / 60.0f);
        Vec3 c{};
        for (const Vec3& q : s.positions()) c += q;
        return c * (1.0f / static_cast<float>(s.positions().size()));
    };
    const Vec3 still = run({0, 0, 0});
    const Vec3 back = run({0, 0, -8.0f}); // wind blowing toward -Z (behind the character)
    CHECK(back.z < still.z - 0.05f);
}

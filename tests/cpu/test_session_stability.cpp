// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT

#include "test_common.hpp"

#include "cynch/core/collision.hpp"

#include <cynnl/core/types.hpp>

#include <cmath>

using namespace cynch;
using namespace cynch::bake;

namespace {

struct StabilityStats {
    uint32_t nonFinite = 0;
    float maxCoeff = 0.0f;
    float maxDistFromBone = 0.0f;
    float maxPinnedError = 0.0f;
    float maxPenetration = 0.0f;
};

// 500+ frames of gusts, abrupt turns, jumps, plus adversarial frames (NaN wind, huge velocities).
StabilityStats runStress(std::shared_ptr<const NchModel> model, uint32_t frames, bool adversarial) {
    CpuSessionDesc sd;
    sd.renderStrandCount = 256;
    auto sR = CpuNchSession::create(model, sd);
    REQUIRE_MESSAGE(sR.ok(), sR.status().message);
    CpuNchSession& s = sR.value();
    MotionDesc md;
    md.scenario = MotionScenario::Mixed;
    md.frameCount = frames;
    md.seed = 4242;
    md.intensity = 1.6f; // beyond the training distribution
    const MotionSequence seq = generateMotion(md);
    const auto drivers = driverBonesFor(model->meta.kind);
    const auto defs = defaultBodyColliders();
    std::vector<BoneState> bones(drivers.size());
    StabilityStats st;
    for (uint32_t f = 0; f < frames; ++f) {
        driverBoneStates(seq, drivers, f, bones);
        ExternalForces forces = seq.forces[f];
        if (adversarial && f % 97 == 50) {
            forces.wind = {NAN, 1e6f, INFINITY};
            bones[0].linearVelocity = {1e7f, -1e7f, 0.0f};
        }
        if (adversarial && f % 131 == 70) {
            bones[0].rotation = quatFromAxisAngle({0, 1, 0}, 3.0f) * bones[0].rotation; // teleport turn
        }
        const auto col = collidersWorld(defs, seq.poses[f]);
        FrameInput in{bones, forces, col, md.dt};
        REQUIRE(s.step(in).ok());
        const Transform bone0{normalize(bones[0].rotation), bones[0].position};
        for (float c : s.normalizedCoefficients()) {
            if (!std::isfinite(c)) ++st.nonFinite;
            st.maxCoeff = std::max(st.maxCoeff, std::fabs(c));
        }
        const auto pos = s.positions();
        for (uint32_t p = 0; p < pos.size(); ++p) {
            if (!isFinite(pos[p])) {
                ++st.nonFinite;
                continue;
            }
            st.maxDistFromBone = std::max(st.maxDistFromBone, length(pos[p] - bone0.translation));
        }
        for (uint32_t i : model->pinned) {
            const Vec3 target = bone0.apply({model->mean[3 * i], model->mean[3 * i + 1], model->mean[3 * i + 2]});
            st.maxPinnedError = std::max(st.maxPinnedError, length(pos[i] - target));
        }
        std::vector<uint8_t> pinned(pos.size(), 0u);
        for (uint32_t i : model->pinned) pinned[i] = 1u;
        for (uint32_t p = 0; p < pos.size(); ++p) {
            if (!pinned[p]) st.maxPenetration = std::max(st.maxPenetration, maxPenetration(pos[p], col, model->meta.collisionMargin));
        }
        for (const Vec3& q : s.strandPositions()) {
            if (!isFinite(q)) ++st.nonFinite;
        }
    }
    return st;
}

// A-priori envelope of the reconstruction: |mean_p| + B * sum_k std_k |basis_pk| (bounded state).
float reconstructionEnvelope(const NchModel& m) {
    float worst = 0.0f;
    for (uint32_t p = 0; p < m.meta.pointCount; ++p) {
        float r = length(Vec3{m.mean[3 * p], m.mean[3 * p + 1], m.mean[3 * p + 2]});
        for (uint32_t k = 0; k < m.meta.pcaRank; ++k) {
            const uint16_t* h = &m.basisHalf[(static_cast<size_t>(p) * m.meta.pcaRank + k) * 4u];
            const Vec3 b{cynnl::halfBitsToFloat(h[0]), cynnl::halfBitsToFloat(h[1]), cynnl::halfBitsToFloat(h[2])};
            r += m.meta.clampBound * m.coeffStd[k] * length(b);
        }
        worst = std::max(worst, r);
    }
    return worst;
}

} // namespace

TEST_CASE("stability: untrained recurrent network stays bounded for 1000 adversarial frames") {
    for (ModelKind kind : {ModelKind::Cloth, ModelKind::Hair}) {
        auto model = test::untrainedModel(kind);
        const StabilityStats st = runStress(model, 1000, true);
        INFO(std::string(modelKindName(kind)));
        CHECK(st.nonFinite == 0u);
        CHECK(st.maxCoeff <= model->meta.clampBound);
        CHECK(st.maxDistFromBone <= reconstructionEnvelope(*model) + 0.2f); // + collision push-out
        CHECK(st.maxPinnedError < 1e-5f);
        CHECK(st.maxPenetration < 1e-3f);
    }
}

TEST_CASE("stability: trained models, 500 frames of gusts and abrupt rotations, zero NaN / explosion") {
    for (ModelKind kind : {ModelKind::Cloth, ModelKind::Hair}) {
        const BakeResult& br = test::ciBake(kind);
        auto model = test::cloneModel(br.model);
        const StabilityStats st = runStress(model, 600, false);
        INFO(std::string(modelKindName(kind)) << " maxCoeff " << st.maxCoeff << " maxDist " << st.maxDistFromBone);
        CHECK(st.nonFinite == 0u);
        CHECK(st.maxCoeff < model->meta.clampBound);
        CHECK(st.maxDistFromBone <= reconstructionEnvelope(*model) + 0.2f); // bounded by construction (+ collision push-out)
        if (test::kAccuracyChecks) {
            // Cape ~1.1 m, hair ~0.35 m from their bone: a trained model stays in a plausible envelope.
            CHECK(st.maxDistFromBone < (kind == ModelKind::Cloth ? 2.0f : 1.0f));
        }
        CHECK(st.maxPinnedError < 1e-5f);
        CHECK(st.maxPenetration < 1e-3f);
        const StabilityStats adv = runStress(model, 600, true);
        CHECK(adv.nonFinite == 0u);
        CHECK(adv.maxPinnedError < 1e-5f);
    }
}

TEST_CASE("session: pinned roots exact, normals unit length, hair tangents unit length") {
    for (ModelKind kind : {ModelKind::Cloth, ModelKind::Hair}) {
        auto model = test::untrainedModel(kind);
        CpuSessionDesc sd;
        sd.renderStrandCount = 128;
        auto sR = CpuNchSession::create(model, sd);
        REQUIRE(sR.ok());
        CpuNchSession& s = sR.value();
        std::vector<BoneState> bones(model->meta.driverBoneCount);
        bones[0].position = {1, 2, 3};
        bones[0].rotation = normalize(quatFromAxisAngle({0.2f, 1, 0}, 0.7f));
        for (size_t b = 1; b < bones.size(); ++b) bones[b].rotation = bones[0].rotation;
        FrameInput in{bones, {}, {}, 1.0f / 60.0f};
        REQUIRE(s.step(in).ok());
        const Transform bone0{bones[0].rotation, bones[0].position};
        for (uint32_t i : model->pinned) {
            const Vec3 t = bone0.apply({model->mean[3 * i], model->mean[3 * i + 1], model->mean[3 * i + 2]});
            CHECK(length(s.positions()[i] - t) < 1e-6f);
        }
        if (kind == ModelKind::Cloth) {
            for (const Vec3& n : s.normals()) CHECK(length(n) == doctest::Approx(1.0f).epsilon(1e-4));
        } else {
            // Root segment (both points pinned) keeps its rest length exactly.
            const uint32_t P = model->meta.pointsPerGuide;
            for (uint32_t g = 0; g < model->meta.guideCount; ++g) {
                const uint32_t i0 = g * P, i1 = i0 + 1;
                const Vec3 r0{model->mean[3 * i0], model->mean[3 * i0 + 1], model->mean[3 * i0 + 2]};
                const Vec3 r1{model->mean[3 * i1], model->mean[3 * i1 + 1], model->mean[3 * i1 + 2]};
                CHECK(length(s.positions()[i1] - s.positions()[i0]) == doctest::Approx(length(r1 - r0)).epsilon(1e-5));
            }
            for (const Vec3& t : s.tangents()) CHECK(length(t) == doctest::Approx(1.0f).epsilon(1e-4));
            CHECK(s.strandCount() == 128u);
            for (const Vec3& t : s.strandTangents()) CHECK(length(t) == doctest::Approx(1.0f).epsilon(1e-4));
        }
        // Wrong bone count is refused.
        std::vector<BoneState> wrong(model->meta.driverBoneCount + 1);
        FrameInput bad{wrong, {}, {}, 1.0f / 60.0f};
        CHECK_FALSE(s.step(bad).ok());
    }
}

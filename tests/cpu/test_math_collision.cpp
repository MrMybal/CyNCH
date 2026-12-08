// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT

#include "cynch/core/collision.hpp"
#include "cynch/core/features.hpp"
#include "cynch/core/math.hpp"
#include "cynch/core/rig.hpp"

#include <cynnl/core/types.hpp>

#include <doctest/doctest.h>

#include <cmath>
#include <vector>

using namespace cynch;

TEST_CASE("math: quaternion rotate / log / exp round trip") {
    const Quat q = normalize(quatFromAxisAngle({0.3f, 1.0f, -0.2f}, 1.1f));
    const Vec3 v{0.4f, -0.7f, 1.3f};
    const Vec3 r = rotate(q, v);
    CHECK(length(r) == doctest::Approx(length(v)).epsilon(1e-5));
    const Vec3 back = rotateInv(q, r);
    CHECK(length(back - v) < 1e-5f);
    const Vec3 lv = quatLog(q);
    CHECK(length(lv) == doctest::Approx(1.1f).epsilon(1e-4));
    const Quat q2 = quatExp(lv);
    CHECK(length(rotate(q2, v) - r) < 1e-5f);
    const Quat h = slerp(Quat::identity(), q, 0.5f);
    CHECK(length(quatLog(h)) == doctest::Approx(0.55f).epsilon(1e-3));
}

TEST_CASE("math: finite-difference bone velocities") {
    BoneState prev[1], cur[1];
    prev[0].position = {0, 0, 0};
    prev[0].rotation = Quat::identity();
    cur[0].position = {0.1f, 0, 0};
    cur[0].rotation = quatFromAxisAngle({0, 1, 0}, 0.05f);
    deriveBoneVelocities(prev, cur, 0.01f);
    CHECK(cur[0].linearVelocity.x == doctest::Approx(10.0f));
    CHECK(cur[0].angularVelocity.y == doctest::Approx(5.0f).epsilon(1e-3));
}

TEST_CASE("collision: single capsule and sphere projection leaves zero penetration") {
    const Capsule cap{{0, 0, 0}, {0, 1, 0}, 0.2f};
    const Capsule sph{{2, 0, 0}, {2, 0, 0}, 0.3f};
    cynnl::Rng rng(5);
    for (int i = 0; i < 2000; ++i) {
        const Vec3 p{rng.nextUniform(-0.5f, 2.5f), rng.nextUniform(-0.5f, 1.5f), rng.nextUniform(-0.5f, 0.5f)};
        const Capsule cs[2] = {cap, sph};
        const Vec3 q = projectOutOfCapsules(p, cs, 0.01f);
        CHECK(maxPenetration(q, cs, 0.01f) <= 1e-5f);
        if (maxPenetration(p, cs, 0.01f) == 0.0f) {
            CHECK(length(q - p) == 0.0f); // outside points never move
        }
    }
    // Point exactly on the axis uses the fallback direction.
    const Vec3 q = projectOutOfCapsules({0, 0.5f, 0}, std::span<const Capsule>(&cap, 1), 0.0f, 4, {0, 0, -1});
    CHECK(q.z == doctest::Approx(-0.2f));
}

TEST_CASE("collision: body colliders (overlapping capsules) leave < 0.5 mm penetration") {
    MotionDesc md;
    md.scenario = MotionScenario::Mixed;
    md.frameCount = 120;
    md.seed = 11;
    const MotionSequence seq = generateMotion(md);
    const auto defs = defaultBodyColliders();
    cynnl::Rng rng(9);
    float worst = 0.0f;
    for (uint32_t f = 0; f < seq.frameCount(); f += 7) {
        const auto col = collidersWorld(defs, seq.poses[f]);
        const Vec3 c = seq.poses[f].bones[0].translation;
        for (int i = 0; i < 400; ++i) {
            const Vec3 p = c + Vec3{rng.nextUniform(-0.4f, 0.4f), rng.nextUniform(-1.0f, 1.0f), rng.nextUniform(-0.4f, 0.4f)};
            const Vec3 q = projectOutOfCapsules(p, col, 0.012f, kDefaultCollisionPasses, p - c);
            worst = std::max(worst, maxPenetration(q, col, 0.012f));
        }
    }
    CHECK(worst < 5e-4f);
}

TEST_CASE("features: layout dimensions fit CyNNL limits") {
    CHECK(FeatureLayout{3, 16}.featureDim() == 31u);
    CHECK(FeatureLayout{3, 16}.inputDim() == 63u);
    CHECK(FeatureLayout{1, 16}.inputDim() == 51u);
    std::vector<float> raw(31), out(31), mean(31, 0.0f), sd(31, 1.0f);
    BoneState b[3];
    b[0].linearVelocity = {1e30f, NAN, 0.0f};
    ExternalForces f;
    f.wind = {INFINITY, 0, 0};
    computeRawFeatures(b, {}, f, 1.0f / 60.0f, raw);
    normalizeFeatures(raw, mean, sd, out);
    for (float v : out) {
        CHECK(std::isfinite(v));
        CHECK(std::fabs(v) <= kFeatureClamp);
    }
    CHECK(softClamp(1e9f, 4.0f) <= 4.0f);
    CHECK(softClamp(NAN, 4.0f) == 0.0f);
    CHECK(softClamp(softClampInverse(2.5f, 4.0f), 4.0f) == doctest::Approx(2.5f).epsilon(1e-5));
}

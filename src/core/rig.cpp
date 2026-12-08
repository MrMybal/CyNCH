// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT

#include "cynch/core/rig.hpp"

#include "cynch/core/collision.hpp"

#include <cynnl/core/types.hpp>

#include <algorithm>
#include <cmath>

namespace cynch {

namespace {

constexpr float kHipHeight = 0.95f;
constexpr Vec3 kHeadOffset{0.0f, 0.70f, 0.01f};
constexpr Vec3 kLeftHip{0.10f, -0.02f, 0.0f};
constexpr Vec3 kRightHip{-0.10f, -0.02f, 0.0f};

float deg(float d) noexcept { return d * (kPi / 180.0f); }

float smoothstep(float e0, float e1, float x) noexcept {
    const float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

float approach(float value, float target, float rate, float dt) noexcept {
    return value + (target - value) * std::min(1.0f, rate * dt);
}

struct Gust {
    float start = 0.0f;
    float duration = 1.0f;
    Vec3 vector{};
};

} // namespace

std::vector<ColliderDef> defaultBodyColliders() {
    const uint32_t pelvis = static_cast<uint32_t>(RigBone::Pelvis);
    const uint32_t head = static_cast<uint32_t>(RigBone::Head);
    return {
        {pelvis, {0.0f, 0.00f, 0.0f}, {0.0f, 0.45f, 0.0f}, 0.15f},     // torso
        {pelvis, {-0.19f, 0.50f, 0.0f}, {0.19f, 0.50f, 0.0f}, 0.075f}, // shoulders
        {pelvis, {0.0f, 0.52f, 0.0f}, {0.0f, 0.66f, 0.01f}, 0.055f},   // neck
        {head, {0.0f, 0.02f, 0.0f}, {0.0f, 0.02f, 0.0f}, 0.105f},      // head (sphere)
        {static_cast<uint32_t>(RigBone::LeftLeg), {0.0f, 0.0f, 0.0f}, {0.0f, -0.82f, 0.0f}, 0.075f},
        {static_cast<uint32_t>(RigBone::RightLeg), {0.0f, 0.0f, 0.0f}, {0.0f, -0.82f, 0.0f}, 0.075f},
    };
}

std::vector<Capsule> collidersWorld(std::span<const ColliderDef> defs, const RigPose& pose) {
    std::vector<Capsule> out;
    out.reserve(defs.size());
    for (const ColliderDef& d : defs) {
        const Transform& t = pose.bones[std::min<uint32_t>(d.bone, static_cast<uint32_t>(RigBone::Count) - 1u)];
        out.push_back({t.apply(d.a), t.apply(d.b), d.radius});
    }
    return out;
}

RigPose interpolate(const RigPose& a, const RigPose& b, float t) noexcept {
    RigPose r;
    for (uint32_t i = 0; i < static_cast<uint32_t>(RigBone::Count); ++i) {
        r.bones[i] = interpolate(a.bones[i], b.bones[i], t);
    }
    return r;
}

MotionSequence generateMotion(const MotionDesc& desc) {
    MotionSequence seq;
    seq.desc = desc;
    const uint32_t n = std::max<uint32_t>(desc.frameCount, 1u);
    seq.poses.resize(n);
    seq.forces.resize(n);

    cynnl::Rng rng(desc.seed * 0x9E3779B97F4A7C15ull + static_cast<uint64_t>(desc.scenario) * 7919ull + 17ull);
    const MotionScenario sc = desc.scenario;
    const float k = std::max(0.0f, desc.intensity);
    const float dt = desc.dt;

    auto uni = [&](float lo, float hi) { return rng.nextUniform(lo, hi); };
    auto chance = [&](float perSecond) { return rng.nextUniform01() < perSecond * dt; };

    // Locomotion state
    Vec3 pos{0.0f, kHipHeight, 0.0f};
    float heading = uni(-kPi, kPi);
    float speed = 0.0f, targetSpeed = 0.0f;
    float yawRate = 0.0f, targetYawRate = 0.0f;
    float segmentLeft = 0.0f;
    float abruptRate = 0.0f, abruptLeft = 0.0f;
    float jumpT = -1.0f, jumpDur = 0.55f, jumpH = 0.0f;
    float legPhase = 0.0f, legAmp = 0.0f;
    float prevSpeed = 0.0f, lean = 0.0f;
    // Head
    float headYaw = 0.0f, headPitch = 0.0f, headYawT = 0.0f, headPitchT = 0.0f, headSeg = 0.0f, headRate = 3.0f;
    // Wind
    float windDir = uni(-kPi, kPi);
    float windDrift = uni(-0.25f, 0.25f);
    float windBase = 0.0f, turb = 0.0f, turbT = 0.0f;
    switch (sc) {
    case MotionScenario::GustStorm: windBase = uni(3.0f, 7.0f); turbT = uni(0.3f, 0.7f); break;
    case MotionScenario::Idle: windBase = uni(0.3f, 1.5f); turbT = uni(0.0f, 0.2f); break;
    default: windBase = uni(0.0f, 3.0f); turbT = uni(0.0f, 0.35f); break;
    }
    std::vector<Gust> gusts;
    const float gustRate = sc == MotionScenario::GustStorm ? 0.9f : (sc == MotionScenario::Idle ? 0.1f : 0.3f);

    const float warmup = 0.3f; // every sequence starts from rest

    for (uint32_t f = 0; f < n; ++f) {
        const float t = static_cast<float>(f) * dt;
        const bool active = t >= warmup && sc != MotionScenario::Idle;

        // --- speed / turn segments
        segmentLeft -= dt;
        if (segmentLeft <= 0.0f) {
            segmentLeft = uni(0.8f, 2.0f);
            switch (sc) {
            case MotionScenario::RunAndTurn: targetSpeed = uni(2.0f, 5.0f); targetYawRate = uni(-1.2f, 1.2f); break;
            case MotionScenario::GustStorm: targetSpeed = uni(0.0f, 1.2f); targetYawRate = uni(-0.6f, 0.6f); break;
            case MotionScenario::StopAndGo:
                targetSpeed = (rng.nextU32() & 1u) ? uni(3.5f, 6.0f) : 0.0f;
                targetYawRate = uni(-0.5f, 0.5f);
                break;
            case MotionScenario::Mixed: targetSpeed = uni(0.0f, 4.5f); targetYawRate = uni(-1.5f, 1.5f); break;
            case MotionScenario::Idle: targetSpeed = 0.0f; targetYawRate = 0.0f; break;
            }
            targetSpeed *= k;
            targetYawRate *= k;
        }
        const float accelRate = sc == MotionScenario::StopAndGo ? 7.0f : 2.5f;
        speed = approach(speed, active ? targetSpeed : 0.0f, accelRate, dt);
        yawRate = approach(yawRate, active ? targetYawRate : 0.0f, 4.0f, dt);

        if (active && abruptLeft <= 0.0f &&
            ((sc == MotionScenario::RunAndTurn && chance(0.35f)) || (sc == MotionScenario::Mixed && chance(0.25f)) ||
             (sc == MotionScenario::StopAndGo && chance(0.15f)))) {
            const float angle = deg(uni(90.0f, 180.0f)) * ((rng.nextU32() & 1u) ? 1.0f : -1.0f);
            abruptLeft = uni(0.25f, 0.45f);
            abruptRate = angle / abruptLeft * std::min(1.0f, k);
        }
        float extraYaw = 0.0f;
        if (abruptLeft > 0.0f) {
            extraYaw = abruptRate;
            abruptLeft -= dt;
        }
        heading += (yawRate + extraYaw) * dt;
        pos.x += std::sin(heading) * speed * dt;
        pos.z += std::cos(heading) * speed * dt;

        if (active && jumpT < 0.0f &&
            ((sc == MotionScenario::StopAndGo && chance(0.2f)) || (sc == MotionScenario::Mixed && chance(0.1f)))) {
            jumpT = 0.0f;
            jumpDur = uni(0.45f, 0.65f);
            jumpH = uni(0.15f, 0.35f) * std::min(1.0f, k);
        }
        float jumpY = 0.0f;
        if (jumpT >= 0.0f) {
            const float u = jumpT / jumpDur;
            jumpY = 4.0f * jumpH * u * (1.0f - u);
            jumpT += dt;
            if (jumpT >= jumpDur) {
                jumpT = -1.0f;
            }
        }

        if (speed > 0.2f) {
            legPhase += dt * 2.0f * kPi * (0.9f + 0.32f * speed);
        }
        legAmp = approach(legAmp, std::clamp(0.17f * speed, 0.0f, 0.75f), 6.0f, dt);
        const float accel = (speed - prevSpeed) / dt;
        prevSpeed = speed;
        lean = approach(lean, std::clamp(0.05f * speed + 0.03f * accel, -0.2f, 0.35f), 5.0f, dt);
        const float bob = 0.035f * std::min(speed, 4.0f) * 0.25f * std::fabs(std::sin(legPhase));

        // --- head
        headSeg -= dt;
        if (headSeg <= 0.0f) {
            headSeg = uni(0.7f, 2.0f);
            headYawT = uni(-0.6f, 0.6f) * std::min(1.0f, k);
            headPitchT = uni(-0.25f, 0.3f) * std::min(1.0f, k);
            headRate = 3.0f;
            if (sc != MotionScenario::Idle && (rng.nextU32() % 3u) == 0u) {
                headYawT = (rng.nextU32() & 1u ? 1.0f : -1.0f) * uni(0.8f, 1.2f) * std::min(1.0f, k); // abrupt look
                headRate = 12.0f;
            }
        }
        headYaw = approach(headYaw, headYawT, headRate, dt);
        headPitch = approach(headPitch, headPitchT, headRate, dt);

        // --- wind
        windDir += windDrift * dt;
        turb = approach(turb, turbT, 0.5f, dt);
        if (chance(gustRate)) {
            const float mag = (sc == MotionScenario::GustStorm ? uni(3.0f, 9.0f) : uni(1.5f, 5.0f)) * k;
            const float dir = windDir + deg(uni(-60.0f, 60.0f));
            gusts.push_back({t, uni(0.4f, 1.4f), Vec3{std::sin(dir) * mag, uni(-0.1f, 0.25f) * mag, std::cos(dir) * mag}});
        }
        Vec3 wind{std::sin(windDir) * windBase * k, 0.0f, std::cos(windDir) * windBase * k};
        for (const Gust& g : gusts) {
            const float u = (t - g.start) / g.duration;
            if (u > 0.0f && u < 1.0f) {
                const float s = std::sin(kPi * u);
                wind += g.vector * (s * s);
            }
        }
        std::erase_if(gusts, [t](const Gust& g) { return t > g.start + g.duration; });

        // --- pose
        RigPose& pose = seq.poses[f];
        Transform& pelvis = pose.bones[static_cast<uint32_t>(RigBone::Pelvis)];
        pelvis.translation = Vec3{pos.x, pos.y + bob + jumpY, pos.z};
        pelvis.rotation = normalize(quatFromAxisAngle({0.0f, 1.0f, 0.0f}, heading) *
                                    quatFromAxisAngle({1.0f, 0.0f, 0.0f}, lean));
        const float swing = legAmp * std::sin(legPhase);
        pose.bones[static_cast<uint32_t>(RigBone::LeftLeg)] =
            pelvis * Transform{quatFromAxisAngle({1.0f, 0.0f, 0.0f}, swing), kLeftHip};
        pose.bones[static_cast<uint32_t>(RigBone::RightLeg)] =
            pelvis * Transform{quatFromAxisAngle({1.0f, 0.0f, 0.0f}, -swing), kRightHip};
        pose.bones[static_cast<uint32_t>(RigBone::Head)] =
            pelvis * Transform{normalize(quatFromAxisAngle({0.0f, 1.0f, 0.0f}, headYaw) *
                                         quatFromAxisAngle({1.0f, 0.0f, 0.0f}, headPitch)),
                               kHeadOffset};

        ExternalForces& fx = seq.forces[f];
        fx.wind = wind;
        fx.turbulence = std::clamp(turb, 0.0f, 1.0f);
        fx.gravity = Vec3{0.0f, -9.81f, 0.0f};
    }
    return seq;
}

std::vector<RigBone> driverBonesFor(ModelKind kind) {
    if (kind == ModelKind::Cloth) {
        return {RigBone::Pelvis, RigBone::LeftLeg, RigBone::RightLeg};
    }
    return {RigBone::Head, RigBone::Pelvis}; // the torso carries the neck / shoulder colliders
}

void driverBoneStates(const MotionSequence& seq, std::span<const RigBone> drivers, uint32_t frame,
                      std::span<BoneState> out) {
    const uint32_t f = std::min(frame, seq.frameCount() - 1u);
    const size_t n = std::min(drivers.size(), out.size());
    for (size_t i = 0; i < n; ++i) {
        const Transform& t = seq.poses[f].bones[static_cast<uint32_t>(drivers[i])];
        out[i].position = t.translation;
        out[i].rotation = t.rotation;
        out[i].linearVelocity = {};
        out[i].angularVelocity = {};
    }
    if (f > 0) {
        BoneState prev[static_cast<uint32_t>(RigBone::Count)];
        for (size_t i = 0; i < n; ++i) {
            const Transform& t = seq.poses[f - 1u].bones[static_cast<uint32_t>(drivers[i])];
            prev[i].position = t.translation;
            prev[i].rotation = t.rotation;
        }
        deriveBoneVelocities(std::span<const BoneState>(prev, n), out.subspan(0, n), seq.desc.dt);
    }
}

// ---------------------------------------------------------------------------------------------
// Cape
// ---------------------------------------------------------------------------------------------
ClothAsset makeCape(const ClothAssetDesc& d) {
    ClothAsset a;
    a.desc = d;
    const uint32_t cols = std::max<uint32_t>(d.columns, 2u);
    const uint32_t rows = std::max<uint32_t>(d.rows, 2u);
    a.desc.columns = cols;
    a.desc.rows = rows;
    a.restLocal.resize(static_cast<size_t>(cols) * rows);
    for (uint32_t r = 0; r < rows; ++r) {
        const float v = static_cast<float>(r) / static_cast<float>(rows - 1u);
        const float w = d.topWidth + (d.bottomWidth - d.topWidth) * v;
        for (uint32_t c = 0; c < cols; ++c) {
            const float u = static_cast<float>(c) / static_cast<float>(cols - 1u);
            a.restLocal[static_cast<size_t>(r) * cols + c] =
                Vec3{(u - 0.5f) * w, d.topHeight - v * d.length, d.backOffset - 0.06f * v};
        }
    }
    a.triangles.reserve(static_cast<size_t>(cols - 1u) * (rows - 1u) * 6u);
    for (uint32_t r = 0; r + 1u < rows; ++r) {
        for (uint32_t c = 0; c + 1u < cols; ++c) {
            const uint32_t i00 = r * cols + c, i01 = i00 + 1u, i10 = i00 + cols, i11 = i10 + 1u;
            if (((r + c) & 1u) == 0u) {
                a.triangles.insert(a.triangles.end(), {i00, i10, i11, i00, i11, i01});
            } else {
                a.triangles.insert(a.triangles.end(), {i00, i10, i01, i01, i10, i11});
            }
        }
    }
    const float area = 0.5f * (d.topWidth + d.bottomWidth) * d.length;
    const float vertexMass = d.massPerArea * area / static_cast<float>(a.restLocal.size());
    a.invMass.assign(a.restLocal.size(), 1.0f / vertexMass);
    for (uint32_t c = 0; c < cols; ++c) {
        a.pinned.push_back(c);
        a.invMass[c] = 0.0f;
    }
    return a;
}

// ---------------------------------------------------------------------------------------------
// Hair
// ---------------------------------------------------------------------------------------------
HairAsset makeHair(const HairAssetDesc& d) {
    HairAsset a;
    a.desc = d;
    const uint32_t R = std::max<uint32_t>(d.rings, 2u);
    const uint32_t M = std::max<uint32_t>(d.perRing, 2u);
    const uint32_t P = std::clamp<uint32_t>(d.pointsPerGuide, 3u, 32u);
    a.desc.rings = R;
    a.desc.perRing = M;
    a.desc.pointsPerGuide = P;
    const uint32_t G = R * M;
    a.restLocal.resize(static_cast<size_t>(G) * P);
    a.rootNormals.resize(G);
    a.invMass.assign(a.restLocal.size(), 1.0f / d.pointMass);

    const Capsule headSphere{d.headCenter, d.headCenter, d.headRadius + 0.012f};
    const Vec3 down{0.0f, -1.0f, 0.0f};
    for (uint32_t i = 0; i < R; ++i) {
        for (uint32_t j = 0; j < M; ++j) {
            const uint32_t g = i * M + j;
            const float phi = deg(-160.0f + 320.0f * static_cast<float>(j) / static_cast<float>(M - 1u));
            const float aphi = std::fabs(phi);
            const float thetaMax = deg(105.0f) + (deg(58.0f) - deg(105.0f)) * smoothstep(deg(80.0f), deg(160.0f), aphi);
            const float theta = deg(12.0f) + (thetaMax - deg(12.0f)) * static_cast<float>(i) / static_cast<float>(R - 1u);
            const Vec3 n{std::sin(theta) * std::sin(phi), std::cos(theta), -std::sin(theta) * std::cos(phi)};
            const float len = d.backLength + (d.frontLength - d.backLength) * smoothstep(deg(60.0f), deg(160.0f), aphi);
            const float seg = len / static_cast<float>(P - 1u);
            a.rootNormals[g] = n;
            Vec3* pts = &a.restLocal[static_cast<size_t>(g) * P];
            pts[0] = d.headCenter + n * (d.headRadius + 0.004f);
            pts[1] = pts[0] + n * seg;
            const Vec3 outward = normalizeOr(Vec3{n.x, 0.0f, n.z}, Vec3{0.0f, 0.0f, -1.0f});
            for (uint32_t p = 2; p < P; ++p) {
                const float blend = std::min(1.0f, static_cast<float>(p - 1u) / 3.0f);
                Vec3 dir = normalize(n * (1.0f - blend) + (down + outward * 0.35f) * blend);
                Vec3 q = pts[p - 1u] + dir * seg;
                for (int it = 0; it < 4; ++it) { // keep the rest style outside the head, fixed length
                    q = projectOutOfCapsules(q, std::span<const Capsule>(&headSphere, 1), 0.0f, 1, n);
                    q = pts[p - 1u] + normalizeOr(q - pts[p - 1u], dir) * seg;
                }
                pts[p] = q;
            }
            a.pinned.push_back(g * P);
            a.pinned.push_back(g * P + 1u);
            a.invMass[static_cast<size_t>(g) * P] = 0.0f;
            a.invMass[static_cast<size_t>(g) * P + 1u] = 0.0f;
        }
    }
    for (uint32_t i = 0; i + 1u < R; ++i) {
        for (uint32_t j = 0; j + 1u < M; ++j) {
            const uint32_t g00 = i * M + j, g01 = g00 + 1u, g10 = g00 + M, g11 = g10 + 1u;
            a.scalpTriangles.insert(a.scalpTriangles.end(), {g00, g10, g11, g00, g11, g01});
        }
    }
    return a;
}

} // namespace cynch

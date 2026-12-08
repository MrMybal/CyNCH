// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT
//
// Hair: the guide points are reconstructed by cynch_cloth_reconstruct (pass RECONSTRUCT, same
// reduced space). This file adds:
//   CYNCH_PASS_TANGENTS : unit tangents of the guide points (segment directions)
//   CYNCH_PASS_STRANDS  : 10k-100k rendered strands, one thread per (strand, instance):
//                         barycentric interpolation of the 3 guides of its scalp triangle,
//                         deterministic clumping toward the dominant guide and helical curl,
//                         head / neck / shoulder projection, segment tangents.

import cynch;

struct PushConstants {
    uint instanceCount;
    uint guideCount;
    uint pointsPerGuide;
    uint strandCount;
    uint collisionPasses;
    float collisionMargin;
    float curlRadius;
    float curlFrequency;
    float clumpStrength;
    uint pad0;
};
[[vk::push_constant]] PushConstants pc;

static const float kTwoPi = 6.28318530717958647692;

#if defined(CYNCH_PASS_TANGENTS)
[[vk::binding(0, 0)]] StructuredBuffer<float> gPositions;  // [instance][G * PG * 3]
[[vk::binding(1, 0)]] RWStructuredBuffer<float> gTangents; // [instance][G * PG * 3]

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint PG = pc.pointsPerGuide;
    uint n = pc.guideCount * PG;
    uint i = tid.x, inst = tid.y;
    if (i >= n || inst >= pc.instanceCount) {
        return;
    }
    uint j = i % PG;
    uint g0 = i - j;
    uint j0 = j + 1u < PG ? j : j - 1u;
    uint b = (inst * n + g0 + j0) * 3u;
    float3 a = float3(gPositions[b], gPositions[b + 1u], gPositions[b + 2u]);
    float3 c = float3(gPositions[b + 3u], gPositions[b + 4u], gPositions[b + 5u]);
    float3 t = cynchNormalizeOr(c - a, float3(0.0, -1.0, 0.0));
    uint o = (inst * n + i) * 3u;
    gTangents[o] = t.x;
    gTangents[o + 1u] = t.y;
    gTangents[o + 2u] = t.z;
}
#endif

#if defined(CYNCH_PASS_STRANDS)
[[vk::binding(0, 0)]] StructuredBuffer<CynchInstanceInput> gInputs;
[[vk::binding(1, 0)]] StructuredBuffer<float> gGuidePositions; // [instance][G * PG * 3]
[[vk::binding(2, 0)]] StructuredBuffer<uint> gScalpTriangles;  // [3T] guide indices
[[vk::binding(3, 0)]] StructuredBuffer<CynchStrandRoot> gRoots; // [S]
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gStrandPositions; // [instance][S * PG * 3]
[[vk::binding(5, 0)]] RWStructuredBuffer<float> gStrandTangents;  // [instance][S * PG * 3]

float3 guidePoint(uint inst, uint g, uint j) {
    uint o = ((inst * pc.guideCount + g) * pc.pointsPerGuide + j) * 3u;
    return float3(gGuidePositions[o], gGuidePositions[o + 1u], gGuidePositions[o + 2u]);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint s = tid.x, inst = tid.y;
    if (s >= pc.strandCount || inst >= pc.instanceCount) {
        return;
    }
    uint PG = pc.pointsPerGuide;
    CynchStrandRoot r = gRoots[s];
    uint g0 = gScalpTriangles[3u * r.triangle];
    uint g1 = gScalpTriangles[3u * r.triangle + 1u];
    uint g2 = gScalpTriangles[3u * r.triangle + 2u];
    float w0 = 1.0 - r.b1 - r.b2;

    float3 base[CYNCH_MAX_POINTS_PER_GUIDE];
    for (uint j = 0u; j < PG; ++j) {
        base[j] = guidePoint(inst, g0, j) * w0 + guidePoint(inst, g1, j) * r.b1 + guidePoint(inst, g2, j) * r.b2;
    }
    CynchCapsule caps[CYNCH_MAX_COLLIDERS] = gInputs[inst].colliders;
    uint capCount = gInputs[inst].colliderCount;
    float invLast = 1.0 / float(PG - 1u);
    float3 outP[CYNCH_MAX_POINTS_PER_GUIDE];
    for (uint j = 0u; j < PG; ++j) {
        float t = float(j) * invLast;
        uint j0 = j + 1u < PG ? j : j - 1u;
        float3 T = cynchNormalizeOr(base[j0 + 1u] - base[j0], float3(0.0, -1.0, 0.0));
        float3 refAxis = abs(T.y) < 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
        float3 B1 = normalize(cross(T, refAxis));
        float3 B2 = cross(T, B1);
        float ang = r.curlPhase + kTwoPi * pc.curlFrequency * t;
        float rad = pc.curlRadius * r.curlScale * t;
        float3 p = lerp(base[j], guidePoint(inst, r.clumpGuide, j), pc.clumpStrength * t);
        p += (B1 * cos(ang) + B2 * sin(ang)) * rad;
        outP[j] = cynchProjectOut(p, caps, capCount, pc.collisionMargin, pc.collisionPasses, T);
    }
    uint o = (inst * pc.strandCount + s) * PG * 3u;
    for (uint j = 0u; j < PG; ++j) {
        uint j0 = j + 1u < PG ? j : j - 1u;
        float3 T = cynchNormalizeOr(outP[j0 + 1u] - outP[j0], float3(0.0, -1.0, 0.0));
        gStrandPositions[o + 3u * j] = outP[j].x;
        gStrandPositions[o + 3u * j + 1u] = outP[j].y;
        gStrandPositions[o + 3u * j + 2u] = outP[j].z;
        gStrandTangents[o + 3u * j] = T.x;
        gStrandTangents[o + 3u * j + 1u] = T.y;
        gStrandTangents[o + 3u * j + 2u] = T.z;
    }
}
#endif

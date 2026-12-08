// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT
//
// Reduced-space reconstruction (cape, and the guide points of hair), one thread per (point, instance):
//   local = mean + sum_k (coeffNorm_k * std_k) * basis_k      (FP16 PCA basis, FP32 accumulation)
//   world = bone0 * local, then capsule / sphere projection (pinned points are exact, never projected)
// Passes (one SPIR-V program each):
//   CYNCH_PASS_RECONSTRUCT : positions
//   CYNCH_PASS_TRINORMALS  : per-triangle area-weighted normals
//   CYNCH_PASS_NORMALS     : smooth vertex normals (vertex -> triangle CSR gather, no atomics)

import cynch;

struct PushConstants {
    uint instanceCount;
    uint pointCount;
    uint pcaRank;
    uint collisionPasses;
    float collisionMargin;
    uint triangleCount;
};
[[vk::push_constant]] PushConstants pc;

#if defined(CYNCH_PASS_RECONSTRUCT)
[[vk::binding(0, 0)]] StructuredBuffer<CynchInstanceInput> gInputs;
[[vk::binding(1, 0)]] StructuredBuffer<float> gCoeffNorm;   // [instance][K]
[[vk::binding(2, 0)]] StructuredBuffer<float> gCoeffStd;    // [K]
[[vk::binding(3, 0)]] StructuredBuffer<float> gMean;        // [3P]
[[vk::binding(4, 0)]] StructuredBuffer<uint2> gBasis;       // [P][K] FP16 (x, y, z, 0)
[[vk::binding(5, 0)]] StructuredBuffer<uint> gPinned;       // [P] 0/1
[[vk::binding(6, 0)]] RWStructuredBuffer<float> gPositions; // [instance][3P]

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint p = tid.x, inst = tid.y;
    if (p >= pc.pointCount || inst >= pc.instanceCount) {
        return;
    }
    uint K = pc.pcaRank;
    float3 local = float3(gMean[3u * p], gMean[3u * p + 1u], gMean[3u * p + 2u]);
    uint cBase = inst * K;
    uint bBase = p * K;
    for (uint k = 0u; k < K; ++k) {
        float c = gCoeffNorm[cBase + k] * gCoeffStd[k];
        local += c * cynchUnpackBasis(gBasis[bBase + k]);
    }
    float4 q = gInputs[inst].boneRotation;
    float3 t = gInputs[inst].bonePosition.xyz;
    float3 w = cynchRotate(q, local) + t;
    if (gPinned[p] == 0u) {
        w = cynchProjectOut(w, gInputs[inst].colliders, gInputs[inst].colliderCount, pc.collisionMargin,
                            pc.collisionPasses, w - t);
    }
    uint o = (inst * pc.pointCount + p) * 3u;
    gPositions[o] = w.x;
    gPositions[o + 1u] = w.y;
    gPositions[o + 2u] = w.z;
}
#endif

#if defined(CYNCH_PASS_TRINORMALS)
[[vk::binding(0, 0)]] StructuredBuffer<uint> gTriangles;    // [3T]
[[vk::binding(1, 0)]] StructuredBuffer<float> gPositions;   // [instance][3P]
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gTriNormals; // [instance][3T]

float3 loadP(uint inst, uint v) {
    uint o = (inst * pc.pointCount + v) * 3u;
    return float3(gPositions[o], gPositions[o + 1u], gPositions[o + 2u]);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint t = tid.x, inst = tid.y;
    if (t >= pc.triangleCount || inst >= pc.instanceCount) {
        return;
    }
    float3 a = loadP(inst, gTriangles[3u * t]);
    float3 b = loadP(inst, gTriangles[3u * t + 1u]);
    float3 c = loadP(inst, gTriangles[3u * t + 2u]);
    float3 n = cross(b - a, c - a);
    uint o = (inst * pc.triangleCount + t) * 3u;
    gTriNormals[o] = n.x;
    gTriNormals[o + 1u] = n.y;
    gTriNormals[o + 2u] = n.z;
}
#endif

#if defined(CYNCH_PASS_NORMALS)
[[vk::binding(0, 0)]] StructuredBuffer<CynchInstanceInput> gInputs;
[[vk::binding(1, 0)]] StructuredBuffer<uint> gVtOffsets;    // [P + 1]
[[vk::binding(2, 0)]] StructuredBuffer<uint> gVtList;
[[vk::binding(3, 0)]] StructuredBuffer<float> gTriNormals;  // [instance][3T]
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gNormals;   // [instance][3P]

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint v = tid.x, inst = tid.y;
    if (v >= pc.pointCount || inst >= pc.instanceCount) {
        return;
    }
    float3 n = float3(0.0, 0.0, 0.0);
    uint tBase = inst * pc.triangleCount;
    for (uint k = gVtOffsets[v]; k < gVtOffsets[v + 1u]; ++k) {
        uint o = (tBase + gVtList[k]) * 3u;
        n += float3(gTriNormals[o], gTriNormals[o + 1u], gTriNormals[o + 2u]);
    }
    float3 fallback = cynchRotate(gInputs[inst].boneRotation, float3(0.0, 0.0, -1.0));
    n = cynchNormalizeOr(n, fallback);
    uint o = (inst * pc.pointCount + v) * 3u;
    gNormals[o] = n.x;
    gNormals[o + 1u] = n.y;
    gNormals[o + 2u] = n.z;
}
#endif

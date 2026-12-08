// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT
//
// GPU multi-step rollout training of the recurrent reduced model (CyNNL 0.4.0 split train API):
//   CYNCH_PASS_INIT    (b)    : window start -> z(t-1), z(t-2) from ground truth (rest before the
//                               sequence start) + Gaussian state noise (hashed, deterministic)
//   per rollout step r:
//     CYNCH_PASS_PREPARE (b,i): network input [features(start + r), z(t-1), z(t-2)]
//     VkNetwork::recordTrainForward
//     CYNCH_PASS_LOSS    (b)  : weighted MSE gradient on the pre-activation targets B*atanh(c/B),
//                               per-sample loss, then the model is fed its own bounded prediction
//                               (z(t-2) <- z(t-1), z(t-1) <- B*tanh(y/B)), detached (pushforward)
//     CYNCH_PASS_REDUCE  (1 group): fixed-order loss sum (bit-reproducible)
//     VkNetwork::recordTrainBackward (Adam + EMA)

import cynch;

struct PushConstants {
    uint batchSize;
    uint featureDim;
    uint stateDim;
    uint pcaRank;
    uint inputDim;
    uint rolloutIndex;
    uint startBase;
    uint lossIndex;
    float clampBound;
    float stateNoise;
    uint seed;
    uint step;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> gNormFeatures; // [frames][F]
[[vk::binding(1, 0)]] StructuredBuffer<float> gCoeffNorm;    // [frames][K]
[[vk::binding(2, 0)]] StructuredBuffer<float> gTargets;      // [frames][K]
[[vk::binding(3, 0)]] StructuredBuffer<float> gWeights;      // [K]
[[vk::binding(4, 0)]] StructuredBuffer<float> gRestState;    // [Z]
[[vk::binding(5, 0)]] StructuredBuffer<uint> gStarts;        // [steps][B]
[[vk::binding(6, 0)]] StructuredBuffer<uint> gSeqFirst;      // [frames]
[[vk::binding(7, 0)]] RWStructuredBuffer<float> gState;      // [B][2Z]
[[vk::binding(8, 0)]] RWStructuredBuffer<float> gTrainIn;    // [B][I]
[[vk::binding(9, 0)]] RWStructuredBuffer<float> gOut;        // [B][K] (recordTrainForward outputs)
[[vk::binding(10, 0)]] RWStructuredBuffer<float> gGrad;      // [B][K]
[[vk::binding(11, 0)]] RWStructuredBuffer<float> gSampleLoss; // [B]
[[vk::binding(12, 0)]] RWStructuredBuffer<float> gLossLog;   // [steps * maxRollout]

uint pcgHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float uniform01(uint a, uint b, uint c, uint d) {
    uint h = pcgHash(a ^ pcgHash(b ^ pcgHash(c ^ pcgHash(d))));
    return (float(h >> 8u) + 0.5) * (1.0 / 16777216.0);
}

float gaussian(uint a, uint b, uint c) {
    float u1 = uniform01(a, b, c, 0x68E31DA4u);
    float u2 = uniform01(a, b, c, 0xB5297A4Du);
    return sqrt(-2.0 * log(u1)) * cos(6.28318530718 * u2);
}

float gtState(uint g, uint back, uint k) {
    uint first = gSeqFirst[g];
    if (g < first + back) {
        return gRestState[k];
    }
    return gCoeffNorm[(g - back) * pc.pcaRank + k];
}

#if defined(CYNCH_PASS_REDUCE)
groupshared float sPartial[256];
#endif

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    uint Z = pc.stateDim, K = pc.pcaRank, F = pc.featureDim;
#if defined(CYNCH_PASS_INIT)
    uint b = tid.x;
    if (b >= pc.batchSize) {
        return;
    }
    uint start = gStarts[pc.startBase + b];
    for (uint k = 0u; k < Z; ++k) {
        gState[b * 2u * Z + k] = gtState(start, 1u, k) + pc.stateNoise * gaussian(pc.seed + pc.step, b, 2u * k);
        gState[b * 2u * Z + Z + k] = gtState(start, 2u, k) + pc.stateNoise * gaussian(pc.seed + pc.step, b, 2u * k + 1u);
    }
#endif

#if defined(CYNCH_PASS_PREPARE)
    uint n = pc.batchSize * pc.inputDim;
    uint idx = tid.x;
    if (idx >= n) {
        return;
    }
    uint b = idx / pc.inputDim, i = idx % pc.inputDim;
    uint g = gStarts[pc.startBase + b] + pc.rolloutIndex;
    float v;
    if (i < F) {
        v = gNormFeatures[g * F + i];
    } else if (i < F + Z) {
        v = gState[b * 2u * Z + (i - F)];
    } else {
        v = gState[b * 2u * Z + Z + (i - F - Z)];
    }
    gTrainIn[idx] = v;
#endif

#if defined(CYNCH_PASS_LOSS)
    uint b = tid.x;
    if (b >= pc.batchSize) {
        return;
    }
    uint g = gStarts[pc.startBase + b] + pc.rolloutIndex;
    float loss = 0.0;
    for (uint k = 0u; k < K; ++k) {
        float diff = gOut[b * K + k] - gTargets[g * K + k];
        gGrad[b * K + k] = 2.0 * gWeights[k] * diff;
        loss += gWeights[k] * diff * diff;
    }
    gSampleLoss[b] = loss;
    for (uint k = 0u; k < Z; ++k) {
        gState[b * 2u * Z + Z + k] = gState[b * 2u * Z + k];
        gState[b * 2u * Z + k] = cynchSoftClamp(gOut[b * K + k], pc.clampBound);
    }
#endif

#if defined(CYNCH_PASS_REDUCE)
    // Launched as ONE group of 64 threads: strided partial sums, then a fixed tree.
    float s = 0.0;
    for (uint b = gi; b < pc.batchSize; b += 64u) {
        s += gSampleLoss[b];
    }
    sPartial[gi] = s;
    GroupMemoryBarrierWithGroupSync();
    for (uint w = 32u; w > 0u; w >>= 1u) {
        if (gi < w) {
            sPartial[gi] += sPartial[gi + w];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (gi == 0u) {
        gLossLog[pc.lossIndex] = sPartial[0] / float(pc.batchSize * K);
    }
#endif
}

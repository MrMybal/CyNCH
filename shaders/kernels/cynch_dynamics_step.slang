// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT
//
// Recurrent reduced-space step, ONE 64-THREAD WORKGROUP PER INSTANCE (character):
//   in  = [normalised features, z(t-1), z(t-2)]
//   y   = MLP(in)                         FP16 path of CyNNL 0.4.0 (cynnlInlineEncodeFp16, then the
//                                         layers of the inline contract: CynnlLayerDesc + packed
//                                         half parameters), evaluated cooperatively: thread o computes
//                                         output neuron o of every layer, with the accumulation order
//                                         of cynnlMlpEvalFp16 (bias, then pairs of halves)
//   c   = B * tanh(y / B)                 (bounded state: no divergence on infinite rollouts)
//   z(t) = c[0, Z)
// A non-finite output resets the instance to its rest state (same guard as CpuNchSession).
//
// Why cooperative: one instance per thread (cynnlEvalInline) runs the ~15k multiply-adds of a 64-wide
// 3-layer MLP serially in one lane (~0.3 ms of latency on an RTX 3090, whatever the character count);
// here a layer costs at most hiddenWidth multiply-adds per lane.

import cynnl;
import cynch;

[[vk::binding(0, 0)]] StructuredBuffer<CynchInstanceInput> gInputs;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> gState;      // [instance][2 * Z]: z(t-1) then z(t-2)
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gCoeffNorm;  // [instance][K]
[[vk::binding(3, 0)]] StructuredBuffer<float> gRestState;    // [Z]
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> gResets;      // [instance] non-finite resets
[[vk::binding(5, 0)]] StructuredBuffer<CynnlInlineEvalDesc> gEvalDesc;
[[vk::binding(6, 0)]] StructuredBuffer<CynnlEncodingSliceDesc> gEncSlices;
[[vk::binding(7, 0)]] StructuredBuffer<CynnlGridLevelDesc> gGridLevels;
[[vk::binding(8, 0)]] ByteAddressBuffer gEncParamsFp16;
[[vk::binding(9, 0)]] StructuredBuffer<CynnlLayerDesc> gMlpLayers;
[[vk::binding(10, 0)]] ByteAddressBuffer gMlpFp16;
[[vk::binding(11, 0)]] StructuredBuffer<CynnlCoopLayerMeta> gCoopLayers; // bound, unused (FP16 path)
[[vk::binding(12, 0)]] ByteAddressBuffer gCoopWeights;
[[vk::binding(13, 0)]] ByteAddressBuffer gCoopBiases;

struct PushConstants {
    uint instanceCount;
    uint featureDim;
    uint stateDim;
    uint pcaRank;
    float clampBound;
    uint networkId;
};
[[vk::push_constant]] PushConstants pc;

static const uint kGroup = 64u;

groupshared float sIn[CYNNL_MAX_HIDDEN];
groupshared float sA[CYNNL_MAX_HIDDEN];
groupshared float sB[CYNNL_MAX_HIDDEN];
groupshared uint sNonFinite;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex) {
    uint inst = gid.x;
    if (inst >= pc.instanceCount) {
        return; // uniform over the group
    }
    uint F = pc.featureDim, Z = pc.stateDim, K = pc.pcaRank;
    float B = pc.clampBound;
    uint sBase = inst * 2u * Z;
    bool reset = gInputs[inst].reset != 0u;
    CynnlInlineEvalDesc desc = gEvalDesc[0];

    // 1. Network input (rest state after a reset).
    for (uint i = gi; i < CYNNL_MAX_HIDDEN; i += kGroup) {
        float v = 0.0;
        if (i < F) {
            v = gInputs[inst].features[i];
        } else if (i < F + 2u * Z) {
            uint k = (i - F) % Z;
            v = reset ? gRestState[k] : gState[sBase + (i - F)];
        }
        sIn[i] = v;
    }
    if (gi == 0u) {
        sNonFinite = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    // 2. Encoding (one lane, cheap: identity / frequency slices of a few dozen inputs).
    if (gi == 0u) {
        float inVec[CYNNL_MAX_HIDDEN];
        for (uint i = 0u; i < CYNNL_MAX_HIDDEN; ++i) {
            inVec[i] = sIn[i];
        }
        float enc[CYNNL_MAX_HIDDEN];
        cynnlInlineEncodeFp16(desc, pc.networkId, gEncSlices, gGridLevels, gEncParamsFp16, inVec, enc);
        for (uint i = 0u; i < CYNNL_MAX_HIDDEN; ++i) {
            sA[i] = i < desc.paddedEncodedDim ? enc[i] : 0.0;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // 3. Layers, one output neuron per lane.
    CynnlActivationParams act = cynnlInlineActivationParams(desc);
    uint netOff = cynnlInlineMlpParamOffset(desc, pc.networkId);
    for (uint l = 0u; l < desc.numLayers; ++l) {
        CynnlLayerDesc lay = gMlpLayers[l];
        uint wBase = netOff + lay.weightOffset;
        uint bBase = netOff + lay.biasOffset;
        for (uint o = gi; o < lay.outDim; o += kGroup) {
            float acc = (lay.useBias != 0u) ? cynnlLoadHalfAsFloat(gMlpFp16, bBase + o) : 0.0;
            uint row = wBase + o * lay.inDim;
            uint i = 0u;
            if ((row & 1u) == 0u) {
                for (; i + 1u < lay.inDim; i += 2u) {
                    float2 w2 = cynnlLoadHalf2AsFloat2(gMlpFp16, row + i);
                    acc += w2.x * sA[i] + w2.y * sA[i + 1u];
                }
            }
            for (; i < lay.inDim; ++i) {
                acc += cynnlLoadHalfAsFloat(gMlpFp16, row + i) * sA[i];
            }
            sB[o] = cynnlActivateForward(lay.activation, acc, act);
        }
        GroupMemoryBarrierWithGroupSync();
        for (uint o = gi; o < lay.outDim; o += kGroup) {
            sA[o] = sB[o];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // 4. Non-finite guard, bounded coefficients, state shift.
    for (uint k = gi; k < K; k += kGroup) {
        if (isnan(sA[k]) || isinf(sA[k])) {
            InterlockedOr(sNonFinite, 1u);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    bool finite = sNonFinite == 0u;
    uint cBase = inst * K;
    for (uint k = gi; k < K; k += kGroup) {
        float y = finite ? sA[k] : (k < Z ? cynchSoftClampInverse(gRestState[k], B) : 0.0);
        float c = cynchSoftClamp(y, B);
        gCoeffNorm[cBase + k] = c;
        if (k < Z) {
            gState[sBase + Z + k] = sIn[F + k]; // z(t-2) <- z(t-1)
            gState[sBase + k] = c;              // z(t-1) <- c
        }
    }
    if (gi == 0u && !finite) {
        gResets[inst] = gResets[inst] + 1u;
    }
}

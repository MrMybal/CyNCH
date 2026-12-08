// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT
//
// Clean-room XPBD, GPU counterpart of cynch::XpbdSolver (same sub-step order and formulas), many
// instances at once (one per simulated sequence / character): thread (element, instance).
//
// Per sub-step h:
//   CYNCH_PASS_AERO     : aerodynamic force of each triangle (drag + lift) or strand segment (drag)
//   CYNCH_PASS_PREDICT  : gather forces (CSR), integrate, predict; pinned points follow bone 0;
//                         clears the XPBD multipliers and contact flags
//   per iteration:
//     CYNCH_PASS_SOLVE  : one constraint colour (no two constraints of a colour share a movable point)
//     CYNCH_PASS_COLLIDE: capsule / sphere projection
//   CYNCH_PASS_FINALIZE : velocities (damping, friction on contact), x = p
//
// Drives (bone, wind, gravity, colliders) are interpolated per sub-step by the host, exactly like
// XpbdSolver::step, and read from gDrive[driveBase + instance].

import cynch;

struct PushConstants {
    uint instanceCount;
    uint particleCount;
    uint constraintCount;
    uint aeroElementCount;
    uint aeroArity;
    uint colorBegin;
    uint colorCount;
    uint driveBase;
    float h;
    float damping;
    float friction;
    float collisionMargin;
    float airDensity;
    float dragCoefficient;
    float liftCoefficient;
    float maxSpeed;
    float aeroWidth;
    uint collisionPasses;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<CynchXpbdDrive> gDrive;
[[vk::binding(1, 0)]] StructuredBuffer<float> gInvMass;            // [n]
[[vk::binding(2, 0)]] StructuredBuffer<float> gRestLocal;          // [3n]
[[vk::binding(3, 0)]] StructuredBuffer<CynchConstraint> gConstraints;
[[vk::binding(4, 0)]] StructuredBuffer<uint> gAeroElements;        // [E * arity]
[[vk::binding(5, 0)]] StructuredBuffer<uint> gParticleAeroOffsets; // [n + 1]
[[vk::binding(6, 0)]] StructuredBuffer<uint> gParticleAeroList;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> gX;                // [instance][3n]
[[vk::binding(8, 0)]] RWStructuredBuffer<float> gV;                // [instance][3n]
[[vk::binding(9, 0)]] RWStructuredBuffer<float> gP;                // [instance][3n]
[[vk::binding(10, 0)]] RWStructuredBuffer<float> gAero;            // [instance][3E]
[[vk::binding(11, 0)]] RWStructuredBuffer<float> gLambda;          // [instance][C]
[[vk::binding(12, 0)]] RWStructuredBuffer<uint> gCollided;         // [instance][n]

float3 load3(RWStructuredBuffer<float> b, uint o) {
    return float3(b[o], b[o + 1u], b[o + 2u]);
}

void store3(RWStructuredBuffer<float> b, uint o, float3 v) {
    b[o] = v.x;
    b[o + 1u] = v.y;
    b[o + 2u] = v.z;
}

uint pidx(uint inst, uint i) {
    return (inst * pc.particleCount + i) * 3u;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint inst = tid.y;
    if (inst >= pc.instanceCount) {
        return;
    }
    CynchXpbdDrive drv = gDrive[pc.driveBase + inst];

#if defined(CYNCH_PASS_AERO)
    uint el = tid.x;
    if (el >= pc.aeroElementCount) {
        return;
    }
    float3 f = float3(0.0, 0.0, 0.0);
    float time = drv.bonePosition.w;
    if (pc.aeroArity == 3u) {
        uint i0 = gAeroElements[3u * el], i1 = gAeroElements[3u * el + 1u], i2 = gAeroElements[3u * el + 2u];
        float3 x0 = load3(gX, pidx(inst, i0)), x1 = load3(gX, pidx(inst, i1)), x2 = load3(gX, pidx(inst, i2));
        float3 vel = (load3(gV, pidx(inst, i0)) + load3(gV, pidx(inst, i1)) + load3(gV, pidx(inst, i2))) * (1.0 / 3.0);
        float3 c = (x0 + x1 + x2) * (1.0 / 3.0);
        float3 nrm = cross(x1 - x0, x2 - x0);
        float area2 = length(nrm);
        float3 vrel = vel - cynchWindAt(drv.wind.xyz, drv.wind.w, c, time);
        float vr = length(vrel);
        if (area2 > 1e-12 && vr > 1e-6) {
            float A = 0.5 * area2;
            float3 nh = nrm * (1.0 / area2);
            float vn = dot(vrel, nh);
            f = nh * (-0.5 * pc.airDensity * pc.dragCoefficient * A * vr * vn);
            if (pc.liftCoefficient > 0.0) {
                float3 vh = vrel * (1.0 / vr);
                float3 n2 = vn >= 0.0 ? nh : -nh;
                float cosT = abs(vn) / vr;
                float3 perp = n2 - vh * cosT;
                float sinT = length(perp);
                if (sinT > 1e-4) {
                    f += perp * (-(0.5 * pc.airDensity * pc.liftCoefficient * A * vr * vr * cosT));
                }
            }
        }
        f *= (1.0 / 3.0);
    } else {
        uint i0 = gAeroElements[2u * el], i1 = gAeroElements[2u * el + 1u];
        float3 x0 = load3(gX, pidx(inst, i0)), x1 = load3(gX, pidx(inst, i1));
        float3 vel = (load3(gV, pidx(inst, i0)) + load3(gV, pidx(inst, i1))) * 0.5;
        float3 seg = x1 - x0;
        float L = length(seg);
        if (L > 1e-7) {
            float3 th = seg * (1.0 / L);
            float3 vrel = vel - cynchWindAt(drv.wind.xyz, drv.wind.w, (x0 + x1) * 0.5, time);
            float3 vperp = vrel - th * dot(vrel, th);
            float vp = length(vperp);
            f = vperp * (-0.5 * pc.airDensity * pc.dragCoefficient * pc.aeroWidth * L * vp * 0.5);
        }
    }
    store3(gAero, (inst * pc.aeroElementCount + el) * 3u, f);
#endif

#if defined(CYNCH_PASS_PREDICT)
    uint i = tid.x;
    if (i >= pc.particleCount) {
        return;
    }
    uint o = pidx(inst, i);
    float w = gInvMass[i];
    if (w > 0.0) {
        float3 f = float3(0.0, 0.0, 0.0);
        if (pc.aeroElementCount > 0u) {
            for (uint k = gParticleAeroOffsets[i]; k < gParticleAeroOffsets[i + 1u]; ++k) {
                f += load3(gAero, (inst * pc.aeroElementCount + gParticleAeroList[k]) * 3u);
            }
        }
        float3 v = load3(gV, o) + (drv.gravity.xyz + f * w) * pc.h;
        float sp = length(v);
        if (!(sp <= pc.maxSpeed)) {
            v = (!isnan(sp) && !isinf(sp) && sp > 0.0) ? v * (pc.maxSpeed / sp) : float3(0.0, 0.0, 0.0);
        }
        store3(gV, o, v);
        store3(gP, o, load3(gX, o) + v * pc.h);
    } else {
        float3 r = float3(gRestLocal[3u * i], gRestLocal[3u * i + 1u], gRestLocal[3u * i + 2u]);
        store3(gP, o, cynchRotate(drv.boneRotation, r) + drv.bonePosition.xyz);
    }
    gCollided[inst * pc.particleCount + i] = 0u;
    for (uint c = i; c < pc.constraintCount; c += pc.particleCount) {
        gLambda[inst * pc.constraintCount + c] = 0.0;
    }
#endif

#if defined(CYNCH_PASS_SOLVE)
    uint local = tid.x;
    if (local >= pc.colorCount) {
        return;
    }
    uint ci = pc.colorBegin + local;
    CynchConstraint c = gConstraints[ci];
    float wi = gInvMass[c.i], wj = gInvMass[c.j];
    float wsum = wi + wj;
    if (wsum <= 0.0) {
        return;
    }
    uint oi = pidx(inst, c.i), oj = pidx(inst, c.j);
    float3 pi = load3(gP, oi), pj = load3(gP, oj);
    float3 d = pi - pj;
    float len = length(d);
    if (len < 1e-9) {
        return;
    }
    float C = len - c.rest;
    if (c.type == 1u && C <= 0.0) {
        return;
    }
    float invH2 = 1.0 / (pc.h * pc.h);
    float alpha = c.compliance * invH2;
    uint li = inst * pc.constraintCount + ci;
    float dl = (-C - alpha * gLambda[li]) / (wsum + alpha);
    float3 n = d * (1.0 / len);
    if (wi > 0.0) {
        store3(gP, oi, pi + n * (wi * dl));
    }
    if (wj > 0.0) {
        store3(gP, oj, pj - n * (wj * dl));
    }
    gLambda[li] = gLambda[li] + dl;
#endif

#if defined(CYNCH_PASS_COLLIDE)
    uint i = tid.x;
    if (i >= pc.particleCount || drv.colliderCount == 0u || gInvMass[i] <= 0.0) {
        return;
    }
    uint o = pidx(inst, i);
    float3 p = load3(gP, o);
    float3 q = cynchProjectOut(p, drv.colliders, drv.colliderCount, pc.collisionMargin, pc.collisionPasses,
                               p - load3(gX, o));
    if (q.x != p.x || q.y != p.y || q.z != p.z) {
        gCollided[inst * pc.particleCount + i] = 1u;
        store3(gP, o, q);
    }
#endif

#if defined(CYNCH_PASS_FINALIZE)
    uint i = tid.x;
    if (i >= pc.particleCount) {
        return;
    }
    uint o = pidx(inst, i);
    float3 p = load3(gP, o);
    float3 v = (p - load3(gX, o)) * (1.0 / pc.h);
    if (gInvMass[i] > 0.0) {
        v *= max(0.0, 1.0 - pc.damping * pc.h);
        if (gCollided[inst * pc.particleCount + i] != 0u) {
            v *= (1.0 - pc.friction);
        }
    }
    store3(gV, o, v);
    store3(gX, o, p);
#endif
}

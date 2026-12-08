// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT
//
// CyNCH public Slang module: the data structures shared with the C++ host (scalar layout, see
// include/cynch/vk/gpu_types.hpp) and the exact GPU counterparts of the CPU reference functions
// (cynch/core/math.hpp, collision.hpp, features.hpp, xpbd.hpp windAt).
//
// Every CyNCH shader is compiled with: -profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name

module cynch;

public static const uint CYNCH_MAX_FEATURES = 64u;      // CyNNL kMaxEncodingInputDim
public static const uint CYNCH_MAX_COLLIDERS = 16u;
public static const uint CYNCH_MAX_POINTS_PER_GUIDE = 32u;
public static const uint CYNCH_MAX_STATE = 32u;

// One capsule (a sphere when a == b): 32 bytes.
public struct CynchCapsule {
    public float3 a;
    public float radius;
    public float3 b;
    public float pad;
};

// Per-instance (character) input of one frame, written by the host: 816 bytes.
public struct CynchInstanceInput {
    public float features[CYNCH_MAX_FEATURES]; // normalised network features (featureDim used)
    public float4 boneRotation;                // bone 0 quaternion (x, y, z, w)
    public float4 bonePosition;                // bone 0 translation (xyz)
    public uint colliderCount;
    public uint reset;                         // != 0: recurrent state back to rest before this step
    public uint pad0;
    public uint pad1;
    public CynchCapsule colliders[CYNCH_MAX_COLLIDERS];
};

// Strand root of a rendered hair strand: 32 bytes (cynch::StrandRoot).
public struct CynchStrandRoot {
    public uint triangle;
    public float b1;
    public float b2;
    public uint clumpGuide;
    public float curlPhase;
    public float curlScale;
    public uint reserved0;
    public uint reserved1;
};

// XPBD distance / tether constraint: 20 bytes (cynch::XpbdConstraint).
public struct CynchConstraint {
    public uint i;
    public uint j;
    public float rest;
    public float compliance;
    public uint type; // 0 distance, 1 tether (unilateral)
};

// XPBD per-instance, per-sub-step drive: bone, forces, colliders (host-interpolated): 592 bytes.
public struct CynchXpbdDrive {
    public float4 boneRotation;
    public float4 bonePosition;  // xyz, w = time of the sub-step
    public float4 wind;          // xyz, w = turbulence
    public float4 gravity;       // xyz, w unused
    public uint colliderCount;
    public uint pad0;
    public uint pad1;
    public uint pad2;
    public CynchCapsule colliders[CYNCH_MAX_COLLIDERS];
};

// ---------------------------------------------------------------------------------------------
// Math (cynch/core/math.hpp)
// ---------------------------------------------------------------------------------------------
public float3 cynchRotate(float4 q, float3 v) {
    float3 u = q.xyz;
    float3 t = cross(u, v) * 2.0;
    return v + t * q.w + cross(u, t);
}

public float3 cynchRotateInv(float4 q, float3 v) {
    return cynchRotate(float4(-q.xyz, q.w), v);
}

public float3 cynchNormalizeOr(float3 v, float3 fallback) {
    float l2 = dot(v, v);
    if (!(l2 > 1e-20) || isinf(l2)) {
        return fallback;
    }
    return v * (1.0 / sqrt(l2));
}

public bool cynchIsFinite3(float3 v) {
    return !(any(isnan(v)) || any(isinf(v)));
}

// ---------------------------------------------------------------------------------------------
// Collisions (cynch/core/collision.hpp)
// ---------------------------------------------------------------------------------------------
public float3 cynchClosestPointOnSegment(float3 p, float3 a, float3 b) {
    float3 ab = b - a;
    float len2 = dot(ab, ab);
    if (!(len2 > 1e-12)) {
        return a;
    }
    float t = clamp(dot(p - a, ab) / len2, 0.0, 1.0);
    return a + ab * t;
}

public bool cynchCapsuleFinite(CynchCapsule c) {
    return cynchIsFinite3(c.a) && cynchIsFinite3(c.b) && !isnan(c.radius) && !isinf(c.radius) && c.radius >= 0.0;
}

// Gauss-Seidel projection of p out of `count` capsules (+ margin), `passes` sweeps, early exit.
public float3 cynchProjectOut(float3 pIn, CynchCapsule caps[CYNCH_MAX_COLLIDERS], uint count, float margin,
                              uint passes, float3 fallbackDir) {
    float3 p = pIn;
    if (!cynchIsFinite3(p)) {
        return p;
    }
    for (uint pass = 0u; pass < passes; ++pass) {
        bool moved = false;
        for (uint ci = 0u; ci < count; ++ci) {
            CynchCapsule c = caps[ci];
            if (!cynchCapsuleFinite(c)) {
                continue;
            }
            float3 q = cynchClosestPointOnSegment(p, c.a, c.b);
            float3 d = p - q;
            float r = c.radius + margin;
            float d2 = dot(d, d);
            if (d2 >= r * r) {
                continue;
            }
            float dist = sqrt(d2);
            float3 n = dist > 1e-6 ? d * (1.0 / dist) : cynchNormalizeOr(fallbackDir, float3(0.0, 0.0, 1.0));
            p = q + n * r;
            moved = true;
        }
        if (!moved) {
            break;
        }
    }
    return p;
}

// ---------------------------------------------------------------------------------------------
// Bounded recurrent state (cynch/core/features.hpp)
// ---------------------------------------------------------------------------------------------
public float cynchSoftClamp(float y, float bound) {
    if (isnan(y) || isinf(y)) {
        return 0.0;
    }
    return bound * tanh(y / bound);
}

public float cynchSoftClampInverse(float c, float bound) {
    float u = clamp(c / bound, -0.999, 0.999);
    return bound * 0.5 * log((1.0 + u) / (1.0 - u));
}

// ---------------------------------------------------------------------------------------------
// Deterministic turbulent wind field (cynch::windAt)
// ---------------------------------------------------------------------------------------------
public float3 cynchWindAt(float3 wind, float turbulence, float3 p, float time) {
    float turb = clamp(turbulence, 0.0, 1.0);
    if (turb <= 0.0) {
        return wind;
    }
    float n1 = sin(1.3 * p.x + 2.1 * time) * sin(1.7 * p.z + 1.3 * time + 0.5);
    float n2 = sin(1.9 * p.y + 2.7 * time + 1.1);
    float speed = length(wind);
    return wind * (1.0 + 0.6 * turb * n1) + float3(n2, n1, -n2) * (0.35 * turb * speed);
}

// ---------------------------------------------------------------------------------------------
// FP16 PCA basis: entry (point p, component k) = 4 halves (x, y, z, 0) packed in a uint2.
// ---------------------------------------------------------------------------------------------
public float3 cynchUnpackBasis(uint2 packed) {
    return float3(f16tof32(packed.x & 0xFFFFu), f16tof32(packed.x >> 16u), f16tof32(packed.y & 0xFFFFu));
}

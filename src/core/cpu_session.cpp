// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT

#include "cynch/core/cpu_session.hpp"

#include "cynch/core/collision.hpp"
#include "cynch/core/features.hpp"

#include <cynnl/core/thread_pool.hpp>
#include <cynnl/core/types.hpp>

#include <algorithm>
#include <cmath>

namespace cynch {

namespace {

constexpr uint32_t kMaxPointsPerGuide = 32u;

uint64_t mix64(uint64_t z) noexcept {
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

float hash01(uint64_t seed, uint64_t s, uint64_t k) noexcept {
    const uint64_t h = mix64(seed * 0x632BE59BD9B4E019ull ^ mix64(s * 4u + k));
    return static_cast<float>(h >> 40) * (1.0f / 16777216.0f);
}

} // namespace

std::vector<StrandRoot> generateStrandRoots(const NchModel& model, uint32_t count, uint64_t seed) {
    std::vector<StrandRoot> roots;
    if (model.meta.kind != ModelKind::Hair || count == 0 || model.triangles.empty()) {
        return roots;
    }
    const uint32_t P = model.meta.pointsPerGuide;
    const uint32_t T = model.triangleCount();
    auto rootOf = [&](uint32_t g) {
        const size_t i = static_cast<size_t>(g) * P * 3u;
        return Vec3{model.mean[i], model.mean[i + 1u], model.mean[i + 2u]};
    };
    std::vector<double> cdf(T + 1u, 0.0);
    for (uint32_t t = 0; t < T; ++t) {
        const Vec3 a = rootOf(model.triangles[3u * t]), b = rootOf(model.triangles[3u * t + 1u]),
                   c = rootOf(model.triangles[3u * t + 2u]);
        cdf[t + 1u] = cdf[t] + 0.5 * static_cast<double>(length(cross(b - a, c - a))) + 1e-12;
    }
    roots.resize(count);
    for (uint32_t s = 0; s < count; ++s) {
        const double u = static_cast<double>(hash01(seed, s, 0)) * cdf[T];
        uint32_t t = static_cast<uint32_t>(std::upper_bound(cdf.begin() + 1, cdf.end(), u) - (cdf.begin() + 1));
        t = std::min(t, T - 1u);
        const float r1 = std::sqrt(hash01(seed, s, 1)), r2 = hash01(seed, s, 2);
        const float w0 = 1.0f - r1, w1 = r1 * (1.0f - r2), w2 = r1 * r2;
        StrandRoot& r = roots[s];
        r.triangle = t;
        r.b1 = w1;
        r.b2 = w2;
        const uint32_t corner = (w0 >= w1 && w0 >= w2) ? 0u : (w1 >= w2 ? 1u : 2u);
        r.clumpGuide = model.triangles[3u * t + corner];
        r.curlPhase = 2.0f * kPi * hash01(seed, s, 3);
        r.curlScale = 0.6f + 0.8f * hash01(seed, s, 4);
    }
    return roots;
}

void buildVertexTriangleCsr(std::span<const uint32_t> tris, uint32_t vertexCount, std::vector<uint32_t>& offsets,
                            std::vector<uint32_t>& list) {
    offsets.assign(vertexCount + 1u, 0u);
    const uint32_t T = static_cast<uint32_t>(tris.size() / 3u);
    for (uint32_t i = 0; i < 3u * T; ++i) {
        ++offsets[tris[i] + 1u];
    }
    for (uint32_t v = 0; v < vertexCount; ++v) {
        offsets[v + 1u] += offsets[v];
    }
    list.assign(offsets.back(), 0u);
    std::vector<uint32_t> cursor(offsets.begin(), offsets.end() - 1);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t k = 0; k < 3u; ++k) {
            list[cursor[tris[3u * t + k]]++] = t;
        }
    }
}

Result<CpuNchSession> CpuNchSession::create(std::shared_ptr<const NchModel> model, const CpuSessionDesc& desc) {
    if (!model) {
        return Status::error(StatusCode::InvalidArgument, "CpuNchSession::create: null model");
    }
    if (Status s = model->validate(); !s.ok()) {
        return s;
    }
    if (model->meta.kind == ModelKind::Hair && model->meta.pointsPerGuide > kMaxPointsPerGuide) {
        return Status::error(StatusCode::Unsupported, "CpuNchSession: more than 32 points per guide");
    }
    CpuNchSession s;
    s.model_ = std::move(model);
    s.desc_ = desc;
    const NchModelMeta& m = s.model_->meta;
    auto ws = cynnl::CpuInferWorkspace::create(s.model_->network, 1u);
    if (!ws.ok()) {
        return ws.status();
    }
    s.ws_ = std::move(ws).value();
    s.raw_.assign(m.featureDim, 0.0f);
    s.input_.assign(m.inputDim, 0.0f);
    s.output_.assign(m.pcaRank, 0.0f);
    s.coeffNorm_.assign(m.pcaRank, 0.0f);
    s.coeff_.assign(m.pcaRank, 0.0f);
    s.prevBones_.assign(m.driverBoneCount, BoneState{});

    const uint32_t P = m.pointCount, K = m.pcaRank;
    s.basis_.resize(static_cast<size_t>(P) * K * 3u);
    for (size_t p = 0; p < P; ++p) {
        for (size_t k = 0; k < K; ++k) {
            const uint16_t* h = &s.model_->basisHalf[(p * K + k) * 4u];
            float* d = &s.basis_[(p * K + k) * 3u];
            d[0] = cynnl::halfBitsToFloat(h[0]);
            d[1] = cynnl::halfBitsToFloat(h[1]);
            d[2] = cynnl::halfBitsToFloat(h[2]);
        }
    }
    s.pinnedMask_.assign(P, 0u);
    for (uint32_t i : s.model_->pinned) {
        s.pinnedMask_[i] = 1u;
    }
    s.positions_.assign(P, Vec3{});
    if (m.kind == ModelKind::Cloth) {
        s.normals_.assign(P, Vec3{});
        s.triNormals_.assign(s.model_->triangleCount(), Vec3{});
        buildVertexTriangleCsr(s.model_->triangles, P, s.vtOffsets_, s.vtList_);
    } else {
        s.tangents_.assign(P, Vec3{});
        if (desc.computeStrands) {
            const uint32_t count = desc.renderStrandCount == kModelDefaultStrands ? m.renderStrandCount : desc.renderStrandCount;
            s.strandRoots_ = generateStrandRoots(*s.model_, count, desc.strandSeed);
            s.strandPositions_.resize(static_cast<size_t>(s.strandRoots_.size()) * m.pointsPerGuide);
            s.strandTangents_.resize(s.strandPositions_.size());
        }
    }
    s.reset();
    return s;
}

void CpuNchSession::reset() {
    const NchModel& md = *model_;
    z1_.assign(md.restState.begin(), md.restState.end());
    z2_ = z1_;
    std::fill(coeffNorm_.begin(), coeffNorm_.end(), 0.0f);
    std::copy(md.restState.begin(), md.restState.end(), coeffNorm_.begin());
    for (uint32_t k = 0; k < md.meta.pcaRank; ++k) {
        coeff_[k] = coeffNorm_[k] * md.coeffStd[k];
    }
    hasPrev_ = false;
    frame_ = 0;
}

Status CpuNchSession::checkInput(const FrameInput& in) const {
    if (in.bones.size() != model_->meta.driverBoneCount) {
        return Status::error(StatusCode::InvalidArgument, "CpuNchSession: wrong number of driver bones");
    }
    if (!(in.dt > 0.0f) || !std::isfinite(in.dt)) {
        return Status::error(StatusCode::InvalidArgument, "CpuNchSession: dt must be > 0");
    }
    return Status::success();
}

void CpuNchSession::setNormalizedCoefficients(std::span<const float> c) {
    const NchModelMeta& m = model_->meta;
    for (uint32_t k = 0; k < m.pcaRank && k < c.size(); ++k) {
        coeffNorm_[k] = std::isfinite(c[k]) ? std::clamp(c[k], -m.clampBound, m.clampBound) : 0.0f;
        coeff_[k] = coeffNorm_[k] * model_->coeffStd[k];
    }
    z2_ = z1_;
    std::copy(coeffNorm_.begin(), coeffNorm_.begin() + m.stateDim, z1_.begin());
}

Status CpuNchSession::stepDynamics(const FrameInput& in) {
    if (Status s = checkInput(in); !s.ok()) {
        return s;
    }
    const NchModel& md = *model_;
    const NchModelMeta& m = md.meta;
    computeRawFeatures(in.bones, hasPrev_ ? std::span<const BoneState>(prevBones_) : std::span<const BoneState>{},
                       in.forces, in.dt, raw_);
    normalizeFeatures(raw_, md.featureMean, md.featureStd, std::span<float>(input_.data(), m.featureDim));
    std::copy(z1_.begin(), z1_.end(), input_.begin() + m.featureDim);
    std::copy(z2_.begin(), z2_.end(), input_.begin() + m.featureDim + m.stateDim);
    if (Status s = md.network.infer(input_, output_, 1u, ws_, true, 0u, desc_.precision); !s.ok()) {
        return s;
    }
    bool finite = true;
    for (uint32_t k = 0; k < m.pcaRank; ++k) {
        finite = finite && std::isfinite(output_[k]);
    }
    if (!finite) {
        // Never propagate a non-finite state: back to rest.
        ++nonFiniteResets_;
        std::fill(output_.begin(), output_.end(), 0.0f);
        for (uint32_t k = 0; k < m.stateDim; ++k) {
            output_[k] = softClampInverse(md.restState[k], m.clampBound);
        }
    }
    for (uint32_t k = 0; k < m.pcaRank; ++k) {
        coeffNorm_[k] = softClamp(output_[k], m.clampBound);
        coeff_[k] = coeffNorm_[k] * md.coeffStd[k];
    }
    z2_ = z1_;
    std::copy(coeffNorm_.begin(), coeffNorm_.begin() + m.stateDim, z1_.begin());
    std::copy(in.bones.begin(), in.bones.end(), prevBones_.begin());
    hasPrev_ = true;
    ++frame_;
    return Status::success();
}

Status CpuNchSession::reconstruct(const FrameInput& in) {
    if (Status s = checkInput(in); !s.ok()) {
        return s;
    }
    const NchModel& md = *model_;
    const NchModelMeta& m = md.meta;
    const uint32_t P = m.pointCount, K = m.pcaRank;
    const Transform bone0{normalize(in.bones[0].rotation), in.bones[0].position};
    const uint32_t passes = desc_.collisionPasses;
    cynnl::parallelFor(P, [&](uint32_t b, uint32_t e, uint32_t) {
        for (uint32_t p = b; p < e; ++p) {
            Vec3 local{md.mean[3u * p], md.mean[3u * p + 1u], md.mean[3u * p + 2u]};
            const float* bp = &basis_[static_cast<size_t>(p) * K * 3u];
            for (uint32_t k = 0; k < K; ++k) {
                const float c = coeff_[k];
                local.x += c * bp[3u * k];
                local.y += c * bp[3u * k + 1u];
                local.z += c * bp[3u * k + 2u];
            }
            Vec3 w = bone0.apply(local);
            if (!pinnedMask_[p]) {
                w = projectOutOfCapsules(w, in.colliders, m.collisionMargin, passes, w - bone0.translation);
            }
            positions_[p] = w;
        }
    }, 1024u);

    if (m.kind == ModelKind::Cloth) {
        const uint32_t T = md.triangleCount();
        cynnl::parallelFor(T, [&](uint32_t b, uint32_t e, uint32_t) {
            for (uint32_t t = b; t < e; ++t) {
                const Vec3 a = positions_[md.triangles[3u * t]], bb = positions_[md.triangles[3u * t + 1u]],
                           c = positions_[md.triangles[3u * t + 2u]];
                triNormals_[t] = cross(bb - a, c - a);
            }
        }, 2048u);
        const Vec3 fallback = bone0.applyDir(Vec3{0.0f, 0.0f, -1.0f});
        cynnl::parallelFor(P, [&](uint32_t b, uint32_t e, uint32_t) {
            for (uint32_t v = b; v < e; ++v) {
                Vec3 n{};
                for (uint32_t k = vtOffsets_[v]; k < vtOffsets_[v + 1u]; ++k) {
                    n += triNormals_[vtList_[k]];
                }
                normals_[v] = normalizeOr(n, fallback);
            }
        }, 2048u);
    } else {
        const uint32_t G = m.guideCount, PG = m.pointsPerGuide;
        for (uint32_t g = 0; g < G; ++g) {
            const Vec3* pts = &positions_[static_cast<size_t>(g) * PG];
            Vec3* tg = &tangents_[static_cast<size_t>(g) * PG];
            for (uint32_t j = 0; j < PG; ++j) {
                const uint32_t j0 = j + 1u < PG ? j : j - 1u;
                tg[j] = normalizeOr(pts[j0 + 1u] - pts[j0], Vec3{0.0f, -1.0f, 0.0f});
            }
        }
        if (!strandRoots_.empty()) {
            interpolateStrands(in.colliders);
        }
    }
    return Status::success();
}

void CpuNchSession::interpolateStrands(std::span<const Capsule> colliders) {
    const NchModel& md = *model_;
    const NchModelMeta& m = md.meta;
    const uint32_t PG = m.pointsPerGuide;
    const uint32_t S = static_cast<uint32_t>(strandRoots_.size());
    const float invLast = 1.0f / static_cast<float>(PG - 1u);
    const uint32_t passes = desc_.collisionPasses;
    cynnl::parallelFor(S, [&](uint32_t b, uint32_t e, uint32_t) {
        Vec3 base[kMaxPointsPerGuide];
        for (uint32_t s = b; s < e; ++s) {
            const StrandRoot& r = strandRoots_[s];
            const uint32_t g0 = md.triangles[3u * r.triangle], g1 = md.triangles[3u * r.triangle + 1u],
                           g2 = md.triangles[3u * r.triangle + 2u];
            const float w0 = 1.0f - r.b1 - r.b2;
            const Vec3* G0 = &positions_[static_cast<size_t>(g0) * PG];
            const Vec3* G1 = &positions_[static_cast<size_t>(g1) * PG];
            const Vec3* G2 = &positions_[static_cast<size_t>(g2) * PG];
            const Vec3* GC = &positions_[static_cast<size_t>(r.clumpGuide) * PG];
            for (uint32_t j = 0; j < PG; ++j) {
                base[j] = G0[j] * w0 + G1[j] * r.b1 + G2[j] * r.b2;
            }
            Vec3* out = &strandPositions_[static_cast<size_t>(s) * PG];
            for (uint32_t j = 0; j < PG; ++j) {
                const float t = static_cast<float>(j) * invLast;
                const uint32_t j0 = j + 1u < PG ? j : j - 1u;
                const Vec3 T = normalizeOr(base[j0 + 1u] - base[j0], Vec3{0.0f, -1.0f, 0.0f});
                const Vec3 ref = std::fabs(T.y) < 0.9f ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{1.0f, 0.0f, 0.0f};
                const Vec3 B1 = normalize(cross(T, ref));
                const Vec3 B2 = cross(T, B1);
                const float ang = r.curlPhase + 2.0f * kPi * m.curlFrequency * t;
                const float rad = m.curlRadius * r.curlScale * t;
                Vec3 p = lerp(base[j], GC[j], m.clumpStrength * t);
                p += (B1 * std::cos(ang) + B2 * std::sin(ang)) * rad;
                out[j] = projectOutOfCapsules(p, colliders, m.collisionMargin, passes, T);
            }
            Vec3* tg = &strandTangents_[static_cast<size_t>(s) * PG];
            for (uint32_t j = 0; j < PG; ++j) {
                const uint32_t j0 = j + 1u < PG ? j : j - 1u;
                tg[j] = normalizeOr(out[j0 + 1u] - out[j0], Vec3{0.0f, -1.0f, 0.0f});
            }
        }
    }, 256u);
}

Status CpuNchSession::step(const FrameInput& in) {
    if (Status s = stepDynamics(in); !s.ok()) {
        return s;
    }
    return reconstruct(in);
}

} // namespace cynch

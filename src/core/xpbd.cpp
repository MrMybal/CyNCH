// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT

#include "cynch/core/xpbd.hpp"

#include "cynch/core/collision.hpp"

#include <cynnl/core/thread_pool.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <functional>
#include <limits>
#include <queue>

namespace cynch {

XpbdParams defaultClothParams() noexcept {
    XpbdParams p;
    p.substeps = 8;
    p.iterations = 2;
    p.stretchCompliance = 1e-7f;
    p.shearCompliance = 1e-5f;
    p.bendCompliance = 0.05f;
    p.damping = 0.25f;
    p.collisionMargin = 0.012f;
    p.friction = 0.3f;
    p.dragCoefficient = 0.8f;
    p.liftCoefficient = 0.25f;
    return p;
}

XpbdParams defaultHairParams() noexcept {
    XpbdParams p;
    p.substeps = 8;
    p.iterations = 2;
    p.stretchCompliance = 0.0f;
    p.shearCompliance = 0.0f;
    p.bendCompliance = 2e-3f;
    p.damping = 0.6f;
    p.collisionMargin = 0.004f;
    p.friction = 0.2f;
    p.dragCoefficient = 1.0f;
    p.liftCoefficient = 0.0f;
    return p;
}

Vec3 windAt(const ExternalForces& f, const Vec3& p, float time) noexcept {
    const float turb = std::clamp(f.turbulence, 0.0f, 1.0f);
    if (turb <= 0.0f) {
        return f.wind;
    }
    const float n1 = std::sin(1.3f * p.x + 2.1f * time) * std::sin(1.7f * p.z + 1.3f * time + 0.5f);
    const float n2 = std::sin(1.9f * p.y + 2.7f * time + 1.1f);
    const float speed = length(f.wind);
    return f.wind * (1.0f + 0.6f * turb * n1) + Vec3{n2, n1, -n2} * (0.35f * turb * speed);
}

std::vector<uint32_t> colorConstraints(std::vector<XpbdConstraint>& constraints, std::span<const float> invMass) {
    const size_t n = constraints.size();
    std::vector<uint64_t> used(invMass.size(), 0ull);
    std::vector<uint32_t> color(n, 0u);
    uint32_t maxColor = 0;
    for (size_t c = 0; c < n; ++c) {
        const XpbdConstraint& k = constraints[c];
        const bool mi = k.i < invMass.size() && invMass[k.i] > 0.0f;
        const bool mj = k.j < invMass.size() && invMass[k.j] > 0.0f;
        const uint64_t mask = (mi ? used[k.i] : 0ull) | (mj ? used[k.j] : 0ull);
        uint32_t col = 64u;
        if (mask != ~0ull) {
            col = static_cast<uint32_t>(std::countr_one(mask));
        }
        if (col < 64u) {
            const uint64_t bit = 1ull << col;
            if (mi) used[k.i] |= bit;
            if (mj) used[k.j] |= bit;
        }
        color[c] = col;
        maxColor = std::max(maxColor, col);
    }
    // Colours >= 64 are resolved sequentially: give each such constraint its own colour.
    uint32_t extra = 0;
    for (size_t c = 0; c < n; ++c) {
        if (color[c] >= 64u) {
            color[c] = 64u + extra++;
        }
    }
    const uint32_t total = (n == 0) ? 0u : (extra > 0 ? 64u + extra : maxColor + 1u);
    std::vector<uint32_t> offsets(total + 1u, 0u);
    for (size_t c = 0; c < n; ++c) {
        ++offsets[color[c] + 1u];
    }
    for (uint32_t i = 0; i < total; ++i) {
        offsets[i + 1u] += offsets[i];
    }
    std::vector<XpbdConstraint> sorted(n);
    std::vector<uint32_t> cursor(offsets.begin(), offsets.end() - 1);
    for (size_t c = 0; c < n; ++c) {
        sorted[cursor[color[c]]++] = constraints[c];
    }
    constraints.swap(sorted);
    // Drop empty colours (keeps the dispatch count minimal).
    std::vector<uint32_t> compact{0u};
    for (uint32_t i = 0; i < total; ++i) {
        if (offsets[i + 1u] > offsets[i]) {
            compact.push_back(offsets[i + 1u]);
        }
    }
    return compact;
}

namespace {

void buildAeroCsr(XpbdTopology& t) {
    const uint32_t ne = t.aeroElementCount();
    t.particleAeroOffsets.assign(t.particleCount + 1u, 0u);
    for (uint32_t e = 0; e < ne; ++e) {
        for (uint32_t k = 0; k < t.aeroArity; ++k) {
            ++t.particleAeroOffsets[t.aeroElements[e * t.aeroArity + k] + 1u];
        }
    }
    for (uint32_t i = 0; i < t.particleCount; ++i) {
        t.particleAeroOffsets[i + 1u] += t.particleAeroOffsets[i];
    }
    t.particleAeroList.assign(t.particleAeroOffsets.back(), 0u);
    std::vector<uint32_t> cursor(t.particleAeroOffsets.begin(), t.particleAeroOffsets.end() - 1);
    for (uint32_t e = 0; e < ne; ++e) {
        for (uint32_t k = 0; k < t.aeroArity; ++k) {
            const uint32_t p = t.aeroElements[e * t.aeroArity + k];
            t.particleAeroList[cursor[p]++] = e;
        }
    }
}

void addDistance(std::vector<XpbdConstraint>& out, const std::vector<Vec3>& rest, uint32_t i, uint32_t j,
                 float compliance, ConstraintType type = ConstraintType::Distance, float restOverride = -1.0f) {
    XpbdConstraint c;
    c.i = i;
    c.j = j;
    c.rest = restOverride >= 0.0f ? restOverride : length(rest[i] - rest[j]);
    c.compliance = compliance;
    c.type = static_cast<uint32_t>(type);
    out.push_back(c);
}

} // namespace

XpbdTopology buildClothTopology(const ClothAsset& a, const XpbdParams& p) {
    XpbdTopology t;
    t.kind = ModelKind::Cloth;
    t.particleCount = a.vertexCount();
    t.invMass = a.invMass;
    t.restLocal = a.restLocal;
    t.pinned = a.pinned;
    const uint32_t cols = a.desc.columns, rows = a.desc.rows;
    auto id = [cols](uint32_t r, uint32_t c) { return r * cols + c; };
    std::vector<XpbdConstraint> cs;
    cs.reserve(static_cast<size_t>(t.particleCount) * 6u);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            if (c + 1u < cols) addDistance(cs, a.restLocal, id(r, c), id(r, c + 1u), p.stretchCompliance);
            if (r + 1u < rows) addDistance(cs, a.restLocal, id(r, c), id(r + 1u, c), p.stretchCompliance);
            if (c + 1u < cols && r + 1u < rows) {
                addDistance(cs, a.restLocal, id(r, c), id(r + 1u, c + 1u), p.shearCompliance);
                addDistance(cs, a.restLocal, id(r, c + 1u), id(r + 1u, c), p.shearCompliance);
            }
            if (c + 2u < cols) addDistance(cs, a.restLocal, id(r, c), id(r, c + 2u), p.bendCompliance);
            if (r + 2u < rows) addDistance(cs, a.restLocal, id(r, c), id(r + 2u, c), p.bendCompliance);
        }
    }
    // Long-range attachments: every free particle is tethered (unilateral) to its geodesically
    // nearest pinned particle, rest = graph geodesic over structural + shear edges. Bounds the
    // global stretch whatever the convergence of the Gauss-Seidel sweeps.
    if (!a.pinned.empty()) {
        const uint32_t n = t.particleCount;
        std::vector<float> dist(n, std::numeric_limits<float>::infinity());
        std::vector<uint32_t> source(n, ~0u);
        using Item = std::pair<float, uint32_t>;
        std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;
        for (uint32_t i : a.pinned) {
            dist[i] = 0.0f;
            source[i] = i;
            pq.push({0.0f, i});
        }
        while (!pq.empty()) {
            const auto [d, v] = pq.top();
            pq.pop();
            if (d > dist[v]) continue;
            const int r = static_cast<int>(v / cols), c = static_cast<int>(v % cols);
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    const int rr = r + dr, cc = c + dc;
                    if ((dr == 0 && dc == 0) || rr < 0 || cc < 0 || rr >= static_cast<int>(rows) || cc >= static_cast<int>(cols)) continue;
                    const uint32_t u = id(static_cast<uint32_t>(rr), static_cast<uint32_t>(cc));
                    const float nd = d + length(a.restLocal[u] - a.restLocal[v]);
                    if (nd < dist[u]) {
                        dist[u] = nd;
                        source[u] = source[v];
                        pq.push({nd, u});
                    }
                }
            }
        }
        for (uint32_t i = 0; i < n; ++i) {
            if (t.invMass[i] > 0.0f && source[i] != ~0u && source[i] != i) {
                addDistance(cs, a.restLocal, source[i], i, 0.0f, ConstraintType::Tether, dist[i]);
            }
        }
    }
    t.colorOffsets = colorConstraints(cs, t.invMass);
    t.constraints = std::move(cs);
    t.aeroArity = 3u;
    t.aeroElements = a.triangles;
    buildAeroCsr(t);
    return t;
}

XpbdTopology buildHairTopology(const HairAsset& a, const XpbdParams& p) {
    XpbdTopology t;
    t.kind = ModelKind::Hair;
    t.particleCount = a.pointCount();
    t.invMass = a.invMass;
    t.restLocal = a.restLocal;
    t.pinned = a.pinned;
    const uint32_t G = a.guideCount(), P = a.desc.pointsPerGuide;
    std::vector<XpbdConstraint> cs;
    cs.reserve(static_cast<size_t>(t.particleCount) * 3u);
    t.aeroArity = 2u;
    t.aeroWidth = a.desc.dragWidth;
    for (uint32_t g = 0; g < G; ++g) {
        const uint32_t base = g * P;
        float arc = 0.0f;
        for (uint32_t k = 0; k + 1u < P; ++k) {
            addDistance(cs, a.restLocal, base + k, base + k + 1u, p.stretchCompliance);
            if (k + 2u < P) addDistance(cs, a.restLocal, base + k, base + k + 2u, p.bendCompliance);
            t.aeroElements.push_back(base + k);
            t.aeroElements.push_back(base + k + 1u);
        }
        for (uint32_t k = 1; k < P; ++k) {
            arc += length(a.restLocal[base + k] - a.restLocal[base + k - 1u]);
            if (k >= 2u) {
                addDistance(cs, a.restLocal, base, base + k, 0.0f, ConstraintType::Tether, arc);
            }
        }
    }
    t.colorOffsets = colorConstraints(cs, t.invMass);
    t.constraints = std::move(cs);
    buildAeroCsr(t);
    return t;
}

Result<XpbdSolver> XpbdSolver::create(XpbdTopology topology, const XpbdParams& params) {
    if (topology.particleCount == 0 || topology.invMass.size() != topology.particleCount ||
        topology.restLocal.size() != topology.particleCount || topology.colorOffsets.empty() ||
        topology.colorOffsets.back() != topology.constraints.size() ||
        topology.particleAeroOffsets.size() != topology.particleCount + 1u) {
        return Status::error(StatusCode::InvalidArgument, "XpbdSolver::create: inconsistent topology");
    }
    for (const XpbdConstraint& c : topology.constraints) {
        if (c.i >= topology.particleCount || c.j >= topology.particleCount) {
            return Status::error(StatusCode::OutOfRange, "XpbdSolver::create: constraint index out of range");
        }
    }
    if (params.substeps == 0 || params.iterations == 0) {
        return Status::error(StatusCode::InvalidArgument, "XpbdSolver::create: substeps and iterations must be >= 1");
    }
    XpbdSolver s;
    s.topo_ = std::move(topology);
    s.params_ = params;
    const size_t n = s.topo_.particleCount;
    s.x_.assign(n, Vec3{});
    s.v_.assign(n, Vec3{});
    s.p_.assign(n, Vec3{});
    s.particleForce_.assign(n, Vec3{});
    s.aeroForce_.assign(s.topo_.aeroElementCount(), Vec3{});
    s.lambda_.assign(s.topo_.constraints.size(), 0.0f);
    s.collided_.assign(n, 0u);
    return s;
}

void XpbdSolver::reset(const Transform& bone0) {
    for (uint32_t i = 0; i < topo_.particleCount; ++i) {
        x_[i] = bone0.apply(topo_.restLocal[i]);
        v_[i] = Vec3{};
    }
}

void XpbdSolver::step(const Transform& bone0Prev, const Transform& bone0Cur,
                      std::span<const Capsule> collidersPrev, std::span<const Capsule> collidersCur,
                      const ExternalForces& forces, float time, float dt) {
    const uint32_t S = params_.substeps;
    const float h = dt / static_cast<float>(S);
    const bool lerpColliders = collidersPrev.size() == collidersCur.size();
    collidersScratch_.resize(collidersCur.size());
    for (uint32_t s = 0; s < S; ++s) {
        const float alpha = static_cast<float>(s + 1u) / static_cast<float>(S);
        const Transform bone = interpolate(bone0Prev, bone0Cur, alpha);
        for (size_t c = 0; c < collidersCur.size(); ++c) {
            if (lerpColliders) {
                collidersScratch_[c] = {lerp(collidersPrev[c].a, collidersCur[c].a, alpha),
                                        lerp(collidersPrev[c].b, collidersCur[c].b, alpha),
                                        collidersPrev[c].radius + (collidersCur[c].radius - collidersPrev[c].radius) * alpha};
            } else {
                collidersScratch_[c] = collidersCur[c];
            }
        }
        substep(h, bone, collidersScratch_, forces, time - dt + alpha * dt);
    }
}

void XpbdSolver::substep(float h, const Transform& bone0, std::span<const Capsule> colliders,
                         const ExternalForces& forces, float time) {
    const uint32_t n = topo_.particleCount;
    const XpbdParams& P = params_;

    // 1. Aerodynamic forces per element (force per incident particle), gathered per particle.
    const uint32_t ne = topo_.aeroElementCount();
    const bool aero = ne > 0u && P.airDensity > 0.0f && (P.dragCoefficient > 0.0f || P.liftCoefficient > 0.0f);
    if (aero) {
        cynnl::parallelFor(ne, [&](uint32_t b, uint32_t e, uint32_t) {
            for (uint32_t el = b; el < e; ++el) {
                const uint32_t* idx = &topo_.aeroElements[static_cast<size_t>(el) * topo_.aeroArity];
                Vec3 f{};
                if (topo_.aeroArity == 3u) {
                    const Vec3 x0 = x_[idx[0]], x1 = x_[idx[1]], x2 = x_[idx[2]];
                    const Vec3 vel = (v_[idx[0]] + v_[idx[1]] + v_[idx[2]]) * (1.0f / 3.0f);
                    const Vec3 c = (x0 + x1 + x2) * (1.0f / 3.0f);
                    const Vec3 nrm = cross(x1 - x0, x2 - x0);
                    const float area2 = length(nrm);
                    const Vec3 vrel = vel - windAt(forces, c, time);
                    const float vr = length(vrel);
                    if (area2 > 1e-12f && vr > 1e-6f) {
                        const float A = 0.5f * area2;
                        const Vec3 nh = nrm * (1.0f / area2);
                        const float vn = dot(vrel, nh);
                        f = nh * (-0.5f * P.airDensity * P.dragCoefficient * A * vr * vn);
                        if (P.liftCoefficient > 0.0f) {
                            const Vec3 vh = vrel * (1.0f / vr);
                            const Vec3 n2 = vn >= 0.0f ? nh : -nh;
                            const float cosT = std::fabs(vn) / vr;
                            const Vec3 perp = n2 - vh * cosT;
                            const float sinT = length(perp);
                            if (sinT > 1e-4f) {
                                f += perp * (-(0.5f * P.airDensity * P.liftCoefficient * A * vr * vr * cosT));
                            }
                        }
                    }
                    f *= (1.0f / 3.0f);
                } else {
                    const Vec3 x0 = x_[idx[0]], x1 = x_[idx[1]];
                    const Vec3 vel = (v_[idx[0]] + v_[idx[1]]) * 0.5f;
                    const Vec3 seg = x1 - x0;
                    const float L = length(seg);
                    if (L > 1e-7f) {
                        const Vec3 th = seg * (1.0f / L);
                        const Vec3 vrel = vel - windAt(forces, (x0 + x1) * 0.5f, time);
                        const Vec3 vperp = vrel - th * dot(vrel, th);
                        const float vp = length(vperp);
                        f = vperp * (-0.5f * P.airDensity * P.dragCoefficient * topo_.aeroWidth * L * vp * 0.5f);
                    }
                }
                aeroForce_[el] = f;
            }
        }, 256u);
    }

    // 2. Integrate external forces and predict.
    cynnl::parallelFor(n, [&](uint32_t b, uint32_t e, uint32_t) {
        for (uint32_t i = b; i < e; ++i) {
            const float w = topo_.invMass[i];
            if (w > 0.0f) {
                Vec3 f{};
                if (aero) {
                    for (uint32_t k = topo_.particleAeroOffsets[i]; k < topo_.particleAeroOffsets[i + 1u]; ++k) {
                        f += aeroForce_[topo_.particleAeroList[k]];
                    }
                }
                Vec3 v = v_[i] + (forces.gravity + f * w) * h;
                const float sp = length(v);
                if (!(sp <= P.maxSpeed)) {
                    v = std::isfinite(sp) && sp > 0.0f ? v * (P.maxSpeed / sp) : Vec3{};
                }
                v_[i] = v;
                p_[i] = x_[i] + v * h;
            } else {
                p_[i] = bone0.apply(topo_.restLocal[i]);
            }
        }
    }, 1024u);

    // 3. Constraint colours, each iteration closed by the collision projection (so the last word
    //    of every sub-step is non-penetration, and stretch / contact compete fairly).
    std::fill(lambda_.begin(), lambda_.end(), 0.0f);
    std::fill(collided_.begin(), collided_.end(), uint8_t{0});
    const float invH2 = 1.0f / (h * h);
    const uint32_t colors = topo_.colorCount();
    for (uint32_t it = 0; it < P.iterations; ++it) {
        for (uint32_t col = 0; col < colors; ++col) {
            const uint32_t begin = topo_.colorOffsets[col];
            const uint32_t count = topo_.colorOffsets[col + 1u] - begin;
            cynnl::parallelFor(count, [&](uint32_t b, uint32_t e, uint32_t) {
                for (uint32_t ci = begin + b; ci < begin + e; ++ci) {
                    const XpbdConstraint& c = topo_.constraints[ci];
                    const float wi = topo_.invMass[c.i], wj = topo_.invMass[c.j];
                    const float wsum = wi + wj;
                    if (wsum <= 0.0f) {
                        continue;
                    }
                    const Vec3 d = p_[c.i] - p_[c.j];
                    const float len = length(d);
                    if (len < 1e-9f) {
                        continue;
                    }
                    const float C = len - c.rest;
                    if (c.type == static_cast<uint32_t>(ConstraintType::Tether) && C <= 0.0f) {
                        continue;
                    }
                    const float alpha = c.compliance * invH2;
                    const float dl = (-C - alpha * lambda_[ci]) / (wsum + alpha);
                    const Vec3 nrm = d * (1.0f / len);
                    if (wi > 0.0f) p_[c.i] += nrm * (wi * dl);
                    if (wj > 0.0f) p_[c.j] -= nrm * (wj * dl);
                    lambda_[ci] += dl;
                }
            }, 512u);
        }
        if (!colliders.empty()) {
            cynnl::parallelFor(n, [&](uint32_t b, uint32_t e, uint32_t) {
                for (uint32_t i = b; i < e; ++i) {
                    if (topo_.invMass[i] > 0.0f) {
                        const Vec3 q = projectOutOfCapsules(p_[i], colliders, P.collisionMargin, 2u, p_[i] - x_[i]);
                        if (q.x != p_[i].x || q.y != p_[i].y || q.z != p_[i].z) {
                            collided_[i] = 1u;
                            p_[i] = q;
                        }
                    }
                }
            }, 1024u);
        }
    }

    // 4. Velocity update (damping, friction on contact).
    cynnl::parallelFor(n, [&](uint32_t b, uint32_t e, uint32_t) {
        for (uint32_t i = b; i < e; ++i) {
            const float w = topo_.invMass[i];
            Vec3 v = (p_[i] - x_[i]) * (1.0f / h);
            if (w > 0.0f) {
                v *= std::max(0.0f, 1.0f - P.damping * h);
                if (collided_[i]) {
                    v *= (1.0f - P.friction);
                }
            }
            v_[i] = v;
            x_[i] = p_[i];
        }
    }, 1024u);
}

} // namespace cynch

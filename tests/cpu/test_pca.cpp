// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT

#include "cynch/core/pca.hpp"

#include <cynnl/core/thread_pool.hpp>
#include <cynnl/core/types.hpp>

#include <doctest/doctest.h>

#include <cmath>
#include <vector>

using namespace cynch;

namespace {

float gauss(cynnl::Rng& r) {
    const float u1 = std::max(r.nextUniform01(), 1e-7f), u2 = r.nextUniform01();
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2);
}

} // namespace

TEST_CASE("pca: symmetric Jacobi eigen decomposition") {
    std::vector<double> a = {4, 1, 0.5, 1, 3, 0.2, 0.5, 0.2, 1};
    const std::vector<double> orig = a;
    std::vector<double> vals(3), vecs(9);
    symmetricEigen(a, 3, vals, vecs);
    CHECK(vals[0] >= vals[1]);
    CHECK(vals[1] >= vals[2]);
    for (int k = 0; k < 3; ++k) { // A v = lambda v
        for (int r = 0; r < 3; ++r) {
            double av = 0.0;
            for (int c = 0; c < 3; ++c) av += orig[r * 3 + c] * vecs[c * 3 + k];
            CHECK(av == doctest::Approx(vals[k] * vecs[r * 3 + k]).epsilon(1e-9));
        }
    }
}

TEST_CASE("pca: randomized SVD recovers a low-rank subspace") {
    const uint32_t D = 600, N = 300, R = 6;
    cynnl::Rng rng(21);
    std::vector<float> U(static_cast<size_t>(D) * R), data(static_cast<size_t>(N) * D);
    for (float& x : U) x = gauss(rng);
    std::vector<float> mean(D);
    for (float& x : mean) x = gauss(rng);
    const float scales[R] = {5.0f, 3.0f, 2.0f, 1.0f, 0.5f, 0.25f};
    for (uint32_t n = 0; n < N; ++n) {
        float c[R];
        for (uint32_t r = 0; r < R; ++r) c[r] = gauss(rng) * scales[r];
        for (uint32_t d = 0; d < D; ++d) {
            float v = mean[d] + 0.001f * gauss(rng);
            for (uint32_t r = 0; r < R; ++r) v += c[r] * U[static_cast<size_t>(d) * R + r] * 0.05f;
            data[static_cast<size_t>(n) * D + d] = v;
        }
    }
    DenseFloatSource src(data, D);
    PcaOptions o;
    o.rank = 8;
    auto res = randomizedPca(src, o);
    REQUIRE(res.ok());
    const PcaResult& p = res.value();
    CHECK(p.rank == 8u);
    CHECK(p.explainedRatio() > 0.995);
    for (uint32_t k = 0; k + 1 < p.rank; ++k) {
        CHECK(p.stddev[k] >= p.stddev[k + 1] * 0.999f);
    }
    // Orthonormal columns.
    for (uint32_t a = 0; a < p.rank; ++a) {
        for (uint32_t b = a; b < p.rank; ++b) {
            double s = 0.0;
            for (uint32_t d = 0; d < D; ++d) s += double(p.basis[d * p.rank + a]) * p.basis[d * p.rank + b];
            CHECK(s == doctest::Approx(a == b ? 1.0 : 0.0).epsilon(1e-3).scale(1.0));
        }
    }
    // Coefficients reconstruct the data.
    std::vector<float> coef(static_cast<size_t>(N) * p.rank);
    projectCoefficients(p, src, coef);
    double err = 0.0, tot = 0.0;
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t d = 0; d < D; ++d) {
            float v = p.mean[d];
            for (uint32_t k = 0; k < p.rank; ++k) v += coef[n * p.rank + k] * p.basis[d * p.rank + k];
            const double e = v - data[static_cast<size_t>(n) * D + d];
            err += e * e;
            const double t = data[static_cast<size_t>(n) * D + d] - p.mean[d];
            tot += t * t;
        }
    }
    CHECK(err / tot < 5e-3);
}

TEST_CASE("pca: result does not depend on the thread count") {
    const uint32_t D = 2500, N = 64;
    cynnl::Rng rng(4);
    std::vector<float> data(static_cast<size_t>(N) * D);
    for (float& x : data) x = gauss(rng);
    DenseFloatSource src(data, D);
    PcaOptions o;
    o.rank = 6;
    cynnl::setThreadCount(1);
    auto a = randomizedPca(src, o);
    cynnl::setThreadCount(0);
    auto b = randomizedPca(src, o);
    REQUIRE(a.ok());
    REQUIRE(b.ok());
    CHECK(a.value().stddev == b.value().stddev);
    CHECK(a.value().basis == b.value().basis);
}

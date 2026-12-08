// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT

#include "cynch/core/pca.hpp"

#include <cynnl/core/thread_pool.hpp>
#include <cynnl/core/types.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>

namespace cynch {

DenseFloatSource::DenseFloatSource(std::span<const float> data, uint32_t dim) noexcept
    : data_(data), dim_(dim), count_(dim == 0 ? 0u : static_cast<uint32_t>(data.size() / dim)) {}

void DenseFloatSource::read(uint32_t sample, uint32_t begin, uint32_t end, float* out) const {
    const float* src = data_.data() + static_cast<size_t>(sample) * dim_;
    std::copy(src + begin, src + end, out);
}

namespace {

constexpr uint32_t kBlock = 1024u;

float gaussian(cynnl::Rng& rng) noexcept {
    float u1 = rng.nextUniform01();
    const float u2 = rng.nextUniform01();
    u1 = std::max(u1, 1e-7f);
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(2.0f * 3.14159265358979f * u2);
}

// Y (column-major, l columns of length D) = Xc * M, M column-major (l columns of length N).
void applyA(const IPcaSource& src, std::span<const float> mean, std::span<const float> M, uint32_t l,
            std::vector<float>& Y) {
    const uint32_t D = src.dim(), N = src.count();
    Y.assign(static_cast<size_t>(D) * l, 0.0f);
    const uint32_t blocks = (D + kBlock - 1u) / kBlock;
    cynnl::parallelFor(blocks, [&](uint32_t bb, uint32_t be, uint32_t) {
        std::vector<float> buf(kBlock);
        std::vector<double> acc(static_cast<size_t>(kBlock) * l);
        std::vector<float> coef(l);
        for (uint32_t blk = bb; blk < be; ++blk) {
            const uint32_t d0 = blk * kBlock, d1 = std::min(D, d0 + kBlock), w = d1 - d0;
            std::fill(acc.begin(), acc.end(), 0.0);
            for (uint32_t n = 0; n < N; ++n) {
                src.read(n, d0, d1, buf.data());
                for (uint32_t j = 0; j < l; ++j) {
                    coef[j] = M[static_cast<size_t>(j) * N + n];
                }
                for (uint32_t d = 0; d < w; ++d) {
                    const double v = static_cast<double>(buf[d] - mean[d0 + d]);
                    double* a = &acc[static_cast<size_t>(d) * l];
                    for (uint32_t j = 0; j < l; ++j) {
                        a[j] += v * coef[j];
                    }
                }
            }
            for (uint32_t d = 0; d < w; ++d) {
                for (uint32_t j = 0; j < l; ++j) {
                    Y[static_cast<size_t>(j) * D + d0 + d] = static_cast<float>(acc[static_cast<size_t>(d) * l + j]);
                }
            }
        }
    }, 1u);
}

// Z (column-major, l columns of length N) = Xc^T * Q, Q column-major (l columns of length D).
void applyAt(const IPcaSource& src, std::span<const float> mean, std::span<const float> Q, uint32_t l,
             std::vector<float>& Z) {
    const uint32_t D = src.dim(), N = src.count();
    Z.assign(static_cast<size_t>(N) * l, 0.0f);
    cynnl::parallelFor(N, [&](uint32_t nb, uint32_t ne, uint32_t) {
        std::vector<float> buf(kBlock);
        std::vector<double> acc(l);
        for (uint32_t n = nb; n < ne; ++n) {
            std::fill(acc.begin(), acc.end(), 0.0);
            for (uint32_t d0 = 0; d0 < D; d0 += kBlock) {
                const uint32_t d1 = std::min(D, d0 + kBlock), w = d1 - d0;
                src.read(n, d0, d1, buf.data());
                for (uint32_t d = 0; d < w; ++d) {
                    buf[d] -= mean[d0 + d];
                }
                for (uint32_t j = 0; j < l; ++j) {
                    const float* q = &Q[static_cast<size_t>(j) * D + d0];
                    double s = 0.0;
                    for (uint32_t d = 0; d < w; ++d) {
                        s += static_cast<double>(buf[d]) * q[d];
                    }
                    acc[j] += s;
                }
            }
            for (uint32_t j = 0; j < l; ++j) {
                Z[static_cast<size_t>(j) * N + n] = static_cast<float>(acc[j]);
            }
        }
    }, 8u);
}

// Fixed-size blocks summed in block order: bit-identical whatever the thread count.
double columnDot(const float* a, const float* b, uint32_t rows) {
    constexpr uint32_t kDotBlock = 8192u;
    const uint32_t blocks = (rows + kDotBlock - 1u) / kDotBlock;
    if (blocks <= 1u) {
        double s = 0.0;
        for (uint32_t r = 0; r < rows; ++r) s += static_cast<double>(a[r]) * b[r];
        return s;
    }
    std::vector<double> partial(blocks, 0.0);
    cynnl::parallelFor(blocks, [&](uint32_t bb, uint32_t be, uint32_t) {
        for (uint32_t blk = bb; blk < be; ++blk) {
            const uint32_t r0 = blk * kDotBlock, r1 = std::min(rows, r0 + kDotBlock);
            double s = 0.0;
            for (uint32_t r = r0; r < r1; ++r) s += static_cast<double>(a[r]) * b[r];
            partial[blk] = s;
        }
    }, 1u);
    double s = 0.0;
    for (double x : partial) s += x;
    return s;
}

// Modified Gram-Schmidt, applied twice ("twice is enough"). Rank-deficient columns become zero.
void orthonormalize(std::vector<float>& M, uint32_t rows, uint32_t cols) {
    for (uint32_t j = 0; j < cols; ++j) {
        float* qj = &M[static_cast<size_t>(j) * rows];
        for (int pass = 0; pass < 2; ++pass) {
            for (uint32_t i = 0; i < j; ++i) {
                const float* qi = &M[static_cast<size_t>(i) * rows];
                const float r = static_cast<float>(columnDot(qi, qj, rows));
                if (r != 0.0f) {
                    for (uint32_t k = 0; k < rows; ++k) {
                        qj[k] -= r * qi[k];
                    }
                }
            }
        }
        const double nrm = std::sqrt(columnDot(qj, qj, rows));
        if (nrm > 1e-12) {
            const float inv = static_cast<float>(1.0 / nrm);
            for (uint32_t k = 0; k < rows; ++k) {
                qj[k] *= inv;
            }
        } else {
            std::fill(qj, qj + rows, 0.0f);
        }
    }
}

} // namespace

void symmetricEigen(std::span<double> a, uint32_t n, std::span<double> values, std::span<double> vectors) {
    std::vector<double> v(static_cast<size_t>(n) * n, 0.0);
    for (uint32_t i = 0; i < n; ++i) {
        v[static_cast<size_t>(i) * n + i] = 1.0;
    }
    auto A = [&](uint32_t r, uint32_t c) -> double& { return a[static_cast<size_t>(r) * n + c]; };
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0.0, diag = 0.0;
        for (uint32_t p = 0; p < n; ++p) {
            diag += A(p, p) * A(p, p);
            for (uint32_t q = p + 1u; q < n; ++q) {
                off += A(p, q) * A(p, q);
            }
        }
        if (off <= 1e-30 * std::max(diag, 1e-300)) {
            break;
        }
        for (uint32_t p = 0; p < n; ++p) {
            for (uint32_t q = p + 1u; q < n; ++q) {
                const double apq = A(p, q);
                if (std::fabs(apq) < 1e-300) {
                    continue;
                }
                const double theta = (A(q, q) - A(p, p)) / (2.0 * apq);
                const double t = (theta >= 0.0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
                for (uint32_t k = 0; k < n; ++k) {
                    const double akp = A(k, p), akq = A(k, q);
                    A(k, p) = c * akp - s * akq;
                    A(k, q) = s * akp + c * akq;
                }
                for (uint32_t k = 0; k < n; ++k) {
                    const double apk = A(p, k), aqk = A(q, k);
                    A(p, k) = c * apk - s * aqk;
                    A(q, k) = s * apk + c * aqk;
                }
                for (uint32_t k = 0; k < n; ++k) {
                    double& vkp = v[static_cast<size_t>(k) * n + p];
                    double& vkq = v[static_cast<size_t>(k) * n + q];
                    const double x = vkp, y = vkq;
                    vkp = c * x - s * y;
                    vkq = s * x + c * y;
                }
            }
        }
    }
    std::vector<uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](uint32_t x, uint32_t y) { return A(x, x) > A(y, y); });
    for (uint32_t i = 0; i < n; ++i) {
        values[i] = A(order[i], order[i]);
        for (uint32_t k = 0; k < n; ++k) {
            vectors[static_cast<size_t>(k) * n + i] = v[static_cast<size_t>(k) * n + order[i]];
        }
    }
}

Result<PcaResult> randomizedPca(const IPcaSource& src, const PcaOptions& opt) {
    const uint32_t D = src.dim(), N = src.count();
    if (D == 0 || N < 2 || opt.rank == 0) {
        return Status::error(StatusCode::InvalidArgument, "randomizedPca: need dim > 0, >= 2 samples and rank > 0");
    }
    const uint32_t rank = std::min({opt.rank, D, N});
    const uint32_t l = std::min({rank + opt.oversampling, D, N});

    PcaResult res;
    res.dim = D;
    res.rank = rank;
    res.mean.assign(D, 0.0f);

    // Mean (double accumulation per dimension block).
    const uint32_t blocks = (D + kBlock - 1u) / kBlock;
    cynnl::parallelFor(blocks, [&](uint32_t bb, uint32_t be, uint32_t) {
        std::vector<float> buf(kBlock);
        std::vector<double> acc(kBlock);
        for (uint32_t blk = bb; blk < be; ++blk) {
            const uint32_t d0 = blk * kBlock, d1 = std::min(D, d0 + kBlock), w = d1 - d0;
            std::fill(acc.begin(), acc.end(), 0.0);
            for (uint32_t n = 0; n < N; ++n) {
                src.read(n, d0, d1, buf.data());
                for (uint32_t d = 0; d < w; ++d) {
                    acc[d] += buf[d];
                }
            }
            for (uint32_t d = 0; d < w; ++d) {
                res.mean[d0 + d] = static_cast<float>(acc[d] / static_cast<double>(N));
            }
        }
    }, 1u);

    {
        std::vector<double> perSample(N, 0.0);
        cynnl::parallelFor(N, [&](uint32_t nb, uint32_t ne, uint32_t) {
            std::vector<float> buf(kBlock);
            for (uint32_t n = nb; n < ne; ++n) {
                double s = 0.0;
                for (uint32_t d0 = 0; d0 < D; d0 += kBlock) {
                    const uint32_t d1 = std::min(D, d0 + kBlock);
                    src.read(n, d0, d1, buf.data());
                    for (uint32_t d = d0; d < d1; ++d) {
                        const double x = static_cast<double>(buf[d - d0] - res.mean[d]);
                        s += x * x;
                    }
                }
                perSample[n] = s;
            }
        }, 8u);
        double tot = 0.0;
        for (double v : perSample) tot += v;
        res.totalVariance = tot / static_cast<double>(N);
    }

    // Range finder.
    std::vector<float> omega(static_cast<size_t>(N) * l);
    cynnl::Rng rng(opt.seed);
    for (float& x : omega) {
        x = gaussian(rng);
    }
    std::vector<float> Y, Z;
    applyA(src, res.mean, omega, l, Y);
    orthonormalize(Y, D, l);
    for (uint32_t q = 0; q < opt.powerIterations; ++q) {
        applyAt(src, res.mean, Y, l, Z);
        orthonormalize(Z, N, l);
        applyA(src, res.mean, Z, l, Y);
        orthonormalize(Y, D, l);
    }
    // B^T = Xc^T Q (N x l);  C = B B^T = (B^T)^T (B^T)  (l x l)
    applyAt(src, res.mean, Y, l, Z);
    std::vector<double> C(static_cast<size_t>(l) * l, 0.0);
    for (uint32_t i = 0; i < l; ++i) {
        for (uint32_t j = i; j < l; ++j) {
            const double s = columnDot(&Z[static_cast<size_t>(i) * N], &Z[static_cast<size_t>(j) * N], N);
            C[static_cast<size_t>(i) * l + j] = s;
            C[static_cast<size_t>(j) * l + i] = s;
        }
    }
    std::vector<double> evals(l), evecs(static_cast<size_t>(l) * l);
    symmetricEigen(C, l, evals, evecs);

    // U = Q V (first `rank` columns), stored row-major [d][k].
    res.basis.assign(static_cast<size_t>(D) * rank, 0.0f);
    res.stddev.assign(rank, 0.0f);
    cynnl::parallelFor(D, [&](uint32_t db, uint32_t de, uint32_t) {
        for (uint32_t d = db; d < de; ++d) {
            for (uint32_t k = 0; k < rank; ++k) {
                double s = 0.0;
                for (uint32_t j = 0; j < l; ++j) {
                    s += static_cast<double>(Y[static_cast<size_t>(j) * D + d]) * evecs[static_cast<size_t>(j) * l + k];
                }
                res.basis[static_cast<size_t>(d) * rank + k] = static_cast<float>(s);
            }
        }
    }, 2048u);
    for (uint32_t k = 0; k < rank; ++k) {
        // Deterministic sign: the largest-magnitude entry is positive.
        float best = 0.0f;
        for (uint32_t d = 0; d < D; ++d) {
            const float v = res.basis[static_cast<size_t>(d) * rank + k];
            if (std::fabs(v) > std::fabs(best)) {
                best = v;
            }
        }
        if (best < 0.0f) {
            for (uint32_t d = 0; d < D; ++d) {
                res.basis[static_cast<size_t>(d) * rank + k] = -res.basis[static_cast<size_t>(d) * rank + k];
            }
        }
        const double var = std::max(0.0, evals[k]) / static_cast<double>(N);
        res.stddev[k] = static_cast<float>(std::sqrt(var));
        res.explainedVariance += var;
    }
    return res;
}

void projectCoefficients(const PcaResult& pca, const IPcaSource& src, std::span<float> out) {
    const uint32_t D = pca.dim, N = src.count(), K = pca.rank;
    cynnl::parallelFor(N, [&](uint32_t nb, uint32_t ne, uint32_t) {
        std::vector<float> buf(kBlock);
        std::vector<double> acc(K);
        for (uint32_t n = nb; n < ne; ++n) {
            std::fill(acc.begin(), acc.end(), 0.0);
            for (uint32_t d0 = 0; d0 < D; d0 += kBlock) {
                const uint32_t d1 = std::min(D, d0 + kBlock);
                src.read(n, d0, d1, buf.data());
                for (uint32_t d = d0; d < d1; ++d) {
                    const double x = static_cast<double>(buf[d - d0] - pca.mean[d]);
                    const float* b = &pca.basis[static_cast<size_t>(d) * K];
                    for (uint32_t k = 0; k < K; ++k) {
                        acc[k] += x * b[k];
                    }
                }
            }
            for (uint32_t k = 0; k < K; ++k) {
                out[static_cast<size_t>(n) * K + k] = static_cast<float>(acc[k]);
            }
        }
    }, 8u);
}

} // namespace cynch

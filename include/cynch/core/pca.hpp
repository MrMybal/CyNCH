// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT
//
// Randomized SVD / PCA (Halko, Martinsson & Tropp style range finder with power iterations), pure
// C++20. The data matrix is never materialised: an IPcaSource streams blocks of each sample, so a
// baked sequence can stay compressed (FP16) in memory. Parallel and deterministic (cynnl::parallelFor
// with fixed chunking; double accumulation in the small dense stages).

#pragma once

#include "cynch/core/types.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace cynch {

class IPcaSource {
public:
    virtual ~IPcaSource() = default;
    [[nodiscard]] virtual uint32_t dim() const noexcept = 0;
    [[nodiscard]] virtual uint32_t count() const noexcept = 0;
    // Writes values [begin, end) of sample `sample` into out[0, end - begin). Thread-safe.
    virtual void read(uint32_t sample, uint32_t begin, uint32_t end, float* out) const = 0;
};

// Samples stored contiguously, sample-major (count x dim floats).
class DenseFloatSource final : public IPcaSource {
public:
    DenseFloatSource(std::span<const float> data, uint32_t dim) noexcept;
    [[nodiscard]] uint32_t dim() const noexcept override { return dim_; }
    [[nodiscard]] uint32_t count() const noexcept override { return count_; }
    void read(uint32_t sample, uint32_t begin, uint32_t end, float* out) const override;

private:
    std::span<const float> data_;
    uint32_t dim_ = 0;
    uint32_t count_ = 0;
};

struct PcaOptions {
    uint32_t rank = 32;
    uint32_t oversampling = 16;
    uint32_t powerIterations = 2;
    uint64_t seed = 0x5EEDull;
};

struct PcaResult {
    uint32_t dim = 0;
    uint32_t rank = 0;
    std::vector<float> mean;    // dim
    std::vector<float> basis;   // dim x rank, row-major: basis[d * rank + k] (orthonormal columns)
    std::vector<float> stddev;  // rank: standard deviation of each coefficient over the samples
    double totalVariance = 0.0;     // mean squared distance to the mean
    double explainedVariance = 0.0; // sum of stddev^2

    [[nodiscard]] double explainedRatio() const noexcept {
        return totalVariance > 0.0 ? explainedVariance / totalVariance : 1.0;
    }
};

[[nodiscard]] Result<PcaResult> randomizedPca(const IPcaSource& source, const PcaOptions& options);

// coefficients[n * rank + k] = basis_k . (x_n - mean)   (not normalised by stddev)
void projectCoefficients(const PcaResult& pca, const IPcaSource& source, std::span<float> coefficients);

// Symmetric eigen decomposition (cyclic Jacobi), n x n row-major in/out. Eigenvalues sorted in
// decreasing order; eigenvectors in the columns of `vectors`.
void symmetricEigen(std::span<double> matrix, uint32_t n, std::span<double> values, std::span<double> vectors);

} // namespace cynch

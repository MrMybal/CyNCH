// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT
//
// Reduced model construction (Randomized SVD, feature statistics, CyNNL network) and CPU training of
// the recurrent network with multi-step rollout noise injection:
//
//   for each optimisation step:
//     sample B windows (sequence, t0); z(t0-1), z(t0-2) = ground truth + N(0, stateNoise)
//     for r in [0, R(step)):            R grows 1 -> rolloutSteps over the curriculum
//        y = net([features(t0 + r), z1, z2])           (master weights, before the update)
//        dL/dy = 2 w_k (y - y*) / (B K)                (w_k ~ variance of component k)
//        net.trainStepFromOutputGrad(...)              (Adam + EMA, CyNNL)
//        z2 = z1 ; z1 = (B tanh(y / B))[0, Z)          (the model consumes its own predictions)

#pragma once

#include "cynch/bake/dataset.hpp"
#include "cynch/core/format.hpp"

#include <cynnl/core/config.hpp>

#include <cstdint>
#include <span>
#include <vector>

namespace cynch::bake {

struct ModelSpec {
    uint32_t pcaRank = 32;
    uint32_t stateDim = 12;
    uint32_t hiddenWidth = 64;
    uint32_t hiddenLayers = 2;
    float clampBound = kDefaultClampBound;
    cynnl::Activation hiddenActivation = cynnl::Activation::SiLU;
    float learningRate = 2e-3f;
    float emaDecay = 0.995f;
    uint64_t seed = 1234;
    PcaOptions pca{};
};

struct TrainSpec {
    uint32_t steps = 2000;
    uint32_t batchSize = 256;
    uint32_t rolloutSteps = 6;
    float curriculumFraction = 0.4f;
    float stateNoise = 0.05f; // in units of coefficient standard deviation
    uint64_t seed = 99;
    bool verbose = false;
    uint32_t logEvery = 500;
};

// Builds the reduced space and an untrained network; fills seq.coeffNorm of every training sequence.
[[nodiscard]] Result<NchModel> buildReducedModel(const BakeAssets& assets, std::span<SequenceData> train,
                                                 const ModelSpec& spec);

// Normalised coefficients of every frame of `seq` in the model's reduced space.
void projectSequence(const NchModel& model, const BakeAssets& assets, SequenceData& seq);

struct ReducedDataset {
    uint32_t featureDim = 0, K = 0, Z = 0, inputDim = 0;
    std::vector<float> normFeatures;  // total frames x featureDim
    std::vector<float> coeffNorm;     // total frames x K
    std::vector<float> targets;       // total frames x K (pre-clamp space)
    std::vector<uint32_t> seqStart;   // first global frame of each sequence
    std::vector<uint32_t> seqLength;
    std::vector<float> componentWeights; // K
    std::vector<float> restState;     // Z
    float clampBound = kDefaultClampBound;

    [[nodiscard]] uint32_t frameCount() const noexcept { return static_cast<uint32_t>(coeffNorm.size() / (K ? K : 1u)); }
};

[[nodiscard]] ReducedDataset buildDataset(const NchModel& model, std::span<const SequenceData> sequences);

// Rollout windows (global start frame) valid for R steps.
[[nodiscard]] std::vector<uint32_t> rolloutWindows(const ReducedDataset& data, uint32_t R);

// Fills one network input row: [features(g), z1, z2]
void assembleInput(const ReducedDataset& data, uint32_t globalFrame, std::span<const float> z1,
                   std::span<const float> z2, std::span<float> out) noexcept;

struct TrainReport {
    float firstLoss = 0.0f;
    float finalLoss = 0.0f;  // mean over the last 5 % of steps
    uint32_t steps = 0;
    uint32_t updates = 0;
    uint32_t skippedUpdates = 0;
    double seconds = 0.0;
    const char* backend = "cpu";
};

[[nodiscard]] Result<TrainReport> trainCpu(NchModel& model, const ReducedDataset& data, const TrainSpec& spec);

} // namespace cynch::bake

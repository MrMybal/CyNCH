// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT
//
// End-to-end baking: XPBD sequences -> Randomized SVD -> recurrent network training (rollout noise
// injection) -> evaluation on unseen sequences -> .cynch. CPU path always available; the GPU path
// (XPBD + training on Vulkan) when the library is built with cynch::vk.

#pragma once

#include "cynch/bake/dataset.hpp"
#include "cynch/bake/trainer.hpp"
#include "cynch/core/format.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace cynch::bake {

enum class Backend : uint32_t { Auto = 0, Cpu = 1, Gpu = 2 };
enum class Preset : uint32_t { Ci = 0, Tiny = 1, Balanced = 2 };

[[nodiscard]] const char* backendName(Backend b) noexcept;
[[nodiscard]] const char* presetName(Preset p) noexcept;
[[nodiscard]] bool parseBackend(std::string_view s, Backend& out) noexcept;
[[nodiscard]] bool parsePreset(std::string_view s, Preset& out) noexcept;
[[nodiscard]] bool parseKind(std::string_view s, ModelKind& out) noexcept;
// True when this build can bake on the GPU (cynch::vk + a headless Vulkan host).
[[nodiscard]] bool gpuBakeAvailable() noexcept;

struct BakeConfig {
    ModelKind kind = ModelKind::Cloth;
    Preset preset = Preset::Tiny;
    Backend backend = Backend::Auto;
    ClothAssetDesc cloth{};
    HairAssetDesc hair{};
    XpbdParams xpbd{};
    uint32_t trainSequences = 6;
    uint32_t validationSequences = 2;
    uint32_t frameCount = 400;
    uint64_t seed = 2026;
    ModelSpec model{};
    TrainSpec train{};
    uint32_t renderStrands = 50000;
    float curlRadius = 0.006f;
    float curlFrequency = 2.5f;
    float clumpStrength = 0.35f;
    // GPU backend: file of a persistent VkPipelineCache (loaded, then rewritten). Empty = the
    // CYNCH_PIPELINE_CACHE environment variable, if set. The CyNNL training pipelines take tens of
    // seconds to compile on some drivers: the cache makes later bakes start in well under a second.
    std::string pipelineCachePath;
    float settleSeconds = 3.0f; // still-air settling of the rest state before the sequences
    bool verbose = false;
};

[[nodiscard]] BakeConfig makeBakeConfig(ModelKind kind, Preset preset);
[[nodiscard]] std::vector<MotionDesc> trainingMotions(const BakeConfig& cfg);
[[nodiscard]] std::vector<MotionDesc> validationMotions(const BakeConfig& cfg);

struct EvalReport {
    float meanErrorCm = 0.0f;      // mean point distance CyNCH vs XPBD (free-running rollout)
    float maxErrorCm = 0.0f;       // worst point of all frames
    float restBaselineCm = 0.0f;   // mean distance of the rigidly attached rest pose vs XPBD
    float pcaFloorCm = 0.0f;       // mean distance of the exact PCA projection vs XPBD (lower bound)
    float maxCoeffAbs = 0.0f;      // largest |normalised coefficient| seen
    uint32_t frames = 0;
    uint32_t nonFiniteValues = 0;
};

// Free-running rollout of the model (CpuNchSession) over XPBD sequences it never saw.
[[nodiscard]] Result<EvalReport> evaluateModel(std::shared_ptr<const NchModel> model, const BakeAssets& assets,
                                               std::span<SequenceData> sequences);

struct BakeReport {
    const char* simulationBackend = "cpu";
    const char* trainingBackend = "cpu";
    double simulationSeconds = 0.0;
    double pcaSeconds = 0.0;
    double trainingSeconds = 0.0;
    double evaluationSeconds = 0.0;
    float explainedVariance = 0.0f;
    TrainReport train{};
    EvalReport eval{};
};

struct BakeResult {
    NchModel model;
    BakeAssets assets;
    std::vector<SequenceData> validation;
    BakeReport report;
};

[[nodiscard]] Result<BakeResult> bake(const BakeConfig& cfg);

} // namespace cynch::bake

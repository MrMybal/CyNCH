// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT
//
// GPU backend of the baker (built only with CYNCH_ENABLE_VULKAN=ON): a headless Vulkan device
// (CyNNL HeadlessHost), batched XPBD simulation (VkXpbdSolver, one instance per sequence) and the
// GPU multi-step rollout trainer (cynch_train_rollout.slang + CyNNL split train API). Same algorithm,
// data and loss as the CPU path (simulateSequenceCpu / trainCpu); results differ only by float
// reordering and the GPU network precision.

#pragma once

#include "cynch/bake/dataset.hpp"
#include "cynch/bake/trainer.hpp"
#include "cynch/core/format.hpp"

#include <memory>
#include <string>
#include <vector>

namespace cynch::bake::detail {

class GpuBakeContext {
public:
    ~GpuBakeContext();
    GpuBakeContext(const GpuBakeContext&) = delete;
    GpuBakeContext& operator=(const GpuBakeContext&) = delete;

    [[nodiscard]] static Result<std::unique_ptr<GpuBakeContext>> create(bool verbose, const std::string& pipelineCachePath = {});

    [[nodiscard]] Result<std::vector<SequenceData>> simulate(const BakeAssets& assets, const XpbdParams& params,
                                                             const std::vector<MotionDesc>& motions);
    [[nodiscard]] Result<TrainReport> train(NchModel& model, const ReducedDataset& data, const TrainSpec& spec);

    [[nodiscard]] const char* deviceName() const noexcept;

private:
    GpuBakeContext();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cynch::bake::detail

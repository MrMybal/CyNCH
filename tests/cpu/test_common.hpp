// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT
//
// Shared fixtures of the CPU tests: CI-sized bakes (cached once per process) and untrained models.

#pragma once

#include "cynch/bake/baker.hpp"
#include "cynch/core/cpu_session.hpp"

#include <doctest/doctest.h>

#include <cstdio>
#include <map>
#include <memory>

namespace cynch::test {

// Debug builds (CI matrix cpu-debug) run a much smaller bake: they check the pipeline, stability
// and the format, not the accuracy, which is only asserted on optimised builds.
#ifdef NDEBUG
inline constexpr bool kAccuracyChecks = true;
#else
inline constexpr bool kAccuracyChecks = false;
#endif

inline const bake::BakeResult& ciBake(ModelKind kind) {
    static std::map<ModelKind, std::unique_ptr<bake::BakeResult>> cache;
    auto it = cache.find(kind);
    if (it == cache.end()) {
        bake::BakeConfig cfg = bake::makeBakeConfig(kind, bake::Preset::Ci);
        cfg.backend = bake::Backend::Cpu;
        if (!kAccuracyChecks) {
            cfg.trainSequences = 4;
            cfg.frameCount = 120;
            cfg.train.steps = 200;
        }
        auto r = bake::bake(cfg);
        REQUIRE_MESSAGE(r.ok(), r.status().message);
        const auto& rep = r.value().report;
        std::printf("[ci bake %s] explained %.4f, loss %.4f -> %.4f, error %.2f cm (PCA floor %.2f, rigid rest %.2f), "
                    "sim %.1fs train %.1fs\n",
                    modelKindName(kind), rep.explainedVariance, rep.train.firstLoss, rep.train.finalLoss,
                    rep.eval.meanErrorCm, rep.eval.pcaFloorCm, rep.eval.restBaselineCm, rep.simulationSeconds,
                    rep.trainingSeconds);
        it = cache.emplace(kind, std::make_unique<bake::BakeResult>(std::move(r).value())).first;
    }
    return *it->second;
}

// Deep copy of a model (through the .cynch serializer).
inline std::shared_ptr<NchModel> cloneModel(const NchModel& m) {
    auto bytes = serializeModel(m);
    REQUIRE(bytes.ok());
    auto back = deserializeModel(bytes.value());
    REQUIRE_MESSAGE(back.ok(), back.status().message);
    return std::make_shared<NchModel>(std::move(back).value());
}

// Small model with an UNTRAINED (random) network: worst case for stability tests.
inline std::shared_ptr<NchModel> untrainedModel(ModelKind kind, bake::BakeAssets* assetsOut = nullptr) {
    bake::BakeConfig cfg = bake::makeBakeConfig(kind, bake::Preset::Ci);
    auto assets = kind == ModelKind::Cloth ? bake::makeClothAssets(cfg.cloth, cfg.xpbd) : bake::makeHairAssets(cfg.hair, cfg.xpbd);
    REQUIRE(assets.ok());
    MotionDesc md;
    md.scenario = MotionScenario::Mixed;
    md.frameCount = 90;
    md.seed = 3;
    auto seq = bake::simulateSequenceCpu(assets.value(), cfg.xpbd, md);
    REQUIRE(seq.ok());
    std::vector<bake::SequenceData> seqs;
    seqs.push_back(std::move(seq).value());
    auto m = bake::buildReducedModel(assets.value(), seqs, cfg.model);
    REQUIRE_MESSAGE(m.ok(), m.status().message);
    if (kind == ModelKind::Hair) {
        m.value().meta.renderStrandCount = 512;
        m.value().meta.curlRadius = cfg.curlRadius;
        m.value().meta.curlFrequency = cfg.curlFrequency;
        m.value().meta.clumpStrength = cfg.clumpStrength;
    }
    if (assetsOut) {
        *assetsOut = std::move(assets).value();
    }
    return std::make_shared<NchModel>(std::move(m).value());
}

} // namespace cynch::test

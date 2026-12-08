// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT

#include "cynch/bake/baker.hpp"

#include "cynch/core/cpu_session.hpp"

#include <cynnl/core/thread_pool.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

#if CYNCH_HAS_VULKAN && CYNCH_HAS_VK_HEADLESS
#include "baker_gpu.hpp"
#endif

namespace cynch::bake {

const char* backendName(Backend b) noexcept {
    switch (b) {
    case Backend::Auto: return "auto";
    case Backend::Cpu: return "cpu";
    case Backend::Gpu: return "gpu";
    }
    return "?";
}

const char* presetName(Preset p) noexcept {
    switch (p) {
    case Preset::Ci: return "ci";
    case Preset::Tiny: return "tiny";
    case Preset::Balanced: return "balanced";
    }
    return "?";
}

bool parseBackend(std::string_view s, Backend& out) noexcept {
    if (s == "auto") { out = Backend::Auto; return true; }
    if (s == "cpu") { out = Backend::Cpu; return true; }
    if (s == "gpu") { out = Backend::Gpu; return true; }
    return false;
}

bool parsePreset(std::string_view s, Preset& out) noexcept {
    if (s == "ci") { out = Preset::Ci; return true; }
    if (s == "tiny") { out = Preset::Tiny; return true; }
    if (s == "balanced") { out = Preset::Balanced; return true; }
    return false;
}

bool parseKind(std::string_view s, ModelKind& out) noexcept {
    if (s == "cloth") { out = ModelKind::Cloth; return true; }
    if (s == "hair") { out = ModelKind::Hair; return true; }
    return false;
}

bool gpuBakeAvailable() noexcept {
#if CYNCH_HAS_VULKAN && CYNCH_HAS_VK_HEADLESS
    return true;
#else
    return false;
#endif
}

BakeConfig makeBakeConfig(ModelKind kind, Preset preset) {
    BakeConfig c;
    c.kind = kind;
    c.preset = preset;
    c.xpbd = kind == ModelKind::Cloth ? defaultClothParams() : defaultHairParams();
    switch (preset) {
    case Preset::Ci:
        c.cloth.columns = 16;
        c.cloth.rows = 24;
        c.hair.rings = 4;
        c.hair.perRing = 8;
        c.hair.pointsPerGuide = 10;
        c.xpbd.substeps = 6;
        c.trainSequences = 64; // data diversity matters more than network size for generalisation
        c.validationSequences = 4;
        c.frameCount = 240;
        c.model.pcaRank = 16;
        c.model.stateDim = 8;
        c.model.hiddenWidth = 32;
        c.model.hiddenLayers = 2;
        c.model.learningRate = 3e-3f;
        c.model.emaDecay = 0.99f;
        c.train.steps = 2500;
        c.train.batchSize = 64;
        c.train.rolloutSteps = 16;
        c.renderStrands = 4096;
        break;
    case Preset::Tiny:
        c.cloth.columns = 64;
        c.cloth.rows = 64;
        c.hair.rings = 8;
        c.hair.perRing = 16;
        c.hair.pointsPerGuide = 12;
        c.trainSequences = 64;
        c.validationSequences = 2;
        c.frameCount = 400;
        c.model.pcaRank = 32;
        c.model.stateDim = 12;
        c.model.hiddenWidth = 64;
        c.model.hiddenLayers = 2;
        c.train.steps = 6000;
        c.train.batchSize = 256;
        c.train.rolloutSteps = 16;
        c.renderStrands = 50000;
        break;
    case Preset::Balanced:
        c.cloth.columns = 96;
        c.cloth.rows = 128;
        c.hair.rings = 8;
        c.hair.perRing = 32;
        c.hair.pointsPerGuide = 16;
        c.trainSequences = 24; // 12k-vertex cape: 24 x 500 frames of FP16 displacements ~ 0.9 GB
        c.validationSequences = 2;
        c.frameCount = 500;
        c.model.pcaRank = 48;
        c.model.stateDim = 16;
        c.model.hiddenWidth = 64;
        c.model.hiddenLayers = 3;
        c.train.steps = 10000;
        c.train.batchSize = 256;
        c.train.rolloutSteps = 16;
        c.renderStrands = 100000;
        break;
    }
    c.train.logEvery = std::max<uint32_t>(1u, c.train.steps / 10u);
    return c;
}

namespace {

constexpr MotionScenario kTrainScenarios[] = {MotionScenario::RunAndTurn, MotionScenario::GustStorm,
                                              MotionScenario::StopAndGo, MotionScenario::Mixed};

double secondsSince(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

} // namespace

std::vector<MotionDesc> trainingMotions(const BakeConfig& cfg) {
    std::vector<MotionDesc> out;
    for (uint32_t i = 0; i < cfg.trainSequences; ++i) {
        MotionDesc m;
        m.scenario = kTrainScenarios[i % 4u];
        m.frameCount = cfg.frameCount;
        m.seed = cfg.seed * 1000ull + i;
        m.intensity = 0.8f + 0.1f * static_cast<float>(i % 5u);
        out.push_back(m);
    }
    return out;
}

std::vector<MotionDesc> validationMotions(const BakeConfig& cfg) {
    std::vector<MotionDesc> out;
    for (uint32_t i = 0; i < cfg.validationSequences; ++i) {
        MotionDesc m;
        m.scenario = i % 2u == 0u ? MotionScenario::Mixed : MotionScenario::GustStorm;
        m.frameCount = cfg.frameCount;
        m.seed = cfg.seed * 1000ull + 777ull + i; // never used for training
        m.intensity = 1.0f;
        out.push_back(m);
    }
    return out;
}

Result<EvalReport> evaluateModel(std::shared_ptr<const NchModel> model, const BakeAssets& assets,
                                 std::span<SequenceData> sequences) {
    CpuSessionDesc sd;
    sd.computeStrands = false;
    auto sessR = CpuNchSession::create(model, sd);
    if (!sessR.ok()) {
        return sessR.status();
    }
    auto floorR = CpuNchSession::create(model, sd);
    if (!floorR.ok()) {
        return floorR.status();
    }
    CpuNchSession& sess = sessR.value();
    CpuNchSession& floorSess = floorR.value();
    EvalReport rep;
    const uint32_t P = assets.pointCount();
    const uint32_t B = static_cast<uint32_t>(assets.drivers.size());
    double sumErr = 0.0, sumRest = 0.0, sumFloor = 0.0;
    uint64_t samples = 0;
    std::vector<BoneState> bones(B);
    for (SequenceData& seq : sequences) {
        projectSequence(*model, assets, seq);
        sess.reset();
        floorSess.reset();
        for (uint32_t f = 0; f < seq.frameCount(); ++f) {
            driverBoneStates(seq.motion, assets.drivers, f, bones);
            const std::vector<Capsule> col = sequenceColliders(assets, seq.motion, f);
            FrameInput in;
            in.bones = bones;
            in.forces = seq.motion.forces[f];
            in.colliders = col;
            in.dt = seq.motion.desc.dt;
            if (Status s = sess.step(in); !s.ok()) {
                return s;
            }
            floorSess.setNormalizedCoefficients(
                std::span<const float>(&seq.coeffNorm[static_cast<size_t>(f) * model->meta.pcaRank], model->meta.pcaRank));
            if (Status s = floorSess.reconstruct(in); !s.ok()) {
                return s;
            }
            const Transform bone0 = seq.motion.poses[f].bones[static_cast<uint32_t>(assets.drivers[0])];
            const auto pos = sess.positions();
            const auto fpos = floorSess.positions();
            for (uint32_t p = 0; p < P; ++p) {
                const Vec3 ref = bone0.apply(seq.localPoint(assets, f, p));
                if (!isFinite(pos[p])) {
                    ++rep.nonFiniteValues;
                    continue;
                }
                const float e = length(pos[p] - ref);
                sumErr += e;
                rep.maxErrorCm = std::max(rep.maxErrorCm, 100.0f * e);
                sumRest += length(bone0.apply(assets.settledLocal[p]) - ref);
                sumFloor += length(fpos[p] - ref);
                ++samples;
            }
            for (float c : sess.normalizedCoefficients()) {
                rep.maxCoeffAbs = std::max(rep.maxCoeffAbs, std::fabs(c));
            }
            ++rep.frames;
        }
    }
    if (samples > 0) {
        rep.meanErrorCm = static_cast<float>(100.0 * sumErr / samples);
        rep.restBaselineCm = static_cast<float>(100.0 * sumRest / samples);
        rep.pcaFloorCm = static_cast<float>(100.0 * sumFloor / samples);
    }
    return rep;
}

Result<BakeResult> bake(const BakeConfig& cfg) {
    Backend backend = cfg.backend;
    if (backend == Backend::Gpu && !gpuBakeAvailable()) {
        return Status::error(StatusCode::Unsupported,
                             "cynch bake: --backend gpu needs a build with CYNCH_ENABLE_VULKAN=ON");
    }
#if CYNCH_HAS_VULKAN && CYNCH_HAS_VK_HEADLESS
    std::unique_ptr<detail::GpuBakeContext> gpu;
    if (backend != Backend::Cpu) {
        auto g = detail::GpuBakeContext::create(cfg.verbose, cfg.pipelineCachePath);
        if (g.ok()) {
            gpu = std::move(g).value();
            backend = Backend::Gpu;
        } else if (backend == Backend::Gpu) {
            return g.status();
        } else {
            if (cfg.verbose) {
                std::printf("[cynch-bake] no usable Vulkan device (%s): CPU backend\n", g.status().message.c_str());
            }
            backend = Backend::Cpu;
        }
    }
#else
    backend = Backend::Cpu;
#endif

    BakeResult res;
    auto assetsR = cfg.kind == ModelKind::Cloth ? makeClothAssets(cfg.cloth, cfg.xpbd) : makeHairAssets(cfg.hair, cfg.xpbd);
    if (!assetsR.ok()) {
        return assetsR.status();
    }
    res.assets = std::move(assetsR).value();
    if (Status s = settleRest(res.assets, cfg.xpbd, cfg.settleSeconds); !s.ok()) {
        return s;
    }
    if (cfg.verbose) {
        std::printf("[cynch-bake] %s / %s / %s: %u points, %u constraints in %u colours\n", modelKindName(cfg.kind),
                    presetName(cfg.preset), backendName(backend), res.assets.pointCount(),
                    static_cast<uint32_t>(res.assets.topology.constraints.size()), res.assets.topology.colorCount());
    }

    // 1. XPBD sequences
    auto t = std::chrono::steady_clock::now();
    std::vector<SequenceData> train;
    const std::vector<MotionDesc> trainMotions = trainingMotions(cfg);
    const std::vector<MotionDesc> valMotions = validationMotions(cfg);
#if CYNCH_HAS_VULKAN && CYNCH_HAS_VK_HEADLESS
    if (gpu) {
        auto tr = gpu->simulate(res.assets, cfg.xpbd, trainMotions);
        if (!tr.ok()) return tr.status();
        train = std::move(tr).value();
        auto vr = gpu->simulate(res.assets, cfg.xpbd, valMotions);
        if (!vr.ok()) return vr.status();
        res.validation = std::move(vr).value();
        res.report.simulationBackend = "gpu";
    }
#endif
    if (train.empty()) {
        for (const MotionDesc& m : trainMotions) {
            auto s = simulateSequenceCpu(res.assets, cfg.xpbd, m);
            if (!s.ok()) return s.status();
            train.push_back(std::move(s).value());
        }
        for (const MotionDesc& m : valMotions) {
            auto s = simulateSequenceCpu(res.assets, cfg.xpbd, m);
            if (!s.ok()) return s.status();
            res.validation.push_back(std::move(s).value());
        }
    }
    res.report.simulationSeconds = secondsSince(t);
    if (cfg.verbose) {
        std::printf("[cynch-bake] XPBD (%s): %zu + %zu sequences x %u frames in %.2f s\n", res.report.simulationBackend,
                    train.size(), res.validation.size(), cfg.frameCount, res.report.simulationSeconds);
    }

    // 2. Reduced space
    t = std::chrono::steady_clock::now();
    auto modelR = buildReducedModel(res.assets, train, cfg.model);
    if (!modelR.ok()) {
        return modelR.status();
    }
    res.model = std::move(modelR).value();
    res.report.pcaSeconds = secondsSince(t);
    res.report.explainedVariance = res.model.meta.explainedVariance;
    if (cfg.verbose) {
        std::printf("[cynch-bake] Randomized SVD: K = %u, explained variance %.4f, %.2f s\n", res.model.meta.pcaRank,
                    res.model.meta.explainedVariance, res.report.pcaSeconds);
    }
    if (cfg.kind == ModelKind::Hair) {
        res.model.meta.renderStrandCount = cfg.renderStrands;
        res.model.meta.curlRadius = cfg.curlRadius;
        res.model.meta.curlFrequency = cfg.curlFrequency;
        res.model.meta.clumpStrength = cfg.clumpStrength;
    }
    res.model.meta.collisionMargin = cfg.xpbd.collisionMargin;

    // 3. Training
    t = std::chrono::steady_clock::now();
    const ReducedDataset data = buildDataset(res.model, train);
    TrainSpec ts = cfg.train;
    ts.verbose = cfg.verbose;
#if CYNCH_HAS_VULKAN && CYNCH_HAS_VK_HEADLESS
    if (gpu) {
        auto tr = gpu->train(res.model, data, ts);
        if (!tr.ok()) return tr.status();
        res.report.train = tr.value();
        res.report.trainingBackend = "gpu";
    }
#endif
    if (res.report.trainingBackend[0] == 'c') {
        auto tr = trainCpu(res.model, data, ts);
        if (!tr.ok()) return tr.status();
        res.report.train = tr.value();
    }
    res.report.trainingSeconds = secondsSince(t);
    if (cfg.verbose) {
        std::printf("[cynch-bake] training (%s): %u steps, loss %.5f -> %.5f, %.2f s\n", res.report.trainingBackend,
                    res.report.train.steps, res.report.train.firstLoss, res.report.train.finalLoss,
                    res.report.trainingSeconds);
    }

    // 4. Evaluation on unseen sequences (CPU reference session)
    t = std::chrono::steady_clock::now();
    auto shared = std::make_shared<NchModel>(std::move(res.model));
    auto ev = evaluateModel(shared, res.assets, res.validation);
    if (!ev.ok()) {
        return ev.status();
    }
    res.report.eval = ev.value();
    res.report.evaluationSeconds = secondsSince(t);
    shared->meta.validationErrorCm = res.report.eval.meanErrorCm;
    res.model = std::move(*shared);
    if (cfg.verbose) {
        std::printf("[cynch-bake] validation (unseen): CyNCH %.2f cm (max %.1f), PCA floor %.2f cm, rigid rest %.2f cm\n",
                    res.report.eval.meanErrorCm, res.report.eval.maxErrorCm, res.report.eval.pcaFloorCm,
                    res.report.eval.restBaselineCm);
    }
    return res;
}

} // namespace cynch::bake

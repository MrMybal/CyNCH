// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT

#include "cynch/bake/trainer.hpp"

#include <cynnl/core/network.hpp>
#include <cynnl/core/thread_pool.hpp>
#include <cynnl/core/types.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>

namespace cynch::bake {

namespace {

float gaussian(cynnl::Rng& rng) noexcept {
    const float u1 = std::max(rng.nextUniform01(), 1e-7f);
    const float u2 = rng.nextUniform01();
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(2.0f * kPi * u2);
}

} // namespace

void projectSequence(const NchModel& model, const BakeAssets& assets, SequenceData& seq) {
    const uint32_t K = model.meta.pcaRank, P = model.meta.pointCount, F = seq.frameCount();
    seq.coeffNorm.assign(static_cast<size_t>(F) * K, 0.0f);
    // Widen the FP32 basis once from the FP16 storage? No: project with the FP16 basis exactly as the
    // runtime reconstructs, so the coefficients are optimal for the stored basis.
    std::vector<float> basis(static_cast<size_t>(P) * K * 3u);
    for (size_t p = 0; p < P; ++p) {
        for (size_t k = 0; k < K; ++k) {
            for (size_t c = 0; c < 3u; ++c) {
                basis[(p * 3u + c) * K + k] = cynnl::halfBitsToFloat(model.basisHalf[(p * K + k) * 4u + c]);
            }
        }
    }
    cynnl::parallelFor(F, [&](uint32_t b, uint32_t e, uint32_t) {
        std::vector<double> acc(K);
        for (uint32_t f = b; f < e; ++f) {
            std::fill(acc.begin(), acc.end(), 0.0);
            for (uint32_t p = 0; p < P; ++p) {
                const Vec3 x = seq.localPoint(assets, f, p);
                for (uint32_t c = 0; c < 3u; ++c) {
                    const double d = static_cast<double>(x[static_cast<int>(c)] - model.mean[3u * p + c]);
                    const float* bp = &basis[(static_cast<size_t>(p) * 3u + c) * K];
                    for (uint32_t k = 0; k < K; ++k) {
                        acc[k] += d * bp[k];
                    }
                }
            }
            for (uint32_t k = 0; k < K; ++k) {
                seq.coeffNorm[static_cast<size_t>(f) * K + k] = static_cast<float>(acc[k]) / model.coeffStd[k];
            }
        }
    }, 4u);
}

Result<NchModel> buildReducedModel(const BakeAssets& assets, std::span<SequenceData> train, const ModelSpec& spec) {
    if (train.empty()) {
        return Status::error(StatusCode::InvalidArgument, "buildReducedModel: no training sequence");
    }
    const uint32_t P = assets.pointCount();
    const FeatureLayout lay = assets.layout(spec.stateDim);
    if (spec.stateDim == 0 || spec.stateDim > spec.pcaRank) {
        return Status::error(StatusCode::InvalidArgument, "buildReducedModel: need 0 < stateDim <= pcaRank");
    }
    if (lay.inputDim() > cynnl::kMaxEncodingInputDim) {
        return Status::error(StatusCode::InvalidArgument, "buildReducedModel: network input dimension exceeds CyNNL's limit (64)");
    }

    SequencePcaSource src(assets, train);
    PcaOptions po = spec.pca;
    po.rank = spec.pcaRank;
    auto pcaR = randomizedPca(src, po);
    if (!pcaR.ok()) {
        return pcaR.status();
    }
    PcaResult pca = std::move(pcaR).value();
    const uint32_t K = pca.rank;
    if (K < spec.stateDim) {
        return Status::error(StatusCode::InvalidArgument, "buildReducedModel: not enough data for the PCA rank");
    }

    NchModel m;
    NchModelMeta& meta = m.meta;
    meta.kind = assets.kind;
    meta.pointCount = P;
    if (assets.kind == ModelKind::Hair) {
        meta.guideCount = assets.hair.guideCount();
        meta.pointsPerGuide = assets.hair.desc.pointsPerGuide;
    }
    meta.pcaRank = K;
    meta.stateDim = spec.stateDim;
    meta.driverBoneCount = static_cast<uint32_t>(assets.drivers.size());
    meta.featureDim = lay.featureDim();
    meta.inputDim = lay.inputDim();
    meta.clampBound = spec.clampBound;
    meta.dt = train[0].motion.desc.dt;
    meta.explainedVariance = static_cast<float>(pca.explainedRatio());
    uint32_t frames = 0;
    for (const SequenceData& s : train) frames += s.frameCount();
    meta.trainFrames = frames;

    // Pinned points: exact rest position, no deformation.
    m.pinned = assets.topology.pinned;
    for (uint32_t i : m.pinned) {
        for (uint32_t c = 0; c < 3u; ++c) {
            pca.mean[3u * i + c] = assets.topology.restLocal[i][static_cast<int>(c)];
            for (uint32_t k = 0; k < K; ++k) {
                pca.basis[(3u * static_cast<size_t>(i) + c) * K + k] = 0.0f;
            }
        }
    }
    m.mean.assign(pca.mean.begin(), pca.mean.end());
    m.basisHalf.assign(static_cast<size_t>(P) * K * 4u, 0u);
    for (size_t p = 0; p < P; ++p) {
        for (size_t k = 0; k < K; ++k) {
            for (size_t c = 0; c < 3u; ++c) {
                m.basisHalf[(p * K + k) * 4u + c] = cynnl::floatToHalfBits(pca.basis[(p * 3u + c) * K + k]);
            }
        }
    }
    m.coeffStd.resize(K);
    for (uint32_t k = 0; k < K; ++k) {
        m.coeffStd[k] = std::max(pca.stddev[k], 1e-6f);
    }
    if (assets.kind == ModelKind::Cloth) {
        m.triangles = assets.cloth.triangles;
    } else {
        m.triangles = assets.hair.scalpTriangles;
    }
    m.rigColliders = assets.colliders;

    // Feature statistics over every training frame.
    const uint32_t F = meta.featureDim;
    std::vector<double> sum(F, 0.0), sq(F, 0.0);
    for (const SequenceData& s : train) {
        for (uint32_t f = 0; f < s.frameCount(); ++f) {
            for (uint32_t i = 0; i < F; ++i) {
                const double v = s.rawFeatures[static_cast<size_t>(f) * F + i];
                sum[i] += v;
                sq[i] += v * v;
            }
        }
    }
    m.featureMean.resize(F);
    m.featureStd.resize(F);
    for (uint32_t i = 0; i < F; ++i) {
        const double mu = sum[i] / frames;
        const double var = std::max(0.0, sq[i] / frames - mu * mu);
        m.featureMean[i] = static_cast<float>(mu);
        m.featureStd[i] = std::max(static_cast<float>(std::sqrt(var)), kStdFloor);
    }

    // Network.
    cynnl::NetworkConfig cfg;
    cfg.encoding = cynnl::EncodingConfig::makeIdentity(meta.inputDim);
    cfg.mlp.hiddenWidth = spec.hiddenWidth;
    cfg.mlp.hiddenLayers = spec.hiddenLayers;
    cfg.mlp.outputDim = K;
    cfg.mlp.hiddenActivation = spec.hiddenActivation;
    cfg.mlp.outputActivation = cynnl::Activation::None;
    cfg.mlp.outputLayerInitScale = 0.5f;
    cfg.loss = cynnl::LossType::External;
    cfg.optimizer.type = cynnl::OptimizerType::Adam;
    cfg.optimizer.learningRate = spec.learningRate;
    cfg.optimizer.weightDecay = 1e-6f;
    cfg.optimizer.epsilon = 1e-8f;
    cfg.optimizer.beta2 = 0.999f;
    cfg.ema.enabled = true;
    cfg.ema.decay = spec.emaDecay;
    cfg.seed = spec.seed;
    auto net = cynnl::CpuNetwork::create(cfg);
    if (!net.ok()) {
        return net.status();
    }
    m.network = std::move(net).value();

    for (SequenceData& s : train) {
        projectSequence(m, assets, s);
    }
    // Rest state: coefficients of the settled pose.
    {
        SequenceData rest;
        rest.pointCount = P;
        rest.motion.poses.resize(1);
        rest.displacement.assign(static_cast<size_t>(P) * 3u, 0u);
        projectSequence(m, assets, rest);
        m.restState.assign(rest.coeffNorm.begin(), rest.coeffNorm.begin() + spec.stateDim);
        for (float& z : m.restState) {
            z = std::clamp(z, -0.95f * spec.clampBound, 0.95f * spec.clampBound);
        }
    }
    if (Status s = m.validate(); !s.ok()) {
        return s;
    }
    return m;
}

ReducedDataset buildDataset(const NchModel& model, std::span<const SequenceData> seqs) {
    ReducedDataset d;
    d.featureDim = model.meta.featureDim;
    d.K = model.meta.pcaRank;
    d.Z = model.meta.stateDim;
    d.inputDim = model.meta.inputDim;
    d.clampBound = model.meta.clampBound;
    d.restState = model.restState;
    uint32_t g = 0;
    for (const SequenceData& s : seqs) {
        d.seqStart.push_back(g);
        d.seqLength.push_back(s.frameCount());
        g += s.frameCount();
    }
    d.normFeatures.resize(static_cast<size_t>(g) * d.featureDim);
    d.coeffNorm.resize(static_cast<size_t>(g) * d.K);
    d.targets.resize(d.coeffNorm.size());
    for (size_t si = 0; si < seqs.size(); ++si) {
        const SequenceData& s = seqs[si];
        for (uint32_t f = 0; f < s.frameCount(); ++f) {
            const size_t gf = d.seqStart[si] + f;
            normalizeFeatures(std::span<const float>(&s.rawFeatures[static_cast<size_t>(f) * d.featureDim], d.featureDim),
                              model.featureMean, model.featureStd,
                              std::span<float>(&d.normFeatures[gf * d.featureDim], d.featureDim));
            for (uint32_t k = 0; k < d.K; ++k) {
                const float c = s.coeffNorm[static_cast<size_t>(f) * d.K + k];
                d.coeffNorm[gf * d.K + k] = c;
                d.targets[gf * d.K + k] = softClampInverse(c, d.clampBound);
            }
        }
    }
    double total = 0.0;
    for (float s : model.coeffStd) total += static_cast<double>(s) * s;
    d.componentWeights.resize(d.K);
    for (uint32_t k = 0; k < d.K; ++k) {
        const double share = total > 0.0 ? static_cast<double>(model.coeffStd[k]) * model.coeffStd[k] / total : 1.0 / d.K;
        d.componentWeights[k] = static_cast<float>(0.25 + 0.75 * share * d.K);
    }
    return d;
}

std::vector<uint32_t> rolloutWindows(const ReducedDataset& d, uint32_t R) {
    std::vector<uint32_t> w;
    for (size_t s = 0; s < d.seqStart.size(); ++s) {
        for (uint32_t f = 0; f + R <= d.seqLength[s]; ++f) {
            w.push_back(d.seqStart[s] + f);
        }
    }
    return w;
}

void assembleInput(const ReducedDataset& d, uint32_t g, std::span<const float> z1, std::span<const float> z2,
                   std::span<float> out) noexcept {
    std::copy_n(&d.normFeatures[static_cast<size_t>(g) * d.featureDim], d.featureDim, out.begin());
    std::copy_n(z1.begin(), d.Z, out.begin() + d.featureDim);
    std::copy_n(z2.begin(), d.Z, out.begin() + d.featureDim + d.Z);
}

Result<TrainReport> trainCpu(NchModel& model, const ReducedDataset& d, const TrainSpec& spec) {
    const auto t0 = std::chrono::steady_clock::now();
    TrainReport rep;
    const uint32_t R = std::max<uint32_t>(spec.rolloutSteps, 1u);
    const std::vector<uint32_t> windows = rolloutWindows(d, R);
    if (windows.empty()) {
        return Status::error(StatusCode::InvalidArgument, "trainCpu: sequences shorter than the rollout");
    }
    // Map a global frame to the first frame of its sequence (for z history at the window start).
    std::vector<uint32_t> seqFirst(d.frameCount());
    for (size_t s = 0; s < d.seqStart.size(); ++s) {
        for (uint32_t f = 0; f < d.seqLength[s]; ++f) {
            seqFirst[d.seqStart[s] + f] = d.seqStart[s];
        }
    }
    cynnl::CpuNetwork& net = model.network;
    const uint32_t B = spec.batchSize, K = d.K, Z = d.Z, I = d.inputDim;
    std::vector<float> in(static_cast<size_t>(B) * I), out(static_cast<size_t>(B) * K), grad(out.size());
    std::vector<float> z1(static_cast<size_t>(B) * Z), z2(z1.size());
    std::vector<uint32_t> start(B);
    cynnl::Rng rng(spec.seed);
    const float gradScale = 1.0f / static_cast<float>(static_cast<size_t>(B) * K);
    const uint32_t curriculum = std::max<uint32_t>(1u, static_cast<uint32_t>(spec.curriculumFraction * static_cast<float>(spec.steps)));
    const uint32_t tail = std::max<uint32_t>(1u, spec.steps / 20u);
    double tailSum = 0.0;
    uint32_t tailCount = 0;

    auto gtState = [&](uint32_t g, int back, uint32_t first, float* dst) {
        const int64_t f = static_cast<int64_t>(g) - back;
        if (f < static_cast<int64_t>(first)) {
            std::copy_n(d.restState.begin(), Z, dst);
        } else {
            std::copy_n(&d.coeffNorm[static_cast<size_t>(f) * K], Z, dst);
        }
    };

    for (uint32_t step = 0; step < spec.steps; ++step) {
        const uint32_t Rcur = 1u + static_cast<uint32_t>(static_cast<uint64_t>(R - 1u) * std::min(step, curriculum) / curriculum);
        for (uint32_t b = 0; b < B; ++b) {
            start[b] = windows[rng.nextU32() % windows.size()];
            gtState(start[b], 1, seqFirst[start[b]], &z1[static_cast<size_t>(b) * Z]);
            gtState(start[b], 2, seqFirst[start[b]], &z2[static_cast<size_t>(b) * Z]);
            for (uint32_t k = 0; k < Z; ++k) {
                z1[static_cast<size_t>(b) * Z + k] += spec.stateNoise * gaussian(rng);
                z2[static_cast<size_t>(b) * Z + k] += spec.stateNoise * gaussian(rng);
            }
        }
        double stepLoss = 0.0;
        for (uint32_t r = 0; r < Rcur; ++r) {
            for (uint32_t b = 0; b < B; ++b) {
                assembleInput(d, start[b] + r, std::span<const float>(&z1[static_cast<size_t>(b) * Z], Z),
                              std::span<const float>(&z2[static_cast<size_t>(b) * Z], Z),
                              std::span<float>(&in[static_cast<size_t>(b) * I], I));
            }
            if (Status s = net.tryInfer(in, out, B, false); !s.ok()) {
                return s;
            }
            double loss = 0.0;
            for (uint32_t b = 0; b < B; ++b) {
                const float* tg = &d.targets[static_cast<size_t>(start[b] + r) * K];
                for (uint32_t k = 0; k < K; ++k) {
                    const size_t i = static_cast<size_t>(b) * K + k;
                    const float diff = out[i] - tg[k];
                    grad[i] = 2.0f * d.componentWeights[k] * diff;
                    loss += static_cast<double>(d.componentWeights[k]) * diff * diff;
                }
            }
            loss /= static_cast<double>(B) * K;
            auto res = net.trainStepFromOutputGrad(in, grad, B, 0u, gradScale, static_cast<float>(loss));
            ++rep.updates;
            if (!res.ok()) {
                if (res.status().code == StatusCode::OutOfRange) {
                    ++rep.skippedUpdates; // non-finite gradient: update skipped by CyNNL
                } else {
                    return res.status();
                }
            }
            stepLoss += loss;
            // Feed the model its own (bounded, detached) prediction.
            for (uint32_t b = 0; b < B; ++b) {
                float* a = &z1[static_cast<size_t>(b) * Z];
                float* c = &z2[static_cast<size_t>(b) * Z];
                std::copy_n(a, Z, c);
                for (uint32_t k = 0; k < Z; ++k) {
                    a[k] = softClamp(out[static_cast<size_t>(b) * K + k], d.clampBound);
                }
            }
        }
        stepLoss /= Rcur;
        if (step == 0) {
            rep.firstLoss = static_cast<float>(stepLoss);
        }
        if (step + tail >= spec.steps) {
            tailSum += stepLoss;
            ++tailCount;
        }
        if (spec.verbose && spec.logEvery > 0 && (step % spec.logEvery == 0 || step + 1u == spec.steps)) {
            std::printf("  [train cpu] step %5u / %u  rollout %u  loss %.5f\n", step, spec.steps, Rcur, stepLoss);
            std::fflush(stdout);
        }
    }
    rep.steps = spec.steps;
    rep.finalLoss = static_cast<float>(tailCount ? tailSum / tailCount : 0.0);
    rep.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return rep;
}

} // namespace cynch::bake

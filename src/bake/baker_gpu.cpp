// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT

#include "baker_gpu.hpp"

#include "cynch/vk/gpu_types.hpp"
#include "cynch/vk/shader_source.hpp"
#include "cynch/vk/vk_xpbd.hpp"

#include <cynnl/core/thread_pool.hpp>
#include <cynnl/core/types.hpp>
#include <cynnl/vk/buffer.hpp>
#include <cynnl/vk/compute_kernel.hpp>
#include <cynnl/vk/headless_host.hpp>
#include <cynnl/vk/network.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <utility>

namespace cynch::bake::detail {

namespace {

using cynnl::vk::BufferSlice;
using cynnl::vk::GpuBuffer;

constexpr uint32_t kMaxSimInstances = 64u;  // sequences simulated together
constexpr uint32_t kFramesPerSubmit = 8u;   // frames recorded per command buffer
constexpr uint32_t kStepsPerSubmit = 25u;   // training steps recorded per command buffer

struct TrainPC {
    uint32_t batchSize, featureDim, stateDim, pcaRank, inputDim, rolloutIndex, startBase, lossIndex;
    float clampBound, stateNoise;
    uint32_t seed, step;
};
static_assert(sizeof(TrainPC) == 48);

Result<GpuBuffer> hostBuffer(const cynnl::vk::VkContext& ctx, uint64_t bytes, VkBufferUsageFlags usage) {
    return GpuBuffer::create(ctx, std::max<uint64_t>(bytes, 16u), usage,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
}

} // namespace

struct GpuBakeContext::Impl {
    std::unique_ptr<cynnl::vk::HeadlessHost> host;
    bool verbose = false;
    // Optional persistent pipeline cache (CYNCH_PIPELINE_CACHE=<file>): the CyNNL training
    // pipelines take tens of seconds to compile on some drivers.
    VkPipelineCache cache = VK_NULL_HANDLE;
    std::string cachePath;

    void saveCache() const {
        if (cache == VK_NULL_HANDLE || cachePath.empty()) {
            return;
        }
        const cynnl::vk::VkContext& ctx = host->ctx();
        size_t size = 0;
        if (ctx.table().vkGetPipelineCacheData(ctx.device(), cache, &size, nullptr) != VK_SUCCESS || size == 0) {
            return;
        }
        std::vector<char> data(size);
        if (ctx.table().vkGetPipelineCacheData(ctx.device(), cache, &size, data.data()) != VK_SUCCESS) {
            return;
        }
        if (std::FILE* f = std::fopen(cachePath.c_str(), "wb")) {
            std::fwrite(data.data(), 1, size, f);
            std::fclose(f);
        }
    }
    ~Impl() {
        if (cache != VK_NULL_HANDLE && host) {
            saveCache();
            host->ctx().table().vkDestroyPipelineCache(host->ctx().device(), cache, nullptr);
        }
    }
};

GpuBakeContext::GpuBakeContext() : impl_(std::make_unique<Impl>()) {}
GpuBakeContext::~GpuBakeContext() = default;

Result<std::unique_ptr<GpuBakeContext>> GpuBakeContext::create(bool verbose, const std::string& pipelineCachePath) {
    cynnl::vk::HeadlessHostOptions opt{};
    opt.readEnvironment = true;
    auto host = cynnl::vk::HeadlessHost::create(opt);
    if (!host.ok()) {
        return host.status();
    }
    std::unique_ptr<GpuBakeContext> g(new GpuBakeContext());
    g->impl_->host = std::move(host).value();
    g->impl_->verbose = verbose;
    std::string path = pipelineCachePath;
    if (path.empty()) {
        if (const char* env = std::getenv("CYNCH_PIPELINE_CACHE"); env != nullptr) {
            path = env;
        }
    }
    if (!path.empty()) {
        std::vector<char> data;
        if (std::FILE* f = std::fopen(path.c_str(), "rb")) {
            char buf[1 << 16];
            size_t got = 0;
            while ((got = std::fread(buf, 1, sizeof(buf), f)) > 0) {
                data.insert(data.end(), buf, buf + got);
            }
            std::fclose(f);
        }
        const cynnl::vk::VkContext& ctx = g->impl_->host->ctx();
        VkPipelineCacheCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
        ci.initialDataSize = data.size();
        ci.pInitialData = data.empty() ? nullptr : data.data();
        if (ctx.table().vkCreatePipelineCache(ctx.device(), &ci, nullptr, &g->impl_->cache) != VK_SUCCESS) {
            ci.initialDataSize = 0; // stale or foreign data: start empty
            ci.pInitialData = nullptr;
            (void)ctx.table().vkCreatePipelineCache(ctx.device(), &ci, nullptr, &g->impl_->cache);
        }
        g->impl_->cachePath = path;
    }
    if (verbose) {
        std::printf("[cynch-bake] Vulkan device: %s\n", g->deviceName());
    }
    return g;
}

const char* GpuBakeContext::deviceName() const noexcept {
    return impl_->host->ctx().capabilities().deviceName.c_str();
}

// ---------------------------------------------------------------------------------------------
// Batched XPBD simulation: one VkXpbdSolver instance per sequence, kFramesPerSubmit frames per
// command buffer, positions copied to a host-visible history after every frame.
// ---------------------------------------------------------------------------------------------
Result<std::vector<SequenceData>> GpuBakeContext::simulate(const BakeAssets& assets, const XpbdParams& params,
                                                           const std::vector<MotionDesc>& motions) {
    const cynnl::vk::HeadlessHost& H = *impl_->host;
    const cynnl::vk::VkContext& ctx = H.ctx();
    const uint32_t n = assets.pointCount();
    const uint32_t b0 = static_cast<uint32_t>(assets.drivers[0]);

    std::vector<SequenceData> out(motions.size());
    // Generated motions and features (CPU, exactly as simulateSequenceCpu).
    for (size_t i = 0; i < motions.size(); ++i) {
        SequenceData& seq = out[i];
        seq.motion = generateMotion(motions[i]);
        seq.pointCount = n;
        seq.displacement.assign(static_cast<size_t>(seq.frameCount()) * n * 3u, 0u);
        computeSequenceFeatures(assets, seq);
    }
    // Batches of sequences sharing the frame time step.
    std::map<float, std::vector<uint32_t>> byDt;
    for (uint32_t i = 0; i < motions.size(); ++i) {
        byDt[motions[i].dt].push_back(i);
    }
    const uint32_t maxBatch = std::min<uint32_t>(kMaxSimInstances, static_cast<uint32_t>(std::max<size_t>(motions.size(), 1u)));
    cynch::vk::VkXpbdDesc xd{};
    xd.maxInstances = maxBatch;
    xd.driveSlots = kFramesPerSubmit;
    auto solverR = cynch::vk::VkXpbdSolver::create(ctx, H.queue(), H.commandPool(), assets.topology, params, xd);
    if (!solverR.ok()) {
        return solverR.status();
    }
    cynch::vk::VkXpbdSolver& solver = solverR.value();
    const uint64_t frameBytes = uint64_t(maxBatch) * n * 3u * sizeof(float);
    auto historyR = hostBuffer(ctx, frameBytes * kFramesPerSubmit, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    if (!historyR.ok()) {
        return historyR.status();
    }
    GpuBuffer history = std::move(historyR).value();
    std::vector<Vec3> frameHost(static_cast<size_t>(maxBatch) * n * kFramesPerSubmit);

    for (const auto& [dt, all] : byDt) {
        for (size_t first = 0; first < all.size(); first += maxBatch) {
            const uint32_t count = static_cast<uint32_t>(std::min<size_t>(maxBatch, all.size() - first));
            std::vector<SequenceData*> seqs(count);
            uint32_t frames = 0;
            std::vector<Vec3> init(static_cast<size_t>(count) * n);
            for (uint32_t j = 0; j < count; ++j) {
                seqs[j] = &out[all[first + j]];
                frames = std::max(frames, seqs[j]->frameCount());
                const Transform t0 = seqs[j]->motion.poses[0].bones[b0];
                for (uint32_t p = 0; p < n; ++p) {
                    init[static_cast<size_t>(j) * n + p] = t0.apply(assets.settledLocal[p]);
                }
                storeFrame(assets, *seqs[j], 0, std::span<const Vec3>(&init[static_cast<size_t>(j) * n], n));
            }
            if (Status s = solver.setState(H.queue(), H.commandPool(), init); !s.ok()) {
                return s;
            }
            for (uint32_t f0 = 1; f0 < frames; f0 += kFramesPerSubmit) {
                const uint32_t chunk = std::min(kFramesPerSubmit, frames - f0);
                for (uint32_t c = 0; c < chunk; ++c) {
                    const uint32_t f = f0 + c;
                    for (uint32_t j = 0; j < count; ++j) {
                        const MotionSequence& m = seqs[j]->motion;
                        const uint32_t last = m.frameCount() - 1u;
                        const uint32_t fc = std::min(f, last), fp = std::min(f - 1u, last);
                        const std::vector<Capsule> prevC = sequenceColliders(assets, m, fp);
                        const std::vector<Capsule> curC = sequenceColliders(assets, m, fc);
                        if (Status s = solver.setFrameDrive(c, j, m.poses[fp].bones[b0], m.poses[fc].bones[b0], prevC, curC,
                                                            m.forces[fc], static_cast<float>(f) * dt, dt);
                            !s.ok()) {
                            return s;
                        }
                    }
                }
                Status rec = Status::success();
                Status sub = cynnl::vk::submitOneShot(ctx, H.queue(), H.commandPool(), [&](VkCommandBuffer cmd) {
                    for (uint32_t c = 0; c < chunk && rec.ok(); ++c) {
                        rec = solver.recordFrame(cmd, c, count);
                        if (!rec.ok()) {
                            break;
                        }
                        ctx.barrierComputeToTransfer(cmd);
                        const VkBufferCopy copy{solver.positionsBuffer().offset, frameBytes * c,
                                                uint64_t(count) * n * 3u * sizeof(float)};
                        ctx.table().vkCmdCopyBuffer(cmd, solver.positionsBuffer().buffer, history.handle(), 1u, &copy);
                        ctx.barrierTransferToCompute(cmd);
                    }
                    ctx.barrierToHost(cmd);
                });
                if (!rec.ok()) {
                    return rec;
                }
                if (!sub.ok()) {
                    return sub;
                }
                if (Status s = history.downloadHost(frameHost.data(), frameBytes * chunk); !s.ok()) {
                    return s;
                }
                cynnl::parallelFor(count, [&](uint32_t begin, uint32_t end, uint32_t) {
                    for (uint32_t j = begin; j < end; ++j) {
                        for (uint32_t c = 0; c < chunk; ++c) {
                            const uint32_t f = f0 + c;
                            if (f >= seqs[j]->frameCount()) {
                                break;
                            }
                            const Vec3* src = &frameHost[(static_cast<size_t>(c) * maxBatch + j) * n];
                            storeFrame(assets, *seqs[j], f, std::span<const Vec3>(src, n));
                        }
                    }
                }, 1u);
            }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------------------------
// GPU rollout trainer: same sampling, curriculum, loss and pushforward feedback as trainCpu.
// ---------------------------------------------------------------------------------------------
Result<TrainReport> GpuBakeContext::train(NchModel& model, const ReducedDataset& d, const TrainSpec& spec) {
    const auto t0 = std::chrono::steady_clock::now();
    const cynnl::vk::HeadlessHost& H = *impl_->host;
    const cynnl::vk::VkContext& ctx = H.ctx();
    VkQueue queue = H.queue();
    VkCommandPool pool = H.commandPool();
    TrainReport rep;
    rep.backend = "gpu";

    const bool profile = std::getenv("CYNCH_PROFILE_TRAIN") != nullptr;
    auto mark = [&](const char* what) {
        if (profile) {
            std::printf("  [train gpu] %s at %.3f s\n", what,
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
    };
    const uint32_t R = std::max<uint32_t>(spec.rolloutSteps, 1u);
    const std::vector<uint32_t> windows = rolloutWindows(d, R);
    if (windows.empty()) {
        return Status::error(StatusCode::InvalidArgument, "trainGpu: sequences shorter than the rollout");
    }
    const uint32_t B = std::max<uint32_t>(spec.batchSize, 1u), K = d.K, Z = d.Z, I = d.inputDim, F = d.featureDim;
    const uint32_t steps = spec.steps;
    if (steps == 0u) {
        return rep;
    }
    std::vector<uint32_t> seqFirst(d.frameCount());
    for (size_t s = 0; s < d.seqStart.size(); ++s) {
        for (uint32_t f = 0; f < d.seqLength[s]; ++f) {
            seqFirst[d.seqStart[s] + f] = d.seqStart[s];
        }
    }
    // Window starts of every step (host RNG, like trainCpu).
    std::vector<uint32_t> starts(static_cast<size_t>(steps) * B);
    cynnl::Rng rng(spec.seed);
    for (uint32_t& s : starts) {
        s = windows[rng.nextU32() % windows.size()];
    }

    mark("windows ready");
    // Network
    cynnl::vk::VkNetworkCreateInfo nci{};
    nci.config = model.network.config();
    nci.maxBatchSize = B;
    nci.maxTrainBatchSize = B;
    nci.maxInferBatchSize = B;
    nci.enableTraining = true;
    nci.enableFusedInference = false;
    nci.inferBackend = cynnl::ExecutionBackend::GpuFp16;
    nci.trainBackend = cynnl::ExecutionBackend::GpuFp16;
    nci.deterministicReductions = true;
    nci.pipelineCache = impl_->cache;
    auto netR = cynnl::vk::VkNetwork::create(ctx, nci);
    if (!netR.ok()) {
        return netR.status();
    }
    cynnl::vk::VkNetwork& net = netR.value();
    impl_->saveCache();
    mark("network created");
    if (Status s = net.uploadFromCpu(queue, pool, model.network); !s.ok()) {
        return s;
    }

    mark("network ready");
    // Buffers
    using cynch::vk::createDeviceBuffer;
    auto dev = [&](GpuBuffer& dst, const void* data, uint64_t bytes) {
        auto b = createDeviceBuffer(ctx, queue, pool, data, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        if (!b.ok()) {
            return b.status();
        }
        dst = std::move(b).value();
        return Status::success();
    };
    GpuBuffer feats, coeff, targets, weights, rest, startBuf, firstBuf, state, trainIn, grad, sampleLoss, lossLog;
    if (Status s = dev(feats, d.normFeatures.data(), d.normFeatures.size() * sizeof(float)); !s.ok()) return s;
    if (Status s = dev(coeff, d.coeffNorm.data(), d.coeffNorm.size() * sizeof(float)); !s.ok()) return s;
    if (Status s = dev(targets, d.targets.data(), d.targets.size() * sizeof(float)); !s.ok()) return s;
    if (Status s = dev(weights, d.componentWeights.data(), d.componentWeights.size() * sizeof(float)); !s.ok()) return s;
    if (Status s = dev(rest, d.restState.data(), d.restState.size() * sizeof(float)); !s.ok()) return s;
    if (Status s = dev(startBuf, starts.data(), starts.size() * sizeof(uint32_t)); !s.ok()) return s;
    if (Status s = dev(firstBuf, seqFirst.data(), seqFirst.size() * sizeof(uint32_t)); !s.ok()) return s;
    if (Status s = dev(state, nullptr, uint64_t(B) * 2u * Z * sizeof(float)); !s.ok()) return s;
    if (Status s = dev(trainIn, nullptr, uint64_t(B) * I * sizeof(float)); !s.ok()) return s;
    if (Status s = dev(grad, nullptr, uint64_t(B) * K * sizeof(float)); !s.ok()) return s;
    if (Status s = dev(sampleLoss, nullptr, uint64_t(B) * sizeof(float)); !s.ok()) return s;
    const uint64_t logCount = uint64_t(steps) * R;
    if (Status s = dev(lossLog, nullptr, logCount * sizeof(float)); !s.ok()) return s;
    const BufferSlice outSlice = net.trainOutputsBuffer();
    const BufferSlice trainInSlice = trainIn.slice(0, uint64_t(B) * I * sizeof(float));
    const BufferSlice gradSlice = grad.slice(0, uint64_t(B) * K * sizeof(float));
    const std::array<BufferSlice, 13> bufs{{feats.slice(), coeff.slice(), targets.slice(), weights.slice(), rest.slice(),
                                             startBuf.slice(), firstBuf.slice(), state.slice(), trainIn.slice(), outSlice,
                                             grad.slice(), sampleLoss.slice(), lossLog.slice()}};

    // Kernels
    cynnl::vk::DescriptorArenaDesc ad{};
    ad.frameSlots = 2u;
    ad.maxBuffersPerSet = 16u;
    ad.maxImagesPerSet = 1u;
    ad.setsPerPool = 4096u;
    auto arenaR = cynnl::vk::DescriptorArena::create(ctx, ad);
    if (!arenaR.ok()) {
        return arenaR.status();
    }
    cynnl::vk::DescriptorArena arena = std::move(arenaR).value();
    cynnl::vk::ComputeKernel kInit, kPrepare, kLoss, kReduce;
    auto kernel = [&](std::string_view name, cynnl::vk::ComputeKernel& dst) {
        auto k = cynch::vk::makeKernel(ctx, nullptr, name, 13u, sizeof(TrainPC));
        if (!k.ok()) {
            return k.status();
        }
        dst = std::move(k).value();
        return Status::success();
    };
    if (Status s = kernel("cynch_train_init", kInit); !s.ok()) return s;
    if (Status s = kernel("cynch_train_prepare", kPrepare); !s.ok()) return s;
    if (Status s = kernel("cynch_train_loss", kLoss); !s.ok()) return s;
    if (Status s = kernel("cynch_train_reduce", kReduce); !s.ok()) return s;
    mark("kernels ready");

    TrainPC pc{};
    pc.batchSize = B;
    pc.featureDim = F;
    pc.stateDim = Z;
    pc.pcaRank = K;
    pc.inputDim = I;
    pc.clampBound = d.clampBound;
    pc.stateNoise = spec.stateNoise;
    pc.seed = static_cast<uint32_t>(spec.seed ^ (spec.seed >> 32u));
    const float gradScale = 1.0f / static_cast<float>(static_cast<size_t>(B) * K);
    const uint32_t curriculum =
        std::max<uint32_t>(1u, static_cast<uint32_t>(spec.curriculumFraction * static_cast<float>(steps)));
    std::vector<uint32_t> rollout(steps);
    for (uint32_t step = 0; step < steps; ++step) {
        rollout[step] = 1u + static_cast<uint32_t>(static_cast<uint64_t>(R - 1u) * std::min(step, curriculum) / curriculum);
    }

    std::vector<float> lossHost(logCount, 0.0f);
    auto stepLoss = [&](uint32_t step) {
        double s = 0.0;
        for (uint32_t r = 0; r < rollout[step]; ++r) {
            s += lossHost[static_cast<size_t>(step) * R + r];
        }
        return s / rollout[step];
    };

    uint32_t chunkIndex = 0;
    for (uint32_t s0 = 0; s0 < steps; s0 += kStepsPerSubmit, ++chunkIndex) {
        const uint32_t s1 = std::min(steps, s0 + kStepsPerSubmit);
        arena.beginFrame(chunkIndex % 2u);
        Status rec = Status::success();
        Status sub = cynnl::vk::submitOneShot(ctx, queue, pool, [&](VkCommandBuffer cmd) {
            auto pass = [&](cynnl::vk::ComputeKernel& k, uint32_t threads) -> Status {
                if (Status s = k.bind(cmd, bufs, &pc, sizeof(pc), &arena); !s.ok()) {
                    return s;
                }
                k.dispatch(cmd, cynch::vk::divUp(std::max(threads, 1u), 64u), 1u);
                ctx.barrierComputeToCompute(cmd);
                return Status::success();
            };
            for (uint32_t step = s0; step < s1 && rec.ok(); ++step) {
                pc.step = step;
                pc.startBase = step * B;
                if (rec = pass(kInit, B); !rec.ok()) break;
                for (uint32_t r = 0; r < rollout[step] && rec.ok(); ++r) {
                    pc.rolloutIndex = r;
                    pc.lossIndex = step * R + r;
                    if (rec = pass(kPrepare, B * I); !rec.ok()) break;
                    if (rec = net.recordTrainForward(cmd, trainInSlice, outSlice, B); !rec.ok()) break;
                    ctx.barrierAllComputeTransfer(cmd);
                    if (rec = pass(kLoss, B); !rec.ok()) break;
                    if (rec = pass(kReduce, 64u); !rec.ok()) break;
                    if (rec = net.recordTrainBackward(cmd, trainInSlice, gradSlice, B, 0u, gradScale); !rec.ok()) break;
                    ctx.barrierAllComputeTransfer(cmd);
                }
            }
            ctx.barrierToHost(cmd);
        });
        if (!rec.ok()) {
            return rec;
        }
        if (!sub.ok()) {
            return sub;
        }
        const bool logNow = spec.verbose && spec.logEvery > 0u &&
                            ((s0 / spec.logEvery) != ((s1 - 1u) / spec.logEvery) || s0 % spec.logEvery == 0u || s1 == steps);
        if (logNow || s1 == steps) {
            const uint64_t bytes = uint64_t(s1) * R * sizeof(float);
            if (Status s = cynch::vk::downloadBuffer(ctx, queue, pool, lossLog.slice(0, bytes), lossHost.data(), bytes);
                !s.ok()) {
                return s;
            }
            if (logNow) {
                std::printf("  [train gpu] step %5u / %u  rollout %u  loss %.5f\n", s1 - 1u, steps, rollout[s1 - 1u],
                            stepLoss(s1 - 1u));
                std::fflush(stdout);
            }
        }
    }

    rep.steps = steps;
    rep.firstLoss = static_cast<float>(stepLoss(0));
    const uint32_t tail = std::max<uint32_t>(1u, steps / 20u);
    double tailSum = 0.0;
    for (uint32_t step = steps - tail; step < steps; ++step) {
        tailSum += stepLoss(step);
    }
    rep.finalLoss = static_cast<float>(tailSum / tail);
    for (uint32_t step = 0; step < steps; ++step) {
        rep.updates += rollout[step];
    }
    mark("loop done");
    if (Status s = net.downloadToCpu(queue, pool, model.network); !s.ok()) {
        return s;
    }
    rep.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return rep;
}

} // namespace cynch::bake::detail

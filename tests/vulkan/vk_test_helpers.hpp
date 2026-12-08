// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT
//
// Shared fixtures of the Vulkan tests: one headless device per process (CyNNL HeadlessHost), GPU
// CI bakes cached per model kind, readback helpers and a sequence driver for CPU / GPU sessions.

#pragma once

#include "cynch/bake/baker.hpp"
#include "cynch/core/cpu_session.hpp"
#include "cynch/vk/gpu_types.hpp"
#include "cynch/vk/vk_session.hpp"

#include <cynnl/vk/headless_host.hpp>

#include <doctest/doctest.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace cynch::vk_test {

// Null when no Vulkan 1.3 device is usable: tests then report and return.
inline cynnl::vk::HeadlessHost* host() {
    static std::unique_ptr<cynnl::vk::HeadlessHost> h = [] {
        auto r = cynnl::vk::HeadlessHost::create({});
        if (!r.ok()) {
            std::printf("[cynch-tests-vulkan] no Vulkan device: %s\n", r.status().message.c_str());
            return std::unique_ptr<cynnl::vk::HeadlessHost>{};
        }
        std::printf("[cynch-tests-vulkan] device: %s\n", r.value()->ctx().capabilities().deviceName.c_str());
        return std::move(r).value();
    }();
    return h.get();
}

// Every test that used the device checks, on exit, that the validation layers (CYNNL_VK_VALIDATION=1,
// enabled by the CI Lavapipe job) reported no new error.
struct ValidationGuard {
    cynnl::vk::HeadlessHost* h;
    uint32_t before;
    explicit ValidationGuard(cynnl::vk::HeadlessHost* host_) : h(host_), before(host_->validationErrorCount()) {}
    ~ValidationGuard() {
        if (std::uncaught_exceptions() == 0) {
            CHECK_MESSAGE(h->validationErrorCount() == before, "Vulkan validation errors were reported");
        }
    }
};

inline bool gpuRequired() {
    const char* v = std::getenv("CYNCH_REQUIRE_GPU");
    return v != nullptr && v[0] == '1';
}

// No device: the test is skipped, or fails when CYNCH_REQUIRE_GPU=1 (CI jobs that provide one).
#define CYNCH_REQUIRE_GPU()                                                                        \
    cynnl::vk::HeadlessHost* gpuHost = ::cynch::vk_test::host();                                   \
    if (gpuHost == nullptr) {                                                                      \
        if (::cynch::vk_test::gpuRequired()) {                                                     \
            FAIL("no Vulkan device although CYNCH_REQUIRE_GPU=1");                                 \
        }                                                                                          \
        MESSAGE("skipped: no Vulkan device");                                                      \
        return;                                                                                    \
    }                                                                                              \
    ::cynch::vk_test::ValidationGuard cynchValidationGuard(gpuHost)

// lavapipe / SwiftShader: the accuracy bakes are shortened there (CPU-emulated device).
inline bool softwareDevice() {
    cynnl::vk::HeadlessHost* h = host();
    if (h == nullptr) {
        return false;
    }
    std::string name = h->ctx().capabilities().deviceName;
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return name.find("llvmpipe") != std::string::npos || name.find("lavapipe") != std::string::npos ||
           name.find("swiftshader") != std::string::npos;
}

// CI bake with the GPU backend (XPBD + training on the device), cached per kind.
inline const bake::BakeResult& gpuCiBake(ModelKind kind) {
    static std::map<ModelKind, std::unique_ptr<bake::BakeResult>> cache;
    auto it = cache.find(kind);
    if (it == cache.end()) {
        bake::BakeConfig cfg = bake::makeBakeConfig(kind, bake::Preset::Ci);
        cfg.backend = bake::Backend::Gpu;
#ifdef CYNCH_TEST_PIPELINE_CACHE
        cfg.pipelineCachePath = CYNCH_TEST_PIPELINE_CACHE;
#endif
        if (softwareDevice()) {
            cfg.trainSequences = 8;
            cfg.frameCount = 120;
            cfg.train.steps = 150;
        }
        if (kind == ModelKind::Hair) {
            cfg.renderStrands = 4096;
        }
        auto r = bake::bake(cfg);
        REQUIRE_MESSAGE(r.ok(), r.status().message);
        const auto& rep = r.value().report;
        std::printf("[gpu ci bake %s] sim %s %.1fs, train %s %.1fs, loss %.4f -> %.4f, error %.2f cm "
                    "(PCA floor %.2f, rigid rest %.2f)\n",
                    modelKindName(kind), rep.simulationBackend, rep.simulationSeconds, rep.trainingBackend,
                    rep.trainingSeconds, rep.train.firstLoss, rep.train.finalLoss, rep.eval.meanErrorCm,
                    rep.eval.pcaFloorCm, rep.eval.restBaselineCm);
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

inline std::vector<Vec3> readVec3(const cynnl::vk::HeadlessHost& h, const cynnl::vk::BufferSlice& s, size_t count) {
    std::vector<Vec3> out(count);
    const Status st = cynch::vk::downloadBuffer(h.ctx(), h.queue(), h.commandPool(), s, out.data(), count * sizeof(Vec3));
    REQUIRE_MESSAGE(st.ok(), st.message);
    return out;
}

inline std::vector<float> readFloats(const cynnl::vk::HeadlessHost& h, const cynnl::vk::BufferSlice& s, size_t count) {
    std::vector<float> out(count);
    const Status st = cynch::vk::downloadBuffer(h.ctx(), h.queue(), h.commandPool(), s, out.data(), count * sizeof(float));
    REQUIRE_MESSAGE(st.ok(), st.message);
    return out;
}

struct Diff {
    double mean = 0.0;
    double max = 0.0;
    bool finite = true;
};

inline Diff compare(std::span<const Vec3> a, std::span<const Vec3> b) {
    Diff d;
    REQUIRE(a.size() == b.size());
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i].x) || !std::isfinite(a[i].y) || !std::isfinite(a[i].z) || !std::isfinite(b[i].x) ||
            !std::isfinite(b[i].y) || !std::isfinite(b[i].z)) {
            d.finite = false;
            continue;
        }
        const double e = length(a[i] - b[i]);
        d.mean += e;
        d.max = std::max(d.max, e);
    }
    d.mean /= static_cast<double>(std::max<size_t>(a.size(), 1u));
    return d;
}

// Frame f of a validation sequence as a FrameInput (storage owned by the caller).
struct SequenceFrame {
    std::vector<BoneState> bones;
    std::vector<Capsule> colliders;
    FrameInput input;

    void set(const bake::BakeAssets& assets, const bake::SequenceData& seq, uint32_t f) {
        bones.resize(assets.drivers.size());
        driverBoneStates(seq.motion, assets.drivers, f, bones);
        colliders = bake::sequenceColliders(assets, seq.motion, f);
        input = FrameInput{bones, seq.motion.forces[f], colliders, seq.motion.desc.dt};
    }
};

// Runs `frames` frames of `seq` on instance `instance` of a GPU session (one submission per frame).
inline void stepGpu(const cynnl::vk::HeadlessHost& h, cynch::vk::VkNchSession& s, uint32_t instance,
                    const bake::BakeAssets& assets, const bake::SequenceData& seq, uint32_t f) {
    SequenceFrame fr;
    fr.set(assets, seq, f);
    const uint32_t slot = f % 2u;
    REQUIRE(s.setInput(slot, instance, fr.input).ok());
    Status rec = Status::success();
    const Status sub = h.submitAndWait([&](VkCommandBuffer cmd) { rec = s.recordStep(cmd, slot, instance + 1u); });
    REQUIRE_MESSAGE(rec.ok(), rec.message);
    REQUIRE_MESSAGE(sub.ok(), sub.message);
}

} // namespace cynch::vk_test

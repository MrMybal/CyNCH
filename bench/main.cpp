// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT
//
// cynch-bench: GPU frame cost of CyNCH against the XPBD reference, measured with Vulkan timestamps
// around the recorded work only (host feature computation reported separately).
//
//   Cloth: cape of ~10k / ~50k vertices x 1 / 16 characters
//          XPBD 16 iterations (1 sub-step)  |  XPBD bake configuration (8 sub-steps x 2 iterations)
//          CyNCH (recurrent MLP + reconstruction + collisions + normals)
//   Hair : 50k / 100k rendered strands x 16 points x 1 / 16 characters
//          XPBD 16 iterations on every strand  |  CyNCH (256 guides + strand interpolation)
//
// The timing models are short GPU bakes of the benchmark resolutions (real PCA bases and trained
// networks of the `balanced` preset sizes); the cost of a frame does not depend on the weights.
//
//   --dump-meshes <dir>  CI-quality GPU bakes, then xpbd_cape.obj, cynch_cape.obj,
//                        cynch_hair_guides.obj (+ xpbd_hair_guides.obj, cynch_hair_strands.obj)
//                        of one frame of an unseen validation sequence.

#include "cynch/bake/baker.hpp"
#include "cynch/core/obj.hpp"
#include "cynch/vk/vk_session.hpp"
#include "cynch/vk/vk_xpbd.hpp"

#include <cynnl/vk/headless_host.hpp>
#include <cynnl/vk/profiler.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

using namespace cynch;
using namespace cynch::bake;

namespace {

struct Options {
    uint32_t warmup = 20;
    uint32_t frames = 120;
    bool quick = false;
    bool timing = true;
    std::string dumpDir;
    std::string pipelineCache;
};

struct Timing {
    double gpuMs = -1.0;  // median GPU time of one frame
    double hostMs = 0.0;  // median host time of the per-frame inputs (all characters)
};

std::string fmt(double ms) {
    if (ms < 0.0) {
        return "n/a";
    }
    char b[32];
    std::snprintf(b, sizeof(b), ms < 1.0 ? "%.3f" : "%.2f", ms);
    return b;
}

double median(std::vector<double> v) {
    if (v.empty()) {
        return -1.0;
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2u];
}

// Runs warmup + frames frames: set(f) on the host, rec(cmd, f) between two timestamps.
Result<Timing> timeFrames(const cynnl::vk::HeadlessHost& H, cynnl::vk::VkTimestampProfiler& prof, const Options& o,
                          const std::function<Status(uint32_t)>& set,
                          const std::function<Status(VkCommandBuffer, uint32_t)>& rec) {
    std::vector<double> gpu, host;
    for (uint32_t f = 0; f < o.warmup + o.frames; ++f) {
        const auto t0 = std::chrono::steady_clock::now();
        if (Status s = set(f); !s.ok()) {
            return s;
        }
        const double hostMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        Status r = Status::success();
        Status sub = H.submitAndWait([&](VkCommandBuffer cmd) {
            prof.reset(cmd, 2);
            prof.writeTimestamp(cmd, 0);
            r = rec(cmd, f);
            prof.writeTimestamp(cmd, 1);
        });
        if (!r.ok()) {
            return r;
        }
        if (!sub.ok()) {
            return sub;
        }
        auto ts = prof.readResults(2);
        if (!ts.ok()) {
            return ts.status();
        }
        if (f >= o.warmup) {
            gpu.push_back(prof.ticksToMs(ts.value()[0], ts.value()[1]));
            host.push_back(hostMs);
        }
    }
    return Timing{median(gpu), median(host)};
}

std::vector<MotionSequence> benchMotions(uint32_t count, uint32_t frames) {
    std::vector<MotionSequence> m;
    for (uint32_t j = 0; j < count; ++j) {
        MotionDesc md;
        md.scenario = j % 2u ? MotionScenario::Mixed : MotionScenario::RunAndTurn;
        md.frameCount = frames + 1u;
        md.seed = 1000u + j;
        md.intensity = 1.0f;
        m.push_back(generateMotion(md));
    }
    return m;
}

// XPBD reference of one topology for `instances` characters.
Result<Timing> timeXpbd(const cynnl::vk::HeadlessHost& H, cynnl::vk::VkTimestampProfiler& prof, const Options& o,
                        const BakeAssets& a, const XpbdParams& params, uint32_t instances) {
    cynch::vk::VkXpbdDesc xd{};
    xd.maxInstances = instances;
    auto sR = cynch::vk::VkXpbdSolver::create(H.ctx(), H.queue(), H.commandPool(), a.topology, params, xd);
    if (!sR.ok()) {
        return sR.status();
    }
    cynch::vk::VkXpbdSolver& s = sR.value();
    const auto motions = benchMotions(instances, o.warmup + o.frames + 1u);
    const uint32_t b0 = static_cast<uint32_t>(a.drivers[0]);
    const uint32_t n = a.pointCount();
    std::vector<Vec3> init(size_t(instances) * n);
    for (uint32_t j = 0; j < instances; ++j) {
        for (uint32_t i = 0; i < n; ++i) {
            init[size_t(j) * n + i] = motions[j].poses[0].bones[b0].apply(a.settledLocal[i]);
        }
    }
    if (Status st = s.setState(H.queue(), H.commandPool(), init); !st.ok()) {
        return st;
    }
    const float dt = motions[0].desc.dt;
    return timeFrames(
        H, prof, o,
        [&](uint32_t f) -> Status {
            for (uint32_t j = 0; j < instances; ++j) {
                const MotionSequence& m = motions[j];
                const auto prevC = sequenceColliders(a, m, f);
                const auto curC = sequenceColliders(a, m, f + 1u);
                if (Status st = s.setFrameDrive(0, j, m.poses[f].bones[b0], m.poses[f + 1u].bones[b0], prevC, curC,
                                                m.forces[f + 1u], (f + 1u) * dt, dt);
                    !st.ok()) {
                    return st;
                }
            }
            return Status::success();
        },
        [&](VkCommandBuffer cmd, uint32_t) { return s.recordFrame(cmd, 0, instances); });
}

// CyNCH runtime of one model for `instances` characters.
Result<Timing> timeCynch(const cynnl::vk::HeadlessHost& H, cynnl::vk::VkTimestampProfiler& prof, const Options& o,
                         const BakeResult& r, std::shared_ptr<const NchModel> model, uint32_t instances, uint32_t strands,
                         bool dynamicsOnly) {
    cynch::vk::VkNchSessionDesc d{};
    d.maxInstances = instances;
    if (strands > 0u) {
        d.renderStrandCount = strands;
    }
    auto sR = cynch::vk::VkNchSession::create(H.ctx(), H.queue(), H.commandPool(), model, d);
    if (!sR.ok()) {
        return sR.status();
    }
    cynch::vk::VkNchSession& s = sR.value();
    const auto motions = benchMotions(instances, o.warmup + o.frames + 1u);
    std::vector<BoneState> bones(r.assets.drivers.size());
    return timeFrames(
        H, prof, o,
        [&](uint32_t f) -> Status {
            for (uint32_t j = 0; j < instances; ++j) {
                driverBoneStates(motions[j], r.assets.drivers, f, bones);
                const auto col = sequenceColliders(r.assets, motions[j], f);
                if (Status st = s.setInput(f % 2u, j, FrameInput{bones, motions[j].forces[f], col, motions[j].desc.dt});
                    !st.ok()) {
                    return st;
                }
            }
            return Status::success();
        },
        [&](VkCommandBuffer cmd, uint32_t f) {
            return dynamicsOnly ? s.recordDynamicsOnly(cmd, f % 2u, instances) : s.recordStep(cmd, f % 2u, instances);
        });
}

Result<BakeResult> timingBake(ModelKind kind, uint32_t columns, uint32_t rows, const Options& o) {
    BakeConfig cfg = makeBakeConfig(kind, Preset::Balanced);
    cfg.backend = Backend::Gpu;
    cfg.verbose = false;
    cfg.pipelineCachePath = o.pipelineCache;
    cfg.settleSeconds = 0.5f;
    cfg.trainSequences = 6;
    cfg.validationSequences = 1;
    cfg.frameCount = 90;
    cfg.train.steps = 200;
    if (kind == ModelKind::Cloth) {
        cfg.cloth.columns = columns;
        cfg.cloth.rows = rows;
    }
    return cynch::bake::bake(cfg);
}

int runTiming(const cynnl::vk::HeadlessHost& H, const Options& o) {
    auto profR = cynnl::vk::VkTimestampProfiler::create(H.ctx(), 4);
    if (!profR.ok()) {
        std::fprintf(stderr, "timestamps unavailable: %s\n", profR.status().message.c_str());
        return 1;
    }
    cynnl::vk::VkTimestampProfiler& prof = profR.value();
    const std::vector<uint32_t> characters = o.quick ? std::vector<uint32_t>{1u} : std::vector<uint32_t>{1u, 16u};

    // ----- Cloth -----
    struct ClothSize {
        const char* name;
        uint32_t columns, rows;
    };
    const ClothSize clothSizes[] = {{"10k", 100, 100}, {"50k", 224, 224}};
    std::printf("\n### Cloth (cape), GPU ms per frame\n\n");
    const XpbdParams xBake = makeBakeConfig(ModelKind::Cloth, Preset::Balanced).xpbd;
    std::printf("| Vertices | Characters | XPBD 16 it | XPBD bake %ux%u | CyNCH | CyNCH network only | Speed-up vs XPBD 16 it | Host inputs (ms) |\n",
                xBake.substeps, xBake.iterations);
    std::printf("|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for (const ClothSize& cs : clothSizes) {
        const auto tb0 = std::chrono::steady_clock::now();
        auto r = timingBake(ModelKind::Cloth, cs.columns, cs.rows, o);
        if (!r.ok()) {
            std::fprintf(stderr, "cloth %s timing bake failed: %s\n", cs.name, r.status().message.c_str());
            return 1;
        }
        std::fprintf(stderr, "[bench] cloth %s: %u vertices, timing bake %.1f s\n", cs.name, r.value().assets.pointCount(),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count());
        auto model = std::make_shared<const NchModel>(std::move(r.value().model));
        XpbdParams x16 = defaultClothParams();
        x16.substeps = 1;
        x16.iterations = 16;
        for (uint32_t c : characters) {
            auto a = timeXpbd(H, prof, o, r.value().assets, x16, c);
            auto b = timeXpbd(H, prof, o, r.value().assets, xBake, c);
            auto n = timeCynch(H, prof, o, r.value(), model, c, 0u, false);
            auto d = timeCynch(H, prof, o, r.value(), model, c, 0u, true);
            const double ta = a.ok() ? a.value().gpuMs : -1.0, tbk = b.ok() ? b.value().gpuMs : -1.0;
            const double tn = n.ok() ? n.value().gpuMs : -1.0, td = d.ok() ? d.value().gpuMs : -1.0;
            if (!a.ok()) std::fprintf(stderr, "  xpbd: %s\n", a.status().message.c_str());
            if (!n.ok()) std::fprintf(stderr, "  cynch: %s\n", n.status().message.c_str());
            char speed[32] = "n/a";
            if (ta > 0.0 && tn > 0.0) std::snprintf(speed, sizeof(speed), "%.1fx", ta / tn);
            std::printf("| %u | %u | %s | %s | %s | %s | %s | %s |\n", r.value().assets.pointCount(), c, fmt(ta).c_str(),
                        fmt(tbk).c_str(), fmt(tn).c_str(), fmt(td).c_str(), speed,
                        n.ok() ? fmt(n.value().hostMs).c_str() : "n/a");
            std::fflush(stdout);
        }
    }

    // ----- Hair -----
    std::printf("\n### Hair, 16 points per strand, GPU ms per frame\n\n");
    std::printf("| Strands | Characters | XPBD 16 it (every strand) | CyNCH (256 guides + strands) | CyNCH network only | Speed-up | Host inputs (ms) |\n");
    std::printf("|---:|---:|---:|---:|---:|---:|---:|\n");
    const auto tb0 = std::chrono::steady_clock::now();
    auto hr = timingBake(ModelKind::Hair, 0, 0, o);
    if (!hr.ok()) {
        std::fprintf(stderr, "hair timing bake failed: %s\n", hr.status().message.c_str());
        return 1;
    }
    std::fprintf(stderr, "[bench] hair: %u guides x %u points, timing bake %.1f s\n", hr.value().model.meta.guideCount,
                 hr.value().model.meta.pointsPerGuide,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count());
    auto hairModel = std::make_shared<const NchModel>(std::move(hr.value().model));
    struct HairSize {
        uint32_t strands, rings, perRing;
    };
    const HairSize hairSizes[] = {{50000u, 200u, 250u}, {100000u, 250u, 400u}};
    for (const HairSize& hs : hairSizes) {
        // XPBD reference: every rendered strand simulated (rings x perRing guides of 16 points).
        XpbdParams x16 = defaultHairParams();
        x16.substeps = 1;
        x16.iterations = 16;
        HairAssetDesc hd = makeBakeConfig(ModelKind::Hair, Preset::Balanced).hair;
        hd.rings = hs.rings;
        hd.perRing = hs.perRing;
        hd.pointsPerGuide = 16;
        auto full = makeHairAssets(hd, x16);
        if (!full.ok()) {
            std::fprintf(stderr, "hair XPBD asset failed: %s\n", full.status().message.c_str());
            return 1;
        }
        for (uint32_t c : characters) {
            auto a = timeXpbd(H, prof, o, full.value(), x16, c);
            auto n = timeCynch(H, prof, o, hr.value(), hairModel, c, hs.strands, false);
            auto d = timeCynch(H, prof, o, hr.value(), hairModel, c, hs.strands, true);
            const double ta = a.ok() ? a.value().gpuMs : -1.0;
            const double tn = n.ok() ? n.value().gpuMs : -1.0, td = d.ok() ? d.value().gpuMs : -1.0;
            if (!a.ok()) std::fprintf(stderr, "  xpbd: %s\n", a.status().message.c_str());
            if (!n.ok()) std::fprintf(stderr, "  cynch: %s\n", n.status().message.c_str());
            char speed[32] = "n/a";
            if (ta > 0.0 && tn > 0.0) std::snprintf(speed, sizeof(speed), "%.1fx", ta / tn);
            std::printf("| %u | %u | %s | %s | %s | %s | %s |\n", hs.strands, c, fmt(ta).c_str(), fmt(tn).c_str(),
                        fmt(td).c_str(), speed, n.ok() ? fmt(n.value().hostMs).c_str() : "n/a");
            std::fflush(stdout);
        }
    }
    return 0;
}

// ----- OBJ dump: one frame of an unseen validation sequence, XPBD vs CyNCH (GPU session) -----
int dumpMeshes(const cynnl::vk::HeadlessHost& H, const Options& o) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(o.dumpDir, ec);
    for (ModelKind kind : {ModelKind::Cloth, ModelKind::Hair}) {
        BakeConfig cfg = makeBakeConfig(kind, Preset::Ci);
        cfg.backend = Backend::Gpu;
        cfg.verbose = false;
        cfg.pipelineCachePath = o.pipelineCache;
        auto rR = cynch::bake::bake(cfg);
        if (!rR.ok()) {
            std::fprintf(stderr, "%s bake failed: %s\n", modelKindName(kind), rR.status().message.c_str());
            return 1;
        }
        BakeResult& r = rR.value();
        auto model = std::make_shared<const NchModel>(std::move(r.model));
        cynch::vk::VkNchSessionDesc d{};
        auto sR = cynch::vk::VkNchSession::create(H.ctx(), H.queue(), H.commandPool(), model, d);
        if (!sR.ok()) {
            std::fprintf(stderr, "session: %s\n", sR.status().message.c_str());
            return 1;
        }
        cynch::vk::VkNchSession& s = sR.value();
        const SequenceData& seq = r.validation[0];
        const uint32_t last = std::min<uint32_t>(seq.frameCount() - 1u, 150u);
        std::vector<BoneState> bones(r.assets.drivers.size());
        for (uint32_t f = 0; f <= last; ++f) {
            driverBoneStates(seq.motion, r.assets.drivers, f, bones);
            const auto col = sequenceColliders(r.assets, seq.motion, f);
            if (Status st = s.setInput(f % 2u, 0, FrameInput{bones, seq.motion.forces[f], col, seq.motion.desc.dt}); !st.ok()) {
                std::fprintf(stderr, "setInput: %s\n", st.message.c_str());
                return 1;
            }
            Status rec = Status::success();
            if (!H.submitAndWait([&](VkCommandBuffer cmd) { rec = s.recordStep(cmd, f % 2u, 1); }).ok() || !rec.ok()) {
                std::fprintf(stderr, "recordStep failed\n");
                return 1;
            }
        }
        const uint32_t P = s.pointCount();
        std::vector<Vec3> pos(P), xpbd(P);
        if (!cynch::vk::downloadBuffer(H.ctx(), H.queue(), H.commandPool(), s.positionsBuffer(), pos.data(), P * sizeof(Vec3)).ok()) {
            return 1;
        }
        const Transform bone0 = seq.motion.poses[last].bones[static_cast<uint32_t>(r.assets.drivers[0])];
        double err = 0.0;
        for (uint32_t p = 0; p < P; ++p) {
            xpbd[p] = bone0.apply(seq.localPoint(r.assets, last, p));
            err += length(xpbd[p] - pos[p]);
        }
        std::printf("[dump] %s, validation sequence 0, frame %u: mean distance CyNCH vs XPBD %.2f cm\n",
                    modelKindName(kind), last, 100.0 * err / P);
        Status st = Status::success();
        if (kind == ModelKind::Cloth) {
            std::vector<Vec3> nrm(P);
            (void)cynch::vk::downloadBuffer(H.ctx(), H.queue(), H.commandPool(), s.normalsBuffer(), nrm.data(), P * sizeof(Vec3));
            st = writeObjMesh(fs::path(o.dumpDir) / "xpbd_cape.obj", xpbd, model->triangles);
            if (st.ok()) st = writeObjMesh(fs::path(o.dumpDir) / "cynch_cape.obj", pos, model->triangles, nrm);
        } else {
            const uint32_t L = model->meta.pointsPerGuide;
            st = writeObjStrands(fs::path(o.dumpDir) / "cynch_hair_guides.obj", pos, L);
            if (st.ok()) st = writeObjStrands(fs::path(o.dumpDir) / "xpbd_hair_guides.obj", xpbd, L);
            if (st.ok()) {
                const size_t count = size_t(s.strandCount()) * s.pointsPerStrand();
                std::vector<Vec3> strands(count);
                (void)cynch::vk::downloadBuffer(H.ctx(), H.queue(), H.commandPool(), s.strandPositionsBuffer(), strands.data(),
                                                count * sizeof(Vec3));
                st = writeObjStrands(fs::path(o.dumpDir) / "cynch_hair_strands.obj", strands, s.pointsPerStrand(), 4096u);
            }
        }
        if (!st.ok()) {
            std::fprintf(stderr, "obj: %s\n", st.message.c_str());
            return 1;
        }
    }
    std::printf("[dump] wrote xpbd_cape.obj, cynch_cape.obj, cynch_hair_guides.obj, xpbd_hair_guides.obj, "
                "cynch_hair_strands.obj to %s\n", o.dumpDir.c_str());
    return 0;
}

void usage() {
    std::printf("cynch-bench - GPU frame cost of CyNCH vs XPBD (Vulkan timestamps)\n\n"
                "  --frames <n>            timed frames per case (default 120)\n"
                "  --warmup <n>            untimed frames per case (default 20)\n"
                "  --quick                 1 character, 30 frames\n"
                "  --dump-meshes <dir>     write xpbd_cape.obj, cynch_cape.obj, cynch_hair_guides.obj, ...\n"
                "  --no-timing             only --dump-meshes\n"
                "  --pipeline-cache <file> persistent Vulkan pipeline cache (default: next to the executable)\n");
}

} // namespace

int main(int argc, char** argv) {
    Options o;
    o.pipelineCache = (std::filesystem::path(argv[0]).parent_path() / "cynch_pipeline_cache.bin").string();
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value after %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--frames") {
            o.frames = static_cast<uint32_t>(std::max(1l, std::strtol(next(), nullptr, 10)));
        } else if (a == "--warmup") {
            o.warmup = static_cast<uint32_t>(std::max(0l, std::strtol(next(), nullptr, 10)));
        } else if (a == "--quick") {
            o.quick = true;
            o.frames = 30;
            o.warmup = 5;
        } else if (a == "--dump-meshes") {
            o.dumpDir = next();
        } else if (a == "--no-timing") {
            o.timing = false;
        } else if (a == "--pipeline-cache") {
            o.pipelineCache = next();
        } else if (a == "--help" || a == "-h") {
            usage();
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            usage();
            return 2;
        }
    }
    auto hostR = cynnl::vk::HeadlessHost::create({});
    if (!hostR.ok()) {
        std::fprintf(stderr, "no Vulkan device: %s\n", hostR.status().message.c_str());
        return 1;
    }
    const cynnl::vk::HeadlessHost& H = *hostR.value();
    const auto& caps = H.ctx().capabilities();
    std::printf("# cynch-bench\n\nDevice: %s (vendor 0x%04x), %u warm-up + %u timed frames per case, median GPU time.\n",
                caps.deviceName.c_str(), caps.vendorId, o.warmup, o.frames);
    std::fflush(stdout);
    int rc = 0;
    if (o.timing) {
        rc = runTiming(H, o);
    }
    if (rc == 0 && !o.dumpDir.empty()) {
        rc = dumpMeshes(H, o);
    }
    return rc;
}

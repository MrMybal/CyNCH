// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT
//
// cynch-bake: bakes a .cynch model from the built-in procedural assets.
//
//   cynch-bake --type cloth|hair [--preset ci|tiny|balanced] [--backend auto|gpu|cpu]
//              [--out <file.cynch>] [--steps N] [--frames N] [--sequences N] [--seed N]
//              [--dump-obj <dir>] [--quiet]

#include "cynch/bake/baker.hpp"
#include "cynch/core/cpu_session.hpp"
#include "cynch/core/obj.hpp"
#include "cynch/version.hpp"

#include <cynnl/core/executor.hpp>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <string_view>

namespace {

void usage() {
    std::printf(
        "cynch-bake %s - CyNCH neural cloth / hair baker (CyNNL 0.4.0)\n\n"
        "  --type cloth|hair          model kind (required)\n"
        "  --preset ci|tiny|balanced  size preset (default tiny)\n"
        "  --backend auto|gpu|cpu     XPBD + training backend (default auto)\n"
        "  --out <file>               output (default cynch_<type>_<preset>.cynch)\n"
        "  --steps N                  training steps override\n"
        "  --frames N                 frames per sequence override\n"
        "  --sequences N              training sequences override\n"
        "  --seed N                   data seed\n"
        "  --dump-obj <dir>           write xpbd / cynch .obj of the last validation frame\n"
        "  --quiet                    no progress output\n",
        cynch::kVersionString);
}

} // namespace

int main(int argc, char** argv) {
    using namespace cynch;
    using namespace cynch::bake;
    ModelKind kind = ModelKind::Cloth;
    bool kindSet = false;
    Preset preset = Preset::Tiny;
    Backend backend = Backend::Auto;
    std::string out, dumpDir, pipelineCache;
    long steps = -1, frames = -1, sequences = -1;
    long long seed = -1;
    bool quiet = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value after %s\n", argv[i]);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--type") {
            if (!parseKind(next(), kind)) { std::fprintf(stderr, "bad --type\n"); return 2; }
            kindSet = true;
        } else if (a == "--preset") {
            if (!parsePreset(next(), preset)) { std::fprintf(stderr, "bad --preset\n"); return 2; }
        } else if (a == "--backend") {
            if (!parseBackend(next(), backend)) { std::fprintf(stderr, "bad --backend\n"); return 2; }
        } else if (a == "--out") {
            out = next();
        } else if (a == "--steps") {
            steps = std::strtol(next(), nullptr, 10);
        } else if (a == "--frames") {
            frames = std::strtol(next(), nullptr, 10);
        } else if (a == "--sequences") {
            sequences = std::strtol(next(), nullptr, 10);
        } else if (a == "--seed") {
            seed = std::strtoll(next(), nullptr, 10);
        } else if (a == "--dump-obj") {
            dumpDir = next();
        } else if (a == "--pipeline-cache") {
            pipelineCache = next();
        } else if (a == "--quiet") {
            quiet = true;
        } else if (a == "--help" || a == "-h") {
            usage();
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument %s\n", argv[i]);
            usage();
            return 2;
        }
    }
    if (!kindSet) {
        usage();
        return 2;
    }
    BakeConfig cfg = makeBakeConfig(kind, preset);
    cfg.backend = backend;
    cfg.verbose = !quiet;
    cfg.pipelineCachePath = pipelineCache;
    if (steps > 0) cfg.train.steps = static_cast<uint32_t>(steps);
    if (frames > 0) cfg.frameCount = static_cast<uint32_t>(frames);
    if (sequences > 0) cfg.trainSequences = static_cast<uint32_t>(sequences);
    if (seed >= 0) cfg.seed = static_cast<uint64_t>(seed);
    if (out.empty()) {
        out = std::string("cynch_") + modelKindName(kind) + "_" + presetName(preset) + ".cynch";
    }

    auto res = cynch::bake::bake(cfg);
    if (!res.ok()) {
        std::fprintf(stderr, "cynch-bake: %s\n", res.status().message.c_str());
        cynnl::shutdownThreadPool();
        return 1;
    }
    BakeResult& r = res.value();
    if (Status s = saveModel(r.model, out); !s.ok()) {
        std::fprintf(stderr, "cynch-bake: %s\n", s.message.c_str());
        cynnl::shutdownThreadPool();
        return 1;
    }
    std::printf("cynch-bake: wrote %s (%s, %u points, K=%u, Z=%u, validation error %.2f cm vs XPBD)\n", out.c_str(),
                modelKindName(kind), r.model.meta.pointCount, r.model.meta.pcaRank, r.model.meta.stateDim,
                r.report.eval.meanErrorCm);

    if (!dumpDir.empty() && !r.validation.empty()) {
        // Last frame of the first validation sequence: XPBD vs CyNCH (free-running rollout).
        auto shared = std::make_shared<NchModel>(std::move(r.model));
        auto sess = CpuNchSession::create(shared);
        if (sess.ok()) {
            SequenceData& seq = r.validation[0];
            std::vector<BoneState> bones(r.assets.drivers.size());
            for (uint32_t f = 0; f < seq.frameCount(); ++f) {
                driverBoneStates(seq.motion, r.assets.drivers, f, bones);
                const auto col = sequenceColliders(r.assets, seq.motion, f);
                FrameInput in{bones, seq.motion.forces[f], col, seq.motion.desc.dt};
                (void)sess.value().step(in);
            }
            const uint32_t last = seq.frameCount() - 1u;
            const Transform bone0 = seq.motion.poses[last].bones[static_cast<uint32_t>(r.assets.drivers[0])];
            std::vector<Vec3> ref(r.assets.pointCount());
            for (uint32_t p = 0; p < ref.size(); ++p) {
                ref[p] = bone0.apply(seq.localPoint(r.assets, last, p));
            }
            const std::filesystem::path dir(dumpDir);
            if (kind == ModelKind::Cloth) {
                (void)writeObjMesh(dir / "xpbd_cape.obj", ref, shared->triangles);
                (void)writeObjMesh(dir / "cynch_cape.obj", sess.value().positions(), shared->triangles,
                                   sess.value().normals());
            } else {
                (void)writeObjStrands(dir / "xpbd_hair_guides.obj", ref, shared->meta.pointsPerGuide);
                (void)writeObjStrands(dir / "cynch_hair_guides.obj", sess.value().positions(), shared->meta.pointsPerGuide);
                (void)writeObjStrands(dir / "cynch_hair_strands.obj", sess.value().strandPositions(),
                                      shared->meta.pointsPerGuide, 20000u);
            }
            std::printf("cynch-bake: .obj written to %s\n", dumpDir.c_str());
        }
    }
    cynnl::shutdownThreadPool();
    return 0;
}

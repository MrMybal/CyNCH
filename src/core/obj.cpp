// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT

#include "cynch/core/obj.hpp"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <string>

namespace cynch {

namespace {

struct FileCloser {
    void operator()(std::FILE* f) const noexcept {
        if (f) {
            std::fclose(f);
        }
    }
};

std::unique_ptr<std::FILE, FileCloser> openWrite(const std::filesystem::path& path) {
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
#if defined(_WIN32)
    return std::unique_ptr<std::FILE, FileCloser>(_wfopen(path.c_str(), L"wb"));
#else
    return std::unique_ptr<std::FILE, FileCloser>(std::fopen(path.c_str(), "wb"));
#endif
}

} // namespace

Status writeObjMesh(const std::filesystem::path& path, std::span<const Vec3> positions,
                    std::span<const uint32_t> triangles, std::span<const Vec3> normals) {
    auto f = openWrite(path);
    if (!f) {
        return Status::error(StatusCode::IoError, "writeObjMesh: cannot open " + path.string());
    }
    std::fprintf(f.get(), "# CyNCH mesh: %zu vertices, %zu triangles\n", positions.size(), triangles.size() / 3u);
    for (const Vec3& p : positions) {
        std::fprintf(f.get(), "v %.6f %.6f %.6f\n", p.x, p.y, p.z);
    }
    const bool hasN = normals.size() == positions.size();
    if (hasN) {
        for (const Vec3& n : normals) {
            std::fprintf(f.get(), "vn %.5f %.5f %.5f\n", n.x, n.y, n.z);
        }
    }
    for (size_t t = 0; t + 2u < triangles.size(); t += 3u) {
        const uint32_t a = triangles[t] + 1u, b = triangles[t + 1u] + 1u, c = triangles[t + 2u] + 1u;
        if (hasN) {
            std::fprintf(f.get(), "f %u//%u %u//%u %u//%u\n", a, a, b, b, c, c);
        } else {
            std::fprintf(f.get(), "f %u %u %u\n", a, b, c);
        }
    }
    if (std::ferror(f.get())) {
        return Status::error(StatusCode::IoError, "writeObjMesh: write failed " + path.string());
    }
    return Status::success();
}

Status writeObjStrands(const std::filesystem::path& path, std::span<const Vec3> points, uint32_t pointsPerStrand,
                       uint32_t maxStrands) {
    if (pointsPerStrand < 2u) {
        return Status::error(StatusCode::InvalidArgument, "writeObjStrands: pointsPerStrand < 2");
    }
    auto f = openWrite(path);
    if (!f) {
        return Status::error(StatusCode::IoError, "writeObjStrands: cannot open " + path.string());
    }
    const uint32_t strands = std::min<uint32_t>(static_cast<uint32_t>(points.size() / pointsPerStrand), maxStrands);
    std::fprintf(f.get(), "# CyNCH strands: %u strands x %u points\n", strands, pointsPerStrand);
    for (size_t i = 0; i < static_cast<size_t>(strands) * pointsPerStrand; ++i) {
        std::fprintf(f.get(), "v %.6f %.6f %.6f\n", points[i].x, points[i].y, points[i].z);
    }
    for (uint32_t s = 0; s < strands; ++s) {
        std::fprintf(f.get(), "l");
        for (uint32_t j = 0; j < pointsPerStrand; ++j) {
            std::fprintf(f.get(), " %u", s * pointsPerStrand + j + 1u);
        }
        std::fprintf(f.get(), "\n");
    }
    if (std::ferror(f.get())) {
        return Status::error(StatusCode::IoError, "writeObjStrands: write failed " + path.string());
    }
    return Status::success();
}

} // namespace cynch

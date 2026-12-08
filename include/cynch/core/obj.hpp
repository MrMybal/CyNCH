// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT
//
// Wavefront .obj export of meshes (cloth) and polylines (hair strands) for visual comparison.

#pragma once

#include "cynch/core/types.hpp"

#include <cstdint>
#include <filesystem>
#include <span>

namespace cynch {

// Triangle mesh; normals optional (empty span: none written).
[[nodiscard]] Status writeObjMesh(const std::filesystem::path& path, std::span<const Vec3> positions,
                                  std::span<const uint32_t> triangles, std::span<const Vec3> normals = {});

// Polylines: `strandCount` strands of `pointsPerStrand` consecutive points each (line elements).
[[nodiscard]] Status writeObjStrands(const std::filesystem::path& path, std::span<const Vec3> points,
                                     uint32_t pointsPerStrand, uint32_t maxStrands = 0xFFFFFFFFu);

} // namespace cynch

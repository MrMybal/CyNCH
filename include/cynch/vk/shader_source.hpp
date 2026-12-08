// Copyright (c) 2026 CyNCH Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynch/core/types.hpp"
#include "cynnl/vk/compute_kernel.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>

namespace cynch::vk {

// Mirrors CyNNL 0.4.0's SpirvProgramInfo / IShaderBinarySource / SpirvLibrary pattern.
// Supports CYNCH_EMBED_SPIRV=OFF where the host supplies compiled .spv binaries at runtime.
struct SpirvProgramInfo {
    const char* name;
    const char* source;
    const char* entryPoint;
    const char* profile;
    const char* capabilities;
    const char* defines;
};

[[nodiscard]] std::span<const SpirvProgramInfo> spirvPrograms() noexcept;
[[nodiscard]] const SpirvProgramInfo* findSpirvProgram(std::string_view name) noexcept;
[[nodiscard]] bool hasEmbeddedSpirv() noexcept;
[[nodiscard]] std::span<const uint32_t> embeddedSpirv(std::string_view name) noexcept;

class IShaderBinarySource {
public:
    virtual ~IShaderBinarySource() = default;
    [[nodiscard]] virtual std::span<const uint32_t> spirv(std::string_view name) const = 0;
};

class SpirvLibrary final : public IShaderBinarySource {
public:
    SpirvLibrary();
    ~SpirvLibrary() override;
    SpirvLibrary(SpirvLibrary&&) noexcept;
    SpirvLibrary& operator=(SpirvLibrary&&) noexcept;
    SpirvLibrary(const SpirvLibrary&) = delete;
    SpirvLibrary& operator=(const SpirvLibrary&) = delete;

    Status add(std::string_view name, std::span<const uint32_t> words);
    Status addBytes(std::string_view name, std::span<const std::byte> bytes);
    Result<uint32_t> loadDirectory(const std::filesystem::path& directory, bool requireAll = false);

    [[nodiscard]] std::span<const uint32_t> spirv(std::string_view name) const override;
    [[nodiscard]] uint32_t size() const noexcept;
    void clear() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// SPIR-V of a program: the host source first (CYNCH_EMBED_SPIRV=OFF builds), then the embedded copy.
[[nodiscard]] std::span<const uint32_t> resolveProgram(const IShaderBinarySource* source, std::string_view name) noexcept;

// Compute kernel of a CyNCH program: `storageBuffers` storage-buffer bindings (0..N-1, set 0) and
// `pushConstantBytes` of push constants; push descriptors when the device has them.
[[nodiscard]] Result<cynnl::vk::ComputeKernel> makeKernel(const cynnl::vk::VkContext& ctx,
                                                          const IShaderBinarySource* source, std::string_view name,
                                                          uint32_t storageBuffers, uint32_t pushConstantBytes);

[[nodiscard]] constexpr uint32_t divUp(uint32_t a, uint32_t b) noexcept { return (a + b - 1u) / b; }

} // namespace cynch::vk

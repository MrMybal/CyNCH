---
id: build
title: Build and link CyNCH
description: Configure CPU-only or Vulkan targets and integrate them through CMake.
section: Guides
parent: overview
order: 10
revision: 1
---

## Requirements {#requirements}

Use a C++20 compiler and Ninja. The project requires CMake 3.23+, while the supplied version-6 preset file requires **CMake 3.25+**. On Windows, run from an x64 Visual Studio developer shell. Place the CyNNL 0.4.0 checkout next to CyNCH, or supply `CYNNL_DIR`.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNCH.git
cd CyNCH
```

Use CyNNL 0.4.0 for the configuration documented here; another branch's current version may differ. The import accepts CyNNL >= 0.4.0, which is not a guarantee of compatibility with all later versions. Initial dependency/toolchain configuration may need network access.

## Build presets {#presets}

CPU-only needs neither Vulkan nor Slang:

```sh
cmake --preset cpu-release -DCYNNL_DIR=../CyNNL
cmake --build --preset cpu-release --parallel
ctest --preset cpu-release
```

Use `cpu-debug` for Debug. For the Vulkan runtime, GPU baking, tests and benchmark:

```sh
cmake --preset vk-release -DCYNNL_DIR=../CyNNL
cmake --build --preset vk-release --parallel
ctest --preset vk-release
```

`vk-debug` is also available. A compatible Vulkan 1.3/1.4 device and driver are required for GPU execution. CyNNL resolves `slangc` from its toolchain search or downloads its pinned build. Select an installed compiler with `-DCYNNL_SLANGC_PATH=/path/to/slangc`. The CyNNL checkout used here pins Slang 2026.23.1.

## Targets and options {#targets}

| Target | Role |
| --- | --- |
| `cynch::core` | Math, collision, XPBD CPU, PCA, model I/O and `CpuNchSession` |
| `cynch::bake` | Dataset generation, training and evaluation |
| `cynch-bake` | Procedural cloth/hair baking CLI |
| `cynch::vk` | GPU session and XPBD solver, when Vulkan is enabled |
| `cynch-tests-cpu`, `cynch-tests-vulkan` | Existing numerical and runtime tests |
| `cynch-bench` | Vulkan timings and OBJ exports |

Useful switches include `CYNCH_ENABLE_VULKAN`, `CYNCH_BUILD_TESTS`, `CYNCH_BUILD_BAKE_CLI`, `CYNCH_BUILD_BENCHMARKS`, `CYNCH_WARNINGS_AS_ERRORS` and `CYNCH_EMBED_SPIRV`. Disabling embedded SPIR-V requires the host to provide an `IShaderBinarySource`.

## Link from another project {#integration}

```cmake
set(CYNNL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../CyNNL" CACHE PATH "CyNNL checkout")
set(CYNCH_ENABLE_VULKAN OFF CACHE BOOL "")
set(CYNCH_BUILD_TESTS OFF CACHE BOOL "")
add_subdirectory(CyNCH)
target_link_libraries(my_app PRIVATE cynch::core)
```

Use `cynch::vk` for the GPU runtime and `cynch::bake` for baking APIs. Public headers live under `include/cynch/`; the generated `cynch/version.hpp` is supplied by the target. For Slang integration, use `CYNCH_PUBLIC_SLANG_DIR` with `import cynch;` and also make CyNNL's public modules available.

Installed-package use requires an installed CyNNL package. Configure CyNCH with `CYNCH_USE_INSTALLED_CYNNL=ON`, `CYNCH_INSTALL=ON` and the appropriate `CMAKE_PREFIX_PATH`, then install it. Consumers call `find_package(CyNCH 0.1 CONFIG REQUIRED)` and link the exported `cynch::` targets.

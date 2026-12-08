<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/en/overview">Manual · local HTML</a><br>
      <a href="https://github.com/MrMybal/CyNCH">Repository</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>CyNCH</strong><br><sub>Cy Neural Cloth / Hair</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Library license</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.md"><strong>CyNCH 0.1.0</strong></a><br><strong>Source distribution</strong></p>
      <p><sub>C++20 · CPU / optional Vulkan</sub></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNCH</h1>

An engine-independent C++20 library for developers adding neural cloth and hair motion to a renderer. A recurrent **CyNNL 0.4.0 MLP in a reduced PCA space** replaces XPBD iterations; GPU reconstruction produces cloth vertices or hair strands, applies analytic collisions, and computes normals or tangents.

> **Source distribution · 0.1.0**
>
> Build from source and evaluate motion quality for your use case. Read the [version notes and known limitations](VERSION.md). No Alpha, Beta or Stable stage is currently declared.

## How it works

Bake a model from varied reference motions, then drive it with bone poses/velocities, wind, turbulence, gravity, capsules and spheres. The CPU reference runtime supports headless tools; the Vulkan runtime keeps inference and geometry reconstruction on the GPU. The host owns its Vulkan context and frame submission.

The included clean-room XPBD CPU/GPU solvers generate training data and provide comparison baselines. The CLI currently uses procedural capes and hair; custom assets require integration through the public bake APIs.

## Features

- **Cloth and hair:** pinned cloth vertices, hair guides, interpolated strands, clumping, curl and collision projection.
- **CPU and Vulkan:** CPU-only operation without Vulkan/Slang, optional Vulkan 1.3/1.4 runtime and GPU baking, multiple characters per session.
- **Training and persistence:** randomized SVD/PCA, noisy recurrent rollouts, unseen-motion evaluation, versioned `.cynch` files with CRC32 checks.
- **Renderer integration:** public C++/Slang interfaces and storage/vertex buffers; no Python, PyTorch or CUDA dependency.
- **Comparison tools:** XPBD timing benchmarks and cloth/hair OBJ exports.

Existing RTX 3090 measurements show 0.054 ms for a 10,000-vertex cape and 0.458 ms for 100,000 hair strands, one character. These are historical GPU timings, with different work for XPBD and guide-based hair reconstruction. Cloth error remains substantial (8.6 cm mean for the recorded `tiny` GPU bake); sustained wind is underestimated. [Measurement conditions, full tables and quality limits](Documentation/Documentation.html#/en/performance) are in the manual. No AMD measurements are available.

---

## Installation

CyNCH is distributed as source. Use a C++20 compiler, **CMake 3.25+ for the supplied presets**, Ninja and a CyNNL 0.4.0 checkout. The CMake project itself has a 3.23 minimum. Windows users should use an x64 Visual Studio developer shell. Linux CPU and Lavapipe configurations are supplied in the [CI workflow](.github/workflows/ci.yml).

Clone the repositories as siblings, and select CyNNL 0.4.0 if its current branch has moved to another version:

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNCH.git
cd CyNCH
cmake --preset cpu-release -DCYNNL_DIR=../CyNNL
cmake --build --preset cpu-release --parallel
ctest --preset cpu-release
```

Open `Documentation/Documentation.html` from the checkout for the searchable English/French manual. Keep the whole `Documentation/DocData/` directory alongside it. Reading requires no server or Node.js. GitHub displays the HTML file as source; open the downloaded file locally to use the reader.

## Source, build and required libraries

### Vulkan build

Use a compatible Vulkan device/driver. CyNNL provides its Vulkan headers/loader integration and resolves or downloads a pinned Slang compiler; first-time configuration may need network access.

```sh
cmake --preset vk-release -DCYNNL_DIR=../CyNNL
cmake --build --preset vk-release --parallel
ctest --preset vk-release
```

Choose your own compiler with `-DCYNNL_SLANGC_PATH=/path/to/slangc`. `cpu-debug` and `vk-debug` presets are also available. See the [build guide](Documentation/Documentation.html#/en/build).

### Bake a model

```sh
./build/cpu-release/cynch-bake --type cloth --preset ci --backend cpu --out cape.cynch
./build/vk-release/cynch-bake --type hair --preset tiny --backend gpu --pipeline-cache build/pipelines.bin --out hair.cynch
```

On Windows, use the corresponding `.exe`. Presets are `ci`, `tiny` (default) and `balanced`; backends are `auto` (default), `cpu` and `gpu`. [Baking options](Documentation/Documentation.html#/en/baking/options) cover steps, sequences, seeds and OBJ exports.

### Link the library

```cmake
set(CYNNL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../CyNNL" CACHE PATH "CyNNL checkout")
set(CYNCH_ENABLE_VULKAN OFF CACHE BOOL "")
set(CYNCH_BUILD_TESTS OFF CACHE BOOL "")
add_subdirectory(CyNCH)
target_link_libraries(my_app PRIVATE cynch::core)
```

| Target | Role |
| --- | --- |
| `cynch::core` | CPU session, math, collision, XPBD, PCA and model files |
| `cynch::bake` | Dataset generation, training and evaluation |
| `cynch::vk` | Optional GPU sessions and XPBD |
| `cynch-bake` | Baking CLI |
| `cynch-bench` | Vulkan timestamps and OBJ comparisons |

The [runtime guide](Documentation/Documentation.html#/en/runtime) explains checked model loading, recurrent state, frame-slot lifetime and host Vulkan synchronization. Public headers are in `include/cynch/`; the Slang module is `shaders/public/cynch.slang`. `CYNCH_USE_INSTALLED_CYNNL=ON` and `CYNCH_INSTALL=ON` support an installed CMake package.

---

## License

CyNCH uses the [MIT license](LICENSE). Preserve the applicable dependency notices when distributing code or the complete generated manual.

| Library · source | License · terms | Use / scope |
| --- | --- | --- |
| [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/LICENSE) | Required runtime, CPU/GPU network and training |
| [doctest 2.4.11](https://github.com/doctest/doctest/tree/v2.4.11) | [MIT](https://github.com/doctest/doctest/blob/v2.4.11/LICENSE.txt) | Tests only |
| [Vulkan-Headers 1.4.309](https://github.com/KhronosGroup/Vulkan-Headers/tree/v1.4.309) | [MIT / Apache-2.0 notices](https://github.com/KhronosGroup/Vulkan-Headers/tree/v1.4.309/LICENSES) | Optional GPU headers through CyNNL |
| [volk](https://github.com/zeux/volk/tree/vulkan-sdk-1.4.309.0) | [MIT](https://github.com/zeux/volk/blob/vulkan-sdk-1.4.309.0/LICENSE.md) | Optional Vulkan loader |
| [Slang 2026.23.1](https://github.com/shader-slang/slang/releases/tag/v2026.23.1) | [MIT and component notices](https://github.com/shader-slang/slang/blob/v2026.23.1/LICENSE) | Shader compilation only |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](.CyDocBuild/assets/licenses/CyDoc-LICENSE.txt) | Generated offline reader and documentation toolchain |
| [marked 17.0.6](https://github.com/markedjs/marked) | [MIT](.CyDocBuild/assets/licenses/marked-LICENSE.txt) | Build-time Markdown compilation |
| [Prism 1.30.0](https://github.com/PrismJS/prism) | [MIT](.CyDocBuild/assets/licenses/Prism-LICENSE.txt) | Build-time code highlighting |
| [esbuild 0.25.12](https://github.com/evanw/esbuild) | [MIT](.CyDocBuild/assets/licenses/esbuild-LICENSE.txt) | Build-time reader bundling |

## References

- [Manual · open locally](Documentation/Documentation.html#/en/overview)
- [Version notes and known limitations](VERSION.md)
- [Source repository](https://github.com/MrMybal/CyNCH) · [Issues](https://github.com/MrMybal/CyNCH/issues)
- [Technical design (French)](docs/DESIGN.md) · [Original RTX 3090 timings](docs/bench_rtx3090.md)

<details>
<summary>AI Usage</summary>

- [Manual integration sidecar](Documentation/DocAI.md): generated page IDs and reader guidance.
- [Documentation authoring and generation](.CyDocBuild/README.md): rebuild this manual with CyDoc 0.2.0.
- [Public headers](include/cynch/): contracts for integrating CyNCH into a host application.

</details>

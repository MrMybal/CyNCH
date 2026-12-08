---
id: licenses
title: Licenses and references
description: CyNCH's MIT license and the separate roles and terms of its dependencies.
section: Reference
order: 80
revision: 1
---

## CyNCH license {#license}

CyNCH uses the MIT license. The complete project terms are in the repository's `LICENSE` file, copyright © 2026 CyNCH Contributors. Preserve applicable third-party license texts when distributing their code or generated documentation.

## Components {#components}

| Library · source | License · terms | Use / scope |
| --- | --- | --- |
| [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/LICENSE) | Required core/runtime and training dependency |
| [doctest 2.4.11](https://github.com/doctest/doctest/tree/v2.4.11) | [MIT](https://github.com/doctest/doctest/blob/v2.4.11/LICENSE.txt) | Test builds through CyNNL/header discovery |
| [Vulkan-Headers 1.4.309](https://github.com/KhronosGroup/Vulkan-Headers/tree/v1.4.309) | [MIT / Apache-2.0 notices](https://github.com/KhronosGroup/Vulkan-Headers/tree/v1.4.309/LICENSES) | Optional GPU build headers |
| [volk](https://github.com/zeux/volk/tree/vulkan-sdk-1.4.309.0) | [MIT](https://github.com/zeux/volk/blob/vulkan-sdk-1.4.309.0/LICENSE.md) | Optional Vulkan loader through CyNNL |
| [Slang 2026.23.1](https://github.com/shader-slang/slang/releases/tag/v2026.23.1) | [MIT and component notices](https://github.com/shader-slang/slang/blob/v2026.23.1/LICENSE) | Shader build tool; not needed by CPU-only builds |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | MIT; bundled notice under `assets/licenses/` in this export | Offline reader and documentation generation |
| [marked](https://github.com/markedjs/marked) | MIT; bundled notice | Build-time Markdown compilation |
| [Prism](https://github.com/PrismJS/prism) | MIT; bundled notice | Build-time code highlighting |
| [esbuild](https://github.com/evanw/esbuild) | MIT; bundled notice | Build-time reader bundling |

This index does not replace the complete notices. Documentation-tool dependency versions are locked in `.CyDocBuild/package-lock.json`. The text-only manual enables no optional media readers and does not bundle Three.js.

## References {#references}

- [CyNCH source repository](https://github.com/MrMybal/CyNCH)
- [Issue tracker](https://github.com/MrMybal/CyNCH/issues)
- [CyNNL](https://github.com/MrMybal/CyNNL)
- [CyDoc](https://github.com/MrMybal/CyDoc)

The source checkout also includes `docs/DESIGN.md` (French technical design) and `docs/bench_rtx3090.md` (original timing data).

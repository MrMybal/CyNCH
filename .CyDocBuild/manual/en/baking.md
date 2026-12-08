---
id: baking
title: Bake a cloth or hair model
description: Choose a preset and backend, train a recurrent model and inspect its validation error.
section: Guides
parent: overview
order: 20
revision: 1
---

## First bake {#first-bake}

From the repository root after a CPU Release build:

```sh
./build/cpu-release/cynch-bake --type cloth --preset ci --backend cpu --out cape.cynch
```

On Windows the executable is `build/cpu-release/cynch-bake.exe`. For a Vulkan build, use the executable under `build/vk-release/`:

```sh
./build/vk-release/cynch-bake --type hair --preset tiny --backend gpu --pipeline-cache build/hair-pipelines.bin --out hair.cynch
```

The baker simulates varied XPBD sequences, constructs a PCA basis, trains with noisy multi-step recurrent rollouts, and evaluates on unseen sequences. Success writes a `.cynch` file and reports mean point error in centimetres. Lower training loss alone does not establish better unseen-motion quality.

## Presets {#presets}

| Preset | Cloth grid | Hair guides × points | Training sequences × frames | PCA rank / recurrent state | MLP |
| --- | --- | --- | --- | --- | --- |
| `ci` | 16 × 24 | 32 × 10 | 64 × 240 | 16 / 8 | 32 × 2 |
| `tiny` | 64 × 64 | 128 × 12 | 64 × 400 | 32 / 12 | 64 × 2 |
| `balanced` | 96 × 128 | 256 × 16 | 24 × 500 | 48 / 16 | 64 × 3 |

The preset names describe configurations, not accuracy guarantees. `tiny` is the CLI default. The `balanced` preset's end-to-end quality has not been measured in the existing results.

## CLI options {#options}

| Option | Meaning |
| --- | --- |
| `--type cloth\|hair` | Required model type |
| `--preset ci\|tiny\|balanced` | Geometry and training configuration |
| `--backend auto\|gpu\|cpu` | Default `auto`; attempts GPU when compiled and available |
| `--out file.cynch` | Defaults to `cynch_<type>_<preset>.cynch` |
| `--steps N` | Positive training-step override |
| `--frames N` | Positive frames-per-sequence override |
| `--sequences N` | Positive training-sequence-count override |
| `--seed N` | Nonnegative dataset seed |
| `--pipeline-cache file` | Persistent Vulkan training pipeline cache |
| `--dump-obj directory` | Last validation frame as XPBD/CyNCH OBJ files |
| `--quiet` | Suppress progress messages |
| `--help` | Print CLI usage |

The parser supports `--pipeline-cache` even though the current short usage text omits it. With no explicit cache path, the GPU backend checks `CYNCH_PIPELINE_CACHE`. A first driver pipeline compilation may take tens of seconds; cache reuse can shorten later starts. Cache portability across drivers/devices is not implied.

## Inspect and iterate {#inspection}

Use `--dump-obj build/preview` to compare cloth meshes or hair guide curves. Hair also exports interpolated render strands, capped at 20,000 by the bake CLI export. The report's rigid-rest baseline and PCA floor help separate representation error from generalization error.

The command-line baker uses built-in procedural assets. For custom rigs/assets, integrate the public bake/dataset APIs and verify feature ordering, attachment frame, collider conventions and training motions. The CLI does not import arbitrary garment files.

See [performance and accuracy](doc:performance#quality) and [troubleshooting](doc:troubleshooting#quality).

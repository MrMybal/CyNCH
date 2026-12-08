---
id: performance
title: Performance and accuracy
description: Existing RTX 3090 timing data, unseen-motion error and documented limitations.
section: Reference
order: 60
revision: 1
---

## Measurement conditions {#conditions}

The existing measurements use NVIDIA GeForce RTX 3090, Windows 10, MSVC 19.40, Release. GPU timings use Vulkan timestamps, 20 warm-up frames and the median of 120 timed frames. They are historical project measurements, not promises for another machine. No AMD measurement is available. The original timing table remains in `docs/bench_rtx3090.md` in the source repository.

## GPU time per frame {#timings}

Cloth timings, milliseconds:

| Vertices | Characters | XPBD 16 iterations | XPBD bake 8 × 2 | CyNCH | Network only | Speed-up vs 16 iterations |
| --- | --- | --- | --- | --- | --- | --- |
| 10,000 | 1 | 0.481 | 0.562 | 0.054 | 0.025 | 8.8× |
| 10,000 | 16 | 1.73 | 2.00 | 0.112 | 0.026 | 15.5× |
| 50,176 | 1 | 0.815 | 0.910 | 0.091 | 0.026 | 8.9× |
| 50,176 | 16 | 8.43 | 10.49 | 0.833 | 0.026 | 10.1× |

Hair uses 16 points per strand. XPBD simulates every strand; CyNCH reconstructs 256 guides and interpolates render strands:

| Strands | Characters | XPBD 16 iterations (ms) | CyNCH (ms) | Network only (ms) | Speed-up |
| --- | --- | --- | --- | --- | --- |
| 50,000 | 1 | 4.67 | 0.285 | 0.025 | 16.4× |
| 50,000 | 16 | 70.70 | 3.41 | 0.025 | 20.7× |
| 100,000 | 1 | 9.19 | 0.458 | 0.025 | 20.1× |
| 100,000 | 16 | 145.08 | 6.72 | 0.025 | 21.6× |

CyNCH includes recurrent inference, FP16 reconstruction, four collision passes and normals/tangents, with strand clumping/curl for hair. Timing-model topology matches the benchmark and uses `balanced` network sizes (rank 48, 64 × 3 MLP) with short GPU bakes. Frame cost does not depend on learned weight values. Host input work is separate: about 0.002 ms for one character and 0.010–0.012 ms for 16 in the saved table. GPU frequency changes caused roughly ±15% timing variation.

## Unseen-motion quality {#quality}

Mean point error in centimetres over free-running validation rollouts. Each cell gives **CyNCH / rigid rest pose / PCA floor**:

| Bake | Cloth | Hair |
| --- | --- | --- |
| `ci` CPU, 64 × 240 frames, 2,500 steps | 12.8 / 22.0 / 3.1 | 3.6 / 5.2 / 2.1 |
| `ci` GPU | 12.1 / 21.7 / 3.2 | 3.9 / 5.2 / 2.1 |
| `tiny` GPU, 64 × 400 frames, 6,000 steps | 8.6 / 17.5 / 1.5 | 3.8 / 5.7 / 2.3 |

The rigid baseline attaches rest geometry to the bone without simulation. The PCA floor is the best reconstruction in that basis. Cloth error remains substantial and far above the PCA floor. More training sequences helped generalization more than a wider network in the existing experiments. `balanced` quality remains unmeasured.

The model underestimates sustained side-wind response: about 5 cm displacement versus 36 cm for XPBD in the dedicated test, with the correct direction. Check this case for wind-driven scenes.

For `ci` cloth baking on the measured machine, XPBD sequence generation took 0.7 s on GPU versus 13–14 s on CPU; training took 7.5 s on GPU with a warm pipeline cache versus 14–26 s on CPU. Small-batch GPU training is dispatch-latency limited.

## CPU/GPU comparisons {#parity}

| Comparison | Existing measurement | Test threshold |
| --- | --- | --- |
| First-frame coefficients, GPU FP16 vs CPU FP16 emulation | 1.4 × 10⁻³ | 2 × 10⁻² |
| Cloth, 180 closed-loop frames | Mean 0.16 mm, max 1.7 mm | Mean 5 mm, max 5 cm |
| Hair guides / 4,096 strands | Mean 0.03 / 0.02 mm | 3 / 5 mm |
| XPBD GPU vs CPU, first ten frames | 0.011 mm | 1 mm |
| Batched vs separate runtime instances | Bit-identical | Bit-identical |

XPBD CPU/GPU trajectories slowly diverge due to floating-point ordering: the recorded mean difference is 2.3 cm after three seconds of running with turns. Validation layers were unavailable on the measurement machine; the CI workflow separately requests Lavapipe validation. Do not treat timings as proof of a validation-layer run.

## Export comparisons {#exports}

```sh
./build/vk-release/bench/cynch-bench --dump-meshes build/meshes --no-timing
```

This exports `xpbd_cape.obj`, `cynch_cape.obj`, `xpbd_hair_guides.obj`, `cynch_hair_guides.obj` and `cynch_hair_strands.obj` for validation frame 150. The saved project measurements reported 9.46 cm cloth and 2.38 cm hair mean error at that frame. Outputs are demonstration geometry, not an interactive renderer.

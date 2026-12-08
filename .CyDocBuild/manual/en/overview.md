---
id: overview
title: CyNCH
description: Bake and run neural cloth and hair models in an engine-independent C++ library.
section: Guides
order: 0
revision: 1
---

## What CyNCH does {#purpose}

CyNCH (Cy Neural Cloth / Hair) is a C++20 library built on CyNNL 0.4.0. It replaces repeated XPBD constraint iterations with a recurrent neural network in a reduced PCA space. GPU reconstruction produces cloth vertices or hair guides and interpolated strands, projects them against capsules and spheres, and computes normals or tangents.

Use it when integrating learned secondary motion into a renderer. The host supplies driver-bone poses and velocities, wind, gravity, collision proxies and a time step. CyNCH does not depend on an engine or own the host's Vulkan instance, device or queue. A CPU reference runtime and clean-room CPU/GPU XPBD solvers support tools, training and comparison.

## Typical workflow {#workflow}

```diagram
{"type":"flow","title":"From reference motion to runtime geometry","description":"Training happens before runtime; a saved model is then shared by runtime sessions.","nodes":[{"id":"xpbd","label":"XPBD sequences","x":0,"y":0},{"id":"bake","label":"PCA + training","x":240,"y":0},{"id":"model","label":".cynch model","x":480,"y":0},{"id":"runtime","label":"Runtime geometry","x":720,"y":0}],"edges":[{"from":"xpbd","to":"bake"},{"from":"bake","to":"model"},{"from":"model","to":"runtime"}]}
```

1. [Build the CPU or Vulkan targets](doc:build#presets).
2. [Bake a cloth or hair model](doc:baking#first-bake) from the built-in procedural assets.
3. [Load it into a runtime session](doc:runtime#cpu) and supply one input per simulation frame.
4. Compare the result against XPBD and read the [quality limits](doc:performance#quality) before selecting production settings.

## Versions and availability {#versions}

This manual describes **CyNCH 0.1.0**, using **CyNNL 0.4.0**. Its offline reader is generated with **CyDoc 0.2.0**. These versions describe separate components.

The repository is a source distribution; no Alpha, Beta or Stable stage is declared. Windows measurements are available. Linux CPU and Lavapipe checks are defined in the CI workflow; that definition alone does not establish a successful run on your hardware. No AMD performance measurements are available.

## Units and conventions {#units}

Positions and collider radii use metres; time uses seconds. Bone velocities, wind and gravity are in world space. Bone 0 is the attachment frame: torso/pelvis for a cape, head for hair. Nominal model motion uses a fixed 1/60 s step; choose inputs consistent with the training data.

The library has no Python, PyTorch or CUDA requirement. Vulkan and Slang are optional for CPU-only builds. See [licenses and dependency roles](doc:licenses#components).

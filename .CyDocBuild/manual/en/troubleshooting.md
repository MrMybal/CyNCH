---
id: troubleshooting
title: Troubleshooting
description: Diagnose configuration, model-loading, recurrent-motion and Vulkan integration problems.
section: Guides
parent: overview
order: 70
revision: 1
---

## CMake cannot configure {#build}

If the preset schema is rejected, use CMake 3.25+ or configure without the preset file. If CyNNL is missing or too old, set `CYNNL_DIR` to the 0.4.0 checkout. If `doctest.h` is missing in an installed-package test build, set `CYNCH_DOCTEST_DIR` to the doctest header directory or provide a doctest CMake package. Use an x64 Visual Studio developer shell when Ninja cannot find MSVC.

For GPU configuration failures, verify Vulkan headers/loader and the resolved Slang compiler. Run the CPU preset to use the reference workflow without Vulkan. A CPU-only build cannot provide the requested GPU baking backend.

## First GPU bake appears slow {#pipelines}

Driver compilation of training pipelines can take tens of seconds. Supply `--pipeline-cache build/pipelines.bin` and reuse that cache on the same compatible setup. A slow first compilation does not alone indicate a training hang. Use normal progress output when diagnosing the current phase.

## A model does not load {#model}

Inspect the returned `Status` message. Check the file path, completed write, format version and CRC errors. Re-bake damaged files rather than editing binary sections. A `.cynnl` network alone is not a complete `.cynch` model.

## Motion is wrong or unstable {#quality}

Check driver count/order, metres/seconds, world-space inputs and attachment bone 0. Supply finite inputs and a positive finite time step; align runtime stepping with the model's training step. Derive velocities from consecutive poses when necessary. Reset recurrent state after teleports.

Compare against XPBD on unseen motion, then inspect the PCA floor and validation error. Read the sustained-wind and cloth-generalization limits under [accuracy](doc:performance#quality). Increasing network width does not guarantee a better model.

## GPU output flickers or is stale {#gpu}

Check every `setInput`/`recordStep` status and the instance/slot ranges. Wait before reusing input slots, synchronize recurrent-state and geometry writes, and add the host's compute-to-draw/read barriers. Check buffer offsets and keep session/context/model ownership alive until GPU use completes. Use validation layers when available; the session does not replace host synchronization.

## Read the manual locally {#manual}

Open `Documentation/Documentation.html` with the whole adjacent `DocData/` directory present. The reader uses local classic scripts and does not need a server. Select English or Français, search for a type such as `FrameInput`, or use the page tree. A missing `DocData/` folder prevents the export from loading correctly.

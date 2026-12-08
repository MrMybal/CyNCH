---
id: runtime
title: Integrate a runtime session
description: Load a model, provide world-space inputs and manage CPU or host-owned Vulkan execution.
section: Integration
order: 30
revision: 1
---

## Load and run on CPU {#cpu}

Include `cynch/core/format.hpp`, `cynch/core/cpu_session.hpp`, `<memory>`, `<utility>` and `<stdexcept>`, and link `cynch::core`. Check every `Result` or `Status` before accessing its value:

```cpp
auto loaded = cynch::loadModel("cape.cynch");
if (!loaded.ok()) throw std::runtime_error(loaded.status().message);
auto model = std::make_shared<cynch::NchModel>(std::move(loaded.value()));
auto created = cynch::CpuNchSession::create(model);
if (!created.ok()) throw std::runtime_error(created.status().message);
auto session = std::move(created.value());

// For each simulation frame, using host-provided inputs:
cynch::FrameInput frame{bones, forces, colliders, dt};
auto status = session.step(frame);
if (!status.ok()) throw std::runtime_error(status.message);
// Read positions()/normals(), or strandPositions()/strandTangents().
```

`bones`, `forces`, `colliders` and `dt` come from the host. Their storage must remain valid during the call. Supply exactly `model->meta.driverBoneCount` driver bones, ordered as during training. Sessions keep recurrent state: create once, step repeatedly, and call `reset()` after a teleport or respawn. `deriveBoneVelocities(previous, current, dt)` can derive velocities when only poses are available.

## Record GPU execution {#gpu}

Include `cynch/vk/vk_session.hpp` and link `cynch::vk`. Create a compatible CyNNL `VkContext` from your externally owned Vulkan objects and required enabled features. Session creation uses the supplied queue and command pool once for model upload. This continues with the loaded `model` above:

```cpp
cynch::vk::VkNchSessionDesc desc;
desc.maxInstances = 16;
desc.maxFramesInFlight = 2;
auto createdGpu = cynch::vk::VkNchSession::create(ctx, queue, pool, model, desc);
if (!createdGpu.ok()) throw std::runtime_error(createdGpu.status().message);
auto gpuSession = std::move(createdGpu.value());

const uint32_t slot = frameIndex % desc.maxFramesInFlight;
for (uint32_t i = 0; i < characterCount; ++i) {
    cynch::FrameInput input{characterBones[i], forces, characterColliders[i], dt};
    auto s = gpuSession.setInput(slot, i, input);
    if (!s.ok()) throw std::runtime_error(s.message);
}
auto recorded = gpuSession.recordStep(cmd, slot, characterCount);
if (!recorded.ok()) throw std::runtime_error(recorded.message);
```

The host provides `ctx`, `queue`, `pool`, a recording command buffer `cmd`, frame/character counts and per-character inputs. Do not overwrite a frame's input slot until its GPU work completes. The session's output geometry and recurrent state are shared across slots; serialize their compute writes and protect any draw/read overlap. The host submits the command buffer and supplies the compute-write to vertex-input/shader-read synchronization required by its renderer, including queue ownership transitions when relevant. The session does not submit each frame for you.

Call `resetInstance(i)` so the next `setInput` restarts that character at rest. A session runs instances of one shared model. Outputs are storage/vertex buffers with `float32 xyz` values: `[instance][point][xyz]` or `[instance][strand][point][xyz]`. Use `positionsOf(i)` or `strandPositionsOf(i)` for instance slices.

## Choose output and precision {#outputs}

Cloth exposes positions and area-weighted smooth normals. Hair exposes guide positions/tangents plus optionally interpolated render strands/tangents. `renderStrandCount` overrides a hair model's strand count; `computeStrands=false` skips render-strand generation. Collisions use four projection passes by default; pinned points remain attached exactly.

The CPU descriptor defaults to FP32 inference. Use CyNNL `CpuPrecisionMode::Fp16Emulated` when comparing with the GPU FP16 path. Floating-point parity tolerances and long-term XPBD divergence are covered under [performance](doc:performance#parity).

The GPU implementation currently rejects more than 32 points per guide and feature/state dimensions beyond its compiled capacity. Check the returned status rather than assuming any CPU model can run on GPU.

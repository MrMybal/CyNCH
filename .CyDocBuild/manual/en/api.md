---
id: api
title: Public API reference
description: Headers, key public types, session calls and model I/O entry points.
section: Integration
parent: runtime
kind: api
order: 40
revision: 1
---

## Inputs {#inputs}

Header: `cynch/core/types.hpp`.

| Type / function | Contract |
| --- | --- |
| `BoneState` | World position, quaternion rotation, linear velocity (m/s), angular velocity (rad/s) |
| `Capsule` | World endpoints `a`, `b` and radius; `a == b` describes a sphere |
| `ExternalForces` | World wind velocity, turbulence and gravity acceleration |
| `FrameInput` | Bone/collider spans, forces and positive finite `dt` |
| `deriveBoneVelocities(prev, cur, dt)` | Fills current bone velocities from pose differences |

## Model persistence {#model}

Header: `cynch/core/format.hpp`. `NchModel` holds metadata, feature statistics, rest state, mean, FP16 basis, topology, rig collider definitions and the CyNNL network. Share a validated immutable model across sessions.

```cpp
cynch::Result<cynch::NchModel> cynch::loadModel(const std::filesystem::path& path);
cynch::Status cynch::saveModel(const cynch::NchModel& model, const std::filesystem::path& path);
cynch::Result<cynch::NchModel> cynch::deserializeModel(std::span<const uint8_t> bytes);
cynch::Result<std::vector<uint8_t>> cynch::serializeModel(const cynch::NchModel& model);
```

Failures return a status with a code and message. The container validates bounds, dimensions and CRCs; `saveModel` uses a temporary file followed by rename. The [format page](doc:format#sections) describes the versioned payload.

## CPU session {#cpu}

Header: `cynch/core/cpu_session.hpp`. Signatures below are in namespace `cynch`; `create` is static:

```cpp
Result<CpuNchSession> CpuNchSession::create(
    std::shared_ptr<const NchModel> model, const CpuSessionDesc& desc);
Status CpuNchSession::step(const FrameInput& input);
void CpuNchSession::reset();
```

The descriptor defaults to `{}` when omitted from `create()`. `stepDynamics()` and `reconstruct()` provide a split form for tools. Read-only spans expose geometry, coefficients and state. `nonFiniteResets()` counts resets caused by non-finite recurrent output. Geometry/state views refer to session-owned storage and change on later steps.

## Vulkan session {#gpu}

Header: `cynch/vk/vk_session.hpp`, namespace `cynch::vk`; `create` is static:

```cpp
Result<VkNchSession> VkNchSession::create(
    const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool,
    std::shared_ptr<const NchModel> model, const VkNchSessionDesc& desc);
Status VkNchSession::setInput(uint32_t frameSlot, uint32_t instance, const FrameInput& input);
Status VkNchSession::recordStep(VkCommandBuffer cmd, uint32_t frameSlot, uint32_t instanceCount);
void VkNchSession::resetInstance(uint32_t instance) noexcept;
```

The descriptor defaults to `{}` when omitted. Returned `cynnl::vk::BufferSlice` objects reference session-owned storage. Keep the session/context alive until all GPU users finish. `recordDynamicsOnly()` profiles or runs the network without geometry reconstruction. It still advances the recurrent dynamics.

## Baking and reference solvers {#bake}

`cynch/bake/baker.hpp` exposes `makeBakeConfig`, `bake`, `evaluateModel`, `BakeConfig`, `BakeReport` and `EvalReport`. Reports separate simulation, PCA, training and evaluation durations, explained variance and unseen-sequence error.

`cynch/core/xpbd.hpp` and `cynch/vk/vk_xpbd.hpp` expose the reference solvers; `cynch/core/collision.hpp` provides capsule distance and projection helpers. Read the corresponding public headers for the complete declarations and ownership comments. This manual presents public contracts and selected signatures, rather than implementation listings.

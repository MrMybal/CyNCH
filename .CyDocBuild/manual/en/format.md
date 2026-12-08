---
id: format
title: The .cynch model format
description: Container version, section roles and validation rules for saved models.
section: Integration
parent: runtime
order: 50
revision: 1
---

## Container {#container}

CyNCH 0.1.0 writes **format version 1**, little-endian. The format version is separate from the library version. Use the public load/save APIs instead of serializing native C++ structs yourself.

The header occupies 64 bytes and begins with `CYNCH\0\r\n`. It contains version, flags, section count, header size, total size and header/payload CRC32 values. Each section-table entry occupies 32 bytes and records its tag, flags, offset, byte count and CRC32. Payloads are aligned to 64 bytes. The reader's current file-size limit is 2 GiB.

## Sections {#sections}

| Tag | Payload |
| --- | --- |
| `META` | Model kind, dimensions, driver count, nominal dt, collision and strand parameters, quality metrics |
| `NORM` | Feature mean/std, coefficient scales and rest state |
| `MEAN` | FP32 mean geometry in the attachment-bone frame |
| `BASE` | FP16 PCA basis, `[point][component] × (x,y,z,0)` |
| `TOPO` | Cloth/scalp triangles and pinned-point indices |
| `RIG ` | Training rig's bone-local collider definitions; trailing space belongs to the tag |
| `NNET` | Serialized CyNNL network, with its own version and CRC checks |

Loading rejects unsupported magic/version, corrupt CRCs, missing sections, invalid ranges, overlap and inconsistent dimensions. A valid checksum establishes file consistency; it does not establish runtime motion quality. Keep validation error and PCA explained variance with your asset-selection criteria.

## Runtime ownership {#ownership}

`loadModel()` returns a model owning its arrays. A session retains a `shared_ptr<const NchModel>`. CPU and GPU sessions can use the same validated source model; Vulkan creation uploads its weights, basis and topology to GPU buffers. Do not edit the model while sessions use it.

# CyNCH 0.1.0

[Français](VERSION.fr.md) · [README](README.md)

## Availability

Source distribution. No Alpha, Beta or Stable maturity designation is currently declared. This version uses CyNNL 0.4.0; its manual uses the separate CyDoc 0.2.0 reader. No prebuilt CyNCH download is linked.

## Included

- C++20 CPU runtime, clean-room XPBD, PCA, collisions and version-1 `.cynch` persistence.
- Recurrent training and unseen-sequence evaluation, procedural cloth/hair baking CLI with CPU and optional GPU backends.
- Vulkan sessions for multiple characters, GPU XPBD, embedded Slang SPIR-V, hair reconstruction and timing/OBJ tools.
- CPU and Vulkan test suites, Windows/Linux CI configuration, English/French README and offline manual.

## Known limitations

- Recorded cloth error is 12.1 cm mean for `ci` GPU and 8.6 cm for `tiny` GPU on unseen motions; the model remains far above its PCA floor.
- Sustained side-wind response is underestimated (about 5 cm versus 36 cm for XPBD in the dedicated test).
- Full `balanced` training quality and AMD performance have not been measured. Timings are existing RTX 3090 measurements and are not hardware-independent guarantees.
- CPU/GPU XPBD trajectories diverge slowly due to floating-point ordering. The measurement machine did not have Vulkan validation layers.
- The CLI bakes procedural assets; custom asset ingestion is a host integration task. Vulkan execution requires host-owned context setup, enabled features and synchronization.

See the [full measurements and conditions](Documentation/Documentation.html#/en/performance). Report reproducible problems in [GitHub Issues](https://github.com/MrMybal/CyNCH/issues); no issue numbers or absence of bugs are implied here.

---
id: runtime
title: Intégrer une session d'exécution
description: Charger un modèle, fournir les entrées monde et gérer l'exécution CPU ou Vulkan appartenant à l'hôte.
section: Intégration
order: 30
sourceRevision: 1
---

## Charger et exécuter sur CPU {#cpu}

Inclure `cynch/core/format.hpp`, `cynch/core/cpu_session.hpp`, `<memory>`, `<utility>` et `<stdexcept>`, puis lier `cynch::core`. Vérifier chaque `Result` ou `Status` avant d'accéder à sa valeur :

```cpp
auto loaded = cynch::loadModel("cape.cynch");
if (!loaded.ok()) throw std::runtime_error(loaded.status().message);
auto model = std::make_shared<cynch::NchModel>(std::move(loaded.value()));
auto created = cynch::CpuNchSession::create(model);
if (!created.ok()) throw std::runtime_error(created.status().message);
auto session = std::move(created.value());

// À chaque frame simulée, avec les entrées de l'hôte :
cynch::FrameInput frame{bones, forces, colliders, dt};
auto status = session.step(frame);
if (!status.ok()) throw std::runtime_error(status.message);
// Lire positions()/normals(), ou strandPositions()/strandTangents().
```

`bones`, `forces`, `colliders` et `dt` viennent de l'hôte. Le stockage doit rester valide pendant l'appel. Fournir exactement `model->meta.driverBoneCount` os moteurs dans l'ordre de l'entraînement. Les sessions conservent l'état récurrent : créer une fois, avancer à chaque frame et appeler `reset()` après téléportation ou réapparition. `deriveBoneVelocities(previous, current, dt)` dérive les vitesses si seules les poses sont disponibles.

## Enregistrer l'exécution GPU {#gpu}

Inclure `cynch/vk/vk_session.hpp` et lier `cynch::vk`. Créer un `VkContext` CyNNL compatible à partir des objets Vulkan de l'hôte et des fonctionnalités nécessaires activées. La création utilise une fois la queue et le pool fournis pour charger le modèle. L'exemple poursuit avec le `model` chargé ci-dessus :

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

L'hôte fournit `ctx`, `queue`, `pool`, un command buffer `cmd` en cours d'enregistrement, les compteurs et les entrées par personnage. Ne pas réécrire un slot d'entrée avant la fin de son travail GPU. Les slots partagent la géométrie de sortie et l'état récurrent : sérialiser leurs écritures compute et protéger les chevauchements de rendu/lecture. L'hôte soumet le command buffer et assure la synchronisation entre écritures compute et lectures vertex/shader, avec les transferts de propriété entre queues nécessaires. La session ne soumet pas chaque frame à sa place.

Appeler `resetInstance(i)` pour que le prochain `setInput` redémarre le personnage au repos. Une session exécute les instances d'un seul modèle partagé. Les sorties sont des buffers storage/vertex de valeurs `float32 xyz` : `[instance][point][xyz]` ou `[instance][strand][point][xyz]`. Utiliser `positionsOf(i)` ou `strandPositionsOf(i)` pour les vues d'une instance.

## Choisir les sorties et la précision {#outputs}

Le tissu fournit les positions et normales lissées pondérées par l'aire. Les cheveux fournissent les positions/tangentes des guides, et éventuellement celles des mèches interpolées. `renderStrandCount` remplace le nombre de mèches du modèle ; `computeStrands=false` désactive leur génération. Les collisions utilisent quatre passes par défaut ; les points épinglés restent exactement attachés.

Le descripteur CPU utilise l'inférence FP32 par défaut. Choisir `CpuPrecisionMode::Fp16Emulated` de CyNNL pour comparer avec le chemin GPU FP16. Les tolérances de parité et la divergence XPBD à long terme figurent dans les [performances](doc:performance#parity).

L'implémentation GPU refuse actuellement plus de 32 points par guide et les dimensions de features/état dépassant sa capacité compilée. Vérifier le statut retourné plutôt que supposer tout modèle CPU compatible GPU.

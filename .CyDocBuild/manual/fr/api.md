---
id: api
title: Référence de l'API publique
description: En-têtes, types publics essentiels, appels des sessions et points d'entrée des fichiers modèles.
section: Intégration
parent: runtime
kind: api
order: 40
sourceRevision: 1
---

## Entrées {#inputs}

En-tête : `cynch/core/types.hpp`.

| Type / fonction | Contrat |
| --- | --- |
| `BoneState` | Position monde, rotation quaternion, vitesse linéaire (m/s) et angulaire (rad/s) |
| `Capsule` | Extrémités monde `a`, `b` et rayon ; `a == b` décrit une sphère |
| `ExternalForces` | Vitesse du vent monde, turbulence et accélération de gravité |
| `FrameInput` | Spans d'os/collisionneurs, forces et `dt` fini strictement positif |
| `deriveBoneVelocities(prev, cur, dt)` | Renseigne les vitesses courantes à partir des différences de poses |

## Persistance du modèle {#model}

En-tête : `cynch/core/format.hpp`. `NchModel` contient les métadonnées, statistiques des features, état de repos, moyenne, base FP16, topologie, collisionneurs du rig et réseau CyNNL. Partager un modèle validé et immuable entre les sessions.

```cpp
cynch::Result<cynch::NchModel> cynch::loadModel(const std::filesystem::path& path);
cynch::Status cynch::saveModel(const cynch::NchModel& model, const std::filesystem::path& path);
cynch::Result<cynch::NchModel> cynch::deserializeModel(std::span<const uint8_t> bytes);
cynch::Result<std::vector<uint8_t>> cynch::serializeModel(const cynch::NchModel& model);
```

Les erreurs retournent un statut avec code et message. Le conteneur valide bornes, dimensions et CRC ; `saveModel` écrit un fichier temporaire puis le renomme. La [page du format](doc:format#sections) décrit les données versionnées.

## Session CPU {#cpu}

En-tête : `cynch/core/cpu_session.hpp`. Les signatures suivantes sont dans le namespace `cynch` ; `create` est statique :

```cpp
Result<CpuNchSession> CpuNchSession::create(
    std::shared_ptr<const NchModel> model, const CpuSessionDesc& desc);
Status CpuNchSession::step(const FrameInput& input);
void CpuNchSession::reset();
```

Le descripteur vaut `{}` s'il est omis dans `create()`. `stepDynamics()` et `reconstruct()` proposent une forme séparée pour les outils. Des spans en lecture seule exposent géométrie, coefficients et état. `nonFiniteResets()` compte les réinitialisations dues à une sortie récurrente non finie. Les vues désignent le stockage de la session et changent aux pas suivants.

## Session Vulkan {#gpu}

En-tête : `cynch/vk/vk_session.hpp`, namespace `cynch::vk` ; `create` est statique :

```cpp
Result<VkNchSession> VkNchSession::create(
    const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool,
    std::shared_ptr<const NchModel> model, const VkNchSessionDesc& desc);
Status VkNchSession::setInput(uint32_t frameSlot, uint32_t instance, const FrameInput& input);
Status VkNchSession::recordStep(VkCommandBuffer cmd, uint32_t frameSlot, uint32_t instanceCount);
void VkNchSession::resetInstance(uint32_t instance) noexcept;
```

Le descripteur vaut `{}` s'il est omis. Les `cynnl::vk::BufferSlice` retournés désignent le stockage de la session. Garder session/contexte en vie jusqu'à la fin des usages GPU. `recordDynamicsOnly()` exécute ou mesure le réseau sans reconstruire la géométrie ; il fait néanmoins avancer l'état récurrent.

## Bake et solveurs de référence {#bake}

`cynch/bake/baker.hpp` expose `makeBakeConfig`, `bake`, `evaluateModel`, `BakeConfig`, `BakeReport` et `EvalReport`. Les rapports séparent durées de simulation, PCA, entraînement et évaluation, variance expliquée et erreur sur séquences jamais vues.

`cynch/core/xpbd.hpp` et `cynch/vk/vk_xpbd.hpp` exposent les solveurs de référence ; `cynch/core/collision.hpp` fournit les fonctions de distance/projection sur capsules. Lire les en-têtes publics correspondants pour les déclarations complètes et contrats de propriété. Ce manuel présente les contrats publics et certaines signatures, sans lister les implémentations.

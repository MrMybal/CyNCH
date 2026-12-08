# CyNCH — Conception (Cy Neural Cloth / Hair)

CyNCH remplace les itérations XPBD d'un vêtement ample ou d'une chevelure par un **MLP récurrent
CyNNL 0.4.0 dans un espace réduit PCA**, suivi d'une **reconstruction GPU Slang** (sommets ou
mèches), d'une **projection de collisions analytiques** (capsules / sphères) et du calcul des
normales / tangentes, entièrement en VRAM. Un **solveur XPBD clean-room** (CPU + GPU) sert de
référence, de générateur de données d'entraînement et de base de comparaison des benchmarks.

Licence MIT. Seule dépendance interne : CyNNL 0.4.0 (`../CyNNL`, jamais modifié).

---

## 1. Arborescence

```
CyNCH/
├── CMakeLists.txt              cynch_core, cynch_bake, cynch-bake, tests, bench, install
├── CMakePresets.json           cpu-release/debug (Vulkan OFF), vk-release/debug
├── cmake/ImportCyNNL.cmake     add_subdirectory(${CYNNL_DIR}) ou find_package(CyNNL 0.4 CONFIG)
├── cmake/CyNCHConfig.cmake.in
├── include/cynch/
│   ├── version.hpp.in
│   ├── core/  math.hpp types.hpp collision.hpp rig.hpp xpbd.hpp pca.hpp features.hpp
│   │          format.hpp cpu_session.hpp obj.hpp
│   ├── bake/  dataset.hpp trainer.hpp baker.hpp
│   └── vk/    gpu_types.hpp shader_source.hpp vk_session.hpp vk_xpbd.hpp
├── src/core/ src/bake/ (baker_gpu.* : backend GPU privé) src/vk/ (CMakeLists.txt + programs.inc)
├── shaders/public/cynch.slang                 module public (`import cynch;`)
├── shaders/kernels/cynch_dynamics_step.slang  MLP récurrent coopératif (un groupe de 64 threads / personnage)
├── shaders/kernels/cynch_cloth_reconstruct.slang (passes RECONSTRUCT / TRINORMALS / NORMALS)
├── shaders/kernels/cynch_hair_reconstruct.slang  (passes TANGENTS / STRANDS)
├── shaders/kernels/cynch_xpbd.slang               (passes AERO / PREDICT / SOLVE / COLLIDE / FINALIZE)
├── shaders/kernels/cynch_train_rollout.slang      (passes INIT / PREPARE / LOSS / REDUCE)
├── tests/cpu/  tests/vulkan/  bench/
└── .github/workflows/ci.yml
```

## 2. Cibles CMake

| Cible | Alias | Contenu | Dépendances |
| --- | --- | --- | --- |
| `cynch_core` | `cynch::core` | C++20 pur, zéro Vulkan : maths, collisions, rig procédural, XPBD CPU tissu + cheveux (coloration de contraintes), Randomized SVD/PCA, features, format `.cynch` + CRC32, `CpuNchSession` | `cynnl::core` |
| `cynch_bake` | `cynch::bake` | génération de séquences XPBD, PCA, entraînement récurrent *multi-step rollout + noise injection*, évaluation (erreur cm) ; backend GPU (`VkXpbdSolver` par lots + entraînement `VkNetwork` split API) si `cynch::vk` et `cynnl::vk_headless` | `cynch::core` (+ `cynch::vk`) |
| `cynch-bake` | — | CLI `--backend auto\|gpu\|cpu --type cloth\|hair --preset ci\|tiny\|balanced` (+ `--pipeline-cache`, `--dump-obj`) | `cynch::bake` |
| `cynch_vk` | `cynch::vk` | `VkNchSession`, `VkXpbdSolver`, SPIR-V embarqué / `IShaderBinarySource` | `cynch::core`, `cynnl::vk` |
| `cynch-tests-cpu` | — | CI headless | `cynch::bake` |
| `cynch-tests-vulkan` | — | parité CPU/GPU, bake GPU | `cynch::vk`, `cynnl::vk_headless` |
| `cynch-bench` | — | XPBD vs CyNCH, dumps `.obj` | `cynch::vk`, `cynnl::vk_headless` |

`-DCYNCH_ENABLE_VULKAN=OFF` construit uniquement `cynch::core`, `cynch::bake` (CPU), `cynch-bake`
et `cynch-tests-cpu` : ni Vulkan ni Slang ne sont requis.

## 3. API neutre (aucun couplage moteur)

Unités : mètres, secondes. Aucun axe « haut » n'est supposé : la gravité est une entrée.

```cpp
namespace cynch {
struct Vec3 { float x, y, z; };
struct Quat { float x, y, z, w; };
struct BoneState {            // monde
    Vec3 position; Quat rotation;
    Vec3 linearVelocity;      // m/s
    Vec3 angularVelocity;     // rad/s
};
struct Capsule { Vec3 a, b; float radius; };     // sphère : a == b
struct ExternalForces { Vec3 wind; float turbulence; Vec3 gravity; };
struct FrameInput {
    std::span<const BoneState> bones;   // model.driverBoneCount() os ; os 0 = os d'attache
    ExternalForces forces;
    std::span<const Capsule> colliders; // monde
    float dt;                           // 1/60 nominal
};
// Dérive vitesses linéaires / angulaires par différences finies entre deux poses.
void deriveBoneVelocities(std::span<const BoneState> prev, std::span<BoneState> cur, float dt);

class NchModel;                     // .cynch chargé (immuable, partageable)
class CpuNchSession {               // référence CPU
    static Result<CpuNchSession> create(std::shared_ptr<const NchModel>, const CpuSessionDesc&);
    void reset();
    Status step(const FrameInput&);
    std::span<const Vec3> positions();   // sommets (Cloth) ou points guides (Hair)
    std::span<const Vec3> normals();     // Cloth
    std::span<const Vec3> tangents();    // Hair (guides)
    std::span<const Vec3> strandPositions(), strandTangents(); // Hair, mèches rendues
    std::span<const float> coefficients(), state();
};
namespace vk {
class VkNchSession {                // N instances (personnages), tout en VRAM, non propriétaire
    static Result<VkNchSession> create(const cynnl::vk::VkContext&, VkQueue, VkCommandPool, // upload unique
                                       std::shared_ptr<const NchModel>, const VkNchSessionDesc&);
    Status setInput(uint32_t frameSlot, uint32_t instance, const FrameInput&); // hôte : features (code CPU)
    void resetInstance(uint32_t instance);                                     // téléportation, respawn
    Status recordStep(VkCommandBuffer, uint32_t frameSlot, uint32_t instanceCount);
    Status recordDynamicsOnly(VkCommandBuffer, uint32_t frameSlot, uint32_t instanceCount);
    cynnl::vk::BufferSlice positionsBuffer(), normalsBuffer(), tangentsBuffer(),
                           strandPositionsBuffer(), strandTangentsBuffer(), positionsOf(i), ...;
};
class VkXpbdSolver;                 // référence XPBD GPU, M instances d'une même topologie
}
}
```

Conventions CyNNL 0.4.0 respectées : `ExternalVkContext` / `VkContext` non propriétaire,
`IParallelExecutor` (tout le CPU passe par `cynnl::parallelFor`), `setHostAllocator` (les gros
tableaux longue durée sont des `cynnl::Vector<T>`), `SpirvLibrary` / `IShaderBinarySource` (aucune
compilation à l'exécution), contrat d'évaluation inline FP16 de CyNNL (`InlineEvalDescBuffer`,
`inlineInferBindings`, `cynnlInlineEncodeFp16`, `CynnlLayerDesc`), flags Slang
`-profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name`.

**Évaluation coopérative du MLP.** `cynnlEvalInline` évalue un échantillon par thread : pour un
MLP 64×3 (~15 k multiplications-additions) un seul personnage coûte alors ~0,29 ms de latence sur
RTX 3090. `cynch_dynamics_step` lance un groupe de 64 threads par personnage : l'encodage passe
par `cynnlInlineEncodeFp16`, puis chaque thread calcule un neurone de sortie par couche en lisant
les mêmes descripteurs de couches et paramètres FP16 que l'évaluateur CyNNL, avec le même ordre
d'accumulation (biais, puis paires de demi-flottants). Les sorties sont **bit-identiques** à
`cynnlEvalInline` (vérifié par les tests de parité) et le coût tombe à ~0,026 ms.

**Cache de pipelines.** La création d'un `VkNetwork` d'entraînement compile une quinzaine de
pipelines CyNNL (40 à 50 s sur le pilote NVIDIA de la machine de mesure, à chaque processus). Le bake GPU
accepte un `VkPipelineCache` persistant (`BakeConfig::pipelineCachePath`, `--pipeline-cache`,
variable `CYNCH_PIPELINE_CACHE`) : ~0,3 s ensuite.

## 4. Modèle dynamique réduit

### Espace réduit
Les positions sont exprimées dans le **repère de l'os d'attache** (bassin pour la cape, tête pour
les cheveux). Sur `N` frames XPBD : moyenne `μ ∈ R^D`, base `U ∈ R^{D×K}` par Randomized SVD,
écarts-types `σ_k`. Coefficients normalisés `ĉ_k = U_kᵀ(x − μ) / σ_k`.

### Réseau (CyNNL, encodage Identity, MLP 64×2 / 64×3)
Entrées (normalisées par moyenne / écart-type du jeu d'entraînement, puis bornées à ±6) :

| Bloc | Dim |
| --- | --- |
| os 0 : vitesse, accélération, vitesse angulaire, accélération angulaire (repère local) | 12 |
| os b ≥ 1 : axes Y et Z de l'os dans le repère de l'os 0 (orientation relative complète) | 6 par os |
| gravité locale, **vent relatif** `(vent − vitesse de l'os 0)` local, turbulence | 7 |
| état `z_{t−1}`, `z_{t−2}` (premières `Z` composantes de `ĉ`) | 2Z |

Os moteurs : cape = {bassin, jambe gauche, jambe droite} ; cheveux = {tête, bassin} (le bassin
porte l'orientation du torse, donc des épaules et du cou sur lesquels les cheveux reposent).
Le vent est relatif à l'os d'attache : avec le vent absolu le modèle confondait « courir » et
« vent de face » et réagissait à l'envers à un vent latéral.

Sortie : `K` valeurs brutes `y`. **Bornage doux** : `ĉ = B·tanh(y / B)` (B = 4 σ).
État récurrent : `z_t = ĉ[0:Z]`. Les cibles d'entraînement sont `B·atanh(ĉ*/B)` : le bornage
est l'inverse exact de la cible, il ne biaise pas les valeurs usuelles.

### Stabilité sur rollouts infinis
1. **Borne par construction** : `ĉ ∈ (−B, B)^K` quelles que soient les entrées ⇒ l'état vit dans un
   compact, la reconstruction est bornée par `|x − μ| ≤ B Σ σ_k |U_k|`. Aucune divergence possible.
2. **Entrées bornées** (normalisation + clamp ±6) et garde NaN/Inf (remise à l'état de repos).
3. **Multi-step rollout noise injection** : à chaque pas d'optimisation on tire des fenêtres
   `(séquence, t0)` ; `z_{t0−1}, z_{t0−2}` = vérité terrain + bruit gaussien ; puis `R` pas où le
   réseau consomme **ses propres prédictions** (détachées) ; perte à chaque pas contre la vérité
   terrain. Curriculum `R : 1 → 16` sur les 40 premiers % des pas. Le modèle apprend à corriger
   ses propres dérives. Le cahier des charges suggérait 4–8 pas ; mesuré sur le preset `ci`, `R = 4`
   donnait un modèle **moins bon que la pose de repos rigide** (21 cm contre 15 cm : biais
   d'exposition sur les rollouts longs), `R = 16` passe à 12,8 cm contre 22 cm.
4. **Perte pondérée** `Σ w_k (y_k − y*_k)²` avec `w_k` croissant avec `σ_k²` (≈ erreur en espace
   sommets) via `CpuNetwork::trainStepFromOutputGrad` / `VkNetwork::recordTrainBackward`.
5. Poids **EMA** pour l'inférence.
6. **Diversité des données** : 64 séquences d'entraînement (course + demi-tours, rafales, arrêts,
   mélange) valent mieux qu'un réseau plus large ; l'écart de généralisation est la limite
   principale à faible budget.

Le même algorithme existe sur CPU (`trainCpu`, `CpuNetwork::trainStepFromOutputGrad`) et sur GPU
(`cynch_train_rollout.slang` + `VkNetwork::recordTrainForward` / `recordTrainBackward`, fenêtres
tirées sur l'hôte, bruit par hachage, réduction de perte en ordre fixe, `deterministicReductions`) :
deux bakes GPU successifs donnent le même modèle.

## 5. Reconstruction (CPU = GPU)

* **Cloth** : `x = R₀(μ + Σ ĉ_k σ_k U_k) + p₀` (base FP16), sommets épinglés forcés à leur position
  d'attache exacte, projection capsules/sphères (4 passes), normales lissées pondérées par l'aire
  (CSR sommet → triangles).
* **Hair** : même reconstruction pour les `G × P` points guides (racines épinglées) ; puis
  `S` mèches rendues : triangle du cuir chevelu + barycentriques déterministes (hash), clumping
  vers le guide le plus proche, frisure hélicoïdale déterministe, projection tête/épaules,
  tangentes par segment.

## 6. XPBD de référence (clean-room)

Pas de 1/60 s, `S` sous-pas (8 par défaut, 6 pour `ci`), `I = 2` itérations. Contraintes de
distance (stretch), de courbure (distance « saut d'un sommet »), attaches (masse inverse nulle,
cible interpolée par sous-pas), **attaches longue portée (LRA)** unilatérales : géodésiques
(Dijkstra sur la grille 8-voisins depuis la rangée épinglée) pour la cape, racine → point k pour les
cheveux ; vent aérodynamique (traînée + portance par triangle, traînée perpendiculaire par
segment), collisions capsules/sphères avec friction **projetées à la fin de chaque itération**
(et non une seule fois par sous-pas : le conflit collision / longueur étirait les mèches). Les contraintes
sont **colorées** (glouton déterministe) : chaque couleur est résolue en parallèle sans conflit
sur CPU (`parallelFor`) comme sur GPU (un dispatch par couleur) ; résultat indépendant du nombre
de threads.

Assets procéduraux : cape 384 (`ci`) / 4k (`tiny`) / 12k (`balanced`) sommets, 10k–50k pour les
benchmarks (bassin + jambes + torse en capsules) ; chevelure 32 / 128 / 256 guides × 10–16 points →
4k / 50k / 100k mèches rendues (tête + cou + épaules).

| Preset | Cape | Cheveux | Séquences × frames | K / Z | MLP | Pas × lot |
| --- | --- | --- | --- | --- | --- | --- |
| `ci` | 16×24 | 32 guides × 10 | 64 × 240 | 16 / 8 | 32×2 | 2500 × 64 |
| `tiny` | 64×64 | 128 × 12 | 64 × 400 | 32 / 12 | 64×2 | 6000 × 256 |
| `balanced` | 96×128 | 256 × 16 | 24 × 500 | 48 / 16 | 64×3 | 10000 × 256 |

## 7. Format `.cynch` (version 1)

Petit-boutiste. En-tête 64 octets (`"CYNCH\0\r\n"`, `formatVersion`, `flags`, `sectionCount`,
`headerSize`, `totalFileSize`, `payloadCrc32`, `headerCrc32`), table de sections de 32 octets
(`tag`, `flags`, `offset`, `byteSize`, `crc32`), charges alignées sur 64 octets.

| Tag | Contenu |
| --- | --- |
| `META` | type (Cloth/Hair), nombre de points, `G`, `P`, `K`, `Z`, os moteurs, dims, borne B, dt, marge collision, paramètres mèches |
| `NORM` | moyenne / écart-type des features, `σ_k`, état de repos |
| `MEAN` | `μ` FP32 (repère local) |
| `BASE` | base PCA FP16, `[point][k] × (x, y, z, 0)` |
| `TOPO` | triangles (Cloth) ou triangles du cuir chevelu (Hair), indices épinglés |
| `RIG ` | collisionneurs d'entraînement (os, extrémités locales, rayon) |
| `NNET` | réseau CyNNL sérialisé (`.cynnl`, lui-même protégé par CRC32) |

Le lecteur refuse : magie / version inconnues, CRC faux, sections manquantes, hors bornes ou
chevauchantes, dimensions incohérentes entre sections. `cynch::core` n'inclut aucun en-tête Vulkan.

## 8. Plan de livraison (réalisé)

* **Phase 1** — `cynch::core` + `cynch::bake` CPU + `cynch-tests-cpu` + CI.
* **Phase 2** — `cynch::vk` : shaders Slang, `VkNchSession` (dynamique + Cloth + Hair 100k mèches),
  `VkXpbdSolver`, entraînement GPU (`VkNetwork` split API + kernels de rollout), parité CPU/GPU.
* **Phase 3** — `cynch-bench` (XPBD 16 itérations vs CyNCH, 10k/50k sommets, 1/16 personnages ;
  cheveux 50k/100k mèches), dumps `.obj`, `README.md`.

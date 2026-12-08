# CyNCH — Cy Neural Cloth / Hair

Bibliothèque C++20 + Slang + Vulkan 1.3, indépendante de tout moteur, qui remplace la simulation
XPBD d'une cape (tissu ample) ou d'une chevelure (mèches haute densité) par un **MLP récurrent
CyNNL dans un espace réduit PCA**, suivi d'une reconstruction GPU (sommets / mèches), d'une
projection sur des collisionneurs analytiques et du calcul des normales / tangentes, le tout en
VRAM. Un solveur **XPBD clean-room** (CPU et GPU) sert de référence, de générateur de données et de
base de comparaison.

* Licence MIT, implémentation clean-room. Zéro Python / PyTorch / CUDA.
* Unique dépendance : **CyNNL 0.4.0** (`../CyNNL`, consommée sans modification par
  `add_subdirectory(${CYNNL_DIR})` ou `find_package(CyNNL 0.4 CONFIG)`).
* API neutre : pose + vitesses des os moteurs, vent / turbulence / gravité, capsules et sphères
  en entrée ; buffers Vulkan de sommets / mèches en sortie. Aucun couplage avec Cyphys, CyKine,
  CyNSDF ou Cyveyl.
* Mode CPU seul (`-DCYNCH_ENABLE_VULKAN=OFF`) pour la CI headless : bake, runtime de référence et
  tests complets sans Vulkan ni Slang.

La conception détaillée (features, stabilité, XPBD, format) est dans [docs/DESIGN.md](docs/DESIGN.md).

## Construire

```sh
# CPU seul (aucun SDK Vulkan / Slang)
cmake --preset cpu-release -DCYNNL_DIR=../CyNNL
cmake --build --preset cpu-release
ctest --preset cpu-release

# Vulkan + Slang (shaders compilés hors ligne et embarqués)
cmake --preset vk-release -DCYNNL_DIR=../CyNNL [-DCYNNL_SLANGC_PATH=<slangc>]
cmake --build --preset vk-release
ctest --preset vk-release
```

| Cible | Rôle |
| --- | --- |
| `cynch::core` | maths, collisions, rig + assets procéduraux, XPBD CPU, Randomized SVD, features, format `.cynch` (CRC32), `CpuNchSession` |
| `cynch::bake` | séquences XPBD, PCA, entraînement récurrent, évaluation ; backend GPU automatique |
| `cynch-bake` | CLI de bake |
| `cynch::vk` | `VkNchSession` (runtime GPU multi-personnages), `VkXpbdSolver`, SPIR-V embarqué |
| `cynch-tests-cpu`, `cynch-tests-vulkan` | tests doctest |
| `cynch-bench` | XPBD vs CyNCH (timestamps GPU), dumps `.obj` |

## Baker un modèle

```sh
cynch-bake --type cloth --preset tiny --backend auto --out cape.cynch
cynch-bake --type hair  --preset balanced --backend gpu --pipeline-cache build/pcache.bin --out hair.cynch
```

`--backend auto|gpu|cpu` (auto : GPU si un device Vulkan est utilisable), `--preset ci|tiny|balanced`,
`--steps`, `--frames`, `--sequences`, `--seed`, `--dump-obj <dir>`. Le bake simule des séquences
XPBD variées (course + demi-tours, rafales, arrêts, mélange), construit la base PCA, entraîne le
réseau avec rollouts multi-pas bruités, puis mesure l'erreur en cm contre XPBD sur des séquences
**jamais vues** (stockée dans le `.cynch`).

`--pipeline-cache <fichier>` : la création du réseau d'entraînement CyNNL compile une quinzaine de
pipelines, 40 à 50 s sur le pilote NVIDIA mesuré ; avec le cache, ~0,3 s aux bakes suivants.

## Utiliser un modèle

```cpp
#include <cynch/vk/vk_session.hpp>

auto model = std::make_shared<cynch::NchModel>(cynch::loadModel("cape.cynch").value());
cynch::vk::VkNchSessionDesc desc;
desc.maxInstances = 16;                         // personnages
auto session = cynch::vk::VkNchSession::create(ctx, queue, pool, model, desc).value();

// chaque frame (slot = frame % desc.maxFramesInFlight)
for (uint32_t i = 0; i < characters; ++i) {
    cynch::FrameInput in{bones[i], forces, colliders[i], dt}; // os moteurs (monde), vent, capsules
    session.setInput(slot, i, in);
}
session.recordStep(cmd, slot, characters);       // MLP récurrent + reconstruction + normales/mèches
// session.positionsBuffer() / normalsBuffer() / strandPositionsBuffer() : storage + vertex buffers
```

`CpuNchSession` offre la même API sur CPU (référence, outils, CI). La session ne possède ni
`VkInstance` ni `VkDevice` ni `VkQueue` (contexte externe CyNNL). Les vitesses des os peuvent être
dérivées des poses avec `deriveBoneVelocities`. `resetInstance(i)` repart de l'état de repos
(téléportation).

## Résultats mesurés

Machine : NVIDIA GeForce RTX 3090, Windows 10, MSVC 19.40, Release. **Aucune mesure AMD n'a été
faite** (pas de matériel disponible) : le banc est neutre vis-à-vis du fabricant, lancez
`cynch-bench` sur la cible.

### Coût GPU par frame (`cynch-bench`, médiane de 120 frames, timestamps Vulkan)

Cape (cloth), ms :

| Sommets | Personnages | XPBD 16 it | XPBD config. bake 8×2 | CyNCH | dont réseau | Accélération vs XPBD 16 it |
|---:|---:|---:|---:|---:|---:|---:|
| 10 000 | 1 | 0,481 | 0,562 | 0,054 | 0,025 | 8,8× |
| 10 000 | 16 | 1,73 | 2,00 | 0,112 | 0,026 | 15,5× |
| 50 176 | 1 | 0,815 | 0,910 | 0,091 | 0,026 | 8,9× |
| 50 176 | 16 | 8,43 | 10,49 | 0,833 | 0,026 | 10,1× |

Cheveux, 16 points par mèche, ms (XPBD simule chaque mèche ; CyNCH : 256 guides + interpolation) :

| Mèches | Personnages | XPBD 16 it | CyNCH | dont réseau | Accélération |
|---:|---:|---:|---:|---:|---:|
| 50 000 | 1 | 4,67 | 0,285 | 0,025 | 16,4× |
| 50 000 | 16 | 70,70 | 3,41 | 0,025 | 20,7× |
| 100 000 | 1 | 9,19 | 0,458 | 0,025 | 20,1× |
| 100 000 | 16 | 145,08 | 6,72 | 0,025 | 21,6× |

* « CyNCH » = MLP récurrent + reconstruction FP16 + 4 passes de collision + normales lissées (cape)
  ou tangentes + 50k/100k mèches interpolées avec clumping, frisure, collisions et tangentes
  (cheveux). Le calcul des features sur l'hôte coûte ~1 µs par personnage (colonne non reproduite).
* Les modèles de chronométrage sont des bakes GPU courts aux résolutions du banc avec les tailles
  du preset `balanced` (K = 48, MLP 64×3) ; le coût d'une frame ne dépend pas des poids.
* XPBD 16 it = 1 sous-pas × 16 itérations ; « config. bake » = 8 sous-pas × 2 itérations, la
  configuration qui produit les données d'entraînement.
* D'un lancement à l'autre les temps varient d'environ ±15 % (fréquences du GPU) ; les
  accélérations restent dans les mêmes ordres de grandeur.
* Le réseau est évalué de façon coopérative (64 threads par personnage, bit-identique à
  `cynnlEvalInline`) : 0,026 ms au lieu de 0,288 ms en un thread par personnage.

### Qualité contre XPBD (séquences jamais vues)

Erreur moyenne par point, en cm, sur les séquences de validation (le modèle tourne en boucle
fermée sur toute la séquence, depuis l'état de repos) :

| Bake | Cape : CyNCH / pose rigide / plancher PCA | Cheveux : CyNCH / pose rigide / plancher PCA |
| --- | --- | --- |
| `ci` CPU (64 × 240 frames, 2500 pas) | 12,8 / 22,0 / 3,1 | 3,6 / 5,2 / 2,1 |
| `ci` GPU | 12,1 / 21,7 / 3,2 | 3,9 / 5,2 / 2,1 |
| `tiny` GPU (64 × 400 frames, 6000 pas, ~2 min) | 8,6 / 17,5 / 1,5 | 3,8 / 5,7 / 2,3 |

La « pose rigide » est la position de repos attachée à l'os (ce que donnerait un skinning sans
simulation) ; le plancher PCA est l'erreur de la meilleure reconstruction possible dans la base.

Durées du bake `ci` de la cape (RTX 3090 / CPU 24 threads logiques de la même machine) : simulation
XPBD 0,7 s GPU contre 13–14 s CPU ; entraînement 7,5 s GPU (avec cache de pipelines) contre 14–26 s
CPU selon la charge de la machine. Avec un réseau aussi petit (lot de 64), l'entraînement GPU est
limité par la latence des ~10 dispatchs de chaque pas de rollout, pas par le calcul.

### Parité CPU / GPU (`cynch-tests-vulkan`)

| Comparaison | Écart mesuré | Seuil du test |
| --- | --- | --- |
| Coefficients, 1re frame (GPU FP16 vs CPU `Fp16Emulated`) | 1,4·10⁻³ | 2·10⁻² (tolérance CyNNL) |
| Cape, 180 frames en boucle fermée | moyenne 0,16 mm, max 1,7 mm | 5 mm / 5 cm |
| Cheveux : guides / 4096 mèches | 0,03 mm / 0,02 mm en moyenne | 3 mm / 5 mm |
| XPBD GPU vs CPU, 10 premières frames | 0,011 mm | 1 mm |
| Instances groupées vs sessions séparées | bit-identique | bit-identique |

## Limites connues

* L'erreur de la cape reste élevée en valeur absolue (12 cm en `ci`, 8,6 cm en `tiny`, en moyenne
  sur des mouvements très vifs) : le modèle bat nettement la pose rigide mais reste loin du
  plancher PCA. Le preset `balanced` n'a pas été mesuré. L'écart de généralisation domine ; plus de séquences aide davantage qu'un réseau plus large.
* Le modèle sous-estime l'amplitude de la réponse à un vent latéral stationnaire (déplacement de
  5 cm contre 36 cm pour XPBD sur le test dédié) ; le sens est correct.
* Trajectoires XPBD GPU et CPU identiques au début, puis divergence chaotique lente (2,3 cm en
  moyenne sur 3 s de course avec demi-tours) : réordonnancements flottants uniquement.
* Pas de mesures AMD ; pas de couches de validation sur la machine de mesure (le job CI Lavapipe
  exécute les tests Vulkan avec `CYNNL_VK_VALIDATION=1` et échoue sur toute erreur de validation).

## Dumps `.obj`

```sh
cynch-bench --dump-meshes out/meshes --no-timing
```

Écrit `xpbd_cape.obj`, `cynch_cape.obj` (avec normales), `cynch_hair_guides.obj`,
`xpbd_hair_guides.obj` et `cynch_hair_strands.obj` (4096 mèches) pour la frame 150 d'une séquence
de validation, modèles `ci` bakés sur GPU (écart moyen à cette frame : cape 9,5 cm, cheveux 2,4 cm).

## Arborescence

```
include/cynch/{core,bake,vk}   API publique
src/core  src/bake  src/vk     implémentation (src/bake/baker_gpu.* : backend GPU privé)
shaders/public/cynch.slang     module Slang public (import cynch;)
shaders/kernels/               dynamique, reconstruction cape / cheveux, XPBD, rollouts d'entraînement
tests/cpu  tests/vulkan        doctest
bench/                         cynch-bench
docs/DESIGN.md                 conception
```

## Licence

MIT, voir [LICENSE](LICENSE).

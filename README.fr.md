<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/fr/overview">Manuel · HTML local</a><br>
      <a href="https://github.com/MrMybal/CyNCH">Dépôt</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>CyNCH</strong><br><sub>Cy Neural Cloth / Hair</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence de la bibliothèque</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.fr.md"><strong>CyNCH 0.1.0</strong></a><br><strong>Distribution source</strong></p>
      <p><sub>C++20 · CPU / Vulkan facultatif</sub></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNCH</h1>

Bibliothèque C++20 indépendante du moteur, destinée aux développeurs qui ajoutent des mouvements neuronaux de tissu et de cheveux à leur rendu. Un **MLP récurrent CyNNL 0.4.0 dans un espace réduit PCA** remplace les itérations XPBD ; la reconstruction GPU produit les sommets ou mèches, applique les collisions analytiques et calcule les normales ou tangentes.

> **Distribution source · 0.1.0**
>
> Compiler les sources et évaluer la qualité du mouvement pour votre usage. Consulter les [notes de version et limites connues](VERSION.fr.md). Aucun statut Alpha, Beta ou Stable n'est actuellement déclaré.

## Fonctionnement

Baker un modèle à partir de mouvements de référence variés, puis le piloter avec poses/vitesses des os, vent, turbulence, gravité, capsules et sphères. Le runtime CPU de référence sert aux outils sans affichage ; le runtime Vulkan conserve l'inférence et la reconstruction géométrique sur GPU. L'hôte possède son contexte Vulkan et soumet les frames.

Les solveurs XPBD CPU/GPU clean-room intégrés génèrent les données d'entraînement et servent de référence. La CLI utilise actuellement des capes et cheveux procéduraux ; vos propres assets demandent une intégration avec les API publiques de bake.

## Fonctionnalités

- **Tissu et cheveux** : sommets épinglés, guides, mèches interpolées, regroupement, frisure et projection de collisions.
- **CPU et Vulkan** : fonctionnement CPU seul sans Vulkan/Slang, runtime Vulkan 1.3/1.4 et bake GPU facultatifs, plusieurs personnages par session.
- **Entraînement et persistance** : SVD/PCA randomisée, rollouts récurrents bruités, évaluation sur mouvements jamais vus, fichiers `.cynch` versionnés avec CRC32.
- **Intégration au rendu** : interfaces publiques C++/Slang et buffers storage/vertex ; aucune dépendance Python, PyTorch ou CUDA.
- **Outils de comparaison** : benchmarks XPBD et exports OBJ de tissu/cheveux.

Les mesures existantes sur RTX 3090 indiquent 0,054 ms pour une cape de 10 000 sommets et 0,458 ms pour 100 000 mèches, avec un personnage. Ce sont des temps GPU historiques ; XPBD et la reconstruction par guides des cheveux ne font pas le même travail. L'erreur du tissu reste importante (8,6 cm en moyenne pour le bake GPU `tiny` enregistré) et le vent stationnaire est sous-estimé. Les [conditions, tableaux complets et limites de qualité](Documentation/Documentation.html#/fr/performance) figurent dans le manuel. Aucune mesure AMD n'est disponible.

---

## Installation

CyNCH est distribué sous forme de sources. Utiliser un compilateur C++20, **CMake 3.25+ pour les presets fournis**, Ninja et un checkout CyNNL 0.4.0. Le projet CMake lui-même exige au minimum 3.23. Sous Windows, utiliser un terminal développeur Visual Studio x64. Les configurations Linux CPU et Lavapipe figurent dans le [workflow CI](.github/workflows/ci.yml).

Cloner les dépôts côte à côte et sélectionner CyNNL 0.4.0 si sa branche courante est passée à une autre version :

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNCH.git
cd CyNCH
cmake --preset cpu-release -DCYNNL_DIR=../CyNNL
cmake --build --preset cpu-release --parallel
ctest --preset cpu-release
```

Ouvrir `Documentation/Documentation.html` depuis le checkout pour le manuel anglais/français avec recherche. Conserver tout le dossier adjacent `Documentation/DocData/`. La lecture n'exige ni serveur ni Node.js. GitHub affiche le fichier HTML comme source ; ouvrir le fichier téléchargé localement pour utiliser le lecteur.

## Sources, compilation et bibliothèques nécessaires

### Compilation Vulkan

Utiliser un device/pilote Vulkan compatible. CyNNL fournit l'intégration des en-têtes et du loader Vulkan, puis recherche ou télécharge un compilateur Slang épinglé ; la première configuration peut nécessiter le réseau.

```sh
cmake --preset vk-release -DCYNNL_DIR=../CyNNL
cmake --build --preset vk-release --parallel
ctest --preset vk-release
```

Choisir un compilateur avec `-DCYNNL_SLANGC_PATH=/path/to/slangc`. Les presets `cpu-debug` et `vk-debug` sont aussi disponibles. Consulter le [guide de compilation](Documentation/Documentation.html#/fr/build).

### Baker un modèle

```sh
./build/cpu-release/cynch-bake --type cloth --preset ci --backend cpu --out cape.cynch
./build/vk-release/cynch-bake --type hair --preset tiny --backend gpu --pipeline-cache build/pipelines.bin --out hair.cynch
```

Sous Windows, utiliser les `.exe` correspondants. Presets : `ci`, `tiny` (défaut), `balanced` ; backends : `auto` (défaut), `cpu`, `gpu`. Les [options de bake](Documentation/Documentation.html#/fr/baking/options) couvrent pas d'entraînement, séquences, graines et exports OBJ.

### Lier la bibliothèque

```cmake
set(CYNNL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../CyNNL" CACHE PATH "CyNNL checkout")
set(CYNCH_ENABLE_VULKAN OFF CACHE BOOL "")
set(CYNCH_BUILD_TESTS OFF CACHE BOOL "")
add_subdirectory(CyNCH)
target_link_libraries(my_app PRIVATE cynch::core)
```

| Cible | Rôle |
| --- | --- |
| `cynch::core` | Session CPU, maths, collisions, XPBD, PCA et fichiers modèles |
| `cynch::bake` | Jeux de données, entraînement et évaluation |
| `cynch::vk` | Sessions GPU et XPBD facultatifs |
| `cynch-bake` | CLI de bake |
| `cynch-bench` | Timestamps Vulkan et comparaisons OBJ |

Le [guide du runtime](Documentation/Documentation.html#/fr/runtime) explique le chargement avec vérification, l'état récurrent, la durée de vie des slots et la synchronisation Vulkan de l'hôte. En-têtes publics : `include/cynch/` ; module Slang : `shaders/public/cynch.slang`. `CYNCH_USE_INSTALLED_CYNNL=ON` et `CYNCH_INSTALL=ON` permettent un paquet CMake installé.

---

## Licence

CyNCH utilise la [licence MIT](LICENSE). Conserver les notices des dépendances applicables lors de la distribution du code ou du manuel généré complet.

| Bibliothèque · source | Licence · conditions | Utilisation / périmètre |
| --- | --- | --- |
| [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/LICENSE) | Runtime, réseau CPU/GPU et entraînement obligatoires |
| [doctest 2.4.11](https://github.com/doctest/doctest/tree/v2.4.11) | [MIT](https://github.com/doctest/doctest/blob/v2.4.11/LICENSE.txt) | Tests seulement |
| [Vulkan-Headers 1.4.309](https://github.com/KhronosGroup/Vulkan-Headers/tree/v1.4.309) | [Notices MIT / Apache-2.0](https://github.com/KhronosGroup/Vulkan-Headers/tree/v1.4.309/LICENSES) | En-têtes GPU facultatifs via CyNNL |
| [volk](https://github.com/zeux/volk/tree/vulkan-sdk-1.4.309.0) | [MIT](https://github.com/zeux/volk/blob/vulkan-sdk-1.4.309.0/LICENSE.md) | Loader Vulkan facultatif |
| [Slang 2026.23.1](https://github.com/shader-slang/slang/releases/tag/v2026.23.1) | [MIT et notices des composants](https://github.com/shader-slang/slang/blob/v2026.23.1/LICENSE) | Compilation des shaders seulement |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](.CyDocBuild/assets/licenses/CyDoc-LICENSE.txt) | Lecteur hors ligne généré et outils documentaires |
| [marked 17.0.6](https://github.com/markedjs/marked) | [MIT](.CyDocBuild/assets/licenses/marked-LICENSE.txt) | Compilation Markdown à la génération |
| [Prism 1.30.0](https://github.com/PrismJS/prism) | [MIT](.CyDocBuild/assets/licenses/Prism-LICENSE.txt) | Coloration du code à la génération |
| [esbuild 0.25.12](https://github.com/evanw/esbuild) | [MIT](.CyDocBuild/assets/licenses/esbuild-LICENSE.txt) | Assemblage du lecteur à la génération |

## Références

- [Manuel · ouvrir localement](Documentation/Documentation.html#/fr/overview)
- [Notes de version et limites connues](VERSION.fr.md)
- [Dépôt source](https://github.com/MrMybal/CyNCH) · [Problèmes](https://github.com/MrMybal/CyNCH/issues)
- [Conception technique (français)](docs/DESIGN.md) · [Mesures RTX 3090 d'origine](docs/bench_rtx3090.md)

<details>
<summary>AI Usage</summary>

- [Guide annexe d'intégration du manuel](Documentation/DocAI.md) : identifiants des pages et indications du lecteur générés.
- [Rédaction et génération documentaire](.CyDocBuild/README.md) : reconstruire ce manuel avec CyDoc 0.2.0.
- [En-têtes publics](include/cynch/) : contrats d'intégration de CyNCH dans une application hôte.

</details>

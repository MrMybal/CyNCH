---
id: build
title: Compiler et lier CyNCH
description: Configurer les cibles CPU seul ou Vulkan et les intégrer avec CMake.
section: Guides
parent: overview
order: 10
sourceRevision: 1
---

## Prérequis {#requirements}

Utiliser un compilateur C++20 et Ninja. Le projet exige CMake 3.23+, mais le fichier de presets fourni, de schéma version 6, nécessite **CMake 3.25+**. Sous Windows, utiliser un terminal développeur Visual Studio x64. Placer CyNNL 0.4.0 à côté de CyNCH, ou renseigner `CYNNL_DIR`.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNCH.git
cd CyNCH
```

Utiliser CyNNL 0.4.0 pour reproduire la configuration décrite ; la version courante d'une autre branche peut différer. L'import accepte CyNNL >= 0.4.0, sans garantir la compatibilité avec toutes les versions suivantes. La configuration initiale des dépendances et outils peut nécessiter un accès réseau.

## Presets de compilation {#presets}

Le mode CPU seul n'exige ni Vulkan ni Slang :

```sh
cmake --preset cpu-release -DCYNNL_DIR=../CyNNL
cmake --build --preset cpu-release --parallel
ctest --preset cpu-release
```

Utiliser `cpu-debug` pour Debug. Pour le runtime Vulkan, le bake GPU, les tests et le benchmark :

```sh
cmake --preset vk-release -DCYNNL_DIR=../CyNNL
cmake --build --preset vk-release --parallel
ctest --preset vk-release
```

`vk-debug` est également disponible. L'exécution GPU demande un device et un pilote compatibles Vulkan 1.3/1.4. CyNNL recherche `slangc` dans ses emplacements d'outillage ou télécharge sa version épinglée. Pour choisir un compilateur installé : `-DCYNNL_SLANGC_PATH=/path/to/slangc`. Le checkout CyNNL utilisé ici épingle Slang 2026.23.1.

## Cibles et options {#targets}

| Cible | Rôle |
| --- | --- |
| `cynch::core` | Maths, collisions, XPBD CPU, PCA, fichiers et `CpuNchSession` |
| `cynch::bake` | Jeux de données, entraînement et évaluation |
| `cynch-bake` | CLI de bake procédural tissu/cheveux |
| `cynch::vk` | Session GPU et solveur XPBD, si Vulkan est activé |
| `cynch-tests-cpu`, `cynch-tests-vulkan` | Tests numériques et d'exécution existants |
| `cynch-bench` | Mesures Vulkan et exports OBJ |

Les options utiles comprennent `CYNCH_ENABLE_VULKAN`, `CYNCH_BUILD_TESTS`, `CYNCH_BUILD_BAKE_CLI`, `CYNCH_BUILD_BENCHMARKS`, `CYNCH_WARNINGS_AS_ERRORS` et `CYNCH_EMBED_SPIRV`. Sans SPIR-V embarqué, l'hôte doit fournir un `IShaderBinarySource`.

## Lier depuis un autre projet {#integration}

```cmake
set(CYNNL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../CyNNL" CACHE PATH "CyNNL checkout")
set(CYNCH_ENABLE_VULKAN OFF CACHE BOOL "")
set(CYNCH_BUILD_TESTS OFF CACHE BOOL "")
add_subdirectory(CyNCH)
target_link_libraries(my_app PRIVATE cynch::core)
```

Utiliser `cynch::vk` pour le runtime GPU et `cynch::bake` pour les API de bake. Les en-têtes publics sont sous `include/cynch/` ; la cible fournit l'en-tête généré `cynch/version.hpp`. Pour Slang, utiliser `CYNCH_PUBLIC_SLANG_DIR` avec `import cynch;`, et rendre également accessibles les modules publics CyNNL.

L'utilisation d'un paquet installé exige un paquet CyNNL installé. Configurer CyNCH avec `CYNCH_USE_INSTALLED_CYNNL=ON`, `CYNCH_INSTALL=ON` et le `CMAKE_PREFIX_PATH` adapté, puis l'installer. Les consommateurs appellent `find_package(CyNCH 0.1 CONFIG REQUIRED)` et lient les cibles exportées `cynch::`.

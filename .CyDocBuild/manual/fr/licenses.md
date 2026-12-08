---
id: licenses
title: Licences et références
description: Licence MIT de CyNCH, rôles distincts et conditions de ses dépendances.
section: Référence
order: 80
sourceRevision: 1
---

## Licence de CyNCH {#license}

CyNCH utilise la licence MIT. Ses conditions complètes figurent dans `LICENSE` à la racine du dépôt, copyright © 2026 CyNCH Contributors. Conserver les textes de licence tiers applicables lors de la distribution de leur code ou de la documentation générée.

## Composants {#components}

| Bibliothèque · source | Licence · conditions | Utilisation / périmètre |
| --- | --- | --- |
| [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/LICENSE) | Dépendance obligatoire du cœur, du runtime et de l'entraînement |
| [doctest 2.4.11](https://github.com/doctest/doctest/tree/v2.4.11) | [MIT](https://github.com/doctest/doctest/blob/v2.4.11/LICENSE.txt) | Tests via CyNNL ou découverte de l'en-tête |
| [Vulkan-Headers 1.4.309](https://github.com/KhronosGroup/Vulkan-Headers/tree/v1.4.309) | [Notices MIT / Apache-2.0](https://github.com/KhronosGroup/Vulkan-Headers/tree/v1.4.309/LICENSES) | En-têtes de compilation GPU facultatifs |
| [volk](https://github.com/zeux/volk/tree/vulkan-sdk-1.4.309.0) | [MIT](https://github.com/zeux/volk/blob/vulkan-sdk-1.4.309.0/LICENSE.md) | Loader Vulkan facultatif via CyNNL |
| [Slang 2026.23.1](https://github.com/shader-slang/slang/releases/tag/v2026.23.1) | [MIT et notices des composants](https://github.com/shader-slang/slang/blob/v2026.23.1/LICENSE) | Compilateur de shaders, inutile en CPU seul |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | MIT ; notice distribuée sous `assets/licenses/` dans cet export | Lecteur hors ligne et génération documentaire |
| [marked](https://github.com/markedjs/marked) | MIT ; notice distribuée | Compilation Markdown à la génération |
| [Prism](https://github.com/PrismJS/prism) | MIT ; notice distribuée | Coloration du code à la génération |
| [esbuild](https://github.com/evanw/esbuild) | MIT ; notice distribuée | Assemblage du lecteur à la génération |

Cet index ne remplace pas les notices complètes. Les versions des outils documentaires sont verrouillées dans `.CyDocBuild/package-lock.json`. Le manuel textuel n'active aucun lecteur média facultatif et n'embarque pas Three.js.

## Références {#references}

- [Dépôt source CyNCH](https://github.com/MrMybal/CyNCH)
- [Suivi des problèmes](https://github.com/MrMybal/CyNCH/issues)
- [CyNNL](https://github.com/MrMybal/CyNNL)
- [CyDoc](https://github.com/MrMybal/CyDoc)

Les sources comprennent aussi `docs/DESIGN.md` (conception technique française) et `docs/bench_rtx3090.md` (mesures d'origine).

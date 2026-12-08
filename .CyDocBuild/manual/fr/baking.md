---
id: baking
title: Baker un modèle tissu ou cheveux
description: Choisir un preset et un backend, entraîner le modèle récurrent et examiner son erreur de validation.
section: Guides
parent: overview
order: 20
sourceRevision: 1
---

## Premier bake {#first-bake}

Depuis la racine du dépôt après compilation CPU Release :

```sh
./build/cpu-release/cynch-bake --type cloth --preset ci --backend cpu --out cape.cynch
```

Sous Windows, l'exécutable est `build/cpu-release/cynch-bake.exe`. Pour une compilation Vulkan, utiliser celui de `build/vk-release/` :

```sh
./build/vk-release/cynch-bake --type hair --preset tiny --backend gpu --pipeline-cache build/hair-pipelines.bin --out hair.cynch
```

Le baker simule des séquences XPBD variées, construit une base PCA, entraîne avec des rollouts récurrents multi-pas bruités, puis évalue sur des séquences jamais vues. En cas de succès, il écrit un `.cynch` et affiche l'erreur moyenne par point en centimètres. Une perte d'entraînement plus basse ne prouve pas une meilleure généralisation.

## Presets {#presets}

| Preset | Grille tissu | Guides cheveux × points | Séquences d'entraînement × frames | Rang PCA / état récurrent | MLP |
| --- | --- | --- | --- | --- | --- |
| `ci` | 16 × 24 | 32 × 10 | 64 × 240 | 16 / 8 | 32 × 2 |
| `tiny` | 64 × 64 | 128 × 12 | 64 × 400 | 32 / 12 | 64 × 2 |
| `balanced` | 96 × 128 | 256 × 16 | 24 × 500 | 48 / 16 | 64 × 3 |

Ces noms décrivent des configurations, sans garantie de précision. La CLI choisit `tiny` par défaut. La qualité complète du preset `balanced` n'a pas été mesurée dans les résultats existants.

## Options de la CLI {#options}

| Option | Signification |
| --- | --- |
| `--type cloth\|hair` | Type de modèle obligatoire |
| `--preset ci\|tiny\|balanced` | Géométrie et configuration d'entraînement |
| `--backend auto\|gpu\|cpu` | `auto` par défaut ; tente le GPU s'il est compilé et disponible |
| `--out file.cynch` | Par défaut `cynch_<type>_<preset>.cynch` |
| `--steps N` | Remplace le nombre de pas d'entraînement, strictement positif |
| `--frames N` | Remplace les frames par séquence, strictement positif |
| `--sequences N` | Remplace le nombre de séquences d'entraînement, strictement positif |
| `--seed N` | Graine du jeu de données, positive ou nulle |
| `--pipeline-cache file` | Cache persistant des pipelines d'entraînement Vulkan |
| `--dump-obj directory` | Dernière frame de validation exportée en OBJ XPBD/CyNCH |
| `--quiet` | Masque les messages de progression |
| `--help` | Affiche l'aide de la CLI |

Le parseur accepte `--pipeline-cache` même si l'aide courte actuelle l'omet. Sans chemin explicite, le backend GPU consulte `CYNCH_PIPELINE_CACHE`. La première compilation des pipelines par le pilote peut durer des dizaines de secondes ; le cache peut accélérer les démarrages suivants. Cela n'implique pas sa portabilité entre pilotes/devices.

## Examiner et ajuster {#inspection}

Utiliser `--dump-obj build/preview` pour comparer les maillages ou courbes guides. Le bake cheveux exporte aussi les mèches interpolées, dans la limite de 20 000 pour la CLI. La référence rigide et le plancher PCA du rapport distinguent l'erreur de représentation de celle de généralisation.

La CLI utilise les assets procéduraux intégrés. Pour vos propres rigs/assets, intégrer les API publiques de bake et de données, et vérifier l'ordre des features, le repère d'attache, les collisionneurs et les mouvements d'entraînement. La CLI n'importe pas des fichiers de vêtements arbitraires.

Consulter [performances et précision](doc:performance#quality) et le [dépannage](doc:troubleshooting#quality).

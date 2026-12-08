---
id: performance
title: Performances et précision
description: Mesures RTX 3090 existantes, erreur sur mouvements jamais vus et limites documentées.
section: Référence
order: 60
sourceRevision: 1
---

## Conditions de mesure {#conditions}

Les mesures existantes utilisent une NVIDIA GeForce RTX 3090, Windows 10, MSVC 19.40, en Release. Les temps GPU proviennent des timestamps Vulkan, avec 20 frames d'échauffement puis la médiane de 120 frames chronométrées. Ce sont des mesures historiques du projet, pas une promesse pour une autre machine. Aucune mesure AMD n'est disponible. Le tableau d'origine reste dans `docs/bench_rtx3090.md` du dépôt source.

## Temps GPU par frame {#timings}

Tissu, en millisecondes :

| Sommets | Personnages | XPBD 16 itérations | XPBD bake 8 × 2 | CyNCH | Réseau seul | Accélération contre 16 itérations |
| --- | --- | --- | --- | --- | --- | --- |
| 10 000 | 1 | 0,481 | 0,562 | 0,054 | 0,025 | 8,8× |
| 10 000 | 16 | 1,73 | 2,00 | 0,112 | 0,026 | 15,5× |
| 50 176 | 1 | 0,815 | 0,910 | 0,091 | 0,026 | 8,9× |
| 50 176 | 16 | 8,43 | 10,49 | 0,833 | 0,026 | 10,1× |

Les cheveux utilisent 16 points par mèche. XPBD simule chaque mèche ; CyNCH reconstruit 256 guides et interpole les mèches de rendu :

| Mèches | Personnages | XPBD 16 itérations (ms) | CyNCH (ms) | Réseau seul (ms) | Accélération |
| --- | --- | --- | --- | --- | --- |
| 50 000 | 1 | 4,67 | 0,285 | 0,025 | 16,4× |
| 50 000 | 16 | 70,70 | 3,41 | 0,025 | 20,7× |
| 100 000 | 1 | 9,19 | 0,458 | 0,025 | 20,1× |
| 100 000 | 16 | 145,08 | 6,72 | 0,025 | 21,6× |

CyNCH inclut l'inférence récurrente, la reconstruction FP16, quatre passes de collision et les normales/tangentes, avec regroupement et frisure des cheveux. Les modèles chronométrés reprennent la topologie du banc et les dimensions réseau de `balanced` (rang 48, MLP 64 × 3), avec des bakes GPU courts. Le coût d'une frame ne dépend pas des valeurs des poids appris. Les entrées hôte sont mesurées séparément : environ 0,002 ms pour un personnage et 0,010–0,012 ms pour 16 dans le tableau conservé. Les fréquences GPU entraînaient environ ±15 % de variation.

## Qualité sur mouvements jamais vus {#quality}

Erreur moyenne par point en centimètres sur des rollouts de validation en boucle fermée. Chaque case donne **CyNCH / pose de repos rigide / plancher PCA** :

| Bake | Tissu | Cheveux |
| --- | --- | --- |
| `ci` CPU, 64 × 240 frames, 2 500 pas | 12,8 / 22,0 / 3,1 | 3,6 / 5,2 / 2,1 |
| `ci` GPU | 12,1 / 21,7 / 3,2 | 3,9 / 5,2 / 2,1 |
| `tiny` GPU, 64 × 400 frames, 6 000 pas | 8,6 / 17,5 / 1,5 | 3,8 / 5,7 / 2,3 |

La référence rigide attache la géométrie de repos à l'os sans simulation. Le plancher PCA est la meilleure reconstruction possible dans cette base. L'erreur du tissu reste importante et dépasse nettement ce plancher. Dans les expériences existantes, davantage de séquences aidait plus la généralisation qu'un réseau plus large. La qualité de `balanced` reste non mesurée.

Le modèle sous-estime la réponse au vent latéral stationnaire : environ 5 cm de déplacement contre 36 cm pour XPBD dans le test dédié, dans le bon sens. Vérifier ce cas pour les scènes exposées au vent.

Pour le bake `ci` du tissu sur la machine mesurée, les séquences XPBD prenaient 0,7 s sur GPU contre 13–14 s sur CPU ; l'entraînement prenait 7,5 s sur GPU avec cache chaud contre 14–26 s sur CPU. Les petits lots GPU sont limités par la latence des dispatchs.

## Comparaisons CPU/GPU {#parity}

| Comparaison | Mesure existante | Seuil du test |
| --- | --- | --- |
| Coefficients de la première frame, GPU FP16 contre émulation CPU FP16 | 1,4 × 10⁻³ | 2 × 10⁻² |
| Tissu, 180 frames en boucle fermée | Moyenne 0,16 mm, max 1,7 mm | Moyenne 5 mm, max 5 cm |
| Guides cheveux / 4 096 mèches | Moyenne 0,03 / 0,02 mm | 3 / 5 mm |
| XPBD GPU contre CPU, dix premières frames | 0,011 mm | 1 mm |
| Instances groupées contre sessions séparées | Bit-identique | Bit-identique |

Les trajectoires XPBD CPU/GPU divergent lentement à cause de l'ordre des calculs flottants : l'écart enregistré est de 2,3 cm en moyenne après trois secondes de course avec demi-tours. Les couches de validation n'étaient pas disponibles sur la machine de mesure ; le workflow CI demande séparément la validation Lavapipe. Les temps ne prouvent pas une exécution avec les couches de validation.

## Exporter les comparaisons {#exports}

```sh
./build/vk-release/bench/cynch-bench --dump-meshes build/meshes --no-timing
```

Cette commande exporte `xpbd_cape.obj`, `cynch_cape.obj`, `xpbd_hair_guides.obj`, `cynch_hair_guides.obj` et `cynch_hair_strands.obj` à la frame 150 de validation. Les mesures conservées indiquaient 9,46 cm d'erreur moyenne pour le tissu et 2,38 cm pour les cheveux à cette frame. Les sorties sont des géométries de démonstration, pas un moteur de rendu interactif.

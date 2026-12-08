---
id: overview
title: CyNCH
description: Baker et exécuter des modèles neuronaux de tissu et de cheveux avec une bibliothèque C++ indépendante du moteur.
section: Guides
order: 0
sourceRevision: 1
---

## Rôle de CyNCH {#purpose}

CyNCH (Cy Neural Cloth / Hair) est une bibliothèque C++20 fondée sur CyNNL 0.4.0. Elle remplace les itérations de contraintes XPBD par un réseau neuronal récurrent dans un espace réduit PCA. La reconstruction GPU produit les sommets du tissu ou les guides et mèches interpolées, les projette contre des capsules et sphères, puis calcule les normales ou tangentes.

Elle s'adresse aux développeurs qui intègrent des mouvements secondaires appris dans un moteur de rendu. L'hôte fournit les poses et vitesses des os moteurs, le vent, la gravité, les collisionneurs et le pas de temps. CyNCH ne dépend d'aucun moteur et ne possède pas l'instance, le device ou la queue Vulkan de l'hôte. Un runtime CPU de référence et des solveurs XPBD CPU/GPU clean-room servent aux outils, à l'entraînement et aux comparaisons.

## Parcours habituel {#workflow}

```diagram
{"type":"flow","title":"Du mouvement de référence à la géométrie exécutée","description":"L'entraînement précède l'exécution ; le modèle sauvegardé est ensuite partagé par les sessions.","nodes":[{"id":"xpbd","label":"Séquences XPBD","x":0,"y":0},{"id":"bake","label":"PCA + entraînement","x":240,"y":0},{"id":"model","label":"Modèle .cynch","x":480,"y":0},{"id":"runtime","label":"Géométrie exécutée","x":720,"y":0}],"edges":[{"from":"xpbd","to":"bake"},{"from":"bake","to":"model"},{"from":"model","to":"runtime"}]}
```

1. [Compiler les cibles CPU ou Vulkan](doc:build#presets).
2. [Baker un modèle tissu ou cheveux](doc:baking#first-bake) à partir des assets procéduraux intégrés.
3. [Le charger dans une session](doc:runtime#cpu) et fournir les entrées de chaque frame simulée.
4. Comparer à XPBD et consulter les [limites de qualité](doc:performance#quality) avant de choisir les réglages de production.

## Versions et disponibilité {#versions}

Ce manuel décrit **CyNCH 0.1.0**, avec **CyNNL 0.4.0**. Son lecteur hors ligne est généré par **CyDoc 0.2.0**. Ces versions correspondent à des composants différents.

Le dépôt est distribué sous forme de sources ; aucun statut Alpha, Beta ou Stable n'est déclaré. Des mesures Windows sont disponibles. Le workflow CI définit des contrôles CPU Linux et Lavapipe ; cette définition seule ne prouve pas une exécution réussie sur votre matériel. Aucune mesure de performances AMD n'est disponible.

## Unités et conventions {#units}

Les positions et rayons utilisent les mètres ; le temps utilise les secondes. Les vitesses des os, le vent et la gravité sont exprimés dans le monde. L'os 0 définit le repère d'attache : torse/bassin pour une cape, tête pour les cheveux. Les mouvements nominaux utilisent un pas fixe de 1/60 s ; conserver des entrées cohérentes avec l'entraînement.

La bibliothèque ne nécessite ni Python, ni PyTorch, ni CUDA. Vulkan et Slang sont facultatifs en CPU seul. Consulter les [licences et rôles des dépendances](doc:licenses#components).

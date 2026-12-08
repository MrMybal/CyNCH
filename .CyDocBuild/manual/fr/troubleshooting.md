---
id: troubleshooting
title: Dépannage
description: Diagnostiquer les problèmes de configuration, fichiers modèles, mouvement récurrent et intégration Vulkan.
section: Guides
parent: overview
order: 70
sourceRevision: 1
---

## CMake ne configure pas {#build}

Si le schéma des presets est refusé, utiliser CMake 3.25+ ou configurer sans ce fichier. Si CyNNL manque ou est trop ancien, renseigner `CYNNL_DIR` vers le checkout 0.4.0. Si `doctest.h` manque pour les tests avec paquet installé, renseigner `CYNCH_DOCTEST_DIR` vers son dossier d'en-tête ou fournir un paquet CMake doctest. Utiliser un terminal développeur Visual Studio x64 si Ninja ne trouve pas MSVC.

Pour les erreurs GPU, vérifier les en-têtes/loader Vulkan et le compilateur Slang résolu. Le preset CPU permet d'utiliser le parcours de référence sans Vulkan. Une compilation CPU seule ne peut pas fournir le backend de bake GPU demandé.

## Le premier bake GPU semble lent {#pipelines}

La compilation des pipelines d'entraînement par le pilote peut prendre des dizaines de secondes. Fournir `--pipeline-cache build/pipelines.bin` et réutiliser le cache sur une configuration compatible. Une première compilation lente ne signifie pas à elle seule un entraînement bloqué. Conserver les messages de progression pour identifier la phase en cours.

## Le modèle ne se charge pas {#model}

Lire le message du `Status` retourné. Vérifier chemin, écriture terminée, version du format et erreurs CRC. Refaire le bake d'un fichier endommagé plutôt que modifier ses sections binaires. Un réseau `.cynnl` seul n'est pas un modèle `.cynch` complet.

## Le mouvement est incorrect ou instable {#quality}

Vérifier nombre/ordre des os moteurs, mètres/secondes, entrées monde et os d'attache 0. Fournir des valeurs finies et un pas fini strictement positif ; aligner le pas d'exécution sur celui de l'entraînement. Dériver les vitesses des poses consécutives si nécessaire. Réinitialiser l'état récurrent après téléportation.

Comparer à XPBD sur des mouvements jamais vus, puis examiner le plancher PCA et l'erreur de validation. Consulter les limites de vent stationnaire et de généralisation du tissu dans la [précision](doc:performance#quality). Élargir le réseau ne garantit pas une amélioration.

## La sortie GPU clignote ou reste ancienne {#gpu}

Vérifier chaque statut de `setInput`/`recordStep` et les plages d'instances/slots. Attendre avant de réutiliser les slots, synchroniser les écritures d'état et de géométrie et ajouter les barrières compute vers rendu/lecture de l'hôte. Vérifier les offsets et conserver session/contexte/modèle jusqu'à la fin des usages GPU. Utiliser les couches de validation si disponibles ; la session ne remplace pas la synchronisation de l'hôte.

## Lire le manuel localement {#manual}

Ouvrir `Documentation/Documentation.html` en conservant tout le dossier adjacent `DocData/`. Le lecteur utilise des scripts classiques locaux et n'exige pas de serveur. Choisir English ou Français, rechercher un type comme `FrameInput` ou utiliser l'arbre. L'absence de `DocData/` empêche le chargement correct de l'export.

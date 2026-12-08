---
id: format
title: Le format de modèle .cynch
description: Version du conteneur, rôle des sections et règles de validation des modèles sauvegardés.
section: Intégration
parent: runtime
order: 50
sourceRevision: 1
---

## Conteneur {#container}

CyNCH 0.1.0 écrit le **format version 1**, petit-boutiste. La version du format est distincte de celle de la bibliothèque. Utiliser les API publiques de chargement/sauvegarde au lieu de sérialiser directement des structures C++ natives.

L'en-tête occupe 64 octets et commence par `CYNCH\0\r\n`. Il contient version, flags, nombre de sections, taille d'en-tête, taille totale et CRC32 de l'en-tête/des données. Chaque entrée de table occupe 32 octets : tag, flags, position, taille et CRC32. Les données sont alignées sur 64 octets. La limite actuelle du lecteur est de 2 Gio.

## Sections {#sections}

| Tag | Données |
| --- | --- |
| `META` | Type, dimensions, os moteurs, dt nominal, paramètres de collision/mèches et mesures de qualité |
| `NORM` | Moyenne/écart-type des features, échelles des coefficients et état de repos |
| `MEAN` | Géométrie moyenne FP32 dans le repère de l'os d'attache |
| `BASE` | Base PCA FP16, `[point][composante] × (x,y,z,0)` |
| `TOPO` | Triangles du tissu/cuir chevelu et indices des points épinglés |
| `RIG ` | Collisionneurs d'entraînement dans les repères des os ; l'espace final fait partie du tag |
| `NNET` | Réseau CyNNL sérialisé, avec ses propres version et contrôles CRC |

Le chargement refuse magie/version inconnues, CRC corrompus, sections absentes, plages invalides, chevauchements et dimensions incohérentes. Un checksum valide indique la cohérence du fichier, pas la qualité du mouvement. Conserver erreur de validation et variance PCA expliquée parmi les critères de choix des assets.

## Propriété à l'exécution {#ownership}

`loadModel()` retourne un modèle propriétaire de ses tableaux. Une session conserve un `shared_ptr<const NchModel>`. Les sessions CPU et GPU peuvent utiliser le même modèle validé ; la création Vulkan charge poids, base et topologie dans des buffers GPU. Ne pas modifier le modèle pendant son utilisation par les sessions.

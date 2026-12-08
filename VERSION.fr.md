# CyNCH 0.1.0

[English](VERSION.md) · [README](README.fr.md)

## Disponibilité

Distribution source. Aucun statut de maturité Alpha, Beta ou Stable n'est actuellement déclaré. Cette version utilise CyNNL 0.4.0 ; son manuel emploie le lecteur distinct CyDoc 0.2.0. Aucun téléchargement binaire CyNCH n'est proposé ici.

## Contenu

- Runtime CPU C++20, XPBD clean-room, PCA, collisions et persistance `.cynch` version 1.
- Entraînement récurrent et évaluation sur séquences jamais vues, CLI de bake procédural tissu/cheveux avec backends CPU et GPU facultatif.
- Sessions Vulkan multi-personnages, XPBD GPU, SPIR-V Slang embarqué, reconstruction des cheveux et outils de mesure/OBJ.
- Suites de tests CPU/Vulkan, configuration CI Windows/Linux, README et manuel hors ligne anglais/français.

## Limites connues

- L'erreur de tissu enregistrée atteint 12,1 cm en moyenne pour `ci` GPU et 8,6 cm pour `tiny` GPU sur des mouvements jamais vus ; elle reste loin du plancher PCA.
- La réponse au vent latéral stationnaire est sous-estimée (environ 5 cm contre 36 cm pour XPBD dans le test dédié).
- La qualité complète de `balanced` et les performances AMD n'ont pas été mesurées. Les temps proviennent des mesures RTX 3090 existantes et ne constituent pas une garantie indépendante du matériel.
- Les trajectoires XPBD CPU/GPU divergent lentement à cause de l'ordre des calculs flottants. La machine de mesure ne disposait pas des couches de validation Vulkan.
- La CLI bake des assets procéduraux ; l'import d'assets personnalisés relève de l'hôte. L'exécution Vulkan exige la configuration du contexte, les fonctionnalités activées et la synchronisation de l'hôte.

Consulter les [mesures complètes et leurs conditions](Documentation/Documentation.html#/fr/performance). Signaler les problèmes reproductibles dans les [Issues GitHub](https://github.com/MrMybal/CyNCH/issues) ; aucun numéro de ticket ni absence de bugs n'est sous-entendu ici.

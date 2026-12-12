# Medical Image Segmentation Benchmark

Benchmark reproductible d'architectures d'apprentissage profond pour la segmentation binaire d'images médicales, axé sur la précision de segmentation, l'efficacité computationnelle, la robustesse et la généralisation.

## 1. Présentation du projet

La segmentation d'images médicales consiste à identifier et délimiter des structures anatomiques ou des régions d'intérêt à l'échelle du pixel.

Ce projet étudie la segmentation automatique de polypes dans des images endoscopiques à partir du dataset Kvasir-SEG.

L'objectif est d'implémenter et de comparer plusieurs approches de segmentation selon un protocole expérimental commun, tout en analysant leurs performances, leurs limites et leurs coûts computationnels.

## 2. Objectifs

- Construire un pipeline reproductible de segmentation d'images médicales.
- Implémenter une baseline de segmentation classique.
- Implémenter et évaluer U-Net.
- Évaluer DeepLabV3+ et SegFormer.
- Comparer les performances à l'aide de métriques complémentaires.
- Analyser l'efficacité computationnelle et la latence d'inférence.
- Étudier la robustesse face aux dégradations d'images.
- Analyser les performances selon la taille des structures.
- Documenter les résultats expérimentaux et les limites méthodologiques.

## 3. Technologies utilisées

- Python
- PyTorch
- Torchvision
- OpenCV
- NumPy
- pandas
- Matplotlib
- Git
- Google Colab

## 4. Dataset

### 4.1. Kvasir-SEG

Kvasir-SEG est un dataset publiquement accessible destiné à la segmentation de polypes dans des images endoscopiques gastro-intestinales.

Page officielle du dataset :

https://datasets.simula.no/kvasir-seg/

Le dataset contient 1 000 images endoscopiques et leurs masques de segmentation associés.

### 4.2. Intégrité du dataset

Le pipeline automatisé de vérification et d'exploration a produit les résultats suivants :

| Indicateur | Valeur |
|---|---:|
| Images | 1 000 |
| Masques de segmentation | 1 000 |
| Paires image-masque valides | 1 000 |
| Problèmes d'intégrité détectés | 0 |
| Masques vides | 0 |
| Masques pleins | 0 |
| Groupes de doublons exacts détectés | 0 |

Toutes les paires image-masque ont satisfait les contrôles d'intégrité implémentés.

### 4.3. Dimensions des images

| Statistique | Hauteur | Largeur |
|---|---:|---:|
| Minimum | 352 | 332 |
| Moyenne | 545,23 | 625,29 |
| Médiane | 530 | 621 |
| Maximum | 1 072 | 1 920 |
| Écart-type | 90,69 | 129,62 |

Le dataset présente des résolutions spatiales hétérogènes, avec un groupe dominant autour de 620 x 530 pixels.

![Dimensions des images](figures/dataset/image_dimensions.png)

### 4.4. Déséquilibre des classes

| Indicateur | Valeur |
|---|---:|
| Proportion globale de pixels positifs | 15,64 % |
| Proportion globale de pixels négatifs | 84,36 % |
| Rapport négatifs/positifs | 5,39:1 |
| Proportion positive moyenne par image | 15,39 % |
| Proportion positive médiane | 11,40 % |
| Proportion positive minimale | 0,47 % |
| Proportion positive maximale | 81,18 % |

Le dataset présente un déséquilibre important entre les classes ainsi qu'une forte variabilité de la taille des structures.

Une prédiction systématique de l'arrière-plan obtiendrait une accuracy globale de 84,36 %, malgré un Dice et une IoU nuls.

Cela justifie l'utilisation de métriques de recouvrement comme critères principaux d'évaluation.

![Distribution des surfaces positives](figures/dataset/positive_ratio_distribution.png)

### 4.5. Composantes connexes

| Composantes connexes | Nombre de masques | Pourcentage |
|---:|---:|---:|
| 1 | 820 | 82,0 % |
| 2 | 163 | 16,3 % |
| 3 | 14 | 1,4 % |
| 4 | 2 | 0,2 % |
| 10 | 1 | 0,1 % |

Au total, 18 % des masques contiennent plusieurs composantes connexes.

La conservation systématique de la plus grande composante pourrait donc supprimer des régions annotées valides.

![Composantes connexes](figures/dataset/connected_components_distribution.png)

### 4.6. Caractéristiques des masques

Les masques bruts contiennent 19 valeurs d'intensité distinctes :

- Valeurs associées à l'arrière-plan : 0 à 8.
- Valeurs associées aux régions positives : 246 à 255.

Ces variations sont compatibles avec des artefacts de compression JPEG avec pertes.

Les masques sont binarisés à l'aide d'un seuil d'intensité de 127 :

- Arrière-plan : intensité <= 127.
- Région positive : intensité > 127.

Aucun filtrage morphologique arbitraire ni suppression de composantes connexes n'est appliqué durant l'exploration.

### 4.7. Observations qualitatives

L'inspection visuelle a révélé plusieurs difficultés de segmentation :

- Reflets spéculaires.
- Éclairage non uniforme.
- Faible contraste entre polypes et tissus environnants.
- Forte variabilité de la taille des structures.
- Présence de régions annotées disjointes.
- Bordures noires et zones occultées.
- Incrustations textuelles.
- Variabilité de l'apparence et de la texture des tissus.
- Contours polygonaux des annotations.

Ces observations motivent les expériences de robustesse et l'évaluation stratifiée selon la taille des structures.

### 4.8. Détection des similarités perceptuelles et regroupement

Une recherche de similarités perceptuelles suivie d'une revue manuelle de 196 paires candidates a identifié 6 paires `related` et 190 paires `unrelated`. Les relations retenues sont regroupées par Union-Find avec compression de chemin et union par taille (10 tests unitaires réussis).

Les 1 000 images sont conservées dans 994 groupes : 988 singletons et 6 doublets. Les contrôles de couverture, d'appartenance unique et de cohérence relationnelle ont réussi.

### 4.9. Découpage expérimental stratifié par groupes

Le découpage utilise une graine aléatoire de 42 et quatre strates de 250 images définies par les quartiles de `positive_ratio`. Les groupes sont affectés intégralement à un seul ensemble, puis les singletons complètent les quotas.

| Strate | Train | Validation | Test |
|---|---:|---:|---:|
| 0 | 175 | 38 | 37 |
| 1 | 175 | 37 | 38 |
| 2 | 175 | 38 | 37 |
| 3 | 175 | 37 | 38 |
| Total | 700 | 150 | 150 |

| Indicateur | Train | Validation | Test |
|---|---:|---:|---:|
| Proportion moyenne de pixels positifs par image | 15,33 % | 15,76 % | 15,30 % |
| Proportion médiane | 11,40 % | 11,86 % | 11,24 % |
| Groupes | 697 | 148 | 149 |

Les dix contrôles d'intégrité ont réussi : aucun chevauchement d'images ou de groupes, aucun groupe fragmenté, aucun fichier image ou masque manquant et aucun quota résiduel. Les trois CSV ont passé la validation après relecture. Leurs empreintes SHA-256 sont identiques après réexécution dans l'environnement local actuel.

Les manifests `data/splits/train.csv`, `val.csv` et `test.csv` définissent le découpage commun du benchmark. Le jeu de validation servira au réglage des hyperparamètres et des seuils ; le jeu de test sera réservé à l'évaluation finale.

## 5. Protocole expérimental prévu

### 5.1. Approches de segmentation

| Approche | Type | Statut |
|---|---|---|
| Baselines Otsu et K-means | Traitement d'images | Évaluées |
| U-Net | CNN encodeur-décodeur | Prévue |
| DeepLabV3+ | CNN à convolutions dilatées | Prévue |
| SegFormer | Segmentation à base de Transformers | Prévue |

### 5.2. Métriques d'évaluation

Métriques principales :

- Coefficient de Dice.
- Intersection over Union (IoU).

Métriques secondaires :

- Precision.
- Recall.
- F1-score.
- Specificity.
- Pixel accuracy.
- Balanced accuracy.

Les agrégations macro et micro sont implémentées et utilisées pour les baselines.

### 5.3. Évaluation computationnelle

Le benchmark étudiera :

- Le nombre de paramètres des modèles.
- Le temps d'entraînement.
- La latence d'inférence.
- La consommation mémoire.
- La taille de stockage des modèles.

### 5.4. Évaluation de la robustesse

Les perturbations envisagées comprennent :

- Bruit gaussien.
- Flou gaussien.
- Variations de contraste.
- Variations de luminosité.
- Dégradation de la qualité des images.

### 5.5. Expériences complémentaires

Sous réserve des ressources computationnelles disponibles :

- Analyse des performances selon la taille des structures.
- Étude de l'influence de la quantité de données d'entraînement.
- Étude d'ablation des augmentations de données.
- Comparaison des résolutions d'entrée.
- Analyse du compromis précision-efficacité.

## 6. Stratégie computationnelle

Le projet adopte une stratégie Local-first, GPU-on-demand.

L'exécution locale sur CPU est privilégiée pour :

- Le téléchargement et l'exploration du dataset.
- La préparation des données.
- L'implémentation des modèles.
- Les tests unitaires.
- Les tests rapides sur CPU.
- La segmentation classique.
- La visualisation et l'analyse des résultats.

Les ressources GPU de Google Colab seront principalement utilisées pour les entraînements et évaluations nécessitant des ressources computationnelles importantes.

La résolution principale proposée est de 256 x 256 pixels, tandis qu'une résolution de 128 x 128 pixels sera utilisée pour les tests légers sur CPU.

Le protocole définitif de redimensionnement, de prétraitement et de chargement PyTorch reste à implémenter.

## 7. Structure du dépôt

```text
medical-image-segmentation-benchmark/
├── data/
│   ├── raw/
│   └── splits/
│       ├── train.csv
│       ├── val.csv
│       └── test.csv
├── figures/
│   ├── dataset/
│   └── baselines/
│       └── val/  # 12 PNG
├── results/
│   ├── dataset_statistics.csv
│   ├── dataset_issues.csv
│   ├── perceptual_duplicates_reviewed.csv
│   ├── image_groups.csv
│   └── baselines/
│       ├── val_per_image.csv
│       ├── val_summary.csv
│       ├── val_qualitative_selection.csv
│       ├── test_per_image.csv
│       └── test_summary.csv
├── scripts/
│   ├── download_dataset.py
│   ├── explore_dataset.py
│   ├── visualize_dataset.py
│   ├── check_perceptual_duplicates.py
│   ├── save_duplicate_annotations.py
│   ├── build_image_groups.py
│   ├── create_dataset_splits.py
│   ├── evaluate_baselines.py
│   ├── select_qualitative_examples.py
│   └── visualize_baselines.py
├── src/
│   ├── evaluation/
│   │   ├── evaluator.py
│   │   └── metrics.py
│   ├── models/
│   │   └── baseline.py
│   └── utils/
│       ├── union_find.py
│       └── visualization.py
├── tests/
│   ├── test_baseline.py
│   ├── test_evaluate_baselines.py
│   ├── test_evaluator.py
│   ├── test_metrics.py
│   ├── test_union_find.py
│   └── test_visualization.py
├── .gitignore
├── requirements.txt
├── README.md
└── README.fr.md
```

La structure du dépôt évoluera progressivement avec l'implémentation de nouveaux composants.

Les données brutes, les environnements virtuels et les fichiers générés volumineux sont exclus du suivi Git.

## 8. Installation et utilisation

Python 3.11 est utilisé dans l'environnement local actuel.

### 8.1. Création de l'environnement virtuel

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 8.2. Installation des dépendances

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 8.3. Téléchargement du dataset

```powershell
python scripts/download_dataset.py
```

### 8.4. Exploration du dataset

```powershell
python scripts/explore_dataset.py
```

### 8.5. Génération des visualisations

```powershell
python scripts/visualize_dataset.py
```

Les rapports d'exploration sont générés dans `results/`.

Les figures de visualisation sont générées dans `figures/dataset/`.

### 8.6. Reconstruction des groupes et des splits

À partir des annotations manuelles versionnées dans `results/perceptual_duplicates_reviewed.csv` :

```powershell
python scripts/build_image_groups.py
python scripts/create_dataset_splits.py
python -m unittest discover -s tests -p "test_union_find.py" -v
```

La recherche de paires candidates peut être relancée avec `python scripts/check_perceptual_duplicates.py`. La revue manuelle n'est pas nécessaire pour réutiliser les annotations existantes.

### 8.7. Évaluation des baselines classiques

```powershell
python scripts/evaluate_baselines.py --split val --seed 42
python scripts/evaluate_baselines.py --split test --configurations otsu_binary kmeans_brighter --seed 42
python -m unittest discover -s tests -v
```

Les résultats par image et agrégés sont enregistrés dans `results/baselines/`. Les configurations sont sélectionnées sur la validation avant l'évaluation sur le test.

Les scripts `select_qualitative_examples.py` et `visualize_baselines.py` permettent de sélectionner et de visualiser les exemples de validation. Les 12 planches obtenues sont disponibles dans `figures/baselines/val/`.

## 9. Roadmap du projet

- [x] 0. Fondamentaux de la segmentation
- [x] 1. Métriques d'évaluation
- [x] 2. Sélection et exploration du dataset
- [x] 3. Préparation des données
- [x] 4. Baseline de segmentation classique
- [ ] 5. Architecture U-Net
- [ ] 6. Fonctions de coût de segmentation
- [ ] 7. Entraînement de U-Net
- [ ] 8. Évaluation qualitative
- [ ] 9. DeepLabV3+
- [ ] 10. SegFormer
- [ ] 11. Benchmark comparatif
- [ ] 12. Évaluation de la robustesse
- [ ] 13. Expériences complémentaires
- [ ] 14. Analyse scientifique et finalisation

## 10. Résultats actuels

Travaux réalisés :

- Configuration de l'environnement de développement local.
- Téléchargement et extraction automatisés du dataset.
- Vérification des correspondances image-masque.
- Contrôles d'intégrité du dataset.
- Détection des doublons exacts.
- Analyse des dimensions des images.
- Analyse de la distribution des classes.
- Analyse des composantes connexes.
- Génération automatisée des rapports statistiques.
- Génération automatisée des visualisations quantitatives et qualitatives.
- Inspection visuelle d'une sélection de paires image-masque.

- Détection perceptuelle et revue manuelle des paires candidates.
- Construction et validation des groupes Union-Find.
- Découpage stratifié par groupes, export et validation SHA-256 des trois manifests.

- Implémentation des métriques, de l'évaluateur et des baselines classiques.
- Comparaison de huit configurations sur la validation, puis évaluation de `otsu_binary` et `kmeans_brighter` sur le test.
- Génération de 12 planches qualitatives de validation avec masques prédits et cartes TP/TN/FP/FN.

### 10.1. Résultats des baselines sur le test

150 images, 300 prédictions, graine 42, exécution locale sur CPU.

| Métrique | Otsu | K-means |
|---|---:|---:|
| Macro Accuracy | 55,78 % | 48,10 % |
| Macro Precision | 25,91 % | 23,20 % |
| Macro Dice | 35,28 % | 33,46 % |
| Écart-type du Dice | 22,84 % | 22,34 % |
| Micro Dice | 37,02 % | 35,15 % |
| Macro IoU | 24,14 % | 22,67 % |
| Micro IoU | 22,72 % | 21,32 % |
| Temps moyen d'inférence | 0,58 ms | 103,36 ms |

Otsu obtient un Macro Dice supérieur de 1,82 point de pourcentage et une latence moyenne environ 179 fois plus faible dans cet environnement. Ces mesures ne constituent pas une comparaison universelle des algorithmes.

### 10.2. Analyse qualitative

Les exemples de validation montrent des faux positifs étendus sur les tissus environnants, des erreurs liées aux reflets et à l’éclairage, ainsi que des difficultés sur les petites lésions. Les cas favorables montrent qu’un contraste suffisant peut permettre un bon recouvrement sans apprentissage. Les exemples sélectionnés ne constituent pas un échantillon représentatif des performances globales.

Aucun réseau neuronal de segmentation n’a encore été entraîné ou évalué.

## 11. Limites méthodologiques

- Tous les masques du dataset actuel contiennent des pixels positifs.
- Les performances sur des images entièrement négatives ne peuvent pas être évaluées avec ce seul dataset.
- L'indépendance des patients entre les sous-ensembles n'est pas établie : les groupes perceptuels ne sont pas des identifiants patients.
- La recherche perceptuelle peut manquer des images apparentées ; la stratification ne garantit un équilibre que pour les caractéristiques étudiées.
- La reproductibilité des splits est vérifiée dans l’environnement local actuel, pas entre différentes versions des bibliothèques.
- Les annotations de segmentation peuvent présenter des incertitudes.
- Les artefacts propres aux acquisitions peuvent favoriser l'apprentissage de raccourcis.
- Les baselines reposent sur les caractéristiques photométriques et ne modélisent pas explicitement la sémantique des lésions.
- Les temps CPU dépendent du matériel et du protocole de mesure.
- Aucune validation externe n'a encore été réalisée.

Le projet est destiné à des fins pédagogiques et de recherche expérimentale, et non à un déploiement clinique.

## 12. Référence du dataset

Jha et al., "Kvasir-SEG: A Segmented Polyp Dataset", International Conference on Multimedia Modeling, 2020.

La propriété du dataset et ses conditions d'utilisation restent celles des fournisseurs originaux.

## 13. Auteur

Kouassi Axel Touré

Élève-ingénieur spécialisé en Imagerie Numérique à l'ESIR, Université de Rennes.

Double diplomation : INP-HB / ESIR.

## 14. Documentation

Version anglaise : [README.md](README.md)

## 15. État du projet

Projet en cours de développement.

Étape actuelle : Baselines classiques implémentées et évaluées.

Prochaine étape : Architecture U-Net. Le chargement PyTorch et les transformations seront implémentés avant les entraînements.

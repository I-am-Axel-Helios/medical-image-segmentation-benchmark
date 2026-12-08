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

## 5. Protocole expérimental prévu

### 5.1. Approches de segmentation

| Approche | Type | Statut |
|---|---|---|
| Baseline classique | Traitement d'images | Prévue |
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

Les agrégations macro et micro seront étudiées.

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

Le protocole définitif de redimensionnement et de prétraitement sera défini durant la préparation des données.

## 7. Structure du dépôt

```text
medical-image-segmentation-benchmark/
├── data/
│   └── raw/
├── figures/
│   └── dataset/
├── results/
│   ├── dataset_statistics.csv
│   └── dataset_issues.csv
├── scripts/
│   ├── download_dataset.py
│   ├── explore_dataset.py
│   └── visualize_dataset.py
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

## 9. Roadmap du projet

- [x] 0. Fondamentaux de la segmentation
- [x] 1. Métriques d'évaluation
- [x] 2. Sélection et exploration du dataset
- [ ] 3. Préparation des données
- [ ] 4. Baseline de segmentation classique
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

Aucun modèle de segmentation n'a encore été entraîné ou évalué.

## 11. Limites méthodologiques

- Tous les masques du dataset actuel contiennent des pixels positifs.
- Les performances sur des images entièrement négatives ne peuvent pas être évaluées avec ce seul dataset.
- L'indépendance des patients entre les futurs sous-ensembles n'a pas encore été établie.
- La détection des doublons exacts n'exclut pas les images perceptuellement similaires.
- Les annotations de segmentation peuvent présenter des incertitudes.
- Les artefacts propres aux acquisitions peuvent favoriser l'apprentissage de raccourcis.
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

Étape actuelle : Exploration du dataset terminée.

Prochaine étape : Préparation reproductible des données et chargement avec PyTorch.

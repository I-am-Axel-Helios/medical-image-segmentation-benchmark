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
- PyYAML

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

## 5. Protocole expérimental

### 5.1. Approches de segmentation

| Approche | Type | Statut |
|---|---|---|
| Baselines Otsu et K-means | Traitement d'images | Évaluées |
| U-Net | CNN encodeur-décodeur | Entraînement et évaluations validation/test terminés |
| DeepLabV3+ | CNN à convolutions dilatées | Entraînement et évaluations validation/test terminés |
| SegFormer | Segmentation à base de Transformers | Entraînement et évaluations validation/test terminés |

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

Les agrégations macro et micro sont utilisées pour les baselines, U-Net, DeepLabV3+ et SegFormer.

### 5.3. Évaluation computationnelle

Le benchmark étudiera :

- Le nombre de paramètres des modèles.
- Le temps d'entraînement.
- La latence d'inférence.
- La consommation mémoire.
- La taille de stockage des modèles.

### 5.4. Évaluation de la robustesse

Les perturbations évaluées comprennent :

- Bruit gaussien.
- Flou gaussien.
- Variations de contraste.
- Variations de luminosité.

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

La résolution cible est de 256 x 256 pixels, validée sur CPU avec U-Net et DeepLabV3+. Les tests légers utilisent principalement des tenseurs synthétiques de résolution et de largeur réduites.

Le pipeline PyTorch utilise des images RGB normalisées dans [0, 1], des masques binaires redimensionnés par interpolation au plus proche voisin et des augmentations géométriques synchronisées. Les augmentations sont réservées au train. Le lanceur Colab restaure le dataset depuis Google Drive, vérifie les splits et conserve les checkpoints et résultats sur Drive.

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
│   ├── robustness/  # 6 PNG
│   ├── benchmark/  # 8 PNG
│   ├── dataset/
│   ├── baselines/
│   │   └── val/  # 12 PNG
│   ├── unet_bce_dice/  # 5 training PNG
│   │   └── val/  # 16 PNG
│   ├── deeplabv3plus_bce_dice/
│   │   └── val/  # 16 PNG
│   └── segformer_bce_dice/
│       └── val/  # 16 PNG
├── results/
│   ├── robustness/
│   │   └── comparison/  # 5 CSV
│   ├── benchmark/  # 6 CSV
│   ├── dataset_statistics.csv
│   ├── dataset_issues.csv
│   ├── perceptual_duplicates_reviewed.csv
│   ├── image_groups.csv
│   ├── baselines/
│   │   ├── val_per_image.csv
│   │   ├── val_summary.csv
│   │   ├── val_qualitative_selection.csv
│   │   ├── resized_256x256/  # harmonized val/test CSV
│   │   ├── test_per_image.csv
│   │   └── test_summary.csv
│   ├── unet_bce_dice/
│   │   ├── config.yaml
│   │   ├── history.csv
│   │   ├── evaluation/
│   │   │   ├── val_per_image.csv
│   │   │   ├── val_summary.csv
│   │   │   ├── test_per_image.csv
│   │   │   └── test_summary.csv
│   │   └── analysis/
│   │       └── val/
│   │           ├── dice_statistics.csv
│   │           ├── dice_distribution.csv
│   │           ├── area_statistics.csv
│   │           ├── pixel_statistics.csv
│   │           └── stratum_statistics.csv
│   ├── deeplabv3plus_bce_dice/
│   │   ├── config.yaml
│   │   ├── history.csv
│   │   ├── evaluation/
│   │   │   ├── val_per_image.csv
│   │   │   ├── val_summary.csv
│   │   │   ├── test_per_image.csv
│   │   │   ├── test_summary.csv
│   │   │   └── val_qualitative_selection.csv
│   │   └── analysis/
│   │       └── val/  # 5 CSV reports
│   └── segformer_bce_dice/
│       ├── config.yaml
│       ├── history.csv
│       ├── evaluation/
│       │   ├── val_per_image.csv
│       │   ├── val_summary.csv
│       │   └── val_qualitative_selection.csv
│       └── analysis/
│           └── val/  # 5 CSV reports
├── configs/
│   ├── unet.yaml
│   ├── deeplabv3plus.yaml
│   └── segformer.yaml
├── notebooks/
│   └── colab_launcher.ipynb
├── checkpoints/
│   ├── unet_bce_dice/  # best.pt, last.pt (local / Drive)
│   ├── deeplabv3plus_bce_dice/  # checkpoints (outside Git)
│   └── segformer_bce_dice/  # checkpoints (outside Git)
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
│   ├── visualize_baselines.py
│   ├── train.py
│   ├── plot_training_history.py
│   ├── evaluate_model.py
│   ├── select_model_examples.py
│   ├── visualize_model_predictions.py
│   ├── evaluate_robustness.py
│   ├── compare_robustness.py
│   ├── compare_models.py
│   └── analyze_segmentation_errors.py
├── src/
│   ├── datasets/
│   │   ├── dataset.py
│   │   ├── transforms.py
│   │   └── dataloaders.py
│   ├── evaluation/
│   │   ├── evaluator.py
│   │   ├── metrics.py
│   │   └── inference.py
│   ├── models/
│   │   ├── baseline.py
│   │   ├── unet.py
│   │   ├── deeplabv3plus.py
│   │   ├── segformer.py
│   │   └── factory.py
│   ├── training/
│   │   ├── losses.py
│   │   ├── trainer.py
│   │   └── callbacks.py
│   └── utils/
│       ├── union_find.py
│       ├── benchmark_visualization.py
│       └── visualization.py
├── tests/
│   ├── test_baseline.py
│   ├── test_evaluate_baselines.py
│   ├── test_evaluator.py
│   ├── test_losses.py
│   ├── test_metrics.py
│   ├── test_unet.py
│   ├── test_union_find.py
│   ├── test_visualization.py
│   ├── test_dataset.py
│   ├── test_transforms.py
│   ├── test_dataloaders.py
│   ├── test_callbacks.py
│   ├── test_train.py
│   ├── test_trainer.py
│   ├── test_inference.py
│   ├── test_deeplabv3plus.py
│   ├── test_segformer.py
│   ├── test_factory.py
│   ├── test_compare_robustness.py
│   ├── test_compare_models.py
│   └── test_analyze_segmentation_errors.py
├── .gitignore
├── requirements.txt
├── README.md
└── README.fr.md
```

Cette arborescence présente les principaux fichiers confirmés, sans prétendre être exhaustive. La structure du dépôt évoluera progressivement avec l'implémentation de nouveaux composants.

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

### 8.8. Validation du U-Net

Depuis la racine du dépôt :

```powershell
python -m unittest discover -s tests -p "test_unet.py" -v
python -m unittest discover -s tests -v
```

Ces commandes exécutent respectivement les 66 tests du U-Net et la suite globale (1 354 tests recensés lors de la configuration de DeepLabV3+). Aucun GPU ni téléchargement du dataset n’est nécessaire pour les tests spécifiques au U-Net.

### 8.9. Validation des fonctions de coût

Depuis la racine du dépôt :

```powershell
python -m unittest discover -s tests -p "test_losses.py" -v
python -m unittest discover -s tests
```

Sur CPU, le test de périphériques incompatibles est ignoré lorsque CUDA est indisponible.

### 8.10. Entraînement et visualisation du U-Net

Ouvrir `notebooks/colab_launcher.ipynb` dans Google Colab avec un GPU. Configurer la référence Git et le stockage Google Drive, puis exécuter les cellules de préparation, de validation et d'entraînement. Le lanceur prend en charge la restauration de l'archive Windows (séparateurs de chemins normalisés), les checkpoints persistants et la reprise.

Après récupération de `results/unet_bce_dice/` sur la machine locale :

```powershell
python -m scripts.plot_training_history --history results/unet_bce_dice/history.csv --output-dir figures/unet_bce_dice --dpi 150
python -m unittest discover -s tests -v
```

### 8.11. Évaluation et analyse des erreurs du U-Net

Les scripts `evaluate_model.py`, `select_model_examples.py` et `visualize_model_predictions.py` assurent l’évaluation, la sélection et la visualisation des prédictions. Utiliser `--help` pour consulter leurs arguments. Après génération du CSV par image, exécuter :

```powershell
python -m scripts.analyze_segmentation_errors --results results/unet_bce_dice/evaluation/val_per_image.csv --split data/splits/val.csv --output-dir results/unet_bce_dice/analysis/val
python -m unittest discover -s tests
```

### 8.12. Entraînement et évaluation de DeepLabV3+

Réutiliser le lanceur Colab avec `configs/deeplabv3plus.yaml` et l'expérience `deeplabv3plus_bce_dice`. Conserver les checkpoints séparément de ceux du U-Net. La Model Factory sélectionne l'architecture à partir de la configuration. Les scripts d'évaluation et de visualisation sont communs aux deux modèles ; consulter leurs arguments avec `--help`.

```powershell
python -m unittest discover -s tests -p "test_deeplabv3plus.py" -v
python -m unittest discover -s tests -p "test_factory.py" -v
python -m scripts.analyze_segmentation_errors --results results/deeplabv3plus_bce_dice/evaluation/val_per_image.csv --split data/splits/val.csv --output-dir results/deeplabv3plus_bce_dice/analysis/val
```

### 8.13. Entraînement et évaluation de SegFormer

Réutiliser le lanceur Colab avec `configs/segformer.yaml` et l’expérience `segformer_bce_dice`. Les checkpoints restent sur Drive, séparés des autres expériences. Les scripts communs permettent l’évaluation et la visualisation.

```powershell
python -m unittest discover -s tests -p "test_segformer.py" -v
python -m unittest discover -s tests -p "test_factory.py" -v
python -m scripts.analyze_segmentation_errors --results results/segformer_bce_dice/evaluation/val_per_image.csv --split data/splits/val.csv --output-dir results/segformer_bce_dice/analysis/val
```

### 8.14. Reproduire le benchmark comparatif

Depuis la racine, après récupération des CSV de validation et de test des trois modèles et des baselines à 256 x 256 :

```powershell
python -m scripts.compare_models --output-dir results/benchmark --figures-dir figures/benchmark --plot-split test --dpi 150
python -m unittest discover -s tests -p "test_compare_models.py" -v
python -m unittest discover -s tests -v
```

### 8.15. Reproduire le benchmark de robustesse

Après récupération des résultats de robustesse des cinq méthodes, consolider localement les CSV et les figures :

```powershell
python -m scripts.compare_robustness --root-dir . --output-dir results/robustness/comparison --figures-dir figures/robustness --dpi 150
python -m unittest discover -s tests -p "test_compare_robustness.py" -v
python -m unittest discover -s tests -q
```

## 9. Roadmap du projet

- [x] 0. Fondamentaux de la segmentation
- [x] 1. Métriques d'évaluation
- [x] 2. Sélection et exploration du dataset
- [x] 3. Préparation des données
- [x] 4. Baseline de segmentation classique
- [x] 5. Architecture U-Net
- [x] 6. Fonctions de coût de segmentation
- [x] 7. Entraînement de U-Net
- [x] 8. Évaluation qualitative et quantitative
- [x] 9. DeepLabV3+
- [x] 10. SegFormer
- [x] 11. Benchmark comparatif
- [x] 12. Évaluation de la robustesse
- [ ] 13. Expériences complémentaires (facultatives, reportées)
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

- Implémentation modulaire et validation technique du U-Net.
- Validation des 66 nouveaux tests et des 455 tests globaux sur CPU.

### 10.1. Résultats historiques des baselines sur le test (résolution native)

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

### 10.3. Architecture U-Net et validation technique

Le module `src/models/unet.py` implémente un U-Net configurable, initialisé sans poids préentraînés. Il comprend `DoubleConv` (deux convolutions 3 x 3 suivies chacune de Batch Normalization et ReLU), `Down` (MaxPool2d puis DoubleConv), `Up` (convolution transposée, concaténation avec la skip connection puis DoubleConv) et `UNet` (assemblage et tête de segmentation 1 x 1).

| Caractéristique | Configuration de référence |
|---|---:|
| Canaux d'entrée / sortie | 3 / 1 |
| Canaux initiaux | 32 |
| Progression encodeur | 32, 64, 128, 256, 512 |
| Progression décodeur | 256, 128, 64, 32 |
| Skip connections | 4 |
| Paramètres entraînables | 7 763 041 |
| Mémoire des paramètres FP32 uniquement | 29,61 Mio |
| Résolution cible | 256 x 256 |

Le modèle accepte des tenseurs NCHW dont les dimensions spatiales sont des multiples positifs de 16. Il renvoie des logits bruts, sans sigmoid ni seuillage final. La contrainte de Batch Normalization au bottleneck est vérifiée en mode entraînement.

| Suite de tests | Tests réussis |
|---|---:|
| DoubleConv | 10/10 |
| Down | 10/10 |
| Up | 15/15 |
| UNet | 24/24 |
| Entraînement technique et sérialisation | 7/7 |
| Total U-Net | 66/66 |
| Suite globale | 455/455 |

Les tests vérifient les dimensions, les paramètres, les entrées invalides, les logits, la stabilité numérique, la rétropropagation, la mise à jour des poids par Adam, la sauvegarde et le rechargement du `state_dict`, ainsi que l'inférence CPU à la résolution cible. La suite U-Net a pris 7,434 s et la suite globale 30,938 s dans l'environnement local. Aucune unité de calcul Colab n'a été consommée pour cette étape.

Les itérations d'optimisation utilisent des données synthétiques et BCEWithLogitsLoss à des fins de validation technique. Ces tests précèdent l’entraînement réel décrit en section 10.5.

### 10.4. Fonctions de coût et validation technique

- BCE et BCE pondérée disponibles via `torch.nn.BCEWithLogitsLoss` (`pos_weight` pour la pondération).
- `SoftDiceLoss` : sigmoid interne, Dice par image puis moyenne sur le batch, epsilon configurable (10⁻⁶ par défaut) au numérateur et au dénominateur.
- `BCEDiceLoss` : combinaison alpha × BCE + (1 − alpha) × Dice, alpha configurable (0,5 par défaut).
- Calculs Dice en FP32 au minimum pour les entrées FP16/BF16 ; conservation du FP64.
- Focal Loss étudiée théoriquement, implémentation reportée.

| Smoke Test synthétique | Valeur |
|---|---:|
| BCE | 0,337539 |
| Soft Dice Loss | 0,277778 |
| BCE + Dice Loss | 0,307658 |

Gradients finis, non nuls et de signes attendus sur cet exemple.

| Suite | Réussis | Ignorés | Durée CPU (s) |
|---|---:|---:|---:|
| Fonctions de coût | 57 | 1 | 2,814 |
| Suite globale | 512 | 1 | 26,470 |

Aucun échec ni erreur. Le test CUDA est ignoré sur la machine locale. La loss combinée a depuis été utilisée avec AMP sur GPU (section 10.5). La comparaison expérimentale des losses reste à réaliser.

### 10.5. Entraînement du U-Net sur Kvasir-SEG

Le pipeline comprend le Dataset PyTorch, les transformations, les DataLoaders, un moteur d'entraînement réutilisable, la précision mixte AMP, l'early stopping et la sauvegarde/reprise des checkpoints. Les splits prédéfinis (700/150/150) ont été validés sur Colab sans chevauchement d'images ni de groupes.

| Configuration | Valeur |
|---|---:|
| GPU | Tesla T4 |
| Résolution | 256 x 256 |
| Batch size | 8 |
| Optimiseur | AdamW |
| Learning rate | 0,001 |
| Loss | BCE + Dice (0,5 / 0,5) |
| Graine | 42 |
| Précision mixte | FP16 AMP |
| Époques | 30 |
| Meilleure époque (Macro Dice validation) | 30 |
| Seuil de segmentation | 0,5 |

| Métrique | Validation, époque 30 |
|---|---:|
| Macro Dice | 74,8962 % |
| Micro Dice | 75,1933 % |
| Macro IoU | 64,6822 % |
| Micro IoU | 60,2478 % |
| Loss | 0,252273 |

La loss train passe de 0,607491 à 0,254665 et la loss validation de 0,599270 à 0,252273. Le Macro Dice validation gagne 64,19 points. La chute temporaire à l'époque 13 est suivie d'une récupération dès l'époque 14 ; sa cause n'est pas établie. Aucun surapprentissage durable évident n'est observé, mais la convergence complète et la généralisation externe ne sont pas démontrées.

Le Macro Dice validation dépasse celui d'Otsu (35,89 %) et de K-means (34,40 %). Cette comparaison est préliminaire : les baselines utilisent la résolution native, U-Net des images de 256 x 256. Le benchmark harmonisé est désormais disponible en section 10.11.

| Mesure computationnelle | Valeur |
|---|---:|
| Temps train | 333,05 s |
| Temps validation | 40,92 s |
| Temps de calcul total | 373,97 s |
| Durée moyenne par époque | 12,47 s |
| Durée totale de session | 7,42 min |
| Taille de chaque checkpoint complet | 89,03 Mio |

Les fichiers `best.pt` et `last.pt` sont conservés hors Git. L'historique contient 30 lignes et 53 colonnes, sans valeurs manquantes. Les 21 tests GPU sélectionnés ont réussi ; les 44 tests de visualisation ont réussi. La suite locale finale recense 789 tests : 784 réussis, 5 ignorés, aucun échec ni erreur (28,672 s).

![Courbes de loss](figures/unet_bce_dice/loss_curves.png)

![Courbes de Dice](figures/unet_bce_dice/dice_curves.png)

![Courbes d’IoU](figures/unet_bce_dice/iou_curves.png)

![Écart de généralisation](figures/unet_bce_dice/generalization_gap.png)

![Durée des époques](figures/unet_bce_dice/epoch_duration.png)

### 10.6. Évaluation qualitative et quantitative du U-Net

Évaluation indépendante de la boucle d’entraînement sur les 150 images de validation, à 256 x 256 pixels et au seuil de 0,5. Les 150 identifiants sont uniques et les résultats ne contiennent aucune valeur manquante. Les métriques ci-dessous proviennent de cette évaluation, distincte des métriques AMP de l’époque 30.

| Indicateur | Valeur |
|---|---:|
| Images évaluées | 150 |
| Macro Dice | 74,8916 % |
| Écart-type du Dice | 24,2275 % |
| Dice médian | 83,7174 % |
| Dice maximal | 97,3443 % |
| Dice ≥ 0,90 | 46 (30,67 %) |
| Dice ≥ 0,80 | 86 (57,33 %) |
| Dice ≥ 0,70 | 106 (70,67 %) |
| Dice < 0,50 | 21 (14 %) |
| Dice nul | 3 (2 %) |
| Micro Dice | 75,1833 % |
| Images sous-segmentées | 89 (59,33 %) |
| Images sur-segmentées | 61 (40,67 %) |
| Erreur relative globale de surface | −23,7356 % |
| Part des FN parmi les erreurs | 77,1308 % |

#### Analyse par strate

| Strate | Images | Macro Dice | Macro Precision | Macro Recall | Erreur globale de surface |
|---|---:|---:|---:|---:|---:|
| 0 | 38 | 68,04 % | 63,66 % | 81,79 % | +36,45 % |
| 1 | 37 | 80,02 % | 78,39 % | 84,64 % | +8,43 % |
| 2 | 38 | 81,79 % | 91,62 % | 77,77 % | −15,23 % |
| 3 | 37 | 69,71 % | 95,66 % | 60,43 % | −42,37 % |

Les strates sont définies par la proportion de pixels positifs, et non par une taille physique. Les strates intermédiaires obtiennent les meilleurs Dice moyens. Les trois prédictions vides concernent la strate 0 ; 35 des 37 images de la strate 3 sont sous-segmentées en surface. Les 522 367 FN dépassent les 154 881 FP (rapport 3,37). L’erreur relative moyenne par image (+0,21 %) masque des erreurs opposées : l’erreur absolue relative moyenne atteint 37,98 %. Ces observations sont descriptives et ne démontrent pas les causes des erreurs.

Seize figures qualitatives sont disponibles dans `figures/unet_bce_dice/val/` et cinq rapports CSV dans `results/unet_bce_dice/analysis/val/`. Les exemples sélectionnés ne sont pas représentatifs à eux seuls. La suite locale recense 1 126 tests : 1 120 réussis, 6 ignorés, aucun échec ni erreur, en 32,627 s. Les tests ignorés ne constituent pas une validation. Aucune unité Colab consommée durant cette section.

### 10.7. Architecture DeepLabV3+ et validation technique

`src/models/deeplabv3plus.py` implémente DeepLabV3+ avec un backbone ResNet-50, un module ASPP à cinq branches (convolution 1 x 1, convolutions dilatées de taux 6, 12 et 18, pooling global) et un décodeur fusionnant les caractéristiques de bas et haut niveau. Le modèle renvoie des logits à la résolution d'entrée. `src/models/factory.py` mutualise la construction des modèles pour l'entraînement et l'inférence.

La configuration de référence utilise 40 347 041 paramètres, un output stride de 16, 256 canaux ASPP, une projection bas niveau de 48 canaux et un décodeur de 256 canaux. L'entraînement est réalisé sans poids préentraînés, avec le pipeline BCE + Dice sur GPU T4. La validation technique comprend 199 tests d'architecture et 26 tests de la factory. Avant l'entraînement, la suite locale recensait 1 354 tests : 1 348 réussis, 6 ignorés, aucun échec.

### 10.8. Évaluation de DeepLabV3+ et comparaison préliminaire

Évaluation sur les mêmes 150 images de validation que U-Net, à 256 x 256 pixels. La configuration et l'historique d'entraînement sont disponibles dans `results/deeplabv3plus_bce_dice/`.

| Indicateur | U-Net | DeepLabV3+ |
|---|---:|---:|
| Macro Dice | 74,8916 % | 81,0161 % |
| Écart-type du Dice | 24,23 % | 19,81 % |
| Dice médian | 83,72 % | 88,94 % |
| Dice maximal | 97,34 % | 98,42 % |
| Dice ≥ 0,90 | 46 | 73 |
| Dice < 0,50 | 21 | 13 |
| Dice nul | 3 | 0 |
| Images sous-segmentées en surface | 89 | 47 |
| Images sur-segmentées en surface | 61 | 103 |
| Faux positifs (pixels) | 154 881 | 303 367 |
| Faux négatifs (pixels) | 522 367 | 281 032 |
| Erreur relative globale de surface | −23,74 % | +1,44 % |
| Erreur absolue relative moyenne de surface | 37,98 % | 48,82 % |

DeepLabV3+ améliore le Macro Dice de 6,12 points et réduit la dispersion des scores. Le nombre de faux négatifs diminue, mais celui des faux positifs augmente. La surface globale prédite est proche de la surface annotée, sans garantir une meilleure estimation par image : les erreurs de signes opposés peuvent se compenser.

#### Analyse par strate

| Strate | Images | Macro Dice U-Net | Macro Dice DeepLabV3+ | Precision DeepLabV3+ | Recall DeepLabV3+ | Erreur globale de surface DeepLabV3+ |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 38 | 68,04 % | 72,55 % | 64,86 % | 94,27 % | +102,70 % |
| 1 | 37 | 80,02 % | 80,80 % | 77,77 % | 88,78 % | +29,42 % |
| 2 | 38 | 81,79 % | 87,38 % | 86,78 % | 91,08 % | +8,42 % |
| 3 | 37 | 69,71 % | 83,39 % | 92,03 % | 78,39 % | −19,97 % |

Le gain est particulièrement marqué pour la strate 3 (+13,68 points). La strate 0 reste difficile : 36 images sur 38 sont sur-segmentées en surface. Les résultats décrivent les modèles entraînés et ne permettent pas d'isoler l'effet causal de l'ASPP ou du backbone.

Seize figures qualitatives sont disponibles dans `figures/deeplabv3plus_bce_dice/val/` et cinq rapports statistiques dans `results/deeplabv3plus_bce_dice/analysis/val/`. Le benchmark final est présenté en section 10.11 ; la robustesse est présentée en section 10.12.

### 10.9. Architecture et entraînement de SegFormer

`src/models/segformer.py` implémente SegFormer-B0 : encodeur Mix Transformer hiérarchique, embeddings de patches chevauchants, attention à réduction spatiale, MixFFN et décodeur MLP multiscale. Les logits binaires sont interpolés à la résolution d'entrée. La configuration compte 3 714 401 paramètres.

L'entraînement sur Tesla T4 utilise 700 images, 150 images de validation, une résolution de 256 x 256, un batch de 8, la graine 42, AdamW (learning rate 0,001, weight decay 0,0001), BCE + Dice (alpha 0,5, epsilon 1e-6), AMP, augmentation train, dropout encodeur 0 et décodeur 0,1, dimension de projection 256, patience 7 et seuil 0,5. Les 30 époques ont été réalisées ; la meilleure est la 29 (Macro Dice 75,9989 % dans l'historique). La loss train passe de 0,547038 à 0,257230 ; la loss validation de 0,729962 à 0,299757, avec un minimum de 0,247269 à l'époque 29. Le cumul train et validation est de 284,92 s ; la session dure 5,10 min. Les checkpoints best.pt et last.pt restent hors Git.

### 10.10. Évaluation et analyse des erreurs de SegFormer

Réévaluation de best.pt sur les 150 images de validation, à 256 x 256 et au seuil 0,5.

| Métrique | SegFormer |
|---|---:|
| Macro Accuracy | 92,5279 % |
| Macro Precision | 82,4003 % |
| Macro Recall | 78,0932 % |
| Macro Specificity | 97,6195 % |
| Macro Balanced Accuracy | 87,8564 % |
| Macro Dice | 75,9992 % |
| Micro Dice | 73,4831 % |
| Macro IoU | 64,8791 % |
| Micro IoU | 58,0817 % |
| Dice std | 19,5690 % |
| Latence moyenne | 9,269 ms |
| Latence médiane | 9,122 ms |

Le Dice médian est de 82,82 %, avec 17 images sous 0,5, 104 à au moins 0,7 et 52 à au moins 0,9. Aucun Dice nul ni masque prédit vide. Les 84 sous-segmentations et 66 sur-segmentations correspondent à une erreur globale de surface de −21,08 %, malgré une erreur relative moyenne par image de +8,06 %. Sur 734 537 pixels erronés, 530 477 sont des faux négatifs (72,22 %) et 204 060 des faux positifs.

| Strate | Images | Macro Dice | Macro Precision | Macro Recall | Erreur globale de surface |
|---|---:|---:|---:|---:|---:|
| 0 | 38 | 74,70 % | 66,32 % | 92,61 % | +56,00 % |
| 1 | 37 | 81,65 % | 80,96 % | 85,56 % | +15,45 % |
| 2 | 38 | 77,42 % | 86,96 % | 73,67 % | -11,89 % |
| 3 | 37 | 70,23 % | 95,67 % | 60,25 % | -42,99 % |

Les petites lésions tendent à être surestimées et les grandes sous-estimées. Les 16 figures sélectionnées illustrent les erreurs de contours, les régions manquées et les faux positifs sur les tissus environnants ; elles ne constituent pas un échantillon représentatif. SegFormer dépasse U-Net de 1,11 point de Macro Dice mais reste derrière DeepLabV3+ de 5,02 points sur la validation. Ces résultats proviennent d’un seul entraînement par architecture et ne démontrent ni supériorité statistique ni généralisation externe. Les latences GPU ne sont pas directement comparables aux mesures CPU des baselines.

Les résultats sont disponibles dans `results/segformer_bce_dice/` (configuration, historique, trois CSV d’évaluation et cinq rapports d’analyse) et les 16 figures dans `figures/segformer_bce_dice/val/`. Le benchmark harmonisé est terminé (section 10.11) ; la robustesse est présentée en section 10.12.


### 10.11. Benchmark comparatif harmonisé

Les cinq méthodes sont évaluées sur les mêmes 150 images de validation et 150 images de test, à 256 x 256 pixels, avec les mêmes masques de référence. Les configurations classiques sont sélectionnées sur la validation ; les modèles neuronaux utilisent les meilleurs checkpoints de validation et un seuil de 0,5. Le Macro Dice est le critère principal de classement. Les résultats ci-dessous remplacent les comparaisons préliminaires à résolution native pour le classement final.

| Model | Macro Dice (val) | Macro Dice (test) | Micro Dice (test) | Macro IoU (test) | Precision (macro) | Recall (macro) | Dice std |
|---|---:|---:|---:|---:|---:|---:|---:|
| DeepLabV3+ | 81,02% | 77,79% | 79,28% | 67,41% | 77,77% | 85,80% | 20,35% |
| SegFormer | 76,00% | 75,51% | 73,62% | 63,88% | 82,11% | 76,96% | 18,79% |
| U-Net | 74,89% | 71,25% | 74,43% | 60,77% | 78,78% | 72,39% | 26,51% |
| Otsu | 35,88% | 35,29% | 37,53% | 24,14% | 25,89% | 89,35% | 22,81% |
| K-means | 34,43% | 33,32% | 36,03% | 22,46% | 22,98% | 96,09% | 21,95% |

DeepLabV3+ arrive en tête, avec 2,28 points de Dice de plus que SegFormer et 6,54 points de plus que U-Net. SegFormer obtient la meilleure précision macro et la plus faible dispersion du Dice. Le rappel élevé des baselines s’accompagne d’une faible précision, signe de nombreux faux positifs.

![Macro Dice](figures/benchmark/test_macro_dice.png)

![Macro IoU](figures/benchmark/test_macro_iou.png)

![Precision / Recall](figures/benchmark/test_precision_recall.png)

![Dice distributions](figures/benchmark/test_dice_distributions.png)

#### Écart validation-test

| Model | Delta Macro Dice (pp) |
|---|---:|
| DeepLabV3+ | -3.22 |
| SegFormer | -0.49 |
| U-Net | -3.64 |
| Otsu | -0.59 |
| K-means | -1.11 |

SegFormer présente le plus faible écart observé. Cela ne démontre ni une meilleure généralisation externe ni une robustesse supérieure aux perturbations.

![Validation / test](figures/benchmark/validation_test_dice.png)

#### Analyse par strate sur le test

| Model | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| DeepLabV3+ | 67,06% | 76,56% | 84,53% | 82,91% |
| SegFormer | 68,46% | 84,15% | 78,60% | 70,74% |
| U-Net | 56,89% | 78,34% | 80,92% | 68,74% |
| Otsu | 12,11% | 24,73% | 38,47% | 65,31% |
| K-means | 10,92% | 23,10% | 35,62% | 63,13% |

SegFormer domine les strates 0 et 1 ; DeepLabV3+ domine les strates 2 et 3. Les strates représentent la proportion de pixels positifs et non une taille physique. Ces observations ne permettent pas d’isoler l’effet causal des architectures.

![Strata](figures/benchmark/test_stratum_comparison.png)

#### Efficacité computationnelle

| Model | Device | Latency (ms) | Estimated images/s |
|---|---|---:|---:|
| Otsu | CPU | 0.269 | 3718.62 |
| K-means | CPU | 29.614 | 33.77 |
| U-Net | CUDA | 7.177 | 139.34 |
| SegFormer | CUDA | 9.437 | 105.97 |
| DeepLabV3+ | CUDA | 16.236 | 61.59 |

U-Net est le plus rapide des modèles GPU ; SegFormer offre un compromis qualité-latence intermédiaire. Les débits sont estimés par l’inverse de la latence moyenne, et non mesurés de bout en bout. Les classements de latence sont séparés par périphérique.

![Latency](figures/benchmark/test_inference_latency.png)

![Quality / latency](figures/benchmark/test_quality_latency.png)

#### Validation et artefacts

Les contrôles ont validé 10 combinaisons méthode-split, 1 500 lignes par image, 12 000 comparaisons de métriques individuelles et 98 304 000 évaluations de pixels (pixels répétés entre méthodes). La cohérence intermodèles, la couverture des strates et la reconstruction pondérée du Dice macro sont validées. Les 54 tests spécifiques ont réussi ; la suite globale intermédiaire comptait 1 490 tests dont 6 ignorés. Le total global après les dernières modifications reste à confirmer.

Six CSV validés dans `results/benchmark/` :

| CSV | Rows |
|---|---:|
| `benchmark_summary.csv` | 10 |
| `benchmark_per_image.csv` | 1500 |
| `model_rankings.csv` | 10 |
| `generalization_comparison.csv` | 5 |
| `stratum_comparison.csv` | 40 |
| `efficiency_comparison.csv` | 10 |

Les huit figures PNG ont également passé les contrôles d’intégrité. La robustesse est présentée en section 10.12 ; les répétitions multi-graines et la validation externe restent à réaliser.

À la clôture de la section 11, la suite de tests de régression locale recense 1 544 tests : 1 538 réussis, 6 ignorés, aucun échec ni erreur.
La durée d'exécution est de 136,694 secondes. Les 54 tests spécifiques au benchmark ont réussi.

### 10.12. Évaluation de la robustesse

Les cinq méthodes ont été évaluées sur les 150 images de test à 256 x 256 pixels, avec quatre dégradations (bruit gaussien, flou gaussien, réduction de luminosité et de contraste), chacune à trois niveaux de sévérité. Les masques de référence restent inchangés et les checkpoints sélectionnés sur validation sont réutilisés sans réentraînement. La graine est fixée à 42.

Le protocole couvre 60 combinaisons méthode-dégradation-sévérité et 9 000 prédictions dégradées. Tous les contrôles d’intégrité ont réussi.

#### Résultats globaux

| Méthode | Dice initial | Dice dégradé moyen | Dice sévère moyen | Perte (pp) | Rétention |
|---|---:|---:|---:|---:|---:|
| DeepLabV3+ | 77,79 % | 73,68 % | 68,27 % | 4,11 | 94,72 % |
| SegFormer | 75,51 % | 73,00 % | 70,41 % | 2,51 | 96,68 % |
| U-Net | 71,25 % | 56,49 % | 35,59 % | 14,76 | 79,28 % |
| Otsu | 35,29 % | 35,21 % | 35,14 % | 0,08 | 99,78 % |
| K-means | 33,32 % | 33,51 % | 33,79 % | -0,19 | 100,57 % |

DeepLabV3+ domine en qualité absolue moyenne (73,68 %), tandis que SegFormer conserve mieux son Dice parmi les réseaux neuronaux (96,68 %). La rétention est le rapport du Dice dégradé moyen au Dice initial. La stabilité des baselines ne compense pas leur faible qualité absolue ; la légère amélioration de K-means ne démontre pas un bénéfice général des dégradations.

#### Résultats par dégradation

| Méthode | Bruit | Flou | Luminosité | Contraste |
|---|---:|---:|---:|---:|
| DeepLabV3+ | 74,66 % | 76,22 % | 70,69 % | 73,16 % |
| SegFormer | 73,73 % | 73,83 % | 72,94 % | 71,51 % |
| U-Net | 65,21 % | 51,86 % | 48,56 % | 60,33 % |
| Otsu | 35,03 % | 35,21 % | 35,31 % | 35,29 % |
| K-means | 33,14 % | 33,37 % | 33,79 % | 33,75 % |

#### Résultats par sévérité

| Méthode | Légère | Modérée | Sévère |
|---|---:|---:|---:|
| DeepLabV3+ | 77,39 % | 75,39 % | 68,27 % |
| SegFormer | 74,86 % | 73,74 % | 70,41 % |
| U-Net | 70,41 % | 63,48 % | 35,59 % |
| Otsu | 35,25 % | 35,24 % | 35,14 % |
| K-means | 33,33 % | 33,42 % | 33,79 % |

SegFormer dépasse DeepLabV3+ de 2,14 points sous dégradations sévères. U-Net perd 35,67 points par rapport aux images originales. Les mécanismes multi-échelles et d’attention constituent des hypothèses explicatives, non des effets causaux démontrés.

#### Artefacts et validation

`results/robustness/comparison/`

| CSV | Lignes |
|---|---:|
| `robustness_per_image.csv` | 9000 |
| `robustness_summary.csv` | 60 |
| `robustness_ranking.csv` | 5 |
| `corruption_comparison.csv` | 20 |
| `severity_comparison.csv` | 15 |

![corruption curves](figures/robustness/corruption_curves.png)

![mean robustness comparison](figures/robustness/mean_robustness_comparison.png)

![quality retention tradeoff](figures/robustness/quality_retention_tradeoff.png)

![robustness heatmap](figures/robustness/robustness_heatmap.png)

![severe corruption comparison](figures/robustness/severe_corruption_comparison.png)

![severity curves](figures/robustness/severity_curves.png)

Les 17 tests de consolidation ont réussi en 1,912 s. La suite complète recense 1 661 tests : 1 655 réussis, 6 ignorés, aucun échec (71,239 s).

#### Synthèse scientifique

DeepLabV3+ maximise le Dice initial et dégradé moyen ; SegFormer offre un compromis qualité-latence et la meilleure qualité sous dégradations sévères ; U-Net reste le réseau le plus rapide sur le GPU mesuré. Les résultats ne démontrent pas de supériorité statistique ni de validité clinique.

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
- Les résultats U-Net, DeepLabV3+ et SegFormer reposent chacun sur un seul entraînement ; la variabilité entre graines reste à mesurer.
- Les analyses par strate sont descriptives ; le benchmark final harmonise la résolution, mais les latences CPU et GPU ne sont pas directement comparables.
- Aucune validation externe n'a encore été réalisée.

- Les dégradations synthétiques ne couvrent pas toute la variabilité clinique réelle.
- Les moyennes de robustesse pondèrent également les conditions étudiées ; aucune fréquence clinique n’est supposée.
- Les effets propres aux composants architecturaux nécessitent des ablations et des répétitions indépendantes.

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

Pipeline expérimental principal terminé.

Étape actuelle : section 12 terminée sur le plan expérimental et documentée.

Section 13 : expériences facultatives reportées.

Prochaine étape : section 14, synthèse scientifique et finalisation du projet.

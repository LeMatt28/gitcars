# CarPrice

> **Used Car Price Analysis & Prediction System**
> Projet mirroir de TARDIS, appliqué à la prédiction du prix de voitures d'occasion.

---

## Vue d'ensemble

CarPrice est un projet de data science développé pour analyser un dataset public de ventes de voitures d'occasion aux États-Unis et construire un modèle prédictif capable d'estimer le prix d'un véhicule à partir de ses caractéristiques.

Le projet suit les mêmes quatre grandes étapes que TARDIS :

1. **Nettoyage & Préparation des données**
2. **Analyse Exploratoire (EDA)**
3. **Modélisation Prédictive**
4. **Dashboard Interactif Streamlit**

---

## Objectifs

- Nettoyer et préparer les données de ventes de voitures
- Explorer les données avec des visualisations
- Construire et évaluer un modèle de régression pour prédire le prix (en dollars)
- Déployer un dashboard Streamlit intégrant le modèle entraîné

---

## Structure du repository

```
📁 CarPrice
├── cleared_dataset.csv
├── data
│   └── project_dataset.csv
├── model.pkl
├── requirements.txt
├── car_dashboard.py
├── car_eda.py
└── car_model.py
```

### Description des fichiers

| Fichier                | Description                                              |
| ----------------------- | --------------------------------------------------------- |
| `requirements.txt`      | Dépendances du projet                                     |
| `car_eda.py`            | Nettoyage, préparation et analyse exploratoire            |
| `cleared_dataset.csv`   | Dataset nettoyé, exporté depuis `car_eda.py`               |
| `car_model.py`          | Entraînement, évaluation et sélection du modèle           |
| `model.pkl`             | Modèle de régression entraîné                             |
| `car_dashboard.py`      | Dashboard interactif Streamlit                            |
| `README.md`             | Documentation du projet                                   |

---

## Source des données

Dataset public : [`us_cars.csv`](https://raw.githubusercontent.com/stat-lu/dataviz/main/data/us_cars.csv)

Colonnes utilisées : `brand`, `model`, `year`, `mileage`, `title_status`, `price`.

---

# Étape 1 — Nettoyage & Préparation

Réalisé dans **`car_eda.py`**

- Chargement et inspection du dataset
- Suppression des doublons
- Suppression des lignes avec un prix à 0 (véhicules "salvage insurance" sans valeur de vente réelle)
- Normalisation du texte (marque, modèle, statut en majuscules)
- Conversion des types numériques

### Sortie

- `cleared_dataset.csv`

---

# Étape 2 — Analyse Exploratoire

Également dans **`car_eda.py`**

- Statistiques descriptives sur le prix
- Distribution du prix (histogramme)
- Comparaison du prix moyen par marque (top 10)

---

# Étape 3 — Modélisation Prédictive

Implémenté dans **`car_model.py`**

### Cible

Prédire :

```
Le prix du véhicule (en $)
```

### Processus

- Encodage des variables catégorielles (One-Hot Encoding)
- Split train/test (80/20)
- Comparaison Baseline (moyenne) / Régression Linéaire / Random Forest
- Évaluation : RMSE, MAE, R²

### Résultats obtenus

| Modèle              | MAE    | RMSE   | R²    |
| -------------------- | ------ | ------ | ----- |
| Baseline (moyenne)   | 9482   | 11927  | -0.00 |
| Régression Linéaire  | 4819   | 6732   | 0.68  |
| Random Forest        | 4701   | 6936   | 0.66  |

Les deux modèles battent nettement la baseline. Contrairement à TARDIS, la régression linéaire égale voire dépasse légèrement le Random Forest ici — probablement à cause de la forte cardinalité de la colonne `model` (126 valeurs uniques), qui dilue l'avantage habituel des forêts aléatoires après encodage One-Hot.

### Sortie

- `model.pkl` (utilisé dans le dashboard)

---

# Étape 4 — Dashboard Streamlit

Implémenté dans **`car_dashboard.py`**

## Fonctionnalités

### Statistiques globales

- Prix moyen
- Nombre de voitures
- Kilométrage moyen

### Filtres interactifs

- Filtrage par marque
- Comparaison du prix moyen par marque

### Interface de prédiction

L'utilisateur saisit :

- Marque
- Modèle
- Année
- Kilométrage
- Statut du titre

Le dashboard retourne :

```
Prix estimé (en $)
```

---

# Installation & Lancement

## Cloner le repository

```
git clone <votre-repo-url>
cd CarPrice
```

## Installer les dépendances

```
pip install -r requirements.txt
```

## Préparer les données et entraîner le modèle

```
python car_eda.py
python car_model.py
```

## Lancer le dashboard

```
streamlit run car_dashboard.py
```

---

# Technologies utilisées

- Python
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- joblib
- streamlit

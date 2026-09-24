"""
Nettoyage et exploration du dataset de voitures d'occasion.
Équivalent de tardis_eda.ipynb dans le projet TARDIS.
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Définition chemin vers fichier de données
path = "./data/project_dataset.csv"

# Lecture fichier CSV
df = pd.read_csv(path)

# Suppression doublons
df = df.drop_duplicates()

# Suppression des lignes avec price == 0
# (majoritairement des véhicules "salvage insurance" sans prix de vente réel,
# donc pas exploitables comme cible d'entraînement)
df = df[df["price"] > 0]

# Normalisation du texte des colonnes catégorielles
df["brand"] = df["brand"].astype(str).str.upper()
df["model"] = df["model"].astype(str).str.upper()
df["title_status"] = df["title_status"].astype(str).str.upper()

# Conversion des colonnes numériques (au cas où elles seraient en texte)
for col in ["year", "mileage"]:
    if df[col].dtype == object:
        df[col] = df[col].astype(str).str.replace(",", ".", regex=False)
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=["year", "mileage", "price"])

# Sauvegarde dataset nettoyé
df.to_csv("cleared_dataset.csv", index=False)
print(f"Dataset nettoyé : {df.shape[0]} lignes, {df.shape[1]} colonnes")
print(df.head())

# --- Statistiques descriptives ---
print("\nStatistiques sur le prix :")
print(df["price"].describe())

# --- Distribution du prix ---
plt.figure(figsize=(8, 5))
sns.histplot(df["price"], bins=30, kde=True)
plt.title("Distribution du prix des voitures d'occasion")
plt.xlabel("Prix ($)")
plt.savefig("eda_price_distribution.png", dpi=100, bbox_inches="tight")
plt.close()

# --- Prix moyen par marque (top 10 marques les plus fréquentes) ---
top_brands = df["brand"].value_counts().head(10).index
brand_price = (
    df[df["brand"].isin(top_brands)]
    .groupby("brand")["price"]
    .mean()
    .sort_values()
)

plt.figure(figsize=(10, 6))
brand_price.plot(kind="barh")
plt.title("Prix moyen par marque (Top 10 marques les plus fréquentes)")
plt.xlabel("Prix moyen ($)")
plt.savefig("eda_price_by_brand.png", dpi=100, bbox_inches="tight")
plt.close()

print("\nPrix moyen par marque (top 10) :")
print(brand_price.sort_values(ascending=False))

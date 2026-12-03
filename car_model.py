"""
Entraînement et évaluation du modèle de prédiction de prix.
Équivalent de tardis_model.ipynb dans le projet TARDIS.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib


def main():
    if not os.path.exists("cleared_dataset.csv"):
        raise FileNotFoundError(
            "cleared_dataset.csv introuvable. Lancez d'abord car_eda.py"
        )

    df = pd.read_csv("cleared_dataset.csv")

    target = "price"

    # Colonnes utilisées pour prédire le prix
    features = ["brand", "year", "mileage", "title_status"]

    X = df[features].copy()
    y = df[target].copy()

    # Encodage des variables catégorielles
    X = pd.get_dummies(X, drop_first=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # --- Baseline : toujours prédire le prix moyen ---
    baseline_value = y_train.mean()
    baseline_pred = np.full(len(y_test), baseline_value)
    print("Baseline (moyenne)")
    print("MAE :", mean_absolute_error(y_test, baseline_pred))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, baseline_pred)))
    print("R2  :", r2_score(y_test, baseline_pred))

    # --- Régression linéaire (comparaison) ---
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)
    print("\nRégression Linéaire")
    print("MAE :", mean_absolute_error(y_test, y_pred_lr))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_lr)))
    print("R2  :", r2_score(y_test, y_pred_lr))

    # --- Random Forest (modèle final) ---
    rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    print("\nRandom Forest")
    print("MAE :", mean_absolute_error(y_test, y_pred_rf))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_rf)))
    print("R2  :", r2_score(y_test, y_pred_rf))

    # Sauvegarde du modèle retenu
    joblib.dump(rf, "model.pkl")
    print("\nModèle sauvegardé en 'model.pkl'")


if __name__ == "__main__":
    main()

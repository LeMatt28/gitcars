import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib

st.set_page_config(page_title="Dashboard CarPrice", layout="wide")
st.title("CarPrice : Prédiction du Prix des Voitures d'Occasion")


@st.cache_data
def load_data():
    df = pd.read_csv("cleared_dataset.csv")
    df["brand"] = df["brand"].astype(str).str.upper()
    df["model"] = df["model"].astype(str).str.upper()
    df["title_status"] = df["title_status"].astype(str).str.upper()
    cols_num = ["year", "mileage", "price"]
    for col in cols_num:
        if df[col].dtype == object:
            df[col] = df[col].astype(str).str.replace(",", ".", regex=False)
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


@st.cache_resource
def load_model():
    return joblib.load("model.pkl")


df = load_data()
model = load_model()


st.sidebar.header("Filtres d'analyse")

liste_marques = df["brand"].dropna().unique().tolist()
liste_marques.sort()

choix_marque = st.sidebar.selectbox("Choix de la marque", ["Toutes"] + liste_marques)

if choix_marque != "Toutes":
    df_filtre = df[df["brand"] == choix_marque]
else:
    df_filtre = df

st.header("Statistiques Globales")
col1, col2, col3 = st.columns(3)

prix_moyen = df_filtre["price"].mean()
total_voitures = len(df_filtre)
km_moyen = df_filtre["mileage"].mean()

col1.metric("Prix Moyen ($)", round(prix_moyen, 2) if pd.notna(prix_moyen) else 0)
col2.metric("Nombre de Voitures", int(total_voitures))
col3.metric("Kilométrage Moyen", round(km_moyen, 0) if pd.notna(km_moyen) else 0)

st.divider()

st.header("Visualisation des Prix")
st.write("Top 10 des marques avec le prix moyen le plus élevé.")

top_marques = (
    df_filtre.groupby("brand")["price"].mean().sort_values(ascending=False).head(10)
)

fig, ax = plt.subplots(figsize=(6, 4))
top_marques.plot(kind="barh", ax=ax, color="#630079")
ax.set_xlabel("Prix moyen ($)")
ax.set_ylabel("Marque")
ax.invert_yaxis()
st.pyplot(fig)

st.divider()

st.header("Prédire un Prix")

with st.form("form_prediction"):
    c1, c2 = st.columns(2)
    with c1:
        marque_input = st.selectbox("Marque", liste_marques)
        modeles_dispo = sorted(
            df[df["brand"] == marque_input]["model"].unique().tolist()
        )
        modele_input = st.selectbox("Modèle", modeles_dispo)
        annee_input = st.number_input(
            "Année", min_value=1990, max_value=2026, value=2018
        )
    with c2:
        km_input = st.number_input("Kilométrage", min_value=0, value=50000)
        statut_input = st.selectbox(
            "Statut du titre", df["title_status"].unique().tolist()
        )
    bouton = st.form_submit_button("Lancer la prédiction")

    if bouton:
        input_user = pd.DataFrame(
            {
                "brand": [marque_input],
                "model": [modele_input],
                "year": [annee_input],
                "mileage": [km_input],
                "title_status": [statut_input],
            }
        )
        features = ["brand", "model", "year", "mileage", "title_status"]
        df_brut = df[features]
        df_combine = pd.concat([df_brut, input_user], ignore_index=True)
        df_dummies = pd.get_dummies(df_combine, drop_first=True)
        ligne_utilisateur = df_dummies.tail(1)
        ligne_utilisateur = ligne_utilisateur.reindex(
            columns=model.feature_names_in_, fill_value=0
        )
        prediction = model.predict(ligne_utilisateur)[0]
        st.success(f"Le prix estimé pour ce véhicule est de : **{prediction:,.2f} $**")

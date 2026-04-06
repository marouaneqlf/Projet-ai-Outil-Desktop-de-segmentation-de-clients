"""
setup_project.py
────────────────
Ingénieur DevOps / Développeur Python
Génère automatiquement l'arborescence complète du projet
"Segmentation Client" (K-Means + Streamlit).

Usage :
    python setup_project.py
"""

import os
import csv
import random
import textwrap

# ─────────────────────────────────────────────
# 1.  ARBORESCENCE DES DOSSIERS
# ─────────────────────────────────────────────
DIRS = ["data", "models", "src"]

for d in DIRS:
    os.makedirs(d, exist_ok=True)
    print(f"[✓] Dossier créé : {d}/")


# ─────────────────────────────────────────────
# 2.  FICHIER  src/app.py  (Streamlit complet)
# ─────────────────────────────────────────────
APP_CODE = textwrap.dedent("""\
    \"\"\"
    app.py  –  Segmentation Client avec K-Means
    Lancement : streamlit run src/app.py
    \"\"\"

    import os
    import pickle

    import pandas as pd
    import numpy as np
    import streamlit as st
    import plotly.express as px
    import plotly.graph_objects as go
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score

    # ── Configuration de la page ───────────────────────────────────────────────
    st.set_page_config(
        page_title="Segmentation Client",
        page_icon="🎯",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("🎯 Segmentation Client — K-Means Clustering")
    st.markdown("---")

    # ── Sidebar ────────────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("⚙️ Paramètres")

        data_path = st.text_input(
            "Chemin du fichier CSV",
            value=os.path.join("data", "mall_customers.csv"),
        )

        n_clusters = st.slider("Nombre de clusters (K)", min_value=2, max_value=10, value=4)

        features_available = []          # rempli après chargement
        scale_data = st.checkbox("Normaliser les données", value=True)

        st.markdown("---")
        run_btn = st.button("🚀 Lancer la segmentation", use_container_width=True)

    # ── Chargement des données ─────────────────────────────────────────────────
    @st.cache_data
    def load_data(path: str) -> pd.DataFrame:
        return pd.read_csv(path)

    if not os.path.exists(data_path):
        st.error(f"Fichier introuvable : **{data_path}**")
        st.stop()

    df = load_data(data_path)

    # ── Aperçu des données ─────────────────────────────────────────────────────
    col1, col2, col3 = st.columns(3)
    col1.metric("📦 Nombre de clients", len(df))
    col2.metric("📋 Colonnes", len(df.columns))
    col3.metric("❌ Valeurs manquantes", int(df.isnull().sum().sum()))

    with st.expander("👁️ Aperçu du jeu de données"):
        st.dataframe(df.head(20), use_container_width=True)

    st.markdown("---")

    # ── Sélection des features numériques ─────────────────────────────────────
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    selected_features = st.multiselect(
        "Sélectionner les variables pour le clustering",
        options=numeric_cols,
        default=numeric_cols[:3] if len(numeric_cols) >= 3 else numeric_cols,
    )

    if len(selected_features) < 2:
        st.warning("⚠️ Veuillez sélectionner au moins 2 variables.")
        st.stop()

    X = df[selected_features].dropna()

    # ── Méthode du coude ──────────────────────────────────────────────────────
    st.subheader("📐 Méthode du Coude (Elbow Method)")

    @st.cache_data
    def compute_inertia(data: np.ndarray, max_k: int = 10):
        inertias, silhouettes = [], []
        for k in range(2, max_k + 1):
            km = KMeans(n_clusters=k, random_state=42, n_init="auto")
            km.fit(data)
            inertias.append(km.inertia_)
            silhouettes.append(silhouette_score(data, km.labels_))
        return inertias, silhouettes

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X) if scale_data else X.values

    inertias, silhouettes = compute_inertia(X_scaled)

    fig_elbow = go.Figure()
    fig_elbow.add_trace(go.Scatter(
        x=list(range(2, 11)), y=inertias,
        mode="lines+markers",
        marker=dict(size=8, color="#636EFA"),
        name="Inertie",
    ))
    fig_elbow.update_layout(
        title="Inertie en fonction du nombre de clusters",
        xaxis_title="K", yaxis_title="Inertie",
        template="plotly_dark",
    )
    st.plotly_chart(fig_elbow, use_container_width=True)

    # ── Segmentation ──────────────────────────────────────────────────────────
    if run_btn:
        with st.spinner("Clustering en cours…"):
            km_final = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
            clusters = km_final.fit_predict(X_scaled)

            df_result = X.copy()
            df_result["Cluster"] = clusters.astype(str)

            # Sauvegarde du modèle
            os.makedirs("models", exist_ok=True)
            with open(os.path.join("models", "kmeans_model.pkl"), "wb") as f:
                pickle.dump(km_final, f)

        st.success(f"✅ Segmentation terminée — {n_clusters} clusters détectés !")
        st.markdown("---")

        # ── Visualisation 2D (PCA si > 2 features) ───────────────────────────
        st.subheader("🗺️ Visualisation des Clusters")

        if X_scaled.shape[1] > 2:
            pca = PCA(n_components=2)
            coords = pca.fit_transform(X_scaled)
            x_label, y_label = "PC1", "PC2"
            explained = pca.explained_variance_ratio_ * 100
            st.info(
                f"Réduction PCA : PC1={explained[0]:.1f}%  |  PC2={explained[1]:.1f}%  "
                f"|  Variance expliquée totale={sum(explained):.1f}%"
            )
        else:
            coords = X_scaled
            x_label, y_label = selected_features[0], selected_features[1]

        df_plot = pd.DataFrame(
            {"x": coords[:, 0], "y": coords[:, 1], "Cluster": clusters.astype(str)}
        )
        fig_scatter = px.scatter(
            df_plot, x="x", y="y", color="Cluster",
            title="Distribution des clients par cluster",
            labels={"x": x_label, "y": y_label},
            template="plotly_dark",
            color_discrete_sequence=px.colors.qualitative.Bold,
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

        # ── Statistiques par cluster ──────────────────────────────────────────
        st.subheader("📊 Profil de chaque Cluster")
        cluster_stats = df_result.groupby("Cluster")[selected_features].mean().round(2)
        st.dataframe(cluster_stats, use_container_width=True)

        fig_bar = px.bar(
            cluster_stats.reset_index().melt(id_vars="Cluster"),
            x="Cluster", y="value", color="variable",
            barmode="group",
            title="Moyennes des variables par cluster",
            template="plotly_dark",
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        # ── Distribution des clusters ─────────────────────────────────────────
        st.subheader("🥧 Répartition des clients")
        cluster_counts = df_result["Cluster"].value_counts().reset_index()
        cluster_counts.columns = ["Cluster", "Nombre"]
        fig_pie = px.pie(
            cluster_counts, names="Cluster", values="Nombre",
            title="Part de chaque cluster",
            template="plotly_dark",
            color_discrete_sequence=px.colors.qualitative.Bold,
        )
        st.plotly_chart(fig_pie, use_container_width=True)

        # ── Score de silhouette ───────────────────────────────────────────────
        sil = silhouette_score(X_scaled, clusters)
        st.metric("📏 Score de Silhouette", f"{sil:.4f}", help="Proche de 1 = clusters bien séparés")

        # ── Export ────────────────────────────────────────────────────────────
        st.subheader("💾 Télécharger les résultats")
        csv_out = df_result.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Télécharger le CSV segmenté",
            data=csv_out,
            file_name="clients_segmentes.csv",
            mime="text/csv",
        )
""")

app_path = os.path.join("src", "app.py")
with open(app_path, "w", encoding="utf-8") as f:
    f.write(APP_CODE)
print(f"[✓] Fichier créé   : {app_path}")


# ─────────────────────────────────────────────
# 3.  FICHIER  requirements.txt
# ─────────────────────────────────────────────
REQUIREMENTS = textwrap.dedent("""\
    streamlit>=1.32.0
    pandas>=2.0.0
    numpy>=1.24.0
    scikit-learn>=1.3.0
    plotly>=5.18.0
    openpyxl>=3.1.0
""")

req_path = "requirements.txt"
with open(req_path, "w", encoding="utf-8") as f:
    f.write(REQUIREMENTS)
print(f"[✓] Fichier créé   : {req_path}")


# ─────────────────────────────────────────────
# 4.  DONNÉES FICTIVES  data/mall_customers.csv
# ─────────────────────────────────────────────
random.seed(42)

SEGMENTS = [
    # (age_range, income_range, score_range, gender_w)  – 4 profils réalistes
    {"age": (18, 30), "income": (15, 40),  "score": (60, 99), "female_prob": 0.60},  # Jeunes dépensiers
    {"age": (30, 50), "income": (60, 120), "score": (40, 75), "female_prob": 0.45},  # Cadres moyens
    {"age": (50, 70), "income": (80, 150), "score": (10, 40), "female_prob": 0.50},  # Seniors aisés prudents
    {"age": (20, 45), "income": (15, 45),  "score": (10, 45), "female_prob": 0.55},  # Budget limité
]

csv_path = os.path.join("data", "mall_customers.csv")
fieldnames = ["CustomerID", "Gender", "Age", "Annual_Income_k", "Spending_Score"]

with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()

    customer_id = 1
    for seg in SEGMENTS:
        n = 50  # 50 clients par segment → 200 total
        for _ in range(n):
            age    = random.randint(*seg["age"])
            income = random.randint(*seg["income"])
            score  = random.randint(*seg["score"])
            gender = "Female" if random.random() < seg["female_prob"] else "Male"
            writer.writerow({
                "CustomerID":      customer_id,
                "Gender":          gender,
                "Age":             age,
                "Annual_Income_k": income,
                "Spending_Score":  score,
            })
            customer_id += 1

print(f"[✓] Fichier créé   : {csv_path}  (200 clients fictifs, 4 segments)")


# ─────────────────────────────────────────────
# 5.  RÉSUMÉ FINAL
# ─────────────────────────────────────────────
print()
print("=" * 60)
print("  PROJET PRÊT  🚀  Segmentation Client — K-Means + Streamlit")
print("=" * 60)
print()
print("  Arborescence générée :")
print("  ├── data/")
print("  │   └── mall_customers.csv")
print("  ├── models/             (contiendra kmeans_model.pkl)")
print("  ├── src/")
print("  │   └── app.py")
print("  └── requirements.txt")
print()
print("  ① Installer les dépendances :")
print("      pip install -r requirements.txt")
print()
print("  ② Lancer l'application :")
print("      streamlit run src/app.py")
print()
print("=" * 60)

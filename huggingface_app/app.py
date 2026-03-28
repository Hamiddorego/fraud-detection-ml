"""
Fraud Detection Dashboard - Deployed on Hugging Face Spaces
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import time
from datetime import datetime

# Configuration de la page
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🔒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Cache pour charger le modèle une seule fois
@st.cache_resource
def load_model():
    """Charge le modèle et le scaler"""
    try:
        model = joblib.load('xgboost_fraud_model.pkl')
        scaler = joblib.load('scaler.pkl')
        return model, scaler, True
    except Exception as e:
        st.error(f"❌ Erreur de chargement : {str(e)}")
        return None, None, False

# Fonction de prédiction
def predict_fraud(transaction_data, model, scaler):
    """Fait une prédiction sur une transaction"""
    start_time = time.time()
    
    # Ordre des features
    feature_order = ['Time', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9',
                    'V10', 'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18',
                    'V19', 'V20', 'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27',
                    'V28', 'Amount']
    
    # Extraire les valeurs dans le bon ordre
    features = [transaction_data[feature] for feature in feature_order]
    
    # Convertir en array numpy
    X = np.array(features).reshape(1, -1)
    
    # Normaliser
    X_scaled = scaler.transform(X)
    
    # Prédire
    probability = model.predict_proba(X_scaled)[0, 1]
    is_fraud = probability >= 0.5
    
    # Niveau de risque
    if probability >= 0.9:
        risk_level = "CRITICAL"
    elif probability >= 0.7:
        risk_level = "HIGH"
    elif probability >= 0.5:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"
    
    processing_time = (time.time() - start_time) * 1000
    
    return is_fraud, probability, risk_level, processing_time

# Charger le modèle
model, scaler, model_loaded = load_model()

# Titre principal
st.title("🔒 Fraud Detection System")
st.markdown("### Système de Détection de Fraudes en Temps Réel")
st.markdown("---")

# Statut du modèle
col1, col2, col3 = st.columns(3)

with col1:
    if model_loaded:
        st.success("✅ Modèle : CHARGÉ")
    else:
        st.error("❌ Modèle : NON CHARGÉ")

with col2:
    st.info("🎯 Recall : 83.67%")

with col3:
    st.info("⚡ Temps : < 100ms")

st.markdown("---")

# Sidebar
st.sidebar.title("📋 Navigation")
page = st.sidebar.radio(
    "Menu",
    ["🏠 Accueil", "🔮 Test de Transaction", "📊 À Propos"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("""
**Performances du Modèle**

- ✅ Recall: 83.67%
- ✅ Précision: 86.45%
- ✅ AUC-ROC: 0.9783
- ✅ Faux positifs: 0.023%

**Feature clé** : V14
""")

# ============================================================
# PAGE 1 : ACCUEIL
# ============================================================
if page == "🏠 Accueil":
    st.header("📊 Vue d'ensemble")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("🎯 Recall", "83.67%", "Fraudes détectées")
    
    with col2:
        st.metric("✅ Précision", "86.45%", "Transactions normales")
    
    with col3:
        st.metric("⚡ Latence", "< 100ms", "Temps réel")
    
    with col4:
        st.metric("🔑 Feature clé", "V14", "Plus importante")
    
    st.markdown("---")
    
    st.subheader("🎯 Problème métier")
    st.write("""
    - **0.1%** des transactions sont frauduleuses mais représentent des **millions d'euros de pertes**
    - Le système détecte **83.67%** des fraudes avec seulement **0.023%** de faux positifs
    - Temps de prédiction **< 100ms** pour un scoring en temps réel
    """)
    
    st.markdown("---")
    
    st.subheader("🛠️ Stack Technique")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **Machine Learning**
        - Algorithme : XGBoost Classifier
        - Dataset : 284,000 transactions
        - Features : 28 variables PCA + Time + Amount
        """)
    
    with col2:
        st.markdown("""
        **Déploiement**
        - Framework : Streamlit
        - Hébergement : Hugging Face Spaces
        - Disponibilité : 24/7
        """)

# ============================================================
# PAGE 2 : TEST DE TRANSACTION
# ============================================================
elif page == "🔮 Test de Transaction":
    st.header("🔮 Tester une Transaction")
    
    if not model_loaded:
        st.error("❌ Le modèle n'est pas chargé. Impossible de faire des prédictions.")
    else:
        st.info("💡 Modifie les valeurs ci-dessous pour tester différents scénarios de transactions")
        
        with st.form("transaction_form"):
            st.subheader("📝 Informations de la transaction")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                time_val = st.number_input("⏰ Time (secondes)", value=406.0, format="%.2f", 
                                          help="Temps écoulé depuis la première transaction du dataset")
                amount = st.number_input("💰 Amount (€)", value=100.0, min_value=0.0, format="%.2f",
                                        help="Montant de la transaction")
            
            with col2:
                v14 = st.number_input("🔑 V14 (Feature clé)", value=-4.29, format="%.2f",
                                     help="Variable la plus importante. V14 < -3 = forte probabilité de fraude")
                v4 = st.number_input("📊 V4", value=3.99, format="%.2f")
            
            with col3:
                v12 = st.number_input("📊 V12", value=-2.90, format="%.2f")
                v10 = st.number_input("📊 V10", value=-2.77, format="%.2f")
            
            st.markdown("---")
            
            with st.expander("⚙️ Paramètres avancés (optionnel)"):
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    v1 = st.number_input("V1", value=-2.31, format="%.2f")
                    v2 = st.number_input("V2", value=1.95, format="%.2f")
                    v3 = st.number_input("V3", value=-1.61, format="%.2f")
                    v5 = st.number_input("V5", value=-0.52, format="%.2f")
                    v6 = st.number_input("V6", value=-1.43, format="%.2f")
                    v7 = st.number_input("V7", value=-2.54, format="%.2f")
                    v8 = st.number_input("V8", value=1.39, format="%.2f")
                    v9 = st.number_input("V9", value=-2.77, format="%.2f")
                    v11 = st.number_input("V11", value=3.20, format="%.2f")
                
                with col2:
                    v13 = st.number_input("V13", value=-0.60, format="%.2f")
                    v15 = st.number_input("V15", value=0.39, format="%.2f")
                    v16 = st.number_input("V16", value=-1.14, format="%.2f")
                    v17 = st.number_input("V17", value=-2.83, format="%.2f")
                    v18 = st.number_input("V18", value=-0.02, format="%.2f")
                    v19 = st.number_input("V19", value=0.42, format="%.2f")
                    v20 = st.number_input("V20", value=0.13, format="%.2f")
                    v21 = st.number_input("V21", value=0.52, format="%.2f")
                    v22 = st.number_input("V22", value=-0.04, format="%.2f")
                
                with col3:
                    v23 = st.number_input("V23", value=-0.47, format="%.2f")
                    v24 = st.number_input("V24", value=0.32, format="%.2f")
                    v25 = st.number_input("V25", value=0.04, format="%.2f")
                    v26 = st.number_input("V26", value=0.18, format="%.2f")
                    v27 = st.number_input("V27", value=0.26, format="%.2f")
                    v28 = st.number_input("V28", value=-0.14, format="%.2f")
            
            submit = st.form_submit_button("🚀 Analyser la Transaction", type="primary", use_container_width=True)
        
        if submit:
            # Construire la transaction
            transaction = {
                "Time": time_val,
                "V1": v1,
                "V2": v2,
                "V3": v3,
                "V4": v4,
                "V5": v5,
                "V6": v6,
                "V7": v7,
                "V8": v8,
                "V9": v9,
                "V10": v10,
                "V11": v11,
                "V12": v12,
                "V13": v13,
                "V14": v14,
                "V15": v15,
                "V16": v16,
                "V17": v17,
                "V18": v18,
                "V19": v19,
                "V20": v20,
                "V21": v21,
                "V22": v22,
                "V23": v23,
                "V24": v24,
                "V25": v25,
                "V26": v26,
                "V27": v27,
                "V28": v28,
                "Amount": amount
            }
            
            # Prédiction
            with st.spinner("🔄 Analyse en cours..."):
                is_fraud, probability, risk_level, processing_time = predict_fraud(transaction, model, scaler)
            
            st.markdown("---")
            st.subheader("📋 Résultat de l'Analyse")
            
            # Message principal
            if is_fraud:
                st.error(f"⚠️ **FRAUDE DÉTECTÉE !** Probabilité : {probability*100:.2f}%")
            else:
                st.success(f"✅ **Transaction Normale** - Probabilité de fraude : {probability*100:.2f}%")
            
            # Métriques
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Probabilité de fraude", f"{probability*100:.2f}%")
            
            with col2:
                risk_colors = {
                    'LOW': '🟢',
                    'MEDIUM': '🟡',
                    'HIGH': '🟠',
                    'CRITICAL': '🔴'
                }
                st.metric("Niveau de risque", f"{risk_colors[risk_level]} {risk_level}")
            
            with col3:
                st.metric("Temps de traitement", f"{processing_time:.2f} ms")
            
            with col4:
                decision = "❌ BLOQUER" if is_fraud else "✅ AUTORISER"
                st.metric("Décision", decision)
            
            # Jauge
            st.markdown("---")
            st.subheader("📊 Visualisation du Risque")
            
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=probability * 100,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Probabilité de Fraude (%)"},
                gauge={
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "darkred" if is_fraud else "green"},
                    'steps': [
                        {'range': [0, 50], 'color': "lightgreen"},
                        {'range': [50, 70], 'color': "yellow"},
                        {'range': [70, 90], 'color': "orange"},
                        {'range': [90, 100], 'color': "red"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 50
                    }
                }
            ))
            
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)

# ============================================================
# PAGE 3 : À PROPOS
# ============================================================
elif page == "📊 À Propos":
    st.header("📊 À Propos du Projet")
    
    st.markdown("""
    ## 🎯 Objectif
    
    Système de détection de fraudes bancaires en temps réel utilisant le Machine Learning.
    
    ## 📈 Performances
    
    | Métrique | Valeur |
    |----------|--------|
    | **Recall** | 83.67% |
    | **Précision** | 86.45% |
    | **AUC-ROC** | 0.9783 |
    | **Taux de faux positifs** | 0.023% |
    | **Temps de prédiction** | < 100ms |
    
    ## 🛠️ Technologies Utilisées
    
    - **Machine Learning** : XGBoost
    - **Frontend** : Streamlit
    - **Hébergement** : Hugging Face Spaces
    - **Dataset** : Credit Card Fraud Detection (Kaggle)
    
    ## 🔑 Feature la Plus Importante
    
    **V14** est la variable la plus déterminante pour détecter les fraudes.
    
    Les transactions avec **V14 < -3** ont une forte probabilité d'être frauduleuses.
    
    ## 💼 Impact Métier
    
    Pour 1 million de transactions par jour :
    - 🎯 Fraudes détectées : ~837/1000
    - ⚠️ Fraudes manquées : ~163/1000
    - 👥 Faux positifs : ~230 clients
    
    ## 👨‍💻 Auteur
    
    **Hamid DO REGO**
    
    - LinkedIn : https://linkedin.com/in/hamid-dorego
    
    ## 📚 Ressources
    
    - [Dataset Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    <p>🔒 Fraud Detection System v1.0 | Powered by XGBoost & Streamlit</p>
</div>
""", unsafe_allow_html=True)
"""
Dashboard de monitoring pour la détection de fraudes
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import requests
import json
import time
from datetime import datetime

# Configuration de la page
st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="🔒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# URL de l'API
API_URL = "http://127.0.0.1:8000"

# Titre principal
st.title("🔒 Fraud Detection Dashboard")
st.markdown("---")

# Vérifier si l'API est disponible
@st.cache_data(ttl=5)
def check_api_health():
    """Vérifie la santé de l'API"""
    try:
        response = requests.get(f"{API_URL}/health", timeout=2)
        return response.json()
    except:
        return {"status": "offline"}

health = check_api_health()

# Afficher le statut de l'API
col1, col2, col3 = st.columns(3)

with col1:
    if health.get("status") == "healthy":
        st.success("✅ API Status: ONLINE")
    else:
        st.error("❌ API Status: OFFLINE")

with col2:
    if health.get("model_loaded"):
        st.success("✅ Model: LOADED")
    else:
        st.warning("⚠️ Model: NOT LOADED")

with col3:
    if health.get("scaler_loaded"):
        st.success("✅ Scaler: LOADED")
    else:
        st.warning("⚠️ Scaler: NOT LOADED")

st.markdown("---")

# Sidebar - Menu
st.sidebar.title("📋 Menu")
page = st.sidebar.radio(
    "Navigation",
    ["🏠 Vue d'ensemble", "🔮 Test de transaction", "📊 Statistiques du modèle", "📈 Analyse en temps réel"]
)

st.sidebar.markdown("---")
st.sidebar.info("""
**À propos**

Dashboard de monitoring pour le système de détection de fraudes.

**Performances du modèle:**
- Recall: 83.67%
- Faux positifs: 0.023%
- Feature clé: V14
""")

# ============================================================
# PAGE 1 : VUE D'ENSEMBLE
# ============================================================
if page == "🏠 Vue d'ensemble":
    st.header("📊 Vue d'ensemble du système")
    
    # Métriques clés
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="🎯 Recall",
            value="83.67%",
            delta="Fraudes détectées"
        )
    
    with col2:
        st.metric(
            label="✅ Précision",
            value="99.98%",
            delta="Transactions normales"
        )
    
    with col3:
        st.metric(
            label="⚡ Temps de réponse",
            value="< 100ms",
            delta="Temps réel"
        )
    
    with col4:
        st.metric(
            label="🔑 Feature clé",
            value="V14",
            delta="Plus importante"
        )
    
    st.markdown("---")
    
    # Graphiques de performance
    st.subheader("📈 Performance du modèle")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Matrice de confusion simulée
        confusion_data = pd.DataFrame({
            'Prédiction': ['Normal', 'Normal', 'Fraude', 'Fraude'],
            'Vrai Label': ['Normal', 'Fraude', 'Normal', 'Fraude'],
            'Nombre': [56850, 16, 13, 83]
        })
        
        fig = px.bar(
            confusion_data,
            x='Prédiction',
            y='Nombre',
            color='Vrai Label',
            title="Matrice de Confusion (Test Set)",
            barmode='group',
            color_discrete_map={'Normal': 'green', 'Fraude': 'red'}
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Distribution des scores de risque
        risk_levels = pd.DataFrame({
            'Niveau de Risque': ['LOW', 'MEDIUM', 'HIGH', 'CRITICAL'],
            'Pourcentage': [95.5, 3.5, 0.8, 0.2]
        })
        
        fig = px.pie(
            risk_levels,
            values='Pourcentage',
            names='Niveau de Risque',
            title="Distribution des Niveaux de Risque",
            color_discrete_sequence=['green', 'yellow', 'orange', 'red']
        )
        st.plotly_chart(fig, use_container_width=True)

# ============================================================
# PAGE 2 : TEST DE TRANSACTION
# ============================================================
elif page == "🔮 Test de transaction":
    st.header("🔮 Tester une transaction")
    
    st.info("💡 Utilise les valeurs par défaut ou modifie-les pour tester différents scénarios")
    
    # Formulaire de transaction
    with st.form("transaction_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            time_val = st.number_input("Time", value=406.0, format="%.2f")
            amount = st.number_input("Amount (€)", value=0.0, min_value=0.0, format="%.2f")
            v14 = st.number_input("V14 (Feature la + importante)", value=-4.29, format="%.2f")
            st.info("💡 V14 < -3 = forte probabilité de fraude")
        
        with col2:
            st.markdown("**Features complémentaires** (ajuste si nécessaire)")
            v1 = st.number_input("V1", value=-2.31, format="%.2f")
            v2 = st.number_input("V2", value=1.95, format="%.2f")
            v3 = st.number_input("V3", value=-1.61, format="%.2f")
        
        # Transaction complète (les autres features ont des valeurs par défaut)
        submit = st.form_submit_button("🚀 Analyser la transaction", type="primary")
    
    if submit:
        # Construire la transaction complète
        transaction = {
            "Time": time_val,
            "V1": v1,
            "V2": v2,
            "V3": v3,
            "V4": 3.99,
            "V5": -0.52,
            "V6": -1.43,
            "V7": -2.54,
            "V8": 1.39,
            "V9": -2.77,
            "V10": -2.77,
            "V11": 3.20,
            "V12": -2.90,
            "V13": -0.60,
            "V14": v14,
            "V15": 0.39,
            "V16": -1.14,
            "V17": -2.83,
            "V18": -0.02,
            "V19": 0.42,
            "V20": 0.13,
            "V21": 0.52,
            "V22": -0.04,
            "V23": -0.47,
            "V24": 0.32,
            "V25": 0.04,
            "V26": 0.18,
            "V27": 0.26,
            "V28": -0.14,
            "Amount": amount
        }
        
        # Appeler l'API
        with st.spinner("🔄 Analyse en cours..."):
            try:
                response = requests.post(f"{API_URL}/predict", json=transaction)
                result = response.json()
                
                st.markdown("---")
                st.subheader("📋 Résultat de l'analyse")
                
                # Affichage selon le résultat
                if result['is_fraud']:
                    st.error(f"⚠️ {result['message']}")
                else:
                    st.success(f"✅ {result['message']}")
                
                # Métriques
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric(
                        "Probabilité de fraude",
                        f"{result['fraud_probability']*100:.2f}%"
                    )
                
                with col2:
                    risk_color = {
                        'LOW': '🟢',
                        'MEDIUM': '🟡',
                        'HIGH': '🟠',
                        'CRITICAL': '🔴'
                    }
                    st.metric(
                        "Niveau de risque",
                        f"{risk_color[result['risk_level']]} {result['risk_level']}"
                    )
                
                with col3:
                    st.metric(
                        "Temps de traitement",
                        f"{result['processing_time_ms']:.2f} ms"
                    )
                
                with col4:
                    decision = "BLOQUER" if result['is_fraud'] else "AUTORISER"
                    st.metric(
                        "Décision",
                        decision
                    )
                
                # Jauge de probabilité
                st.markdown("---")
                st.subheader("📊 Visualisation du risque")
                
                fig = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=result['fraud_probability'] * 100,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Probabilité de Fraude (%)"},
                    delta={'reference': 50},
                    gauge={
                        'axis': {'range': [None, 100]},
                        'bar': {'color': "darkred" if result['is_fraud'] else "green"},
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
                
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)
                
                # JSON brut
                with st.expander("🔍 Voir la réponse JSON complète"):
                    st.json(result)
                
            except Exception as e:
                st.error(f"❌ Erreur lors de l'appel à l'API : {str(e)}")
                st.info("💡 Vérifie que l'API est bien lancée avec `uvicorn api.main:app --reload`")

# ============================================================
# PAGE 3 : STATISTIQUES DU MODÈLE
# ============================================================
elif page == "📊 Statistiques du modèle":
    st.header("📊 Statistiques et performances du modèle")
    
    # Performance détaillée
    st.subheader("🎯 Métriques de performance")
    
    metrics_df = pd.DataFrame({
        'Métrique': ['Recall (Détection fraudes)', 'Précision', 'F1-Score', 'AUC-ROC', 'Taux de faux positifs'],
        'Valeur': ['83.67%', '86.45%', '85.04%', '0.9783', '0.023%'],
        'Objectif': ['> 90%', '> 80%', '> 80%', '> 0.95', '< 1%'],
        'Statut': ['🟡 Bon', '✅ Excellent', '✅ Excellent', '✅ Excellent', '✅ Excellent']
    })
    
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    
    # Top features importantes
    st.subheader("🔑 Features les plus importantes")
    
    features_importance = pd.DataFrame({
        'Feature': ['V14', 'V4', 'V12', 'V10', 'V11', 'V17', 'V3', 'V16', 'V7', 'V18'],
        'Importance': [0.145, 0.112, 0.098, 0.087, 0.076, 0.068, 0.062, 0.058, 0.054, 0.051]
    }).sort_values('Importance', ascending=True)
    
    fig = px.bar(
        features_importance,
        x='Importance',
        y='Feature',
        title="Top 10 Features Importantes (XGBoost)",
        color='Importance',
        color_continuous_scale='Viridis'
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)
    
    st.info("💡 **V14** est la feature la plus importante pour détecter les fraudes !")
    
    st.markdown("---")
    
    # Distribution des prédictions
    st.subheader("📈 Distribution des probabilités de fraude")
    
    # Simulation de distribution
    np.random.seed(42)
    normal_proba = np.random.beta(2, 10, 5000) * 0.5  # Transactions normales
    fraud_proba = np.random.beta(8, 2, 100) * 0.5 + 0.5  # Fraudes
    
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=normal_proba,
        name='Transactions normales',
        marker_color='green',
        opacity=0.7,
        nbinsx=50
    ))
    fig.add_trace(go.Histogram(
        x=fraud_proba,
        name='Fraudes',
        marker_color='red',
        opacity=0.7,
        nbinsx=50
    ))
    
    fig.update_layout(
        title="Distribution des probabilités de fraude",
        xaxis_title="Probabilité de fraude",
        yaxis_title="Nombre de transactions",
        barmode='overlay',
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)

# ============================================================
# PAGE 4 : ANALYSE EN TEMPS RÉEL
# ============================================================
elif page == "📈 Analyse en temps réel":
    st.header("📈 Simulation de monitoring en temps réel")
    
    st.info("💡 Cette page simule l'analyse de transactions en temps réel")
    
    # Bouton pour générer des transactions aléatoires
    if st.button("🎲 Générer 10 transactions aléatoires", type="primary"):
        
        # Placeholder pour les résultats
        results_placeholder = st.empty()
        progress_bar = st.progress(0)
        
        results = []
        
        for i in range(10):
            # Générer une transaction aléatoire
            is_fraud_sim = np.random.random() < 0.1  # 10% de fraudes
            
            if is_fraud_sim:
                # Transaction frauduleuse
                transaction = {
                    "Time": np.random.uniform(0, 172800),
                    "V14": np.random.uniform(-6, -3),  # V14 bas = fraude
                    "Amount": np.random.uniform(100, 5000),
                    **{f"V{j}": np.random.randn() for j in range(1, 29) if j != 14}
                }
            else:
                # Transaction normale
                transaction = {
                    "Time": np.random.uniform(0, 172800),
                    "V14": np.random.uniform(-1, 2),  # V14 normal
                    "Amount": np.random.uniform(0, 200),
                    **{f"V{j}": np.random.randn() * 0.5 for j in range(1, 29) if j != 14}
                }
            
            # Appeler l'API
            try:
                response = requests.post(f"{API_URL}/predict", json=transaction)
                result = response.json()
                
                results.append({
                    'ID': f"TX_{i+1:03d}",
                    'Montant (€)': transaction['Amount'],
                    'V14': transaction['V14'],
                    'Fraude ?': '🔴 OUI' if result['is_fraud'] else '🟢 NON',
                    'Probabilité': f"{result['fraud_probability']*100:.2f}%",
                    'Risque': result['risk_level'],
                    'Temps (ms)': f"{result['processing_time_ms']:.2f}"
                })
                
                time.sleep(0.3)  # Pause pour effet visuel
                progress_bar.progress((i + 1) / 10)
                
            except Exception as e:
                st.error(f"Erreur sur la transaction {i+1}: {str(e)}")
        
        # Afficher les résultats
        results_df = pd.DataFrame(results)
        
        st.markdown("---")
        st.subheader("📋 Résultats des transactions")
        st.dataframe(results_df, use_container_width=True, hide_index=True)
        
        # Statistiques
        n_frauds = len([r for r in results if '🔴' in r['Fraude ?']])
        avg_time = np.mean([float(r['Temps (ms)']) for r in results])
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Transactions analysées", len(results))
        with col2:
            st.metric("Fraudes détectées", n_frauds)
        with col3:
            st.metric("Temps moyen", f"{avg_time:.2f} ms")

# Footer
st.markdown("---")
st.markdown("""
            <div style='text-align: center; color: gray;'>
    <p>Réalisé par Hamid DO REGO, ingénieur en reconversion IA</p>
</div>
<div style='text-align: center; color: gray;'>
    <p>🔒 Fraud Detection Dashboard v1.0 | Powered by XGBoost & FastAPI</p>
</div>
""", unsafe_allow_html=True)
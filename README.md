# 🔒 Fraud Detection System

Système intelligent de détection de fraudes bancaires en temps réel utilisant le Machine Learning.

![Dashboard Overview](screenshots/dashboard_overview.png)

---

## 🎯 Le projet

Un système complet qui analyse les transactions bancaires en temps réel et détecte les fraudes avec une grande précision :

- ⚡ **Détection en < 100ms** : Analyse ultra-rapide pour ne pas ralentir les transactions
- 🎯 **83.67% de fraudes détectées** : Sur un dataset de 284,000 transactions
- ✅ **Seulement 0.023% de faux positifs (fausse alerte)** : Les clients légitimes ne sont presque jamais bloqués
- 🧠 **Intelligence artificielle XGBoost** : Algorithme de Machine Learning performant

---

## 💡 Pourquoi ce projet ?

**Problème :** 0.1% des transactions bancaires sont frauduleuses, mais représentent des millions de pertes pour les banques.

**Solution :** Un système intelligent qui apprend à reconnaître les patterns de fraude et bloque les transactions suspectes en temps réel.

---

## 🛠️ Tech stack

| Domaine | Technologies |
|---------|--------------|
| **Machine Learning** | XGBoost, Scikit-learn, Pandas, NumPy |
| **API Backend** | FastAPI, Uvicorn, Pydantic |
| **Dashboard** | Streamlit, Plotly |
| **Data** | 284,000 transactions (Kaggle) |

---

## 📊 Performances

### Résultats sur données de test

| Métrique | Valeur |
|----------|--------|
| 🎯 Fraudes détectées (Recall) | **83.67%** |
| ✅ Précision | **86.45%** |
| ⚠️ Faux positifs (fausses alertes) | **0.023%** |
| ⚡ Temps de réponse | **< 100ms** |

![Model Statistics](screenshots/model_stats.png)

---

## 🔮 Fonctionnalités du dashboard

### Test de transactions
Interface pour tester des transactions en temps réel et voir la probabilité de fraude.

![Transaction Test](screenshots/transaction_test.png)

### Analyse remps réel
Simulation de monitoring avec analyse de multiples transactions simultanées.

![Realtime Analysis](screenshots/realtime_analysis.png)

---


---

## 🚀 Améliorations futures

- [ ] Optimiser le recall (faudres détecté) à +90% 


---

## 📚 Dataset

[Credit Card Fraud Detection - Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

---

## 👨‍💻 Auteur

**Hamid DO REGO**

Ce projet fait partie de mon portfolio de Machine Learning.

---


**Construit avec ❤️ en utilisant le Machine Learning**
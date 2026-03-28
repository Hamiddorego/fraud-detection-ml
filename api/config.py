"""
Configuration de l'API
"""
import os

# Chemins des fichiers
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'xgboost_fraud_model.pkl')
SCALER_PATH = os.path.join(BASE_DIR, 'models', 'scaler.pkl')

# Seuil de décision (probabilité au-dessus de laquelle on considère comme fraude)
FRAUD_THRESHOLD = 0.5

# Configuration API
API_TITLE = "Fraud Detection API"
API_VERSION = "1.0.0"
API_DESCRIPTION = """
🔒 API de détection de fraudes en temps réel

## Fonctionnalités
* Scoring de transactions en <100ms
* Détection avec 83.67% de recall
* Taux de faux positifs : 0.023%
"""

print(f"✅ Configuration chargée")
print(f"📂 Modèle attendu : {MODEL_PATH}")
print(f"📂 Scaler attendu : {SCALER_PATH}")
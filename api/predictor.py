"""
Logique de prédiction avec chargement du modèle
"""
import joblib
import numpy as np
import time
from typing import Tuple
from . import config

class FraudPredictor:
    """
    Classe pour gérer les prédictions de fraude
    """
    def __init__(self):
        self.model = None
        self.scaler = None
        self.load_model()
    
    def load_model(self):
        """
        Charge le modèle et le scaler au démarrage
        """
        try:
            print(f"📂 Chargement du modèle depuis {config.MODEL_PATH}...")
            self.model = joblib.load(config.MODEL_PATH)
            print("✅ Modèle chargé avec succès")
            
            print(f"📂 Chargement du scaler depuis {config.SCALER_PATH}...")
            self.scaler = joblib.load(config.SCALER_PATH)
            print("✅ Scaler chargé avec succès")
            
        except FileNotFoundError as e:
            print(f"❌ Erreur : Fichier non trouvé - {e}")
            raise
        except Exception as e:
            print(f"❌ Erreur lors du chargement : {e}")
            raise
    
    def preprocess(self, transaction_data: dict) -> np.ndarray:
        """
        Prétraite les données de la transaction
        """
        # Ordre des features (identique à l'entraînement)
        feature_order = ['Time', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9',
                        'V10', 'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18',
                        'V19', 'V20', 'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27',
                        'V28', 'Amount']
        
        # Extraire les valeurs dans le bon ordre
        features = [transaction_data[feature] for feature in feature_order]
        
        # Convertir en array numpy
        X = np.array(features).reshape(1, -1)
        
        # Normaliser avec le scaler
        X_scaled = self.scaler.transform(X)
        
        return X_scaled
    
    def predict(self, transaction_data: dict) -> Tuple[bool, float, str, float]:
        """
        Fait une prédiction sur une transaction
        
        Returns:
            Tuple: (is_fraud, probability, risk_level, processing_time_ms)
        """
        start_time = time.time()
        
        # Prétraiter
        X = self.preprocess(transaction_data)
        
        # Prédire
        probability = self.model.predict_proba(X)[0, 1]  # Probabilité de fraude
        is_fraud = probability >= config.FRAUD_THRESHOLD
        
        # Niveau de risque
        if probability >= 0.9:
            risk_level = "CRITICAL"
        elif probability >= 0.7:
            risk_level = "HIGH"
        elif probability >= 0.5:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"
        
        # Temps de traitement
        processing_time = (time.time() - start_time) * 1000  # en ms
        
        return is_fraud, float(probability), risk_level, processing_time
    
    def is_ready(self) -> bool:
        """
        Vérifie si le modèle est chargé et prêt
        """
        return self.model is not None and self.scaler is not None


# Instance globale (chargée une seule fois au démarrage)
predictor = FraudPredictor()
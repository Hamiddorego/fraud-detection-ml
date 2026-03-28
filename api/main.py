"""
API FastAPI pour la détection de fraudes
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from .models import Transaction, PredictionResponse, HealthResponse
from .predictor import predictor
from . import config

# Créer l'application FastAPI
app = FastAPI(
    title=config.API_TITLE,
    version=config.API_VERSION,
    description=config.API_DESCRIPTION
)

# CORS (pour permettre les appels depuis un frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["Root"])
async def root():
    """
    Page d'accueil de l'API
    """
    return {
        "message": "🔒 Fraud Detection API",
        "version": config.API_VERSION,
        "status": "running",
        "endpoints": {
            "predict": "/predict",
            "health": "/health",
            "docs": "/docs"
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Vérifie l'état de santé de l'API
    """
    is_ready = predictor.is_ready()
    
    return {
        "status": "healthy" if is_ready else "unhealthy",
        "model_loaded": predictor.model is not None,
        "scaler_loaded": predictor.scaler is not None
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict_fraud(transaction: Transaction):
    """
    🔮 Prédit si une transaction est frauduleuse
    
    **Paramètres:**
    - transaction: Objet contenant toutes les features de la transaction
    
    **Retourne:**
    - is_fraud: True si fraude détectée
    - fraud_probability: Probabilité de fraude (0-1)
    - risk_level: Niveau de risque (LOW, MEDIUM, HIGH, CRITICAL)
    - message: Message descriptif
    - processing_time_ms: Temps de traitement
    """
    if not predictor.is_ready():
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    
    try:
        # Convertir en dictionnaire
        transaction_dict = transaction.model_dump()
        
        # Faire la prédiction
        is_fraud, probability, risk_level, processing_time = predictor.predict(transaction_dict)
        
        # Message
        if is_fraud:
            message = f"⚠️ FRAUDE DÉTECTÉE ! Probabilité : {probability*100:.2f}%"
        else:
            message = f"✅ Transaction normale. Probabilité de fraude : {probability*100:.2f}%"
        
        return {
            "is_fraud": is_fraud,
            "fraud_probability": probability,
            "risk_level": risk_level,
            "message": message,
            "processing_time_ms": processing_time
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction : {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
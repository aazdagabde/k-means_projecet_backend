import io
import datetime
import json
import os
from bson import ObjectId

import pandas as pd
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Path
from fastapi.middleware.cors import CORSMiddleware
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from pymongo import MongoClient
from dotenv import load_dotenv

#  API OFFICIELLE GEMINI 2.5 (2025)
from google import genai

# =========================================================
# 1. Chargement des variables d'environnement
# =========================================================
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    # ⚠️ UNIQUEMENT POUR TEST LOCAL
    API_KEY = "AIzaSyDjf21N8wEOnJEnMtli_Tg8Fp2F0LJtjEA"

# Client Gemini officiel
client = genai.Client(api_key=API_KEY)

# =========================================================
# 2. FastAPI
# =========================================================
app = FastAPI(title="SmartSeg AI – Gemini 2.5")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================================================
# 3. MongoDB (Connexion)
# =========================================================
try:
    mongo_client = MongoClient("mongodb://localhost:27017/")
    db = mongo_client["smartseg_db"]
    analysis_collection = db["analyses"]  # Collection dédiée
    print("✅ MongoDB connecté")
except Exception as e:
    db = None
    analysis_collection = None
    print("⚠️ MongoDB non disponible :", e)


# Helper pour convertir ObjectId en string
def serialize_doc(doc):
    if not doc:
        return None
    doc["_id"] = str(doc["_id"])
    return doc


# =========================================================
# 4. FONCTIONS MÉTIER
# =========================================================
def clean_and_process_rfm(df: pd.DataFrame) -> pd.DataFrame:
    # Nettoyage
    df = df.dropna(subset=['CustomerID'])

    if df['UnitPrice'].dtype == 'O':
        df['UnitPrice'] = df['UnitPrice'].str.replace(',', '.').astype(float)

    df = df[df['Quantity'] > 0]
    df['CustomerID'] = df['CustomerID'].astype(int).astype(str)
    df['TotalAmount'] = df['Quantity'] * df['UnitPrice']

    # Dates
    df['InvoiceDate'] = pd.to_datetime(
        df['InvoiceDate'], dayfirst=True, errors='coerce'
    )
    df = df.dropna(subset=['InvoiceDate'])

    reference_date = df['InvoiceDate'].max() + datetime.timedelta(days=1)

    # RFM
    rfm = df.groupby('CustomerID').agg({
        'InvoiceDate': lambda x: (reference_date - x.max()).days,
        'InvoiceNo': 'count',
        'TotalAmount': 'sum'
    }).reset_index()

    rfm.columns = ['CustomerID', 'Recency', 'Frequency', 'Monetary']
    return rfm


def calculate_feature_importance(X_scaled, kmeans):
    """Calcule l'importance des features basée sur les centres de clusters"""
    centers = kmeans.cluster_centers_
    feature_variation = np.std(centers, axis=0)
    total_variation = np.sum(feature_variation)

    if total_variation > 0:
        importance = feature_variation / total_variation
        return {
            'Recency': float(importance[0]),
            'Frequency': float(importance[1]),
            'Monetary': float(importance[2])
        }
    return {'Recency': 0.33, 'Frequency': 0.33, 'Monetary': 0.33}


# =========================================================
# 5. ANALYSE GEMINI 2.5
# =========================================================
def get_gemini_analysis_standard(stats_list: list) -> dict:
    prompt = f"""
Tu es un Expert Marketing Senior.

Analyse ces segments clients issus d'un clustering RFM :
{json.dumps(stats_list, indent=2)}

POUR CHAQUE CLUSTER, retourne STRICTEMENT ce format JSON :

{{
  "0": {{
    "AI_Marketing_Name": "Nom du segment",
    "AI_Description": "Description en une phrase",
    "AI_Action": "Action marketing recommandée"
  }}
}}

Aucun texte hors JSON.
"""

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        clean_text = (
            response.text
            .replace("```json", "")
            .replace("```", "")
            .strip()
        )

        return json.loads(clean_text)

    except Exception as e:
        print("❌ Erreur Gemini :", e)
        return {}


# =========================================================
# 6. ROUTE PRINCIPALE
# =========================================================
@app.post("/analyze")
async def analyze_file(
        file: UploadFile = File(...),
        k: int = Form(3),
        delimiter: str = Form(",")
):
    try:
        # 1. Lecture CSV
        content = await file.read()
        file_size = len(content)

        try:
            df_raw = pd.read_csv(io.BytesIO(content), sep=delimiter, encoding="utf-8")
        except:
            df_raw = pd.read_csv(io.BytesIO(content), sep=delimiter, encoding="latin1")

        initial_rows = len(df_raw)

        # 2. RFM
        df_rfm = clean_and_process_rfm(df_raw)
        processed_rows = len(df_rfm)

        # 3. Clustering
        scaler = StandardScaler()
        scaled = scaler.fit_transform(df_rfm[['Recency', 'Frequency', 'Monetary']])

        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        df_rfm['Cluster'] = kmeans.fit_predict(scaled)

        # Calcul des métriques
        inertia = float(kmeans.inertia_)

        # Silhouette score (uniquement si plus d'un cluster)
        silhouette = None
        if k > 1:
            try:
                silhouette = float(silhouette_score(scaled, df_rfm['Cluster']))
            except:
                silhouette = None

        # Distribution des clusters
        cluster_distribution = df_rfm['Cluster'].value_counts().sort_index().tolist()

        # Importance des features
        feature_importance = calculate_feature_importance(scaled, kmeans)

        # 4. Synthèse
        summary = (
            df_rfm
            .groupby('Cluster')[['Recency', 'Frequency', 'Monetary']]
            .mean()
            .round(2)
        )

        summary['Count'] = df_rfm['Cluster'].value_counts()
        summary_data = summary.reset_index().to_dict(orient="records")

        # 5. Gemini
        print("🧠 Appel Gemini 2.5 Flash...")
        ai_insights = get_gemini_analysis_standard(summary_data)

        # 6. Fusion IA
        for item in summary_data:
            c_id = str(item['Cluster'])

            if c_id in ai_insights:
                item.update(ai_insights[c_id])
            else:
                item['AI_Marketing_Name'] = f"Segment {c_id}"
                item['AI_Description'] = "Analyse indisponible"
                item['AI_Action'] = "Aucune action"

        # --- NOUVEAU : Création de l'objet résultat ---
        result_payload = {
            "status": "success",
            "created_at": datetime.datetime.now().isoformat(),  # Timestamp
            "k_used": k,
            "summary": summary_data,
            "raw_data": df_rfm.head(2000).to_dict(orient="records"),
            "kmeans_metrics": {
                "inertia": inertia,
                "silhouette_score": silhouette,
                "cluster_distribution": cluster_distribution,
                "feature_importance": feature_importance
            },
            "file_info": {
                "name": file.filename,
                "size": file_size,
                "rows_processed": processed_rows,
                "separator": delimiter,
                "upload_date": datetime.datetime.now().isoformat()
            }
        }

        # --- SAUVEGARDE EN BASE DE DONNÉES ---
        if analysis_collection is not None:
            inserted = analysis_collection.insert_one(result_payload.copy())
            result_payload["_id"] = str(inserted.inserted_id)  # Ajout ID pour le frontend

        return result_payload

    except Exception as e:
        print("❌ ERREUR SERVEUR :", e)
        raise HTTPException(status_code=500, detail=str(e))


# =========================================================
# 7. NOUVELLES ROUTES : HISTORIQUE
# =========================================================

@app.get("/history")
async def get_history_list(limit: int = 10):
    """Récupère la liste des analyses (sans les raw_data pour la performance)"""
    if analysis_collection is None:
        return []

    # On exclut 'raw_data' car c'est trop lourd pour une liste
    cursor = analysis_collection.find({}, {"raw_data": 0}).sort("created_at", -1).limit(limit)
    history = [serialize_doc(doc) for doc in cursor]
    return history


@app.get("/history/{analysis_id}")
async def get_analysis_detail(analysis_id: str):
    """Récupère une analyse complète par son ID"""
    if analysis_collection is None:
        raise HTTPException(status_code=503, detail="Base de données non disponible")

    try:
        doc = analysis_collection.find_one({"_id": ObjectId(analysis_id)})
        if not doc:
            raise HTTPException(status_code=404, detail="Analyse introuvable")
        return serialize_doc(doc)
    except Exception:
        raise HTTPException(status_code=400, detail="ID invalide")


# =========================================================
# 8. LANCEMENT (main)
# =========================================================
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
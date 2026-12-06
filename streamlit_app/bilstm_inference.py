"""Inférence BiLSTM JPM : chargement du paquet outputs/pytorch et prédiction à une origine.

Le calcul des 20 variables réutilise les fonctions du module du projet
(biLSTM_jpm_pytorch.py à la racine), avec les paramètres GARCH sauvegardés
dans outputs/pytorch/config.json : aucun réajustement, comme dans le notebook.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from safetensors.torch import load_model

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import biLSTM_jpm_pytorch as B  # noqa: E402

PACKAGE = ROOT / "outputs" / "pytorch"


@st.cache_resource(show_spinner="Chargement du modèle BiLSTM…")
def load_package():
    with open(PACKAGE / "config.json", encoding="utf-8") as f:
        config = json.load(f)
    scaler = joblib.load(PACKAGE / "scaler.joblib")
    modele = B.BiLSTMJPM(config.get("variante", "bi_empilee"))
    load_model(modele, str(PACKAGE / "model.safetensors"))
    modele.eval()
    residus = np.load(PACKAGE / "residus_predictions.npz")
    return {
        "config": config,
        "scaler": scaler,
        "modele": modele,
        "echelle": np.array(config["echelle_cible"], dtype=float),
        "residus": {k: residus[k] for k in ("p05", "p50", "p95")},
    }


@st.cache_data(show_spinner="Construction des variables (historique complet)…")
def load_inference_frame():
    """Variables causales sur tout l'historique, GARCH figé depuis la config du paquet."""
    with open(PACKAGE / "config.json", encoding="utf-8") as f:
        config = json.load(f)
    jpm = pd.read_csv(ROOT / "donnees" / "jpm_ohlcv.csv", index_col=0, parse_dates=True).sort_index()
    ctx = B.aligner_contextes(jpm, B.lire_contextes(str(ROOT / "donnees")))
    infos = {"garch": config["preprocessing"]["garch"]}
    return B.construire_variables_inference(jpm, ctx, infos)


@st.cache_data(show_spinner=False)
def load_ohlcv():
    df = pd.read_csv(ROOT / "donnees" / "jpm_ohlcv.csv", index_col=0, parse_dates=True).sort_index()
    return df


@st.cache_data(show_spinner=False)
def load_saved_prediction():
    return pd.read_csv(PACKAGE / "prediction_20_jours.csv", parse_dates=["date"])


@st.cache_data(show_spinner=False)
def load_metadata():
    with open(PACKAGE / "metadata.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_table(csv_name):
    path = PACKAGE / csv_name
    return pd.read_csv(path) if path.exists() else None


def predict_at(origin):
    """Prédit les 20 séances suivant l'origine (Timestamp présent dans le frame d'inférence)."""
    pkg = load_package()
    df = load_inference_frame()
    origin = pd.Timestamp(origin)
    i = int(df.index.get_loc(origin))
    if i < B.LOOKBACK - 1:
        raise ValueError("Origine trop ancienne : il faut 60 séances avant elle.")
    brut = df.iloc[i - B.LOOKBACK + 1:i + 1][B.VARIABLES].to_numpy(dtype="float64")
    fenetre = np.clip(pkg["scaler"].transform(brut).astype("float32"), -8.0, 8.0)[None, :, :]
    sigma = float(df[B.VOL_REFERENCE].iloc[i])
    cours0 = float(df["close"].iloc[i])
    sortie = B.predire_torch(pkg["modele"], fenetre)[0]
    rendements = sortie * sigma * pkg["echelle"]
    cumule = np.cumsum(rendements)
    r = pkg["residus"]
    dates = pd.bdate_range(start=origin + pd.Timedelta(days=1), periods=B.HORIZON)
    prevision = pd.DataFrame({
        "date": dates,
        "prediction": cours0 * np.exp(cumule + r["p50"] * sigma),
        "borne_basse_90": cours0 * np.exp(cumule + r["p05"] * sigma),
        "borne_haute_90": cours0 * np.exp(cumule + r["p95"] * sigma),
    })
    infos = {
        "origine": origin,
        "cours_depart": cours0,
        "vol_20": sigma,
        "variation_20j": float(prevision["prediction"].iloc[-1] / cours0 - 1),
        "prix_j20": float(prevision["prediction"].iloc[-1]),
    }
    return prevision, infos

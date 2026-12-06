"""Pipeline commun JPM (BiLSTM, PyTorch) : données, variables, modèle, métriques.

Ce module est partagé par les notebooks 01, 03 et 04. Il contient toute
l'intelligence du preprocessing : téléchargement/relecture des séries Yahoo,
alignement des contextes de marché, calcul des 20 variables causales
(GARCH Student ajusté sur l'entraînement seul), découpage chronologique en
fenêtres de 60 séances, utilitaires d'évaluation en dollars, la classe du
réseau BiLSTM en PyTorch (``BiLSTMJPM``) et le rejeu d'une prévision depuis
un paquet modèle sur disque (``prevoir``).

PyTorch uniquement dans tout le projet. Le notebook
autonome ``BiLSTM-jp-morgan.ipynb`` n'importe pas ce module : il en intègre
une copie dans sa deuxième cellule de code, pour pouvoir tourner seul.

Contrat de prévision : à chaque origine, le réseau voit les 60 séances de la
fenêtre (toutes antérieures à l'origine stockée) et doit rendre les
rendements logarithmiques des 20 séances suivantes, normalisés par
``vol_20`` à l'origine puis par ``echelle_cible``.
"""

import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import gammaln
from sklearn.preprocessing import RobustScaler

# ---------------------------------------------------------------------------
# Constantes du pipeline
# ---------------------------------------------------------------------------

GRAINE = 42
LOOKBACK = 60
HORIZON = 20
VOL_REFERENCE = "vol_20"
MODE_CIBLE = "normalisee_vol"

# Découpage chronologique (sur la date d'origine des fenêtres).
BORNES = {
    "entrainement": ("2000-01-01", "2018-12-31"),
    "validation": ("2019-01-01", "2021-12-31"),
    "test": ("2022-01-01", "2026-12-31"),
}

# Les 20 variables du tenseur, dans l'ordre exact attendu par les modèles.
VARIABLES = [
    "ret_1", "ret_5", "ret_20", "vol_20", "vol_60", "garch_vol",
    "range_hl", "ret_oc", "volume_z20", "rsi_14", "macd_norm", "macd_signal",
    "bb_position", "drawdown_252",
    "spx_ret_1", "spx_ret_20", "xlf_ret_1", "vix_log", "tnx_chg_5",
    "pente_courbe",
]

_CIBLES = [f"cible_{k}" for k in range(1, HORIZON + 1)]

# Correspondance entre les symboles Yahoo et les colonnes du contexte aligné.
_RENOMMAGE_CONTEXTES = {
    "^GSPC": "spx", "GSPC": "spx",
    "^VIX": "vix", "VIX": "vix",
    "^TNX": "tnx10", "TNX": "tnx10",
    "^IRX": "irx", "IRX": "irx",
    "XLF": "xlf",
}
_COLONNES_CONTEXTES = ["spx", "vix", "tnx10", "irx", "xlf"]


def sha256(chemin):
    """Empreinte SHA-256 d'un fichier, lue par blocs."""
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(1024 * 1024), b""):
            h.update(bloc)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Données : téléchargement Yahoo (endpoint chart public) ou relecture locale
# ---------------------------------------------------------------------------

def _telecharger_serie(symbole):
    """Télécharge une série journalière Yahoo et sa provenance élémentaire."""
    import requests

    period1 = 946684800  # 2000-01-01
    period2 = int(time.time())
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbole}"
    reponse = requests.get(
        url,
        params={"period1": period1, "period2": period2,
                "interval": "1d", "events": "div,split"},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=60,
    )
    reponse.raise_for_status()
    resultat = reponse.json()["chart"]["result"][0]
    meta = resultat.get("meta", {})
    horodatages = resultat["timestamp"]
    quote = resultat["indicators"]["quote"][0]
    adj = resultat["indicators"].get("adjclose", [{}])[0].get("adjclose")
    dates = pd.to_datetime(horodatages, unit="s", utc=True).tz_localize(None)
    dates = dates.normalize()
    df = pd.DataFrame(
        {
            "low": quote.get("low"),
            "open": quote.get("open"),
            "close": quote.get("close"),
            "volume": quote.get("volume"),
            "high": quote.get("high"),
        },
        index=pd.DatetimeIndex(dates, name="date"),
    )
    if adj is not None:
        df["adjclose"] = adj
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")]
    df = df.dropna(subset=["close"])

    evenements = resultat.get("events", {}) or {}
    dividende = evenements.get("dividends", {}) or {}
    splits_dict = evenements.get("splits", {}) or {}
    splits = [
        {
            "date": v["date"],
            "numerator": float(v["numerator"]),
            "denominator": float(v["denominator"]),
            "splitRatio": v.get("splitRatio", ""),
        }
        for v in splits_dict.values()
    ]
    provenance = {
        "symbole": symbole,
        "source": url,
        "parametres": {
            "period1": period1,
            "period2": period2,
            "interval": "1d",
            "events": "div,split",
        },
        "devise": meta.get("currency"),
        "place": meta.get("longExchangeName") or meta.get("exchangeName"),
        "premiere_seance": str(df.index.min().date()),
        "derniere_seance": str(df.index.max().date()),
        "nombre_seances": int(len(df)),
        "dividendes": int(len(dividende)),
        "splits": splits,
        "recupere_le": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
    }
    return df, provenance


def charger_ou_telecharger(dossier="donnees"):
    """Relit les CSV de ``dossier`` s'ils existent, sinon les télécharge.

    Retourne ``(jpm, contextes, provenance)`` où ``contextes`` associe chaque
    symbole Yahoo de contexte à son DataFrame journalier.
    """
    os.makedirs(dossier, exist_ok=True)
    chemin_jpm = os.path.join(dossier, "jpm_ohlcv.csv")
    chemin_ctx = os.path.join(dossier, "contextes_ohlcv.csv")
    chemin_prov = os.path.join(dossier, "provenance.json")

    if os.path.exists(chemin_jpm) and os.path.exists(chemin_ctx) \
            and os.path.exists(chemin_prov):
        jpm = pd.read_csv(chemin_jpm, index_col=0, parse_dates=True)
        jpm = jpm.sort_index()
        ctx_all = pd.read_csv(chemin_ctx, index_col=0, parse_dates=True)
        ctx_all = ctx_all.sort_index()
        with open(chemin_prov, encoding="utf-8") as f:
            provenance = json.load(f)
        contextes = {}
        for symbole in provenance.get("contextes", {}):
            colonne = symbole.lstrip("^")
            if colonne in ctx_all.columns:
                contextes[symbole] = ctx_all[[colonne]].copy()
        return jpm, contextes, provenance

    # Téléchargement complet, dans le même format que les fichiers relus ci-dessus.
    jpm, prov_jpm = _telecharger_serie("JPM")
    symboles_ctx = ["^GSPC", "^VIX", "^TNX", "^IRX", "XLF"]
    contextes = {}
    colonnes_ctx = {}
    prov_ctx = {}
    for symbole in symboles_ctx:
        df_sym, prov_sym = _telecharger_serie(symbole)
        contextes[symbole] = df_sym
        colonnes_ctx[symbole.lstrip("^")] = df_sym["close"]
        prov_ctx[symbole] = prov_sym
    ctx_all = pd.DataFrame(colonnes_ctx)
    ctx_all.index.name = "date"

    jpm.to_csv(chemin_jpm)
    ctx_all.to_csv(chemin_ctx)
    provenance = {
        "jpm": prov_jpm,
        "contextes": prov_ctx,
        "formats": {
            "close": "cours affiché, déjà ajusté des splits par Yahoo",
            "adjclose": "cours ajusté des splits et des dividendes",
        },
        "sha256": {
            "jpm_ohlcv.csv": sha256(chemin_jpm),
            "contextes_ohlcv.csv": sha256(chemin_ctx),
        },
        "versions": {
            "python": __import__("platform").python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    with open(chemin_prov, "w", encoding="utf-8") as f:
        json.dump(provenance, f, ensure_ascii=False, indent=2)
    return jpm, contextes, provenance


def lire_contextes(dossier="donnees"):
    """Lit le CSV des contextes bruts (colonnes GSPC, VIX, TNX, IRX, XLF)."""
    ctx = pd.read_csv(os.path.join(dossier, "contextes_ohlcv.csv"),
                      index_col=0, parse_dates=True)
    return ctx.sort_index()


def aligner_contextes(jpm, ctx):
    """Aligne les contextes sur le calendrier JPM (report vers l'avant)."""
    renomme = ctx.rename(columns={c: _RENOMMAGE_CONTEXTES.get(c, c)
                                   for c in ctx.columns})
    renomme = renomme[[c for c in _COLONNES_CONTEXTES if c in renomme.columns]]
    aligne = renomme.reindex(jpm.index).sort_index().ffill()
    return aligne[_COLONNES_CONTEXTES]


# ---------------------------------------------------------------------------
# Tests statistiques (sans statsmodels : régressions explicites)
# ---------------------------------------------------------------------------

def test_adf(serie, lags=5):
    """Test ADF (constante, ``lags`` retards) par les moindres carrés.

    Régression Δy[t] = a + ρ·y[t-1] + Σ γᵢ·Δy[t-i] + e[t] ; la statistique
    rendue est le t de ρ. La p-value approchée suit la formule historique du
    notebook : ``2 · t.cdf(statistique, ddl)``.
    """
    y = pd.Series(serie).dropna().to_numpy(dtype=float)
    n = len(y)
    dy = np.diff(y)
    # Dy dépendante, y[t-1] et lags de dy : première ligne utilisable à t = lags+1.
    depart = lags + 1
    dep = dy[depart - 1:]
    colonnes = [np.ones(len(dep)), y[depart - 1:n - 1]]
    for i in range(1, lags + 1):
        colonnes.append(dy[depart - 1 - i:n - 1 - i])
    X = np.column_stack(colonnes)
    coef, *_ = np.linalg.lstsq(X, dep, rcond=None)
    residus = dep - X @ coef
    ddl = len(dep) - X.shape[1]
    s2 = float(np.sum(residus ** 2) / ddl)
    cov = s2 * np.linalg.inv(X.T @ X)
    statistique = float(coef[1] / np.sqrt(cov[1, 1]))
    return {
        "statistique": statistique,
        "p_value_approchee": float(2 * stats.t.cdf(statistique, ddl)),
        "observations": int(len(dep)),
    }


def test_ljung_box(serie, lags):
    """Test de Ljung-Box : Q = n(n+2) Σ ρₖ²/(n−k), p sous χ²(lags)."""
    x = pd.Series(serie).dropna().to_numpy(dtype=float)
    n = len(x)
    x0 = x - x.mean()
    denominateur = float(np.sum(x0 ** 2))
    acf = [
        float(np.sum(x0[k:] * x0[:-k]) / denominateur) if denominateur > 0 else 0.0
        for k in range(1, lags + 1)
    ]
    k_idx = np.arange(1, lags + 1)
    Q = float(n * (n + 2) * np.sum(np.array(acf) ** 2 / (n - k_idx)))
    return {
        "statistique_Q": Q,
        "p_value": float(stats.chi2.sf(Q, lags)),
        "acf": acf,
    }


# ---------------------------------------------------------------------------
# GARCH(1,1) à erreurs de Student, en ordre causal strict
# ---------------------------------------------------------------------------

def _sigma2_garch(eps, omega, alpha, beta):
    """Variance conditionnelle : σ²[t] = ω + α·ε²[t−1] + β·σ²[t−1]."""
    e = np.where(np.isnan(eps), 0.0, eps)
    drive = omega + alpha * np.concatenate([[0.0], e[:-1] ** 2])
    drive[0] = omega / (1.0 - alpha - beta)
    return lfilter([1.0], [1.0, -beta], drive)


def _fit_garch_student(rendements_train):
    """Ajuste le GARCH Student sur les rendements d'entraînement seuls.

    La vraisemblance est calculée sur la variance (t standardisée), puis les
    paramètres ω et α sont convertis dans la convention historique du
    pipeline, où la récurrence publiée σ²[t] = ω + α·ε²[t−1] + β·σ²[t−1]
    porte sur l'échelle de la loi de Student : σ²_effective =
    σ²·(ν/(ν−2))², d'où le facteur ((ν−2)/ν)² appliqué à ω et α.
    """
    ret = pd.Series(rendements_train).dropna().to_numpy(dtype=float)
    mu = float(ret.mean())
    eps = ret - mu
    var_eps = float(np.var(eps, ddof=1))

    def nll(params):
        omega, alpha, beta, nu = params
        if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 1 or nu <= 2.0:
            return 1e9
        s2 = _sigma2_garch(eps, omega, alpha, beta)
        if np.any(s2 <= 0) or not np.all(np.isfinite(s2)):
            return 1e9
        const = (gammaln((nu + 1) / 2) - gammaln(nu / 2)
                 - 0.5 * np.log((nu - 2) * np.pi))
        ll = np.sum(const - 0.5 * np.log(s2)
                    - ((nu + 1) / 2) * np.log1p((eps ** 2 / s2) / (nu - 2)))
        return -float(ll)

    bornes = [(var_eps * 1e-8, var_eps), (0.0, 0.5), (0.0, 0.999), (2.05, 50.0)]
    departs = [
        [var_eps * 0.003, 0.05, 0.90, 6.0],
        [var_eps * 0.001, 0.03, 0.92, 5.5],
        [var_eps * 0.01, 0.08, 0.88, 7.0],
    ]
    meilleur = None
    for x0 in departs:
        res = minimize(nll, x0, method="L-BFGS-B", bounds=bornes,
                       options={"maxiter": 800})
        if meilleur is None or res.fun < meilleur.fun:
            meilleur = res
    # Polissage par Nelder-Mead, retenu seulement s'il reste valide et meilleur.
    poli = minimize(nll, meilleur.x, method="Nelder-Mead",
                    options={"maxiter": 5000, "xatol": 1e-12, "fatol": 1e-10})
    x = poli.x if poli.fun < meilleur.fun else meilleur.x
    omega_v, alpha_v, beta, nu = (float(v) for v in x)
    facteur = ((nu - 2.0) / nu) ** 2
    return {
        "omega": float(omega_v * facteur),
        "alpha": float(alpha_v * facteur),
        "beta": float(beta),
        "nu_student": float(nu),
        "mu": mu,
    }


def _volatilite_garch(rendements, parametres):
    """σ[t] issu de la récurrence causale (σ²[t] ne voit que ε[t−1])."""
    eps = np.asarray(rendements, dtype=float) - parametres["mu"]
    s2 = _sigma2_garch(eps, parametres["omega"], parametres["alpha"],
                        parametres["beta"])
    return np.sqrt(s2)


# ---------------------------------------------------------------------------
# Construction des 20 variables causales + cibles
# ---------------------------------------------------------------------------

def _construire(jpm, ctx, parametres_garch):
    """Calcule variables et cibles ; ajuste le GARCH si ``parametres_garch`` est None."""
    jpm = jpm.sort_index()
    ctx = ctx.reindex(jpm.index).sort_index().ffill()

    log_close = np.log(jpm["close"])
    ret_1 = log_close.diff()

    out = jpm.copy()
    out["log_close"] = log_close
    out["ret_1"] = ret_1
    out["ret_5"] = log_close.diff(5)
    out["ret_20"] = log_close.diff(20)
    out["vol_20"] = ret_1.rolling(20).std()
    out["vol_60"] = ret_1.rolling(60).std()
    out["range_hl"] = (jpm["high"] - jpm["low"]) / jpm["close"]
    out["ret_oc"] = (jpm["close"] - jpm["open"]) / jpm["open"]

    log_volume = np.log1p(jpm["volume"].astype(float))
    out["volume_z20"] = ((log_volume - log_volume.rolling(20).mean())
                         / log_volume.rolling(20).std())

    delta = jpm["close"].diff()
    gains = delta.clip(lower=0)
    pertes = (-delta).clip(lower=0)
    ag = gains.ewm(alpha=1 / 14, adjust=False).mean()
    al = pertes.ewm(alpha=1 / 14, adjust=False).mean()
    out["rsi_14"] = 100 - 100 / (1 + ag / al)

    ema12 = jpm["close"].ewm(span=12, adjust=False).mean()
    ema26 = jpm["close"].ewm(span=26, adjust=False).mean()
    out["macd_norm"] = (ema12 - ema26) / jpm["close"]
    out["macd_signal"] = out["macd_norm"].ewm(span=9, adjust=False).mean()

    moyenne_20 = jpm["close"].rolling(20).mean()
    out["bb_position"] = (jpm["close"] - moyenne_20) / (2 * jpm["close"].rolling(20).std())
    out["drawdown_252"] = jpm["close"] / jpm["close"].rolling(252).max() - 1.0

    for colonne in _COLONNES_CONTEXTES:
        out[colonne] = ctx[colonne]
    out["spx_ret_1"] = np.log(ctx["spx"]).diff(1)
    out["spx_ret_20"] = np.log(ctx["spx"]).diff(20)
    out["xlf_ret_1"] = np.log(ctx["xlf"]).diff(1)
    out["vix_log"] = np.log(ctx["vix"])
    out["tnx_chg_5"] = ctx["tnx10"].diff(5)
    out["pente_courbe"] = ctx["tnx10"] - ctx["irx"]

    if parametres_garch is None:
        debut, fin = BORNES["entrainement"]
        ret_train = ret_1.loc[debut:fin].dropna()
        parametres_garch = _fit_garch_student(ret_train)
    out["garch_vol"] = _volatilite_garch(ret_1.to_numpy(dtype=float),
                                         parametres_garch)

    for k, colonne in enumerate(_CIBLES, start=1):
        out[colonne] = np.log(jpm["close"].shift(-k) / jpm["close"])
    return out, parametres_garch


def construire_variables(jpm, ctx):
    """Construit le DataFrame complet (lignes sans NaN) et les infos du pipeline.

    Le GARCH est ajusté ici, sur les seuls rendements de la période
    d'entraînement. Les lignes retenues sont celles où toutes les variables
    et toutes les cibles à 20 séances existent.
    """
    df, parametres = _construire(jpm, ctx, parametres_garch=None)
    df = df.dropna()
    infos = {
        "garch": parametres,
        "lignes_utilisables": int(len(df)),
        "premiere_ligne": str(df.index[0].date()),
        "derniere_ligne": str(df.index[-1].date()),
    }
    return df, infos


def construire_variables_inference(jpm, ctx, infos):
    """Même calcul, paramètres GARCH figés depuis ``infos`` (aucun réajustement).

    Seules les variables sont exigées : les dernières séances, sans cible
    encore observable, sont conservées pour l'inférence.
    """
    parametres = infos["garch"] if isinstance(infos, dict) and "garch" in infos else infos
    df, _ = _construire(jpm, ctx, parametres_garch=parametres)
    return df.dropna(subset=VARIABLES + ["close"])


# ---------------------------------------------------------------------------
# Découpage chronologique et fenêtres
# ---------------------------------------------------------------------------

def preparer_lots(df, dossier=None):
    """Découpe ``df`` en fenêtres (60 × 20) par période d'origine.

    Le RobustScaler est ajusté sur les seules lignes d'entraînement ; l'échelle
    de la cible est l'écart type (ddof=0) de ``cible_h / vol_20`` sur
    l'entraînement, par horizon. Chaque lot contient aussi ``indices`` : la
    position de chaque origine dans ``df``. Si ``dossier`` est fourni, écrit
    ``fenetres.npz``, ``split_manifest.csv`` et ``config_cible.json``.
    """
    d0_train, d1_train = BORNES["entrainement"]
    lignes_train = df.loc[d0_train:d1_train]
    scaler = RobustScaler().fit(lignes_train[VARIABLES].to_numpy(dtype=float))

    cibles = df[_CIBLES].to_numpy(dtype=float)
    ratio_train = (lignes_train[_CIBLES].to_numpy(dtype=float)
                   / lignes_train[VOL_REFERENCE].to_numpy(dtype=float)[:, None])
    echelle_cible = np.std(ratio_train, axis=0)  # ddof=0

    valeurs = np.clip(scaler.transform(df[VARIABLES].to_numpy(dtype=float))
                      .astype("float32"), -8.0, 8.0)
    sigma_series = df[VOL_REFERENCE].to_numpy(dtype=float)

    lots = {}
    manifestes = []
    for nom, (d0, d1) in BORNES.items():
        debut_lignes = int(np.searchsorted(df.index.to_numpy(),
                                           np.datetime64(d0), side="left"))
        fin_lignes = int(np.searchsorted(df.index.to_numpy(),
                                         np.datetime64(d1), side="right"))
        xs, ys, sigmas, dates, indices = [], [], [], [], []
        for i in range(LOOKBACK, len(df)):
            if not (debut_lignes <= i < fin_lignes):
                continue
            if not np.all(np.isfinite(cibles[i])) or not np.isfinite(sigma_series[i]) \
                    or sigma_series[i] <= 0:
                continue
            xs.append(valeurs[i - LOOKBACK:i])
            ys.append(cibles[i] / (sigma_series[i] * echelle_cible))
            sigmas.append(sigma_series[i])
            dates.append(df.index[i])
            indices.append(i)
        if xs:
            lots[nom] = {
                "X": np.stack(xs).astype("float32"),
                "y": np.stack(ys).astype("float32"),
                "dates": pd.DatetimeIndex(dates),
                "sigma": np.array(sigmas, dtype="float32"),
                # Position de l'origine dans ``df`` : le contrôle d'étanchéité
                # l'utilise directement, sans recherche par date (donc sans
                # KeyError possible sur un Timestamp mal assorti).
                "indices": np.array(indices, dtype=int),
            }
        else:
            lots[nom] = {
                "X": np.empty((0, LOOKBACK, len(VARIABLES)), dtype="float32"),
                "y": np.empty((0, HORIZON), dtype="float32"),
                "dates": pd.DatetimeIndex([]),
                "sigma": np.empty((0,), dtype="float32"),
                "indices": np.empty((0,), dtype=int),
            }
        if fin_lignes > debut_lignes:
            manifestes.append({
                "periode": nom,
                "debut": str(df.index[debut_lignes].date()),
                "fin": str(df.index[fin_lignes - 1].date()),
                "lignes": int(fin_lignes - debut_lignes),
                "fenetres": int(len(lots[nom]["dates"])),
            })

    if dossier is not None:
        os.makedirs(dossier, exist_ok=True)
        np.savez_compressed(
            os.path.join(dossier, "fenetres.npz"),
            **{f"X_{nom}": lots[nom]["X"] for nom in BORNES},
            **{f"y_{nom}": lots[nom]["y"] for nom in BORNES},
            **{f"dates_{nom}": lots[nom]["dates"].to_numpy() for nom in BORNES},
            **{f"sigma_{nom}": lots[nom]["sigma"] for nom in BORNES},
            echelle_cible=echelle_cible,
        )
        pd.DataFrame(manifestes, columns=["periode", "debut", "fin",
                                          "lignes", "fenetres"]).to_csv(
            os.path.join(dossier, "split_manifest.csv"), index=False)
        config_cible = {
            "mode": MODE_CIBLE,
            "vol_reference": VOL_REFERENCE,
            "echelle_cible": [float(v) for v in echelle_cible],
            "horizon": HORIZON,
            "lookback": LOOKBACK,
        }
        with open(os.path.join(dossier, "config_cible.json"), "w",
                  encoding="utf-8") as f:
            json.dump(config_cible, f, ensure_ascii=False, indent=2)

    return {"lots": lots, "scaler": scaler, "echelle_cible": echelle_cible}


def dernier_fenetre(df, scaler):
    """Dernière fenêtre (1, 60, 20) de ``df``, passée au scaler, écrêtée à ±8."""
    if len(df) < LOOKBACK:
        raise ValueError(f"il faut au moins {LOOKBACK} séances, reçu {len(df)}")
    brut = df[VARIABLES].to_numpy(dtype="float64")[-LOOKBACK:]
    return np.clip(scaler.transform(brut).astype("float32"),
                   -8.0, 8.0)[None, :, :]


# ---------------------------------------------------------------------------
# Conversion des sorties du modèle, trajectoires de prix, métriques
# ---------------------------------------------------------------------------

def inverser_sortie(y_modele, sigma, echelle_cible):
    """Rendements bruts = sortie modèle × vol_20 (par origine) × échelle."""
    y = np.asarray(y_modele, dtype=float)
    sig = np.asarray(sigma, dtype=float)
    if sig.ndim == 1 and y.ndim == 2:
        sig = sig[:, None]
    return y * sig * np.asarray(echelle_cible, dtype=float)


def trajectoires_prix(cours_depart, rendements):
    """Prix par horizon : P0 · exp(rendement cumulé jusqu'à cet horizon).

    Chaque colonne de ``rendements`` est déjà le rendement logarithmique
    cumulé de l'origine à cette séance (comme les cibles ``cible_h`` et les
    sorties du modèle une fois reconverties) : il n'y a donc pas de cumul
    supplémentaire à faire entre colonnes.
    """
    p0 = np.atleast_1d(np.asarray(cours_depart, dtype=float))
    rend = np.atleast_2d(np.asarray(rendements, dtype=float))
    return p0[:, None] * np.exp(rend)


def metriques_horizon(prix_reels, prix_predits, cours_depart):
    """MAE/RMSE/MAPE moyens, MAE par horizon, exactitude de direction à J+20."""
    reel = np.atleast_2d(np.asarray(prix_reels, dtype=float))
    pred = np.atleast_2d(np.asarray(prix_predits, dtype=float))
    p0 = np.atleast_1d(np.asarray(cours_depart, dtype=float))
    err = pred - reel
    mae_par_horizon = np.mean(np.abs(err), axis=0)
    return {
        "mae_moyen": float(np.mean(np.abs(err))),
        "rmse_moyen": float(np.sqrt(np.mean(err ** 2))),
        "mape_moyen": float(np.mean(np.abs(err) / np.abs(reel)) * 100),
        "direction_20j": float(np.mean(
            np.sign(pred[:, -1] - p0) == np.sign(reel[:, -1] - p0))),
        "mae_par_horizon": [float(v) for v in mae_par_horizon],
    }


def comparer_bases(rendements_reels, previsions, cours_depart):
    """Métriques en dollars de chaque prévision (rendements bruts) fournie."""
    prix_reels = trajectoires_prix(cours_depart, rendements_reels)
    return {
        nom: metriques_horizon(prix_reels,
                               trajectoires_prix(cours_depart, pred),
                               cours_depart)
        for nom, pred in previsions.items()
    }


def construire_bases(X_test, X_train, y_train_modele, y_train_brut,
                     sigma_test, echelle_cible):
    """Prévisions de référence en rendements bruts : persistance, moyenne, Ridge.

    La moyenne est celle des rendements bruts d'entraînement ; le Ridge est
    ajusté sur la cible du modèle puis reconverti avec ``sigma_test``.
    """
    X_test = np.asarray(X_test, dtype=float)
    sigma_test = np.asarray(sigma_test, dtype=float)
    echelle = np.asarray(echelle_cible, dtype=float)
    n_test = len(X_test)

    persistence = np.zeros((n_test, HORIZON))
    moyenne = np.repeat(np.mean(y_train_brut, axis=0)[None, :], n_test, axis=0)

    from sklearn.linear_model import Ridge
    ridge = Ridge(alpha=1.0)
    ridge.fit(np.asarray(X_train, dtype=float), np.asarray(y_train_modele, dtype=float))
    pred_modele = ridge.predict(X_test)
    ridge_brut = inverser_sortie(pred_modele, sigma_test, echelle)

    return {"persistence": persistence, "moyenne": moyenne, "ridge": ridge_brut}


def diebold_mariano(erreurs_1, erreurs_2, lag=None):
    """Test de Diebold-Mariano sur les pertes quadratiques (HAC, Newey-West)."""
    e1 = np.asarray(erreurs_1, dtype=float).ravel()
    e2 = np.asarray(erreurs_2, dtype=float).ravel()
    d = e1 ** 2 - e2 ** 2
    n = len(d)
    if lag is None:
        lag = HORIZON - 1  # chevauchement des prévisions à 20 séances
    lag = int(min(lag, n - 1)) if n > 1 else 0
    centre = d - d.mean()
    var_long_terme = float(np.mean(centre ** 2))
    for k in range(1, lag + 1):
        gamma_k = float(np.mean(centre[k:] * centre[:-k]))
        var_long_terme += 2 * (1 - k / (lag + 1)) * gamma_k
    if var_long_terme <= 0 or n == 0:
        return {"statistique": 0.0, "p_value": 1.0}
    statistique = float(d.mean() / np.sqrt(var_long_terme / n))
    return {
        "statistique": statistique,
        "p_value": float(2 * stats.norm.sf(abs(statistique))),
    }


# ---------------------------------------------------------------------------
# Le réseau BiLSTM en PyTorch
# ---------------------------------------------------------------------------

import torch
from torch import nn


class BiLSTMJPM(nn.Module):
    """LSTM multi-sorties pour JPM : 20 rendements à 20 séances.

    Variantes :
    - uni        : LSTM(64)
    - bi         : BiLSTM(64)
    - bi_empilee : BiLSTM(64, séquences) -> BiLSTM(32), états finaux concaténés

    Le sens arrière ne lit que la fenêtre d'entrée, entièrement dans le passé
    de l'origine. Rien d'autre n'est bidirectionnel dans ce pipeline.

    La classe vit ici, dans le module, plutôt que recopiée dans chaque
    notebook : les poids au format safetensors ne transportent pas de code,
    donc tout chargeur (notebook 04, service d'inférence) importe cette même
    définition pour instancier le modèle avant de charger les tenseurs.
    """

    def __init__(self, variante="bi_empilee", n_variables=20, horizon=20, unite=64):
        super().__init__()
        self.variante = variante
        self.drop1 = nn.Dropout(0.10)
        if variante == "uni":
            self.rnn = nn.LSTM(n_variables, unite, batch_first=True)
            tete_in = unite
        elif variante == "bi":
            self.rnn = nn.LSTM(n_variables, unite, batch_first=True, bidirectional=True)
            tete_in = 2 * unite
        elif variante == "bi_empilee":
            self.rnn1 = nn.LSTM(n_variables, unite, batch_first=True, bidirectional=True)
            self.rnn2 = nn.LSTM(2 * unite, unite // 2, batch_first=True, bidirectional=True)
            tete_in = 2 * (unite // 2)
        else:
            raise ValueError("variante doit être 'uni', 'bi' ou 'bi_empilee'")
        self.tete = nn.Sequential(
            nn.Linear(tete_in, unite), nn.ReLU(), nn.Dropout(0.05), nn.Linear(unite, horizon),
        )

    def forward(self, x):
        if self.variante == "bi_empilee":
            sortie, _ = self.rnn1(x)
            sortie, (h, _) = self.rnn2(self.drop1(sortie))
            # h[-2] : fin du sens avant ; h[-1] : fin du sens arrière.
            z = torch.cat([h[-2], h[-1]], dim=-1)
        else:
            _, (h, _) = self.rnn(x)
            if self.variante == "uni":
                z = h[-1]
            else:
                z = torch.cat([h[-2], h[-1]], dim=-1)
            z = self.drop1(z)
        return self.tete(z)


def predire_torch(modele, X, batch=512):
    """Prédit par lots, en mode évaluation, sans gradient. Rend un (n, 20)."""
    modele.eval()
    sorties = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            sorties.append(modele(torch.tensor(X[i:i + batch])).numpy())
    if not sorties:
        return np.empty((0, HORIZON), dtype="float32")
    return np.concatenate(sorties)


# ---------------------------------------------------------------------------
# Prévision rejouée depuis un paquet modèle sur disque
# ---------------------------------------------------------------------------

def prevoir(df_inf, dossier_modele, echelle_cible):
    """Rejoue la prévision à 20 séances depuis le paquet PyTorch ``dossier_modele``.

    Charge ``scaler.joblib`` et les poids ``model.safetensors`` du dossier
    (la variante est lue dans ``config.json`` si elle y est), prédit sur la
    dernière fenêtre et convertit en prix. Les quantiles de résidus sont lus
    dans ``residus_predictions.npz`` (dossier du modèle ou dossier parent)
    s'ils existent ; sinon les bandes coïncident avec la médiane à quantiles nuls.
    """
    import joblib
    from safetensors.torch import load_model

    scaler = joblib.load(os.path.join(dossier_modele, "scaler.joblib"))
    variante = "bi_empilee"
    chemin_config = os.path.join(dossier_modele, "config.json")
    if os.path.exists(chemin_config):
        with open(chemin_config, encoding="utf-8") as f:
            variante = json.load(f).get("variante", variante)
    modele = BiLSTMJPM(variante)
    load_model(modele, os.path.join(dossier_modele, "model.safetensors"))
    modele.eval()
    fenetre = dernier_fenetre(df_inf, scaler)
    sortie = predire_torch(modele, fenetre)[0]

    sigma = float(df_inf[VOL_REFERENCE].iloc[-1])
    cours0 = float(df_inf["close"].iloc[-1])
    rendements = sortie * sigma * np.asarray(echelle_cible, dtype=float)
    cumule = np.cumsum(rendements)

    quantiles = None
    for candidat in (
        os.path.join(dossier_modele, "residus_predictions.npz"),
        os.path.join(os.path.dirname(os.path.abspath(dossier_modele)),
                     "residus_predictions.npz"),
    ):
        if os.path.exists(candidat):
            quantiles = np.load(candidat)
            break
    if quantiles is not None:
        q05, q50, q95 = quantiles["p05"], quantiles["p50"], quantiles["p95"]
    else:
        q05 = q50 = q95 = np.zeros(HORIZON)

    return pd.DataFrame({
        "date": pd.bdate_range(start=df_inf.index[-1] + pd.Timedelta(days=1),
                               periods=HORIZON),
        "jour": np.arange(1, HORIZON + 1),
        "prediction": cours0 * np.exp(cumule + q50 * sigma),
        "borne_basse_90": cours0 * np.exp(cumule + q05 * sigma),
        "borne_haute_90": cours0 * np.exp(cumule + q95 * sigma),
        "rendement_cumule": cumule,
    })

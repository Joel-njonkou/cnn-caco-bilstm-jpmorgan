"""Application Streamlit — CNN cacao (artifacts/) et BiLSTM JPM (outputs/pytorch/).

Lancement (depuis la racine du projet) :
    streamlit run streamlit_app/app.py
"""
import json
import sys
from io import BytesIO
from pathlib import Path

from PIL import Image

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import bilstm_inference as BL  # noqa: E402
import cnn_inference as C  # noqa: E402

st.set_page_config(page_title="Deep Learning — Cacao & JPM", page_icon="🌿",
                   layout="wide", initial_sidebar_state="auto")

_css = (HERE / "styles.css").read_text(encoding="utf-8")
st.markdown(f"<style>{_css}</style>", unsafe_allow_html=True)

PAGES = ["Accueil", "CNN — Cacao", "BiLSTM — JPM"]
CLASS_FOLDERS = {"Black Pod Rot": "black_pod_rot", "Healthy": "healthy", "Pod Borer": "pod_borer"}
CLASS_COLORS = {"Healthy": "#16a34a", "Black Pod Rot": "#f97316", "Pod Borer": "#9333ea"}
CLASS_CSS = {"Healthy": "pred-healthy", "Black Pod Rot": "pred-blackpod", "Pod Borer": "pred-podborer"}


def hero(title, subtitle, css_class=""):
    st.markdown(f'<div class="hero {css_class}"><h1>{title}</h1><p>{subtitle}</p></div>',
                unsafe_allow_html=True)


PAGE_SLUGS = {"Accueil": "accueil", "CNN — Cacao": "cnn", "BiLSTM — JPM": "bilstm"}
_SLUG_TO_PAGE = {v: k for k, v in PAGE_SLUGS.items()}
_qp_page = st.query_params.get("page", "")
if _qp_page in _SLUG_TO_PAGE:
    st.session_state.page = _SLUG_TO_PAGE[_qp_page]
elif "page" not in st.session_state:
    st.session_state.page = "Accueil"
page = st.session_state.page

st.sidebar.markdown(
    '<div class="sidebar-hero"><div class="sidebar-title">🌿 Deep Learning</div>'
    '<div class="sidebar-sub">CNN cacao · BiLSTM JPM<br>Une seule application, deux modèles.</div></div>',
    unsafe_allow_html=True)
NAV_ICONS = {"Accueil": "🏠", "CNN — Cacao": "🍫", "BiLSTM — JPM": "📈"}
_liens_nav = "".join(
    f'<a class="nav-item{" active" if _item == page else ""}" href="?page={PAGE_SLUGS[_item]}">'
    f"<span>{NAV_ICONS[_item]}</span><span>{_item}</span></a>"
    for _item in PAGES)
st.sidebar.markdown(f'<div class="sidebar-nav">{_liens_nav}</div>', unsafe_allow_html=True)
st.sidebar.markdown(
    '<div class="sidebar-foot-card"><b>CNN :</b> EfficientNet-B0 sélectionné (checkpoint calibré).<br>'
    '<b>BiLSTM :</b> paquet outputs/pytorch/ (safetensors + scaler).</div>',
    unsafe_allow_html=True)


@st.cache_resource(show_spinner="Chargement d'EfficientNet-B0…")
def get_cnn_model():
    return C.load_model()


@st.cache_data(show_spinner=False)
def cnn_metrics():
    path = ROOT / "artifacts" / "cnn_metrics.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# La navigation se fait par liens ancrés (?page=…), définis plus haut.


# ------------------------------------------------------------------ Accueil
def show_home():
    hero("Deux modèles de deep learning, une seule application",
         "Détection des maladies de la cabosse de cacao (CNN) et prévision boursière à 20 séances "
         "pour JPMorgan (BiLSTM PyTorch) — prédictions réelles, modèles entraînés dans ce projet.")

    met_cnn = cnn_metrics().get("test", {})
    meta_jpm = BL.load_metadata().get("metriques_test", {})
    mae_modele = meta_jpm.get("modele", {}).get("mae_moyen")
    direction = meta_jpm.get("modele", {}).get("direction_20j")

    with st.container(border=True):
        st.markdown('<div class="card-title">🍫 Maladies du cacao</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="card-text">EfficientNet-B0 (checkpoint sélectionné, probabilités '
            'calibrées par température) pour classer une cabosse : <b>pourriture noire</b>, '
            '<b>saine</b> ou <b>foreur</b>.</div>', unsafe_allow_html=True)
        a, b, c = st.columns(3)
        a.metric("Précision (test)", f"{met_cnn.get('accuracy', 0):.1%}" if met_cnn else "—")
        b.metric("F1 macro (test)", f"{met_cnn.get('macro_f1', 0):.3f}" if met_cnn else "—")
        c.metric("Classes", "3")
        st.markdown('<a class="btn-link" href="?page=cnn">Ouvrir la page CNN</a>', unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown('<div class="card-title">📈 Prévision JPM — 20 séances</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="card-text">BiLSTM empilé entraîné sur 20 variables causales '
            '(dont volatilité GARCH) : il prédit les rendements des 20 prochaines séances, '
            'convertis en prix avec bandes à 90 %.</div>', unsafe_allow_html=True)
        a, b, c = st.columns(3)
        a.metric("MAE test (modèle)", f"{mae_modele:.2f} $" if mae_modele else "—")
        b.metric("Direction J+20", f"{direction:.1%}" if direction else "—")
        c.metric("Horizon", "20 jours")
        st.markdown('<a class="btn-link" href="?page=bilstm">Ouvrir la page BiLSTM</a>', unsafe_allow_html=True)

    st.markdown("### Résultats récents")
    col1, col2 = st.columns(2, gap="large")
    img_cnn = ROOT / "artifacts" / "cnn_confusion_matrix.png"
    if img_cnn.exists():
        with col1:
            st.image(str(img_cnn), caption="CNN cacao — matrice de confusion (test)", use_container_width=True)
    img_jpm = ROOT / "outputs" / "pytorch" / "figures" / "02_evaluation_test.png"
    if img_jpm.exists():
        with col2:
            st.image(str(img_jpm), caption="BiLSTM JPM — réel vs prédit sur le test", use_container_width=True)

    st.markdown('<div class="footer-note">Projet académique — les prévisions financières ne constituent pas un conseil d\'investissement.</div>',
                unsafe_allow_html=True)


# ------------------------------------------------------------------ CNN
def show_cnn():
    hero("Maladies de la cabosse de cacao",
         "EfficientNet-B0 déployé, probabilités calibrées par température (T = 0,37) : "
         "choisis une image, la prédiction est calculée en direct.", "hero-cnn")

    with st.container(border=True):
        col_modele, col_source = st.columns(2, gap="large")
        col_modele.markdown("**Modèle déployé**")
        col_modele.markdown("EfficientNet-B0 — checkpoint sélectionné (`cnn_cacao.pt`).")
        source = col_source.radio("Source de l'image", ["Image d'exemple", "Téléverser une image"],
                                  horizontal=True)

        image_src = None
        image_caption = None
        if source == "Image d'exemple":
            classe = col_modele.selectbox("Classe de l'image d'exemple", list(CLASS_FOLDERS.keys()))
            folder = HERE / "samples" / CLASS_FOLDERS[classe]
            fichiers = sorted(p.name for p in folder.glob("*")
                              if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})[:30]
            if fichiers:
                nom = col_source.selectbox("Fichier", fichiers)
                image_src = folder / nom
                image_caption = f"{classe} — {nom}"
            else:
                st.warning("Aucune image d'exemple trouvée dans streamlit_app/samples/.")
        else:
            up = col_source.file_uploader("Dépose une photo de cabosse", type=["jpg", "jpeg", "png", "bmp", "webp"])
            if up is not None:
                image_src = up.read()
                image_caption = up.name

    if image_src is None:
        st.info("Téléverse une image de cabosse pour lancer la prédiction.")
    else:
        with st.spinner("Prédiction en cours…"):
            model, meta = get_cnn_model()
            probs, pred_idx, img256 = C.predict_cnn(model, meta, image_src)
        class_names = meta["class_names"]
        pred_class = class_names[pred_idx]
        confiance = float(probs[pred_idx])
        healthy_idx = class_names.index("Healthy") if "Healthy" in class_names else 1
        p_malade = 1.0 - float(probs[healthy_idx])
        seuil = float(meta.get("sick_threshold", 0.4888))

        col_img, col_res = st.columns([1, 1], gap="large")
        with col_img:
            if isinstance(image_src, (str, Path)):
                st.image(str(image_src), caption=image_caption or "Image analysée", use_container_width=True)
            else:
                st.image(Image.open(BytesIO(image_src)), caption=image_caption or "Image analysée",
                         use_container_width=True)
        with col_res:
            if source == "Téléverser une image" and confiance < 0.70:
                st.warning(f"**Confiance faible ({confiance:.0%})** — l'image ressemble peu aux cabosses "
                           f"vues pendant l'entraînement. Le modèle doit choisir entre les 3 classes : "
                           f"vérifie qu'il s'agit bien d'une photo de cacao.")
            css_class = CLASS_CSS.get(pred_class, "pred-default")
            st.markdown(
                f'<div class="pred-card {css_class}"><div class="pred-label">Diagnostic le plus probable</div>'
                f'<div class="pred-class">{pred_class}</div>'
                f'<div class="pred-conf">Confiance : {confiance:.1%}</div></div>',
                unsafe_allow_html=True)
            st.write("")
            if p_malade >= seuil:
                st.warning(f"**Cabosse probablement malade** — probabilité de maladie {p_malade:.1%} "
                           f"(seuil {seuil:.0%}).")
            else:
                st.success(f"**Plutôt saine** — probabilité de maladie {p_malade:.1%} (seuil {seuil:.0%}).")
            st.markdown(
                '<div class="small-note">Probabilité de maladie</div>'
                f'<div class="sick-meter"><div class="sick-fill" style="width:{p_malade:.0%}"></div></div>',
                unsafe_allow_html=True)

            ordre = probs.argsort()[::-1]
            fig = go.Figure(go.Bar(
                x=[float(probs[i]) * 100 for i in ordre],
                y=[class_names[i] for i in ordre],
                orientation="h",
                text=[f"{float(probs[i]):.1%}" for i in ordre],
                textposition="outside",
                marker_color=[CLASS_COLORS.get(class_names[i], "#64748b") for i in ordre],
                hovertemplate="%{y} : %{x:.1f}%<extra></extra>",
            ))
            fig.update_layout(template="plotly_white", height=300, margin=dict(l=10, r=55, t=25, b=10),
                              xaxis=dict(title="Probabilité (%)", range=[0, 112]), yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, use_container_width=True)
            if meta.get("calibrated"):
                st.caption(f"Probabilités calibrées par température (T = {float(meta['temperature']):.2f}, "
                           f"checkpoint sélectionné).")
            else:
                st.caption("Probabilités non calibrées pour ce checkpoint (T = 1).")

    with st.expander("Résultats d'EfficientNet-B0 sur le test"):
        test_m = cnn_metrics().get("test", {})
        if test_m:
            a, b, c = st.columns(3)
            a.metric("Accuracy (test)", f"{test_m.get('accuracy', 0):.1%}")
            b.metric("F1 macro (test)", f"{test_m.get('macro_f1', 0):.3f}")
            c.metric("Rappel équilibré (test)", f"{test_m.get('balanced_accuracy', 0):.1%}")
            rapport = test_m.get("report", {})
            lignes = [{"Classe": nom, "Précision": v.get("precision"), "Rappel": v.get("recall"),
                       "F1": v.get("f1-score"), "Support": int(v.get("support", 0))}
                      for nom, v in rapport.items() if isinstance(v, dict) and "precision" in v]
            if lignes:
                st.dataframe(pd.DataFrame(lignes).round(3), use_container_width=True, hide_index=True)
        img_conf = ROOT / "artifacts" / "cnn_confusion_matrix.png"
        img_train = ROOT / "artifacts" / "cnn_training_curves.png"
        if img_conf.exists() or img_train.exists():
            c1, c2 = st.columns(2, gap="large")
            if img_conf.exists():
                c1.image(str(img_conf), caption="Matrice de confusion (test, modèle sélectionné)", use_container_width=True)
            if img_train.exists():
                c2.image(str(img_train), caption="Courbes d'entraînement", use_container_width=True)
    st.markdown('<div class="footer-note">CNN cacao — EfficientNet-B0 sélectionné par perte de validation calibrée (accuracy test 97,1 %).</div>',
                unsafe_allow_html=True)


# ------------------------------------------------------------------ BiLSTM
def _forecast_fig(hist_dates, hist_close, prevision, titre, realise=None):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist_dates, y=hist_close, mode="lines", name="Cours observé",
                             line=dict(color="#0c2d4a", width=2)))
    fig.add_trace(go.Scatter(x=prevision["date"], y=prevision["borne_basse_90"], mode="lines",
                             line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=prevision["date"], y=prevision["borne_haute_90"], mode="lines",
                             line=dict(width=0), fill="tonexty", fillcolor="rgba(2,132,199,.18)",
                             name="Bande 90 %", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=prevision["date"], y=prevision["prediction"], mode="lines+markers",
                             name="Prévision", line=dict(color="#0284c7", width=2.5),
                             marker=dict(size=5), hovertemplate="%{x|%d %b %Y} : %{y:.2f} $<extra></extra>"))
    if realise is not None and len(realise):
        fig.add_trace(go.Scatter(x=realise.index, y=realise.values, mode="lines+markers",
                                 name="Réel après l'origine", line=dict(color="#dc2626", width=2, dash="dash"),
                                 marker=dict(size=4), hovertemplate="%{x|%d %b %Y} : %{y:.2f} $<extra></extra>"))
    fig.update_layout(template="plotly_white", height=460, margin=dict(l=10, r=10, t=55, b=55),
                      title=titre, hovermode="x unified",
                      yaxis=dict(title="Prix ($)"),
                      legend=dict(orientation="h", yanchor="top", y=-0.12, x=0))
    return fig


def show_bilstm():
    hero("Prévision JPMorgan à 20 séances",
         "BiLSTM empilé (PyTorch) sur 20 variables causales, entraîné sur 2000-2018, validé sur 2019-2021, "
         "testé sur 2022-2026. Prévision rejouée en direct depuis le paquet sauvegardé.", "hero-jpm")

    meta = BL.load_metadata()
    met = meta.get("metriques_test", {})
    modele_m = met.get("modele", {})
    pers_m = met.get("persistence", {})
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    c1.metric("MAE modèle (test)", f"{modele_m.get('mae_moyen', float('nan')):.2f} $")
    c2.metric("MAE persistance (test)", f"{pers_m.get('mae_moyen', float('nan')):.2f} $")
    c3.metric("MAPE modèle", f"{modele_m.get('mape_moyen', float('nan')):.2f} %")
    c4.metric("Direction J+20", f"{modele_m.get('direction_20j', float('nan')):.1%}")

    ohlcv = BL.load_ohlcv()
    close_hist = ohlcv["close"]

    with st.container(border=True):
        st.markdown('<div class="card-title">Prévision sauvegardée dans le paquet</div>', unsafe_allow_html=True)
        saved = BL.load_saved_prediction()
        origine_sauvee = close_hist.index.max()
        hist = close_hist.tail(170)
        fig = _forecast_fig(hist.index, hist.values, saved,
                            f"Historique et prévision sauvegardée (origine : {origine_sauvee.date()})")
        st.plotly_chart(fig, use_container_width=True)
        variation = saved["prediction"].iloc[-1] / float(close_hist.iloc[-1]) - 1
        st.caption(f"Variation prédite à 20 séances : {variation:+.1%} · paquet `outputs/pytorch/`. "
                   f"Les bandes sont très larges à long horizon : la prévision centrale est indicative.")

    with st.container(border=True):
        st.markdown('<div class="card-title">Prédire depuis une autre origine</div>', unsafe_allow_html=True)
        st.markdown('<div class="card-text">La fenêtre vue par le réseau est les 60 séances se terminant '
                    'à l\'origine choisie ; la sortie est convertie en prix avec la volatilité et les '
                    'résidus sauvegardés, comme dans le notebook.</div>', unsafe_allow_html=True)
        df_inf = BL.load_inference_frame()
        origines = df_inf.index[59:]
        choix = st.selectbox("Origine de la prévision", [str(d.date()) for d in origines],
                             index=len(origines) - 1)
        origin = pd.Timestamp(choix)
        prevision, infos = BL.predict_at(origin)

        hist2 = close_hist.loc[:origin].tail(170)
        realise = None
        apres = close_hist.loc[origin:].iloc[1:21]
        if len(apres):
            realise = apres
        fig2 = _forecast_fig(hist2.index, hist2.values, prevision,
                             f"Prévision depuis le {origin.date()}"
                             + ("" if realise is None else " — comparée au réel observé ensuite"))
        # le réel ne doit pas apparaître deux fois : on le garde seulement s'il suit l'origine
        st.plotly_chart(fig2, use_container_width=True)

        a, b, c, d = st.columns(4, gap="medium")
        a.metric("Cours à l'origine", f"{infos['cours_depart']:.2f} $")
        b.metric("Volatilité 20 j", f"{infos['vol_20']:.4f}")
        c.metric("Prix prédit J+20", f"{infos['prix_j20']:.2f} $")
        d.metric("Variation J+20", f"{infos['variation_20j']:+.1%}")
        with st.expander("Tableau des 20 jours prédits"):
            st.dataframe(prevision.assign(date=prevision["date"].dt.strftime("%Y-%m-%d"))
                         .round(2), use_container_width=True, hide_index=True)

    with st.expander("Évaluation détaillée du modèle"):
        if met:
            lignes = [{"Méthode": nom, "MAE ($)": v.get("mae_moyen"), "RMSE ($)": v.get("rmse_moyen"),
                       "MAPE (%)": v.get("mape_moyen"), "Direction 20 j": v.get("direction_20j")}
                      for nom, v in met.items()]
            st.dataframe(pd.DataFrame(lignes).round(3), use_container_width=True, hide_index=True)
        gliss = BL.load_table("validation_glissante.csv")
        if gliss is not None:
            st.markdown("**Validation glissante (par plis)**")
            st.dataframe(gliss.round(3), use_container_width=True, hide_index=True)
        journal = BL.load_table("journal_entrainement.csv")
        if journal is not None and {"variante", "epoque", "loss", "val_loss"} <= set(journal.columns):
            fig3 = go.Figure()
            for variante, groupe in journal.groupby("variante"):
                fig3.add_trace(go.Scatter(x=groupe["epoque"], y=groupe["val_loss"], mode="lines",
                                          name=f"Validation — {variante}", line=dict(width=2.5)))
                fig3.add_trace(go.Scatter(x=groupe["epoque"], y=groupe["loss"], mode="lines",
                                          name=f"Entraînement — {variante}", line=dict(width=1.2, dash="dot")))
            fig3.update_layout(template="plotly_white", height=380, margin=dict(l=10, r=10, t=45, b=60),
                               title="Perte de Huber par époque", xaxis=dict(title="Époque"),
                               yaxis=dict(title="Perte"),
                               legend=dict(orientation="h", yanchor="top", y=-0.16, x=0))
            st.plotly_chart(fig3, use_container_width=True)
        img_occ = ROOT / "outputs" / "pytorch" / "figures" / "04_occlusion.png"
        if img_occ.exists():
            st.image(str(img_occ), caption="Carte d'occlusion (importance des variables et des blocs de temps)",
                     use_container_width=True)
    st.markdown('<div class="footer-note">BiLSTM JPM — prototype académique : le gain sur la persistance n\'est pas significatif (Diebold-Mariano, p = 0,27).</div>',
                unsafe_allow_html=True)


if page == "CNN — Cacao":
    show_cnn()
elif page == "BiLSTM — JPM":
    show_bilstm()
else:
    show_home()

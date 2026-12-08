import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import altair as alt
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SERIES_PATH = DATA_DIR / "m5_lightgbm_forecast_3500.csv"
METRICS_PATH = DATA_DIR / "backtest_summary.csv"
API_URL = "http://127.0.0.1:8001"

st.set_page_config(
    page_title="SuperStock",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #172033;
        --muted: #58677D;
        --line: #E2E8F0;
        --accent: #2563EB;
        --surface: #ffffff;
        --canvas: #F4F7FB;
    }
    html, body, [class*="css"] {font-family: Inter, "Segoe UI", Arial, sans-serif;}
    .stApp {background: var(--canvas); color: var(--ink);}
    p, label, li, span, h1, h2, h3, h4 {color: var(--ink);}
    header[data-testid="stHeader"] {
        background: rgba(244,247,251,.96);
        height: 3rem;
    }
    header[data-testid="stHeader"] [data-testid="stToolbar"] {right: 16px;}
    .block-container {
        max-width: 1500px;
        padding: 1rem 1.25rem 2rem;
    }
    [data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid var(--line);
        min-width: 275px;
    }
    [data-testid="stSidebar"] > div:first-child {padding-top: 1.25rem;}
    [data-testid="stSidebar"] * {color: #243247;}
    [data-testid="stSidebar"] [data-baseweb="input"],
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background: #FFFFFF;
        border-color: #CBD5E1;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #172033;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label {
        color: #34445A;
        font-weight: 600;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        color: #1D4ED8;
    }
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
        color: #475569;
        font-weight: 650;
    }
    [data-testid="stMetric"] {background: transparent; border: 0; padding: 0;}
    [data-testid="stMetricLabel"] {color: #58677D; font-size: .82rem;}
    [data-testid="stMetricValue"] {color: #172033; font-size: 1.7rem;}
    [data-testid="stMetricDelta"] {font-size: .8rem;}
    [data-testid="stDataFrame"] {border: 1px solid var(--line); border-radius: 10px;}
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF;
        border-color: var(--line) !important;
        border-radius: 14px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, .035);
    }
    .brand {
        display:flex; align-items:center; gap:.75rem;
        margin: 0 0 1.4rem .15rem;
    }
    .brand-mark {
        width:38px;height:38px;border-radius:11px;
        background:#DBEAFE;color:#1D4ED8;
        display:grid;place-items:center;font-size:20px;font-weight:900;
    }
    .brand-name {font-size:20px;font-weight:800;letter-spacing:-.03em;color:#172033;}
    .topbar {
        display:flex; align-items:center; justify-content:space-between;
        margin: 0 0 1.25rem 0;
    }
    .eyebrow {
        color:#64748B;font-size:.75rem;text-transform:uppercase;
        letter-spacing:.12em;font-weight:800;margin-bottom:.25rem;
    }
    .page-title {
        font-size:2rem;line-height:1.1;font-weight:820;
        letter-spacing:-.045em;margin:0;color:var(--ink);
    }
    .sync-pill {
        background:#FFFFFF;border:1px solid var(--line);border-radius:999px;
        color:#475569;font-size:.8rem;font-weight:700;padding:.55rem .85rem;
    }
    .card-title {
        color:#475569;font-size:.78rem;font-weight:800;
        text-transform:uppercase;letter-spacing:.08em;
        margin:.15rem 0 .85rem;
    }
    .kpi-grid {
        display:grid;grid-template-columns:repeat(3,1fr);gap:.8rem;
    }
    .kpi {
        background:#FFFFFF;border:1px solid var(--line);border-radius:14px;
        padding:1.1rem 1.2rem;min-height:116px;
    }
    .kpi-label {color:#58677D;font-size:.8rem;font-weight:700;}
    .kpi-value {color:#172033;font-size:1.7rem;font-weight:800;letter-spacing:-.035em;margin:.4rem 0;}
    .kpi-sub {font-size:.78rem;color:#64748B;}
    .status-card {
        border-radius:14px;padding:1rem 1.15rem;margin:.85rem 0;
        display:flex;align-items:center;justify-content:space-between;gap:1rem;
    }
    .status-ok {background:#F0FDF4;border:1px solid #BBF7D0;}
    .status-warning {background:#FFFBEB;border:1px solid #FDE68A;}
    .status-danger {background:#FEF2F2;border:1px solid #FECACA;}
    .status-main {font-size:.92rem;font-weight:820;color:var(--ink);}
    .status-copy {font-size:.82rem;color:#475569;margin-top:.25rem;}
    .status-badge {
        white-space:nowrap;border-radius:999px;padding:.5rem .75rem;
        font-size:.72rem;font-weight:850;
    }
    .badge-ok {background:#DCFCE7;color:#166534;}
    .badge-warning {background:#FEF3C7;color:#92400E;}
    .badge-danger {background:#FEE2E2;color:#991B1B;}
    .section-title {
        color:var(--ink);font-size:1rem;font-weight:820;margin:.15rem 0 .75rem;
    }
    .action-row {
        display:flex;align-items:flex-start;gap:.75rem;padding:.75rem 0;
        border-bottom:1px solid #edf0ee;
    }
    .action-row:last-child {border-bottom:0;}
    .action-number {
        width:28px;height:28px;border-radius:8px;background:#F1F5F9;
        display:grid;place-items:center;font-size:.72rem;font-weight:850;
        color:#475569;flex:none;
    }
    .action-number.priority {background:#DBEAFE;color:#1D4ED8;}
    .action-title {font-size:.84rem;font-weight:800;color:var(--ink);}
    .action-copy {font-size:.8rem;color:#58677D;margin-top:.2rem;}
    .risk-label {font-size:.78rem;font-weight:800;color:#58677D;}
    .risk-value {font-size:1.1rem;font-weight:850;color:var(--ink);margin:.12rem 0;}
    .footer-note {color:#64748B;font-size:.75rem;text-align:center;margin-top:1.2rem;}
    @media (max-width: 900px) {
        .block-container {padding: .75rem .75rem 1.5rem;}
        .kpi-grid {grid-template-columns:repeat(2,1fr);}
        .page-title {font-size:1.65rem;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=30)
def api_get(path: str) -> dict:
    with urlopen(f"{API_URL}{path}", timeout=5) as response:
        return json.loads(response.read().decode("utf-8"))


@st.cache_data
def load_series_catalog() -> list[str]:
    series = pd.read_csv(SERIES_PATH, usecols=["unique_id"])["unique_id"]
    return sorted(series.astype(str).unique().tolist())


@st.cache_data
def load_metrics() -> pd.DataFrame:
    return pd.read_csv(METRICS_PATH)


def parse_series_id(series_id: str) -> tuple[str, str, str]:
    parts = series_id.split("_")
    category_names = {
        "HOBBIES": "Loisirs",
        "FOODS": "Alimentation",
        "HOUSEHOLD": "Maison",
    }
    category = category_names.get(parts[0], parts[0].capitalize()) if parts else "Article"
    state = parts[-2] if len(parts) >= 2 else "N/A"
    store = f"{state}_{parts[-1]}" if len(parts) >= 2 else "N/A"
    return category, state, store


def get_forecast(
    series: str, horizon: int
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict], list[str]]:
    payload = api_post(
        "/predict",
        {"unique_id": series, "horizon": horizon},
    )
    forecast = pd.DataFrame(payload["forecast"])
    history = pd.DataFrame(payload["history"])
    forecast["ds"] = pd.to_datetime(forecast["ds"])
    history["ds"] = pd.to_datetime(history["ds"])
    forecast["y_hat"] = pd.to_numeric(forecast["y_hat"], errors="raise").clip(lower=0)
    return forecast, history, payload["explanations"], payload["assumptions"]


@st.cache_data(ttl=300)
def api_post(path: str, payload: dict) -> dict:
    request = Request(
        f"{API_URL}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


series_options = load_series_catalog()
if not series_options:
    st.error("Aucune prevision disponible.")
    st.stop()

categories = sorted({parse_series_id(v)[0] for v in series_options})

with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="brand-mark">S</div>'
        '<div class="brand-name">SuperStock</div></div>',
        unsafe_allow_html=True,
    )
    page = st.radio(
        "Navigation",
        ["Vue d'ensemble", "Jours à forte demande", "Historique", "Rapports"],
        label_visibility="collapsed",
    )
    st.markdown("### Filtres")
    category = st.selectbox("Rayon", categories)
    category_series = [v for v in series_options if parse_series_id(v)[0] == category]
    states = sorted({parse_series_id(v)[1] for v in category_series})
    state = st.selectbox("Region", states)
    state_series = [v for v in category_series if parse_series_id(v)[1] == state]
    stores = sorted({parse_series_id(v)[2] for v in state_series})
    store = st.selectbox("Magasin", stores)
    store_series = [v for v in state_series if parse_series_id(v)[2] == store]
    series = st.selectbox("Produit", store_series)

    st.markdown("### Prévisions")
    horizon = st.radio(
        "Période",
        [7, 28],
        horizontal=True,
        format_func=lambda days: f"{days} jours",
    )

try:
    forecast_df, history_df, explanations, assumptions = get_forecast(series, horizon)
except HTTPError as exc:
    try:
        detail = json.loads(exc.read().decode("utf-8")).get("detail", str(exc))
    except (json.JSONDecodeError, UnicodeDecodeError):
        detail = str(exc)
    if exc.code == 404 and detail == "Not Found":
        detail = (
            "L'API en cours est une ancienne version. Arrêtez-la avec Ctrl+C, "
            "puis relancez `python -m uvicorn api.main:app --host 127.0.0.1 --port 8001`."
        )
    st.error(f"La prévision n'a pas pu être calculée : {detail}")
    st.stop()
except (URLError, TimeoutError) as exc:
    st.error(
        "Le service de prévision est indisponible. Démarrez l'API avec "
        "`python -m uvicorn api.main:app --host 127.0.0.1 --port 8001`."
    )
    st.stop()

total_demand = float(forecast_df["y_hat"].sum())
average_demand = float(forecast_df["y_hat"].mean())
peak_row = forecast_df.loc[forecast_df["y_hat"].idxmax()]
peak_demand = float(peak_row["y_hat"])
peak_date = peak_row["ds"].strftime("%d/%m/%Y")

category_name, _, store_name = parse_series_id(series)

st.markdown(
    f"""
    <div class="topbar">
      <div>
        <div class="eyebrow">Prévision des ventes / {category_name}</div>
        <h1 class="page-title">{series}</h1>
        <div class="eyebrow">{store_name} · prochaines {horizon} journées</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if page == "Vue d'ensemble":
    kpi_html = f"""
    <div class="kpi-grid">
      <div class="kpi"><div class="kpi-label">Ventes estimées au total</div>
        <div class="kpi-value">{total_demand:.0f}</div>
        <div class="kpi-sub">unités sur {horizon} jours</div></div>
      <div class="kpi"><div class="kpi-label">En moyenne par jour</div>
        <div class="kpi-value">{average_demand:.1f}</div>
        <div class="kpi-sub">unités estimées chaque jour</div></div>
      <div class="kpi"><div class="kpi-label">Journée la plus chargée</div>
        <div class="kpi-value">{peak_demand:.0f} unités</div>
        <div class="kpi-sub">le {peak_date}</div></div>
    </div>
    """
    st.markdown(kpi_html, unsafe_allow_html=True)
    st.caption(
        "Ce sont des estimations pour vous aider à anticiper les ventes, "
        "pas des quantités garanties."
    )

    left, right = st.columns([2.15, 1], gap="large")
    with left:
        with st.container(border=True):
            st.markdown('<div class="card-title">Ventes passées et estimation</div>', unsafe_allow_html=True)
            chart_history = history_df.tail(28).rename(columns={"y": "demand"}).copy()
            chart_history["type"] = "Ventes observées"
            chart_forecast = forecast_df.rename(columns={"y_hat": "demand"}).copy()
            chart_forecast["type"] = "Ventes estimées"
            chart_data = pd.concat([chart_history, chart_forecast], ignore_index=True)
            chart = (
                alt.Chart(chart_data)
                .mark_line(
                    strokeWidth=3,
                    interpolate="monotone",
                    point=alt.OverlayMarkDef(filled=True, fill="#FFFFFF", size=65),
                )
                .encode(
                    x=alt.X(
                        "ds:T",
                        title=None,
                        axis=alt.Axis(
                            format="%d %b",
                            labelColor="#475569",
                            labelOverlap=True,
                            tickCount=7,
                            domainColor="#CBD5E1",
                            tickColor="#CBD5E1",
                        ),
                    ),
                    y=alt.Y(
                        "demand:Q",
                        title="Unites",
                        axis=alt.Axis(
                            labelColor="#475569",
                            gridColor="#E9EEF5",
                            domain=False,
                        ),
                    ),
                    color=alt.Color(
                        "type:N",
                        title=None,
                        scale=alt.Scale(
                            domain=["Ventes observées", "Ventes estimées"],
                            range=["#94A3B8", "#2563EB"],
                        ),
                    ),
                    tooltip=[
                        alt.Tooltip("ds:T", title="Date", format="%d/%m/%Y"),
                        alt.Tooltip("demand:Q", title="Ventes (unités)", format=".1f"),
                        alt.Tooltip("type:N", title=""),
                    ],
                )
                .properties(height=300)
                .configure(
                    background="#FFFFFF",
                    font="Arial",
                )
                .configure_view(stroke=None)
                .configure_axis(titleColor="#334155", titleFontSize=12, labelFontSize=12)
            )
            st.altair_chart(chart, use_container_width=True)
            st.caption("À gauche : ventes déjà réalisées. À droite : ventes estimées.")

    with right:
        with st.container(border=True):
            st.markdown('<div class="card-title">À retenir</div>', unsafe_allow_html=True)
            st.markdown(f"Le jour le plus chargé est le **{peak_date}**.")
            st.markdown(f"Environ **{peak_demand:.0f} unités** sont attendues ce jour-là.")
            st.info("Consultez « Jours à forte demande » pour voir les autres dates à surveiller.")

    with st.expander("Pourquoi cette estimation ?"):
        explanation_day = st.selectbox(
            "Jour a expliquer",
            range(len(explanations)),
            format_func=lambda index: forecast_df.iloc[index]["ds"].strftime("%d/%m/%Y"),
        )
        selected_explanation = explanations[explanation_day]
        st.caption(
            "Ces éléments ont influencé l'estimation. Ils indiquent des liens dans "
            "les ventes passées, pas des causes certaines."
        )
        factor_labels = {
            "lag_7": "Ventes de la semaine dernière",
            "lag_28": "Ventes des semaines précédentes",
            "lag_364": "Ventes à la même période l'an passé",
            "roll_std_28": "Variations récentes des ventes",
            "dow": "Jour de la semaine",
            "roll_mean_7": "Tendance des ventes récente",
            "roll_mean_28": "Tendance des ventes sur un mois",
            "sell_price": "Prix",
            "price_ratio": "Prix par rapport à la moyenne",
            "price_change_7d": "Évolution récente du prix",
            "is_weekend": "Jour de week-end",
            "has_event": "Événement au calendrier",
            "snap": "Jour avec aide alimentaire déclarée",
        }
        factors = pd.DataFrame(selected_explanation["top_factors"])
        factors["Élément pris en compte"] = factors["feature"].map(factor_labels).fillna(
            "Tendance observée dans les ventes"
        )
        factors["Influence estimée"] = factors["direction"].map(
            {
                "increases": "Va vers plus de ventes",
                "decreases": "Va vers moins de ventes",
                "unchanged": "Influence faible",
            }
        )
        st.dataframe(
            factors[["Élément pris en compte", "Influence estimée"]],
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "Hypothèses simples : " + "; ".join(assumptions) + ". "
            "Les ventes réelles peuvent différer si les prix, promotions ou événements changent."
        )

elif page == "Jours à forte demande":
    top_days = forecast_df.nlargest(5, "y_hat").sort_values("ds").copy()
    top_days["Date"] = top_days["ds"].dt.strftime("%d/%m/%Y")
    top_days["Ventes estimées (unités)"] = top_days["y_hat"].round(0).astype(int)
    with st.container(border=True):
        st.markdown(
            '<div class="card-title">Dates où les ventes pourraient être les plus fortes</div>',
            unsafe_allow_html=True,
        )
        st.caption("Voici les cinq journées avec le plus grand nombre de ventes estimées.")
        st.dataframe(
            top_days[["Date", "Ventes estimées (unités)"]],
            use_container_width=True,
            hide_index=True,
        )

elif page == "Historique":
    history = history_df.tail(56)
    with st.container(border=True):
        st.markdown('<div class="card-title">Ventes récentes</div>', unsafe_allow_html=True)
        if history.empty:
            st.info("Historique indisponible pour ce produit.")
        else:
            base = (
                alt.Chart(history)
                .mark_bar(color="#60A5FA", cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                .encode(
                    x=alt.X(
                        "ds:T",
                        title=None,
                        axis=alt.Axis(format="%d/%m", labelColor="#475569", labelOverlap=True, tickCount=10),
                    ),
                    y=alt.Y(
                        "y:Q",
                        title="Ventes",
                        axis=alt.Axis(labelColor="#475569", gridColor="#E9EEF5", domain=False),
                    ),
                    tooltip=[
                        alt.Tooltip("ds:T", title="Date", format="%d/%m/%Y"),
                        alt.Tooltip("y:Q", title="Ventes"),
                    ],
                )
                .properties(height=330)
                .configure(background="#FFFFFF", font="Arial")
                .configure_view(stroke=None)
                .configure_axis(titleColor="#334155", titleFontSize=12, labelFontSize=12)
            )
            st.altair_chart(base, use_container_width=True)

else:
    export = forecast_df[["ds", "y_hat"]].copy()
    export["Date"] = export["ds"].dt.strftime("%d/%m/%Y")
    export["Ventes estimées (unités)"] = export["y_hat"].round(0).astype(int)
    export.insert(0, "Code article", series.rsplit("_", 2)[0])
    export.insert(1, "Magasin", store_name)
    export = export[["Code article", "Magasin", "Date", "Ventes estimées (unités)"]]
    with st.container(border=True):
        st.markdown('<div class="card-title">Prévisions de ventes par jour</div>', unsafe_allow_html=True)
        st.caption(
            f"Quantités estimées pour les {horizon} prochains jours. "
            "Les résultats peuvent varier selon les conditions réelles."
        )
        st.dataframe(export, use_container_width=True, hide_index=True)
        csv = export.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Télécharger le tableau",
            csv,
            f"previsions_{series}_{horizon}j.csv",
            "text/csv",
            type="primary",
            use_container_width=True,
        )

    try:
        metrics_payload = api_get("/metrics?model=lightgbm")
        avg = metrics_payload["average"]
    except (HTTPError, URLError, TimeoutError):
        summary = load_metrics()
        avg = summary[summary["model"] == "lightgbm"]["mae"].mean()
    else:
        avg = avg["mae"]

    with st.container(border=True):
        st.markdown('<div class="card-title">Fiabilité observée sur les ventes passées</div>', unsafe_allow_html=True)
        st.metric("Écart moyen avec les ventes réelles", f"{avg:.1f} unité(s) par jour")
        st.caption(
            "Lors des évaluations sur des ventes passées, la prévision s'écartait "
            "en moyenne de cette quantité par jour. Cela donne un repère, pas une "
            "garantie pour les ventes à venir."
        )

st.markdown(
    '<div class="footer-note">SuperStock · Estimation des ventes pour mieux préparer les journées à venir</div>',
    unsafe_allow_html=True,
)

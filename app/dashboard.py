import html
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import httpx
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.model_selection import train_test_split

from src.config import settings
from src.train import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RAW_DATA_PATH, load_or_download_data

st.set_page_config(
    page_title="ChurnAction · Inteligência de Retenção",
    page_icon="▪",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# ESTILIZAÇÃO CUSTOMIZADA (DESIGN SYSTEM)
# ==============================================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #0F172A;
    }

    /* Limpeza do chrome padrão do Streamlit */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {
        background: rgba(248, 250, 252, 0.85);
        backdrop-filter: blur(8px);
    }

    .block-container {
        padding-top: 2.2rem;
        padding-bottom: 3rem;
        max-width: 1320px;
    }

    /* Sidebar refinada */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 2rem;
    }

    /* Cabeçalho da Aplicação */
    .app-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        padding-bottom: 1.25rem;
        margin-bottom: 1.5rem;
        border-bottom: 1px solid #E2E8F0;
    }
    .app-brand {
        display: flex;
        align-items: center;
        gap: 0.65rem;
    }
    .brand-mark {
        width: 12px;
        height: 12px;
        border-radius: 3px;
        background: #0F172A;
        display: inline-block;
    }
    .app-title {
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: -0.03em;
        color: #0F172A;
        margin: 0;
        line-height: 1.2;
    }
    .app-subtitle {
        font-size: 0.9rem;
        color: #64748B;
        margin: 0.25rem 0 0 0;
    }

    /* Badges de status */
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.35rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.01em;
    }
    .pill-online {
        background: #ECFDF5;
        color: #065F46;
        border: 1px solid #A7F3D0;
    }
    .pill-offline {
        background: #FEF2F2;
        color: #991B1B;
        border: 1px solid #FECACA;
    }
    .dot-online {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #10B981;
    }
    .dot-offline {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #EF4444;
    }

    /* Abas estilo editorial */
    .stTabs [data-baseweb="tab-list"] {
        gap: 1.75rem;
        border-bottom: 1px solid #E2E8F0;
        margin-bottom: 1.5rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 42px;
        padding: 0 0.25rem;
        background: transparent;
        font-weight: 500;
        font-size: 0.9rem;
        color: #64748B;
    }
    .stTabs [aria-selected="true"] {
        color: #0F172A !important;
        font-weight: 600 !important;
        border-bottom: 2px solid #0F172A !important;
    }

    /* Cartão de Formulário */
    [data-testid="stForm"] {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
    }

    .section-kicker {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #64748B;
        margin: 0.75rem 0 0.5rem 0;
    }

    /* Botão Principal */
    .stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] > button {
        background-color: #0F172A;
        color: #FFFFFF;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.2rem;
        font-weight: 600;
        font-size: 0.88rem;
        letter-spacing: -0.01em;
        transition: all 0.15s ease;
    }
    .stButton > button[kind="primary"]:hover, [data-testid="stFormSubmitButton"] > button:hover {
        background-color: #1E293B;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.12);
    }

    /* Cards de KPI */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 1rem;
        margin-bottom: 1.5rem;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1.1rem 1.25rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.02);
    }
    .kpi-label {
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 0.4rem;
    }
    .kpi-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.45rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.02em;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #64748B;
        margin-top: 0.25rem;
    }

    /* Card de Diagnóstico */
    .diag-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
        margin-bottom: 1rem;
    }
    .diag-top {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        margin-bottom: 1rem;
    }
    .diag-score {
        font-family: 'JetBrains Mono', monospace;
        font-size: 2.35rem;
        font-weight: 700;
        line-height: 1;
        letter-spacing: -0.03em;
    }
    .badge-critical {
        background: #FEF2F2;
        color: #B91C1C;
        border: 1px solid #FECACA;
        padding: 0.3rem 0.7rem;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.04em;
    }
    .badge-cooldown {
        background: #FFFBEB;
        color: #B45309;
        border: 1px solid #FDE68A;
        padding: 0.3rem 0.7rem;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.04em;
    }
    .badge-safe {
        background: #F1F5F9;
        color: #334155;
        border: 1px solid #CBD5E1;
        padding: 0.3rem 0.7rem;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.04em;
    }

    /* Barra de Progresso com Marcador de Corte */
    .risk-bar-wrap {
        position: relative;
        height: 10px;
        background: #E2E8F0;
        border-radius: 999px;
        margin: 1.1rem 0 0.45rem 0;
    }
    .risk-bar-fill {
        height: 100%;
        border-radius: 999px;
        transition: width 0.4s ease;
    }
    .risk-threshold-pin {
        position: absolute;
        top: -4px;
        bottom: -4px;
        width: 2px;
        background: #0F172A;
    }
    .risk-bar-legend {
        display: flex;
        justify-content: space-between;
        font-size: 0.75rem;
        color: #64748B;
        margin-bottom: 1.25rem;
    }

    /* Preview da Mensagem Enviada */
    .msg-preview {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 3px solid #0F172A;
        border-radius: 8px;
        padding: 0.95rem 1.1rem;
        margin-top: 0.75rem;
    }
    .msg-preview-header {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #475569;
        margin-bottom: 0.35rem;
    }
    .msg-preview-body {
        font-size: 0.88rem;
        line-height: 1.55;
        color: #1E293B;
    }

    .empty-state {
        background: #FFFFFF;
        border: 1px dashed #CBD5E1;
        border-radius: 12px;
        padding: 3.5rem 2rem;
        text-align: center;
        color: #64748B;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# DADOS DE APOIO E TRADUÇÕES DE EXIBIÇÃO
# ==============================================================================
PRESET_PROFILES = {
    "Risco Crítico — Contrato Mensal (Dispara Alerta)": {
        "customer_id": "CUST-9042",
        "customer_name": "Carlos Silva",
        "tenure": 1,
        "MonthlyCharges": 104.80,
        "Contract": "Month-to-month",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "TechSupport": "No",
        "PaymentMethod": "Electronic check",
        "PaperlessBilling": "Yes",
        "Partner": "No",
        "Dependents": "No",
    },
    "Risco Moderado — Monitoramento Preventivo": {
        "customer_id": "CUST-4410",
        "customer_name": "Mariana Costa",
        "tenure": 14,
        "MonthlyCharges": 74.50,
        "Contract": "Month-to-month",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "Yes",
        "TechSupport": "No",
        "PaymentMethod": "Bank transfer (automatic)",
        "PaperlessBilling": "Yes",
        "Partner": "Yes",
        "Dependents": "No",
    },
    "Base Estável — Contrato Bienal": {
        "customer_id": "CUST-1025",
        "customer_name": "Roberto Almeida",
        "tenure": 58,
        "MonthlyCharges": 55.20,
        "Contract": "Two year",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "TechSupport": "Yes",
        "PaymentMethod": "Credit card (automatic)",
        "PaperlessBilling": "No",
        "Partner": "Yes",
        "Dependents": "Yes",
    },
}

CONTRACT_LABELS = {
    "Month-to-month": "Mensal (sem fidelidade)",
    "One year": "Anual (12 meses)",
    "Two year": "Bienal (24 meses)",
}
INTERNET_LABELS = {
    "Fiber optic": "Fibra Óptica",
    "DSL": "DSL",
    "No": "Sem internet",
}
SERVICE_LABELS = {
    "No": "Não contratado",
    "Yes": "Ativo",
    "No internet service": "Sem serviço de internet",
}
PAYMENT_LABELS = {
    "Electronic check": "Boleto / Cheque Eletrônico",
    "Mailed check": "Fatura Impressa",
    "Bank transfer (automatic)": "Débito Automático",
    "Credit card (automatic)": "Cartão de Crédito Recorrente",
}
YES_NO_LABELS = {"Yes": "Sim", "No": "Não"}

FEATURE_PT_NAMES = {
    "Contract": "Tipo de Contrato",
    "MonthlyCharges": "Valor da Mensalidade",
    "tenure": "Tempo de Casa (Meses)",
    "TotalCharges": "Faturamento Acumulado",
    "TechSupport": "Suporte Técnico",
    "OnlineSecurity": "Segurança Digital",
    "InternetService": "Tecnologia de Internet",
    "PaymentMethod": "Meio de Pagamento",
    "PaperlessBilling": "Fatura Digital",
    "Partner": "Estado Civil / Cônjuge",
    "Dependents": "Dependentes",
}


@st.cache_data(show_spinner=False)
def load_test_evaluation_data() -> tuple[np.ndarray, np.ndarray] | None:
    model_path = Path(settings.model_path)
    if not model_path.exists() or not RAW_DATA_PATH.exists():
        return None

    df = load_or_download_data()
    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[features].copy()
    y = df["Churn"].values

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    bundle = joblib.load(model_path)
    X_test_proc = bundle["preprocessor"].transform(X_test)
    cal_probs = bundle["calibrated_model"].predict_proba(X_test_proc)[:, 1]
    return y_test, cal_probs


def check_api_health(api_url: str) -> dict | None:
    try:
        with httpx.Client(timeout=2.5) as client:
            resp = client.get(f"{api_url}/health")
            if resp.status_code == 200:
                return resp.json()
    except httpx.HTTPError:
        return None
    return None


# ==============================================================================
# BARRA LATERAL (CONFIGURAÇÃO E CENÁRIOS)
# ==============================================================================
with st.sidebar:
    st.markdown("### Ambiente & Conexão")
    api_url = st.text_input("Endpoint da API", value="http://127.0.0.1:8000").rstrip("/")
    health = check_api_health(api_url)

    if health:
        st.caption(
            f"Corte de disparo: **{health['churn_threshold'] * 100:.0f}%** · "
            f"Cooldown: **{health['cooldown_days']} dias**\n\n"
            f"Canal Telegram: **{'Conectado' if health['telegram_enabled'] else 'Modo Simulado'}**"
        )
    else:
        st.caption("Servidor FastAPI inacessível na porta 8000.")

    st.divider()
    st.markdown("### Cenários de Demonstração")
    st.caption("Selecione um perfil pré-configurado para preencher o formulário automaticamente.")
    selected_preset = st.selectbox(
        "Perfil de cliente",
        options=list(PRESET_PROFILES.keys()),
        label_visibility="collapsed",
    )
    preset = PRESET_PROFILES[selected_preset]


# ==============================================================================
# CABEÇALHO PRINCIPAL
# ==============================================================================
status_html = (
    '<span class="status-pill pill-online"><span class="dot-online"></span>API Operacional</span>'
    if health
    else '<span class="status-pill pill-offline"><span class="dot-offline"></span>API Offline</span>'
)

st.markdown(
    f"""
    <div class="app-header">
        <div>
            <div class="app-brand">
                <span class="brand-mark"></span>
                <h1 class="app-title">ChurnAction</h1>
            </div>
            <p class="app-subtitle">
                Inferência calibrada de evasão, diagnóstico SHAP e disparo automatizado de retenção
            </p>
        </div>
        <div>{status_html}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_sim, tab_hist, tab_roi = st.tabs(
    [
        "Simulador & Disparo",
        "Auditoria de Envios",
        "Análise Financeira (ROI)",
    ]
)

# ==============================================================================
# ABA 1: SIMULADOR & DISPARO EM TEMPO REAL
# ==============================================================================
with tab_sim:
    col_form, col_result = st.columns([1.15, 1], gap="large")

    with col_form:
        with st.form("prediction_form"):
            st.markdown('<div class="section-kicker" style="margin-top:0;">1. Identificação do Cliente</div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            customer_id = c1.text_input("Código do Cliente", value=preset["customer_id"])
            customer_name = c2.text_input("Nome Completo", value=preset["customer_name"])

            st.markdown('<div class="section-kicker">2. Contrato & Faturamento</div>', unsafe_allow_html=True)
            c3, c4, c5 = st.columns(3)
            tenure = c3.number_input("Meses Ativos", min_value=0, max_value=120, value=preset["tenure"])
            monthly_charges = c4.number_input(
                "Mensalidade (R$)", min_value=10.0, max_value=500.0, value=float(preset["MonthlyCharges"]), step=5.0
            )
            total_charges = c5.number_input(
                "Receita Acumulada (R$)",
                min_value=0.0,
                max_value=50000.0,
                value=float(round(tenure * monthly_charges, 2)),
                step=10.0,
            )

            c6, c7 = st.columns(2)
            contract_opts = list(CONTRACT_LABELS.keys())
            contract = c6.selectbox(
                "Modalidade de Contrato",
                contract_opts,
                index=contract_opts.index(preset["Contract"]),
                format_func=lambda k: CONTRACT_LABELS[k],
            )
            pay_opts = list(PAYMENT_LABELS.keys())
            payment_method = c7.selectbox(
                "Forma de Pagamento",
                pay_opts,
                index=pay_opts.index(preset["PaymentMethod"]),
                format_func=lambda k: PAYMENT_LABELS[k],
            )

            st.markdown('<div class="section-kicker">3. Serviços & Perfil</div>', unsafe_allow_html=True)
            c8, c9, c10 = st.columns(3)
            internet_opts = list(INTERNET_LABELS.keys())
            internet_service = c8.selectbox(
                "Conexão",
                internet_opts,
                index=internet_opts.index(preset["InternetService"]),
                format_func=lambda k: INTERNET_LABELS[k],
            )
            sec_opts = list(SERVICE_LABELS.keys())
            online_security = c9.selectbox(
                "Segurança Digital",
                sec_opts,
                index=sec_opts.index(preset["OnlineSecurity"]),
                format_func=lambda k: SERVICE_LABELS[k],
            )
            tech_support = c10.selectbox(
                "Suporte Dedicado",
                sec_opts,
                index=sec_opts.index(preset["TechSupport"]),
                format_func=lambda k: SERVICE_LABELS[k],
            )

            c11, c12, c13 = st.columns(3)
            yn_opts = list(YES_NO_LABELS.keys())
            paperless = c11.selectbox(
                "Fatura Digital",
                yn_opts,
                index=yn_opts.index(preset["PaperlessBilling"]),
                format_func=lambda k: YES_NO_LABELS[k],
            )
            partner = c12.selectbox(
                "Cônjuge",
                yn_opts,
                index=yn_opts.index(preset["Partner"]),
                format_func=lambda k: YES_NO_LABELS[k],
            )
            dependents = c13.selectbox(
                "Dependentes",
                yn_opts,
                index=yn_opts.index(preset["Dependents"]),
                format_func=lambda k: YES_NO_LABELS[k],
            )

            st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)
            submitted = st.form_submit_button("Executar Análise de Risco", use_container_width=True, type="primary")

    with col_result:
        if submitted:
            payload = {
                "customer_id": customer_id,
                "customer_name": customer_name,
                "tenure": int(tenure),
                "MonthlyCharges": float(monthly_charges),
                "TotalCharges": float(total_charges),
                "Contract": contract,
                "InternetService": internet_service,
                "OnlineSecurity": online_security,
                "TechSupport": tech_support,
                "PaymentMethod": payment_method,
                "PaperlessBilling": paperless,
                "Partner": partner,
                "Dependents": dependents,
            }
            try:
                with httpx.Client(timeout=10.0) as client:
                    response = client.post(f"{api_url}/predict", json=payload)
                    response.raise_for_status()
                    st.session_state["last_prediction"] = response.json()
            except httpx.HTTPError as exc:
                st.error(f"Falha na comunicação com a API: {exc}")

        res = st.session_state.get("last_prediction")
        if res:
            prob_pct = res["churn_probability"] * 100
            thresh_pct = res["threshold"] * 100
            status = res["action_status"]

            if status == "DISPATCH_SCHEDULED":
                badge_html = '<span class="badge-critical">AÇÃO DISPARADA · TELEGRAM</span>'
                bar_color = "#DC2626"
                score_color = "#B91C1C"
            elif status == "SKIPPED_COOLDOWN":
                badge_html = '<span class="badge-cooldown">BLOQUEADO · COOLDOWN ATIVO</span>'
                bar_color = "#D97706"
                score_color = "#B45309"
            else:
                badge_html = '<span class="badge-safe">ABAIXO DO CORTE · SEM ENVIO</span>'
                bar_color = "#0F172A"
                score_color = "#0F172A"

            safe_label = html.escape(res["top_risk_label"])
            safe_msg = html.escape(res["retention_message"])
            safe_client = html.escape(f"{res['customer_name']} ({res['customer_id']})")

            st.markdown(
                f"""
                <div class="diag-card">
                    <div class="diag-top">
                        <div>
                            <div class="kpi-label">Probabilidade Calibrada de Churn</div>
                            <div class="diag-score" style="color: {score_color};">{prob_pct:.1f}%</div>
                        </div>
                        <div>{badge_html}</div>
                    </div>
                    <div class="risk-bar-wrap">
                        <div class="risk-bar-fill" style="width: {min(prob_pct, 100):.1f}%; background: {bar_color};"></div>
                        <div class="risk-threshold-pin" style="left: {thresh_pct:.0f}%;" title="Corte: {thresh_pct:.0f}%"></div>
                    </div>
                    <div class="risk-bar-legend">
                        <span>0%</span>
                        <span>Corte de acionamento: <strong>{thresh_pct:.0f}%</strong></span>
                        <span>100%</span>
                    </div>
                    <div style="font-size: 0.85rem; color: #334155;">
                        <strong>Cliente:</strong> {safe_client}<br/>
                        <strong>Fator Dominante (SHAP):</strong> {safe_label}
                    </div>
                    <div class="msg-preview">
                        <div class="msg-preview-header">Conteúdo da Oferta Personalizada</div>
                        <div class="msg-preview-body">{safe_msg}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            factors_df = pd.DataFrame(res["top_3_factors"])
            if not factors_df.empty:
                factors_df["label_pt"] = factors_df["feature"].map(lambda f: FEATURE_PT_NAMES.get(f, f))
                factors_df = factors_df.sort_values("shap_impact", ascending=True)

                fig_shap = go.Figure(
                    go.Bar(
                        x=factors_df["shap_impact"],
                        y=factors_df["label_pt"],
                        orientation="h",
                        marker_color=["#94A3B8", "#475569", "#0F172A"][-len(factors_df):],
                        text=factors_df["shap_impact"].map(lambda v: f"{v:+.2f}"),
                        textposition="outside",
                    )
                )
                fig_shap.update_layout(
                    title=dict(text="Contribuição SHAP por Atributo (Log-Odds)", font=dict(size=13, color="#334155")),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(family="Inter, sans-serif", size=12, color="#475569"),
                    xaxis=dict(showgrid=True, gridcolor="#E2E8F0", zeroline=True, zerolinecolor="#CBD5E1"),
                    yaxis=dict(showgrid=False),
                    height=220,
                    margin=dict(l=10, r=40, t=38, b=10),
                )
                st.plotly_chart(fig_shap, use_container_width=True, config={"displayModeBar": False})

            if res["in_cooldown"] or status == "DISPATCH_SCHEDULED":
                if st.button(f"Liberar cooldown de {res['customer_id']} para novo teste", use_container_width=True):
                    try:
                        with httpx.Client(timeout=5.0) as client:
                            client.delete(f"{api_url}/cooldown/{res['customer_id']}")
                        st.toast(f"Cooldown removido para {res['customer_id']}.")
                    except httpx.HTTPError as exc:
                        st.error(f"Erro ao resetar cooldown: {exc}")
        else:
            st.markdown(
                """
                <div class="empty-state">
                    <div style="font-weight: 600; color: #334155; font-size: 0.95rem; margin-bottom: 0.35rem;">
                        Aguardando parâmetros do cliente
                    </div>
                    <div style="font-size: 0.84rem;">
                        Ajuste os dados ao lado ou escolha um cenário na barra lateral e clique em
                        <strong>Executar Análise de Risco</strong>.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ==============================================================================
# ABA 2: AUDITORIA DE ENVIOS (SQLITE)
# ==============================================================================
with tab_hist:
    col_h1, col_h2 = st.columns([5, 1])
    col_h1.markdown("#### Registro de Avaliações e Disparos Automatizados")
    if col_h2.button("Atualizar", use_container_width=True):
        st.rerun()

    try:
        with httpx.Client(timeout=5.0) as client:
            hist_resp = client.get(f"{api_url}/history", params={"limit": 100})
            hist_resp.raise_for_status()
            logs = hist_resp.json()
    except httpx.HTTPError:
        logs = []
        st.warning("Não foi possível consultar o histórico. Verifique se a API está em execução.")

    if logs:
        df_logs = pd.DataFrame(logs)
        total_eval = len(df_logs)
        critical_count = int((df_logs["churn_probability"] >= settings.churn_threshold).sum())
        sent_count = int(df_logs["message_sent"].sum())
        blocked_count = max(0, critical_count - sent_count)

        st.markdown(
            f"""
            <div class="kpi-grid">
                <div class="kpi-card">
                    <div class="kpi-label">Clientes Avaliados</div>
                    <div class="kpi-value">{total_eval}</div>
                    <div class="kpi-sub">Total de requisições</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Risco Crítico (≥ 75%)</div>
                    <div class="kpi-value">{critical_count}</div>
                    <div class="kpi-sub">Elegíveis para retenção</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Mensagens Enviadas</div>
                    <div class="kpi-value" style="color: #059669;">{sent_count}</div>
                    <div class="kpi-sub">Entregues via Telegram</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Retidos por Cooldown</div>
                    <div class="kpi-value" style="color: #B45309;">{blocked_count}</div>
                    <div class="kpi-sub">Duplicidades evitadas</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        df_display = df_logs.copy()
        df_display["Probabilidade"] = (df_display["churn_probability"] * 100).map("{:.1f}%".format)
        df_display["Status"] = df_display["message_sent"].map({True: "Enviado", False: "Sem envio"})
        df_display["Data (UTC)"] = pd.to_datetime(df_display["created_at"]).dt.strftime("%d/%m/%Y %H:%M")

        st.dataframe(
            df_display[
                ["id", "customer_id", "Probabilidade", "top_risk_factor", "Status", "message_content", "Data (UTC)"]
            ].rename(
                columns={
                    "id": "ID",
                    "customer_id": "Cliente",
                    "top_risk_factor": "Diagnóstico SHAP",
                    "message_content": "Mensagem Gerada",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Nenhum evento registrado até o momento.")


# ==============================================================================
# ABA 3: ANÁLISE FINANCEIRA (ROI POR THRESHOLD)
# ==============================================================================
with tab_roi:
    st.markdown("#### Simulação de Retorno Líquido por Ponto de Corte")
    st.caption(
        "Avalia o trade-off financeiro sobre o conjunto de teste calibrado: cortes muito baixos "
        "desperdiçam orçamento de desconto com falsos positivos; cortes muito altos deixam escapar clientes recuperáveis."
    )

    eval_data = load_test_evaluation_data()

    if eval_data is None:
        st.warning("Execute o treinamento (`python -m src.train`) para habilitar a simulação financeira.")
    else:
        y_test, cal_probs = eval_data

        p1, p2, p3, p4 = st.columns(4)
        ltv_value = p1.number_input("LTV Médio por Cliente (R$)", min_value=100.0, max_value=10000.0, value=1200.0, step=100.0)
        offer_cost = p2.number_input("Custo do Incentivo (R$)", min_value=5.0, max_value=1000.0, value=90.0, step=10.0)
        save_rate = p3.slider("Conversão da Oferta (%)", min_value=5, max_value=80, value=30, step=5) / 100.0
        selected_thresh = p4.slider("Corte de Acionamento (%)", min_value=50, max_value=95, value=75, step=5) / 100.0

        def compute_roi(thresh: float) -> dict:
            flagged = cal_probs >= thresh
            total_contacted = int(flagged.sum())
            true_churners_caught = int(((flagged) & (y_test == 1)).sum())
            retained_customers = true_churners_caught * save_rate
            gross_saved = retained_customers * ltv_value
            total_cost = total_contacted * offer_cost
            net_roi = gross_saved - total_cost

            return {
                "threshold_pct": thresh * 100,
                "contacted": total_contacted,
                "true_positives": true_churners_caught,
                "total_cost": total_cost,
                "net_roi": net_roi,
            }

        cur = compute_roi(selected_thresh)

        st.markdown(
            f"""
            <div class="kpi-grid">
                <div class="kpi-card">
                    <div class="kpi-label">Base Abordada (Teste)</div>
                    <div class="kpi-value">{cur['contacted']}</div>
                    <div class="kpi-sub">Clientes acima de {selected_thresh * 100:.0f}%</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Evasões Interceptadas</div>
                    <div class="kpi-value">{cur['true_positives']}</div>
                    <div class="kpi-sub">Verdadeiros positivos</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Custo das Ofertas</div>
                    <div class="kpi-value">R$ {cur['total_cost']:,.0f}</div>
                    <div class="kpi-sub">Investimento em retenção</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">ROI Líquido Estimado</div>
                    <div class="kpi-value" style="color: #059669;">R$ {cur['net_roi']:,.0f}</div>
                    <div class="kpi-sub">Receita preservada líquida</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        thresholds_grid = np.arange(0.50, 0.96, 0.05)
        roi_curve = pd.DataFrame([compute_roi(t) for t in thresholds_grid])

        fig_roi = go.Figure()
        fig_roi.add_trace(
            go.Scatter(
                x=roi_curve["threshold_pct"],
                y=roi_curve["net_roi"],
                mode="lines+markers",
                name="ROI Líquido",
                line=dict(color="#0F172A", width=2.5),
                marker=dict(size=7, color="#0F172A"),
                fill="tozeroy",
                fillcolor="rgba(15, 23, 42, 0.05)",
            )
        )
        fig_roi.add_vline(
            x=selected_thresh * 100,
            line_dash="dash",
            line_color="#059669",
            annotation_text=f"Corte Ativo ({selected_thresh * 100:.0f}%)",
            annotation_font=dict(color="#059669", size=12),
        )
        fig_roi.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter, sans-serif", size=12, color="#475569"),
            xaxis=dict(
                title="Ponto de Corte de Probabilidade (%)",
                showgrid=True,
                gridcolor="#E2E8F0",
                ticksuffix="%",
            ),
            yaxis=dict(
                title="ROI Líquido Estimado (R$)",
                showgrid=True,
                gridcolor="#E2E8F0",
                tickprefix="R$ ",
            ),
            height=360,
            margin=dict(l=10, r=20, t=20, b=10),
        )
        st.plotly_chart(fig_roi, use_container_width=True, config={"displayModeBar": False})
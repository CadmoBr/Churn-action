
# 📉 ChurnAction — Previsão Calibrada de Churn e Retenção Automatizada

Sistema **end-to-end de Decision Intelligence** que estima a probabilidade calibrada de cancelamento (churn) de clientes, identifica o principal fator de risco individual via **SHAP** e dispara automaticamente uma oferta de retenção personalizada via **Telegram Bot** quando o risco atinge **≥ 75%**.

---

## 🎯 Problema de Negócio e Arquitetura da Solução

Modelos tradicionais de churn param na geração de um score em notebook. Em operação real, abordar clientes com baixo risco gera custo desnecessário de desconto e corrói a margem, enquanto abordagens genéricas têm baixa conversão.

O **ChurnAction** resolve esse gargalo em quatro etapas:

1. **Calibração de Probabilidade:** Ajusta o *LightGBM* com `CalibratedClassifierCV` (*Isotonic Regression*), garantindo que um score de `0.75` corresponda estatisticamente a 75% de chance real de evasão.
2. **Explicabilidade Individual (SHAP):** Agrupa os valores SHAP das variáveis transformadas (*One-Hot Encoding*) de volta para os atributos de negócio e seleciona a oferta ideal (desconto de fidelidade, suporte prioritário ou ajuste de fatura).
3. **Trava Anti-Spam (Idempotência):** Consulta o banco **SQLite** antes de cada envio para impedir múltiplos disparos ao mesmo cliente dentro da janela configurável de *cooldown* (padrão: 30 dias).
4. **Automação Assíncrona:** Executa o disparo via `BackgroundTasks` do **FastAPI** sem bloquear a resposta da API.

### 🏗️ Arquitetura

```mermaid
flowchart LR
    A[Cliente / Simulador Streamlit] -->|POST /predict| B[FastAPI Engine]
    B --> C[LightGBM Calibrado]
    C -->|Probabilidade >= 75%| D{Motor de Decisão}
    D -->|Não| E[Registra Log sem Ação]
    D -->|Sim| F[SHAP TreeExplainer]
    F --> G{Em Cooldown 30d?}
    G -->|Sim| H[Bloqueia Envio Duplicado]
    G -->|Não| I[BackgroundTask: Telegram Bot]
    I --> J[(SQLite Audit Logs)]
```

---

## 📱 Demonstração

Exemplo real de execução onde o modelo identificou **92,8% de probabilidade de evasão**, diagnosticou o contrato mensal sem fidelidade como fator dominante via SHAP e disparou a proposta personalizada no Telegram.

![Demonstração do disparo automatizado via Telegram](assets/demo_telegram.png)

---

## 🛠️ Stack Tecnológica

| Camada | Tecnologias | Responsabilidade |
|---|---|---|
| Modelagem & XAI | Python, Pandas, Scikit-learn, LightGBM, SHAP | Pré-processamento, calibração isotônica e explicabilidade local |
| MLOps | MLflow | Rastreamento de hiperparâmetros, Brier Score, PR-AUC e artefatos |
| API & Automação | FastAPI, Pydantic Settings, Uvicorn, HTTPX | Inferência REST, regras de negócio e disparo assíncrono no Telegram |
| Persistência | SQLAlchemy, SQLite | Auditoria de predições e controle de cooldown por cliente |
| Interface & BI | Streamlit, Plotly | Simulador em tempo real, histórico de disparos e calculadora de ROI |
| Qualidade | Pytest, FastAPI TestClient | Testes automatizados isolados de threshold e idempotência |

---

## 📂 Estrutura do Repositório

```text
churn-action/
├── .vscode/                  # Configurações de debug e execução integrada (F5)
├── app/
│   └── dashboard.py          # Painel Streamlit (Simulador, Histórico e Calculadora de ROI)
├── assets/
│   └── demo_telegram.png     # Evidência visual do disparo automatizado
├── data/
│   ├── raw/                  # Dataset original (Telco Customer Churn - IBM)
│   └── processed/            # Dados tratados
├── models/                   # Artefato serializado (preprocessor + modelo calibrado + árvore base)
├── notebooks/                # Análise exploratória e validação de calibração
├── src/
│   ├── config.py             # Gestão tipada de variáveis de ambiente (.env)
│   ├── database.py           # Modelos SQLAlchemy e regra de cooldown
│   ├── train.py              # Pipeline de treino, calibração e registro no MLflow
│   ├── explainer.py          # Cálculo SHAP e roteamento de mensagens personalizadas
│   ├── notifier.py           # Integração com a API oficial do Telegram Bot
│   └── api.py                # Endpoints FastAPI (/predict, /history, /cooldown, /health)
├── tests/
│   └── test_api.py           # Suíte de testes unitários e de integração
├── .env.example              # Modelo de variáveis de ambiente
└── requirements.txt           # Dependências do projeto
```

---

## 🚀 Como Executar Localmente (Windows / VS Code)

### 1. Clonar o repositório e ativar o ambiente virtual

```powershell
git clone https://github.com/CadmoBr/churn-action.git
cd churn-action

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Configurar variáveis de ambiente

Copie `.env.example` para `.env` e preencha suas credenciais do Telegram (criadas via `@BotFather` e `@userinfobot`).

```env
CHURN_THRESHOLD=0.75
COOLDOWN_DAYS=30
DATABASE_URL=sqlite:///./data/churn_action.db
MLFLOW_TRACKING_URI=sqlite:///./mlflow.db
MODEL_PATH=models/churn_model.joblib

TELEGRAM_BOT_TOKEN=seu_token_aqui
TELEGRAM_CHAT_ID=seu_chat_id_aqui
ENABLE_NOTIFICATIONS=true
```

> **Importante:** Envie `/start` para o seu bot no Telegram antes do primeiro disparo.

### 3. Treinar o modelo e iniciar os serviços

Você pode usar os perfis configurados em `.vscode/launch.json`, pressionando `F5` no VS Code, ou executar via terminal:

```powershell
# 1. Treinar o modelo calibrado e registrar métricas no MLflow
python -m src.train

# 2. Subir a API FastAPI (Terminal 1)
uvicorn src.api:app --reload --host 127.0.0.1 --port 8000

# 3. Subir o Dashboard Streamlit (Terminal 2)
streamlit run app/dashboard.py --server.port 8501
```

---

## 📊 Resultados do Modelo e Impacto Operacional

Avaliação realizada sobre o conjunto de teste estratificado (20% da base tratada de 7.043 clientes, taxa real de churn de **26,54%**):

| Métrica | Valor Obtido | Interpretação de Negócio |
|:---|:---:|:---|
| **ROC-AUC** | `0.8392` | Alta capacidade de separação entre clientes retidos e churners |
| **PR-AUC** | `0.6474` | 2,4x superior à linha de base (0.2654) em cenário desbalanceado |
| **Brier Score (Calibrado)** | `0.1375` | Probabilidades alinhadas à frequência real (redução frente a `0.1385` bruto) |
| **Precision @ 75%** | `85.45%` | A cada 100 alertas disparados, ~85 são cancelamentos reais evitáveis |
| **Recall @ 75%** | `12.57%` | Foco exclusivo na faixa crítica para preservar margem de descontos |
| **Volume Acionado** | `3.90%` | Apenas os clientes de altíssimo risco recebem oferta financeira automática |

### 🌐 Acessar a Aplicação

| Serviço | URL |
|---|---|
| Dashboard Interativo | http://localhost:8501 |
| Documentação Swagger da API | http://127.0.0.1:8000/docs |

---

## 🔌 Endpoints Principais da API

| Método | Endpoint | Descrição |
|---|---|---|
| `POST` | `/predict` | Recebe os dados cadastrais e de consumo do cliente, retorna a probabilidade calibrada, os 3 principais fatores SHAP e agenda o disparo se `churn_probability >= 0.75` e fora de cooldown. |
| `GET` | `/history` | Lista os registros de predição e status de envio armazenados no SQLite. |
| `DELETE` | `/cooldown/{customer_id}` | Reseta a janela de bloqueio anti-spam de um cliente específico para testes. |
| `GET` | `/health` | Verifica status da API, corte ativo e habilitação do Telegram. |

---

## 🧪 Testes Automatizados

A suíte em `tests/test_api.py` utiliza bancos SQLite isolados em memória/temporários para validar:

- Bloqueio de envio quando a probabilidade é **74,9%** (abaixo do corte).
- Disparo assíncrono exato em **75,0%**.
- Trava de cooldown em chamadas duplicadas e liberação após reset.

### Executar os testes

```powershell
pytest -v
```

---

### 📈 Curva de Calibração (Reliability Diagram)

Como a regra de disparo automatizado atua estritamente quando a probabilidade atinge **≥ 75%**, o *LightGBM* foi calibrado com *Isotonic Regression* para alinhar o score previsto à frequência observada de evasão:

![Curva de Calibração do Modelo](assets/calibration_curve.png)

---

## 💡 Objetivo do Projeto

Demonstrar como transformar um modelo de Machine Learning em uma solução de decisão automatizada, combinando **predição, calibração, explicabilidade, regras de negócio, API, persistência, automação e interface interativa** em um fluxo integrado.

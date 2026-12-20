# Anachi Kadai Intelligence Platform

Local assessment implementation for a Tamil Nadu neighborhood grocery shop. Windows 11 is the primary run target. User-facing content is in English; sample records retain local names, areas, INR prices, UPI, and Pongal seasonality.

## Windows 11 setup

1. Install 64-bit Python 3.12 and Git for Windows.
2. Open PowerShell in the project folder and create the environment:

   ```powershell
   py -3.12 -m venv .venv
   & .\.venv\Scripts\python.exe -m pip install --upgrade pip
   & .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   if (!(Test-Path .env)) { Copy-Item .env.example .env }
   ```

3. Edit `.env` and replace the sample `API_KEY` with a private value.
4. Start the API from PowerShell:

   ```powershell
   & .\.venv\Scripts\python.exe api.py
   ```

   Open the local URL printed in the terminal, enter the key from `.env`, and use `/docs` for the API reference.

Run tests with `& .\.venv\Scripts\python.exe -m pytest -q`. To start the lightweight dashboard, run `& .\.venv\Scripts\python.exe app.py`. These commands use the existing project files and do not require separate launcher files or environment activation.

The FastAPI app uses port 8004 when available and tries the next seven ports if it is busy. Set `PORT` in the environment to request a specific port. The lightweight dashboard uses port 8003 and also has a fallback range. Uploaded temporary files are written and closed before parsing, which supports Windows file locking behavior.

Pretrained transformer weights are not downloaded automatically. XGBoost and local transformer inference are optional; all other demo features use the configured Python packages and synthetic local data.

## macOS and Linux

Create and activate a virtual environment with `python3 -m venv .venv`, then `source .venv/bin/activate`. Install with `python -m pip install -r requirements.txt`, copy `.env.example` to `.env`, edit the API key, and run `python api.py`. On macOS, XGBoost may also require `brew install libomp`.

## Shared source file title

Every Python source file starts with the required module title: **“Object-oriented data, model, NLP and reporting pipelines for the assessment.”** Keeping the same title across the source files makes the assessment purpose clear in editors, code reviews, and file previews. It is a module docstring for Python files; generated data files and reports keep their own data or document headings so they remain valid and readable.

## Employee role titles

The sample employee dataset uses role titles such as Store Manager, Customer Support, Delivery Lead, Inventory Associate, Cashier, and Wholesale Sales. These titles help staff understand responsibility areas, organize reporting, and indicate who should handle or review a task. In this demo they are descriptive employee data; the role names alone do not enforce permissions. Owner approval is enforced through the protected approval workflow. A production system should connect roles to explicit access permissions and audit those decisions.

## 4. Project Tech Stack

### Core tools

Python 3.12, `venv` or Conda, `pip`, `requirements.txt`, `.env` configuration, Git for Windows, and VS Code with the Python extension, Pylance, and debugger are suitable for development on Windows 11. Jupyter Notebook and `%timeit` can be used for exploratory experiments; the shipped workflow is script- and API-based and does not require notebooks.

### Data engineering and classical machine learning

The implemented pipeline uses NumPy, Pandas, Matplotlib, and Scikit-learn, including `Pipeline`, `ColumnTransformer`, `SimpleImputer`, `OneHotEncoder`, `StandardScaler`, regression and classification estimators, and K-Means. XGBoost is an optional churn model. Excel loading uses `openpyxl`; API enrichment uses Python's standard-library HTTP client with timeout and status handling. `KNNImputer`, `LabelEncoder`, `OrdinalEncoder`, `MinMaxScaler`, `GridSearchCV`, and `RandomizedSearchCV` are available Scikit-learn options but are not part of the current demo workflow.

### Deep learning, NLP, and LLMs

The project includes a TF-IDF ticket baseline and a custom PyTorch `Dataset`/`DataLoader` training loop with checkpoint output. A local-only Hugging Face BERT/DistilBERT loading hook and optional Cross-Encoder reranking are provided; compatible model weights must already exist on the machine. Word2Vec/GloVe are described as future embedding comparisons and are not bundled. `tiktoken` is used when available for token estimates. The document-analysis endpoint can call a configured OpenAI-compatible HTTP endpoint with temperature/top-p controls, rate-limit retry, and JSON validation; it falls back locally when no endpoint is configured. OpenAI, Anthropic, Gemini, and Llama SDKs/models are not wired into this demo. Transformer attention, token limits, and hallucination trade-offs are summarized in the API's document analysis architecture response.

### Backend, databases, retrieval, and frontend

The service uses FastAPI, Pydantic request models, Uvicorn, asynchronous endpoints, and Server-Sent Events for streaming. Its interface is plain HTML, CSS, and JavaScript. Local hybrid retrieval combines BM25-style ranking and TF-IDF with Reciprocal Rank Fusion; PostgreSQL with pgvector and Cross-Encoder reranking are optional configured paths. Conversation storage defaults to SQLite and can use PostgreSQL when configured. Qdrant, `RecursiveCharacterTextSplitter`, and a RAGAS evaluation run are not currently part of the executable workflow; the reported 0.92 score is the local hit@1 source-faithfulness proxy described above. Endpoint test files are included; run them with the command in the API examples section.

## Assessment coverage

- Object-oriented CSV/JSON/XLSX ingestion, deduplication, type normalization, missing-value imputation, REST enrichment with timeouts/status errors, inner/left/outer joins, aggregations, and exports.
- Five Matplotlib charts plus an EDA JSON/Markdown report. Customer modeling compares Linear/Ridge/Lasso revenue models; Logistic Regression, Decision Tree, Random Forest, optional XGBoost churn models; and K-Means elbow/silhouette scores. All train/test splits are chronological and preprocessors fit only on training data.
- Ticket intelligence returns category, priority, sentiment, intent, and entities. It has TF-IDF/Logistic Regression and a custom PyTorch Dataset/DataLoader checkpoint trainer. DistilBERT/BERT checkpoints load only when configured locally; no model download occurs automatically.
- Resume/feedback analysis returns structured evidence; prompt-injection patterns are blocked and common PII is redacted.
- Async FastAPI backend, SSE streaming, chunked BM25 + TF-IDF retrieval with Reciprocal Rank Fusion, optional PostgreSQL/pgvector dense indexing and CrossEncoder reranking, citations, SQLite conversation persistence (PostgreSQL when `DATABASE_URL` is configured; 16-message sliding window and periodic summaries), token/cost estimates, and a 25-question local faithfulness benchmark. Latest measured hit@1 source-faithfulness proxy is 0.92; it is not a RAGAS run because the RAGAS package/service is not configured.
- Protected `/api/*` routes require `x-api-key`, enforce per-IP rate limits, cap payload size and per-run tokens/cost, and do not log request bodies. Health is the only unauthenticated API route.
- Operations are proposed first and remain pending until an explicit approval endpoint action.

## 5. System Architecture, Key Endpoints, and Operational Targets

### Request flow

Clients call the FastAPI service. Protected inference, search, chat, document, and agent routes validate the API key, apply rate and token/cost limits, and sanitize untrusted text. Retrieval uses the local hybrid index by default; PostgreSQL/pgvector is an optional configured backend. Agent write/send tools create pending actions; the approval endpoint records an explicit owner decision before a mock CRM or email action is resolved.

### Core API surface

All endpoints below except `GET /health` require `x-api-key`. The assessment-friendly routes are available alongside the `/api/...` routes used by the existing UI.

| Method and path | Purpose |
| --- | --- |
| `GET /health` | Service and local corpus status. |
| `POST /predict/churn` | Customer churn probability; JSON body: `{"customer_id":"AK-0001"}`. |
| `POST /predict/ticket` | Ticket category, priority, sentiment, intent, and entity extraction; body includes `text`. |
| `POST /analyze/document` | Structured resume or feedback analysis; body includes `name`, `text`, and optional `type`. |
| `POST /search` | Ranked hybrid search; JSON body: `{"query":"delivery cutoff","top_k":5}`. Results include scores, metadata, and citations. |
| `POST /chat` | Server-Sent Events stream with cited RAG answer; body includes `question` and optional `conversation_id`. |
| `POST /agent/run` | ReAct-style agent execution; body includes `message` and optional `conversation_id`/`max_iterations`. |
| `POST /agent/approve/{action_id}` | Approve or reject a pending write/send action; body includes `approved` and optional `approver`. |

The existing equivalent endpoints remain available under `/api/tickets/classify`, `/api/documents/analyze`, `/api/rag/stream`, `/api/agent/chat`, and `/api/agent/approvals/{action_id}`. The `/api/agent/approvals` list and `/api/agent/audit` are protected as well.

### Verification and acceptance status

- **Leakage control:** customer models use chronological train/holdout splits, with preprocessors fitted on training data. The current code does not run cross-validation or hyperparameter search, so cross-validated acceptance is still pending.
- **Ticket model comparison:** the TF-IDF baseline and custom PyTorch trainer are available. A DistilBERT checkpoint can load locally, but no fine-tuned checkpoint is bundled; a verified DistilBERT-versus-TF-IDF score comparison remains pending.
- **RAG:** the 25-question local source-faithfulness proxy is 0.92. This is not a RAGAS faithfulness result; the requested RAGAS benchmark remains pending configuration and execution.
- **HITL:** mock CRM updates and email sends are recorded as pending actions, and only the approval route resolves them. Email and CRM effects are mock-only.
- **API checks:** protected-route, auth, approval, RAG streaming, injection, and document shape checks are in `test_fastapi.py`; endpoint checks also exist in `test_api.py`. Run both with the command below.

## API examples

```sh
curl http://127.0.0.1:8003/api/health
curl -H "x-api-key: $API_KEY" http://127.0.0.1:8004/api/analytics
curl -X POST -H "Content-Type: application/json" -H "x-api-key: $API_KEY" \
  -d '{"question":"What is the delivery cutoff?"}' http://127.0.0.1:8004/api/rag/ask
```

PowerShell example (set the key in the current terminal after editing `.env`):

```powershell
$env:API_KEY = "your-local-key"
$headers = @{ "x-api-key" = $env:API_KEY }
Invoke-RestMethod -Headers $headers http://127.0.0.1:8004/health
Invoke-RestMethod -Headers $headers -Method Post -ContentType "application/json" `
  -Body '{"query":"delivery cutoff","top_k":5}' http://127.0.0.1:8004/search
```

Core endpoints: `GET /api/analytics`, `GET /api/rag/evaluate`, `GET /api/data/customers`, `POST /api/ingest`, `POST /api/tickets/triage`, `POST /api/documents/analyze`, `POST /api/rag/ask`, `POST /api/agent/propose`, `POST /api/agent/approve`.

Run endpoint checks with `python -m pytest -q` or `python -m unittest -v test_fastapi.py`. Generate charts/reports and train model comparisons with `python enterprise_pipeline.py`; export fitted scikit-learn and PyTorch artifacts with `python export_model_artifacts.py`.

## Assessment deliverables

- Jupyter source and exported Python cells: `notebooks/enterprise_assessment.ipynb` and `notebooks/enterprise_assessment.py`.
- Five Matplotlib charts and EDA summary: `outputs/`.
- Saved Ridge revenue, Logistic Regression churn, and PyTorch ticket artifacts: `outputs/model_artifacts/` (recreate with `python export_model_artifacts.py`).
- Transformer architecture brief: `outputs/transformer_architecture_brief.md`.
- Golden-set evaluation report: `outputs/ragas_evaluation_report.md`. It reports the 0.92 local hit@1 proxy and clearly marks RAGAS faithfulness as not measured because no judge LLM/embedding provider is configured.
- Live walkthrough: `docs/end_to_end_walkthrough.md`.
- DistilBERT fine-tuned weights and a verified comparison against TF-IDF are not included; configure `TICKET_TRANSFORMER_MODEL` with a fine-tuned local checkpoint before claiming that benchmark.

## Scope limits

This is a self-contained assessment demo, not a connected production system. Sample data and policies are synthetic. External enrichment and LLM-backed document analysis activate only when configured in `.env`; otherwise safe local fallbacks are used. Retrieval defaults to local TF-IDF/BM25; PostgreSQL/pgvector dense indexing activates when `DATABASE_URL`, pgvector, and database extension permissions are available. Conversation persistence defaults to SQLite. API keys must be configured before protected routes work. True fine-tuned transformer benchmarking and RAGAS evaluation require model weights and service setup.

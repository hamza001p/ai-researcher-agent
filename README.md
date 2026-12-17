# AI Researcher Agent

An AI-powered research automation system built with Python, LangChain, LangGraph, RAG, FastAPI, PostgreSQL, and ChromaDB.

The project automates research planning, source discovery, source evaluation, publication metadata verification, content retrieval, evidence-based synthesis, and citation generation.

## Features

- AI-powered research planning and question generation.
- Research source discovery using Tavily.
- Source relevance, credibility, and quality evaluation.
- Publication metadata verification using Crossref.
- Source ranking with manual-review indicators.
- Research content extraction and document chunking.
- Semantic retrieval using embeddings and ChromaDB.
- Cross-encoder reranking.
- Evidence-based research synthesis.
- Citation generation and verification.
- LangGraph workflow orchestration.
- FastAPI endpoints for research execution and retrieval.
- PostgreSQL persistence for completed research runs.
- Input validation and failure handling.
- Optional LangSmith tracing.
- Automated tests using pytest.

## Architecture

The research workflow follows these stages:

1. Planning - generates the research plan.
2. Discovery - searches, evaluates, verifies, and ranks research sources.
3. Storage - chunks research content and stores it in ChromaDB.
4. Retrieval - retrieves and reranks relevant research chunks.
5. Synthesis - generates evidence-based research findings.
6. Citations - generates and verifies citations and maps supporting evidence.

### Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| LLM providers | Groq, Ollama |
| LLM framework | LangChain |
| Agent orchestration | LangGraph |
| Search | Tavily |
| Publication verification | Crossref |
| Vector database | ChromaDB |
| Embeddings | Sentence Transformers |
| Reranking | Cross-encoder |
| API | FastAPI |
| Relational database | PostgreSQL |
| ORM | SQLAlchemy |
| Database migrations | Alembic |
| Tracing | LangSmith |
| Testing | Pytest |

## Project Setup

### 1. Clone the repository

```powershell
git clone https://github.com/hamza001p/ai-researcher-agent.git
cd ai-researcher-agent
```

### 2. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy the example environment file:

```powershell
Copy-Item .env.example .env
```

Open `.env` and configure your credentials.

Required for the default Groq and Tavily workflow:

- `GROQ_API_KEY`
- `TAVILY_API_KEY`
- PostgreSQL connection settings

For Groq:

```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
```

Alternatively, use a locally running Ollama instance:

```env
LLM_PROVIDER=ollama
OLLAMA_MODEL=qwen2.5:3b
```

Make sure the selected Ollama model is available locally.

### 5. Configure PostgreSQL

Create a PostgreSQL database and configure:

```env
DB_HOST=localhost
DB_PORT=5432
DB_NAME=your_database_name
DB_USER=your_database_user
DB_PASSWORD=your_database_password
```

### 6. Apply database migrations

Run:

```powershell
alembic upgrade head
```

This creates or updates the database schema using the project's Alembic migrations.

## Running the Application

### FastAPI server

Start the API:

```powershell
python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

Health check:

```text
GET http://127.0.0.1:8000/health
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

### Research API

#### Start a research run

```http
POST /research
Content-Type: application/json
```

Example request:

```json
{
  "topic": "Impact of Artificial Intelligence in Healthcare"
}
```

A successful request returns HTTP `201` with the saved research run, including its ID, topic, research result, and creation timestamp.

#### Retrieve a saved research run

```http
GET /research/{research_id}
```

Replace `research_id` with the UUID returned by the research endpoint.

#### Health check

```http
GET /health
```

Returns the API health status.

## Command-Line Workflow

The original command-line research workflow is also available:

```powershell
python main.py
```

Enter a research topic when prompted.

The CLI workflow generates a research plan, discovers and evaluates sources, verifies publication metadata, ranks sources, and displays manual-review warnings.

## LangSmith Tracing (Optional)

LangSmith can be used to inspect LangChain and LangGraph execution traces.

Configure the following environment variables:

```env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=ai-researcher-agent
```

Set `LANGSMITH_TRACING=false` to disable tracing.

Never commit API keys or other credentials.

## Testing

Run the complete test suite:

```powershell
python -m pytest -p no:langsmith -q
```

The `-p no:langsmith` option disables automatic pytest plugin loading for LangSmith in this project test command.

Run an individual test file:

```powershell
python -m pytest -p no:langsmith -v .\tests\test_research_api.py
```

## Data Storage

- PostgreSQL stores completed research runs.
- ChromaDB stores research document chunks and embeddings.
- ChromaDB persistent data is stored in `data/chroma_db/`.
- Alembic manages PostgreSQL schema migrations.

## Environment Variables

| Variable | Purpose |
|---|---|
| `LLM_PROVIDER` | Selects Groq or Ollama |
| `GROQ_API_KEY` | Groq API authentication |
| `GROQ_MODEL` | Groq model name |
| `OLLAMA_MODEL` | Local Ollama model name |
| `TAVILY_API_KEY` | Tavily search authentication |
| `DB_HOST` | PostgreSQL host |
| `DB_PORT` | PostgreSQL port |
| `DB_NAME` | PostgreSQL database name |
| `DB_USER` | PostgreSQL username |
| `DB_PASSWORD` | PostgreSQL password |
| `LANGSMITH_TRACING` | Enables or disables tracing |
| `LANGSMITH_API_KEY` | LangSmith API authentication |
| `LANGSMITH_PROJECT` | LangSmith project name |

## Important Notes

- AI-generated research assessments are preliminary and require human review.
- Crossref metadata matching does not independently establish source credibility.
- Research synthesis depends on the availability and quality of retrieved evidence.
- Insufficient evidence should not be interpreted as a verified research conclusion.
- API credentials and database passwords must remain private.

## License

No license has been specified yet.

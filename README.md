# Email RAG System

A production-grade Retrieval-Augmented Generation (RAG) system for querying email datasets.

## Features

- 🚀 **One-command deployment** with Docker Compose
- 📧 **Email ingestion pipeline** with extraction, enrichment, and metadata-enriched embeddings
- 🔍 **Semantic search** using vector embeddings (sentence-transformers)
- 🎯 **Cross-encoder reranking** for improved retrieval accuracy
- 🤖 **Dual LLM support**: OpenAI (with API key) or Ollama (local, free)
- 💾 **Metadata tracking** with PostgreSQL
- 🎨 **Simple web UI** for ingestion and Q&A
- 📊 **Query complexity detection** for adaptive retrieval (auto top-k)
- 🔄 **No frameworks** - Built from scratch without LangChain/LlamaIndex
- 📝 **Comprehensive logging** for debugging and monitoring

## Prerequisites

- Docker and Docker Compose installed
- 8GB+ RAM recommended (for Ollama)
- Internet connection (for initial setup)

## Quick Start

### ⚡ One-Command Startup (Recommended)

```bash
chmod +x start.sh
./start.sh
```

This script will:
1. Start all 5 Docker services (Postgres, Qdrant, Ollama, Backend, Nginx)
2. Pull the llama3 model for Ollama (~4.7GB)
3. Check service health
4. Display access URLs

**Total startup time**: ~3-5 minutes (mostly pulling llama3)

### 🔧 Manual Startup

If you prefer manual control:

```bash
# 1. Start all services
docker-compose up -d

# 2. Wait for services to initialize
sleep 15

# 3. Pull Ollama model (required for local LLM)
docker exec email_rag_ollama ollama pull llama3

# 4. Check health
curl http://localhost:3000/api/health | python3 -m json.tool
```

## Using the System

### Step 1: Access the UI
Open your browser and navigate to: **http://localhost:3000**

### Step 2: Ingest Emails
1. Click the **"Ingest All Emails"** button
2. Wait 10-15 seconds for processing
3. You should see: "✅ Successfully ingested 100 emails"

### Step 3: Ask Questions
1. (Optional) Enter OpenAI API key for faster, better answers
   - Without API key: Uses Ollama (free, slower ~30-60s per query)
   - With API key: Uses GPT-3.5-turbo (fast ~2-3s per query)

2. Type your question, for example:
   - "What are all the budget related emails?"
   - "Show me emails from John about technical issues"
   - "Which emails mention deadline extensions?"
   - Click "Submit Query"
4. **View Results**: See the generated answer and retrieved emails

### Example Queries

- "What emails are about budget approvals?"
- "Who sent emails about technical issues?"
- "Summarize all meeting requests"
- "What are the urgent emails?"

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Nginx     │────▶│   FastAPI   │────▶│   Qdrant    │
│  (UI Host)  │     │  (Backend)  │     │  (Vectors)  │
└─────────────┘     └─────────────┘     └─────────────┘
    :8080               :8000                :6333
                            │
                            ├────▶┌─────────────┐
                            │     │ PostgreSQL  │
                            │     │ (Metadata)  │
                            │     └─────────────┘
                            │          :5432
                            │
                            └────▶┌─────────────┐
                                  │   Ollama    │
                                  │  (Local LLM)│
                                  └─────────────┘
                                      :11434
```

### Components

- **Nginx (port 8080)**: Serves UI and proxies API requests
- **FastAPI Backend (port 8000)**: REST API for ingestion and querying
- **Qdrant (port 6333)**: Vector database for semantic search
- **PostgreSQL (port 5432)**: Metadata and query logs
- **Ollama (port 11434)**: Local LLM (fallback when no OpenAI key)

## Pipeline

### Ingestion Pipeline
```
📧 Email Files → Extractor → Enricher → Embedder → [Qdrant + Postgres]
```

1. **Extraction**: Parse email structure (subject, from, to, body)
2. **Enrichment**: Add metadata (topics, urgency, description)
3. **Embedding**: Generate 384-dim vectors using all-MiniLM-L6-v2
4. **Storage**: Store vectors in Qdrant, metadata in Postgres

### Query Pipeline
```
🔍 Query → Embedder → Retriever → Reranker → Generator → 💬 Answer
```

1. **Retrieval**: Semantic search with adaptive top-K (5-15)
2. **Reranking**: Cross-encoder reranking for relevance
3. **Generation**: LLM (OpenAI or Ollama) generates answer with citations

## API Endpoints

- `GET /` - API info
- `GET /health` - Health check
- `GET /stats` - System statistics
- `POST /ingest` - Ingest emails
- `POST /query` - Query emails

Full API docs: http://localhost:8000/docs

## Development

### Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run backend locally (without Docker)
export POSTGRES_HOST=localhost
export QDRANT_HOST=localhost
export OLLAMA_HOST=localhost
uvicorn src.api:app --reload
```

### Project Structure

```
email_rag/
├── src/
│   ├── ingestion/         # Email extraction and enrichment
│   ├── embedding/         # Vector embedding generation
│   ├── db/               # Database management
│   ├── retrieval/        # Search and reranking
│   ├── generation/       # LLM answer generation
│   └── api.py           # FastAPI application
├── ui/                   # Frontend (HTML/CSS/JS)
├── emails/              # Email dataset (100 emails)
├── docker-compose.yml   # Service orchestration
├── Dockerfile          # Backend container
└── DECISIONS.md        # Architecture decisions

```

### Design Decisions

See [DECISIONS.md](DECISIONS.md) for detailed architectural decisions and trade-offs including:
- Why no chunking for 100-word emails
- Embedding model selection
- Reranking strategy
- Query complexity detection
- LLM provider selection

## Technical Stack

- **Embeddings**: sentence-transformers/all-MiniLM-L6-v2 (384 dim, fast)
- **Reranking**: cross-encoder/ms-marco-MiniLM-L-6-v2
- **Vector DB**: Qdrant (cosine similarity)
- **Metadata DB**: PostgreSQL + SQLAlchemy
- **Backend**: FastAPI + Python 3.11
- **Frontend**: Vanilla HTML/CSS/JavaScript
- **LLM**: OpenAI GPT-3.5-turbo OR Ollama llama3

## Stopping the System

```bash
# Stop all services
docker-compose down

# Stop and remove volumes (clean slate)
docker-compose down -v
```

## Troubleshooting

### Port already in use (5432)
If you get "port 5432 already in use":
```bash
# We use port 5433 instead. Check docker-compose.yml
# Your local postgres won't conflict
```

### Query timeout (504 Gateway Timeout)
Ollama with llama3 is slow on CPU (30-60s). This is normal for the first query.
**Solution**: Enter an OpenAI API key in the UI for instant responses.

### Backend not starting
```bash
# Check logs
docker logs email_rag_backend --tail 50

# Common fix: restart
docker-compose restart backend
```

### Ollama model not found error
```bash
# Pull llama3 model manually
docker exec email_rag_ollama ollama pull llama3

# Verify it's there
docker exec email_rag_ollama ollama list
```

### Postgres connection issues
```bash
docker-compose restart postgres
docker-compose logs postgres
```

### Services not responding
```bash
# Check all services status
docker-compose ps

# Check specific service logs
docker logs email_rag_qdrant
docker logs email_rag_nginx
```

### Complete reset (fresh start)
```bash
# Stop and remove everything including volumes
docker-compose down -v

# Start fresh
./start.sh
```

### View real-time logs
```bash
# All services
docker-compose logs -f

# Specific service
docker logs -f email_rag_backend
```

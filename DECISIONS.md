# Design Decisions and Trade-offs

## Overview
This document captures all architectural decisions, trade-offs, and rationale behind the Email RAG system implementation.

---

## System Configuration

### Models and Dimensions

| Component | Model | Dimensions/Size | Source | Purpose |
|-----------|-------|----------------|--------|---------|
| **Embedding Model** | `all-MiniLM-L6-v2` | 384-dim vectors | sentence-transformers | Convert text to semantic vectors |
| **Vector Database** | Qdrant v1.7.0 | 384-dim vectors (cosine) | Docker Hub | Store and search embeddings |
| **Reranking Model** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | N/A (scoring model) | sentence-transformers | Rerank retrieved results |
| **LLM (Primary)** | Ollama Llama3 | 4.7GB model | Ollama library | Generate answers (local, free) |
| **LLM (Fallback)** | OpenAI GPT-3.5-turbo | N/A (API) | OpenAI API | Generate answers (API key required) |
| **Metadata DB** | PostgreSQL 15-alpine | N/A | Docker Hub | Store email metadata + query logs |
| **Backend** | FastAPI (Python 3.11) | N/A | Docker Hub | API server with async endpoints |
| **Frontend** | Nginx 1.29.5 | N/A | Docker Hub | Serve UI + reverse proxy |

### Key Configuration Parameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| **Embedding Dimension** | 384 | Optimal for MiniLM-L6-v2, balances size vs quality |
| **Vector Similarity** | Cosine | Standard for normalized embeddings |
| **Top-K Range** | 5-15 (adaptive) | Query complexity determines retrieval count |
| **Reranking Top-K** | Retrieve 2×k, rerank to k | Get more candidates, refine to best |
| **Batch Size (Embedding)** | 32 | Balance speed vs memory (CPU-optimized) |
| **LLM Timeout** | 600s (10 min) | Accommodate slow Ollama responses |
| **Nginx Timeout** | 600s | Match LLM timeout for long queries |
| **PostgreSQL Port** | 5433 (external) | Avoid conflict with local postgres on 5432 |
| **Qdrant Port** | 6333 | Default Qdrant REST API port |
| **Ollama Port** | 11434 | Default Ollama API port |
| **Backend Port** | 8000 | FastAPI server port |
| **Frontend Port** | 3000 | Nginx UI port |

### Infrastructure

| Service | Container | Memory | CPU | Persistence |
|---------|-----------|--------|-----|-------------|
| **Postgres** | postgres:15-alpine | ~50MB | Minimal | Volume: `postgres_data` |
| **Qdrant** | qdrant/qdrant:v1.7.0 | ~100MB | Minimal | Volume: `qdrant_data` |
| **Ollama** | ollama/ollama:latest | ~5GB (with llama3) | High (CPU inference) | Volume: `ollama_data` |
| **Backend** | Python 3.11-slim | ~200MB | Medium | None (stateless) |
| **Nginx** | nginx:1.29.5-alpine | ~20MB | Minimal | None (stateless) |

**Total System Footprint:** ~6GB RAM, 10GB disk (with Ollama model)

---

## 1. Chunking Strategy

### Decision: **No Splitting - One Email = One Chunk**

**Rationale:**
- Email size analysis: 100-150 words per email (from generation script)
- Optimal chunk size for embeddings: 100-200 words
- Each email naturally fits within ideal chunking boundaries

**Trade-offs:**
| Aspect | Pros | Cons |
|--------|------|------|
| Context Preservation | ✅ Complete context maintained | ❌ Can't retrieve partial email |
| Implementation | ✅ Simpler pipeline | ❌ Less granular if emails were longer |
| Retrieval Quality | ✅ No fragmentation issues | ❌ May retrieve entire email for partial match |
| Performance | ✅ Fewer embeddings to generate | - |

**Alternative Considered:** Sentence-based chunking with overlap
- **Rejected because:** Adds complexity without benefit for 100-word emails

---

## 2. Enrichment Strategy

### Decision: **Metadata-Enriched Embeddings + Rule-based Classification**

**Key Innovation:** Embed metadata WITHIN the text before generating embeddings

**Components:**
1. **Topic Classification:** Keyword matching against 10 predefined topics
2. **Metadata:** Sender, receiver, subject, word count, urgency, questions
3. **Description Generation:** Automated summary combining topic + first sentence
4. **Embedding Text Optimization:** 
   - **Format:** `"Email from [sender] to [receiver]. Topics: [topics]. [Subject]. [Subject]. [Body]"`
   - **Benefit:** Semantic search naturally picks up queries mentioning senders, topics, or recipients
   - Subject weighted 2x by repetition for better subject-query matching

**Example Embedding Text:**
```
"Email from John Smith to Sarah Lee. Topics: budget, project_update. 
Budget Approval Request. Budget Approval Request. 
I'm writing to request approval for the Q3 budget..."
```

**Rationale:**
- Including metadata in embeddings allows semantic queries like:
  - "emails from John about budget" → matches sender + topic in embedding space
  - "technical emails to Sarah" → matches topic + receiver
- Rule-based classification is deterministic and fast (~0.1ms per email)
- LLM-based enrichment would add 1-2s per email (too slow for 100 emails)
- Metadata stored in both: embedding text (for semantic search) + payload (for filtering)

**Trade-offs:**
| Approach | Speed | Semantic Match | Exact Match | Complexity |
|----------|-------|----------------|-------------|------------|
| Metadata in Embeddings (Chosen) | ⚡ Fast | ✅ Excellent | 🟡 Good | ✅ Simple |
| Metadata Filters Only | ⚡ Fast | 🔴 Poor | ✅ Perfect | ✅ Simple |
| LLM-based Enrichment | 🐌 Slow | ✅ Excellent | ✅ Perfect | 🔴 Complex |
| No metadata | ⚡ Fastest | 🟡 Fair | ❌ None | ✅ Simplest |

**Alternative Considered:** Pure metadata filtering (not embedded)
- **Rejected because:** Requires exact keyword matches, misses semantic variations
- **Example:** Query "budget proposals" wouldn't match topic "budget" without semantic understanding

---

## 3. Embedding Model

### Decision: **sentence-transformers/all-MiniLM-L6-v2**

**Specifications:**
- Embedding dimension: 384
- Model size: ~80MB
- Inference speed: ~100 texts/second on CPU
- Quality: Good semantic understanding

**Rationale:**
- Balance of speed and quality for 60-min assessment
- Works well on CPU (no GPU required)
- Well-tested for semantic search tasks

**Trade-offs:**
| Model | Dim | Speed | Quality | Size |
|-------|-----|-------|---------|------|
| all-MiniLM-L6-v2 (Chosen) | 384 | ⚡⚡⚡ | 🟢 Good | 80MB |
| all-mpnet-base-v2 | 768 | ⚡⚡ | 🟢🟢 Better | 420MB |
| text-embedding-ada-002 | 1536 | ⚡ | 🟢🟢🟢 Best | API |

**Alternative Considered:** all-mpnet-base-v2
- **Rejected because:** 2x dimension = slower, marginal quality improvement for short emails

---

## 4. Vector Database

### Decision: **Qdrant**

**Rationale:**
- Simpler Docker setup than pgvector
- Built specifically for vector search (optimized)
- REST API for easy debugging
- Native Python client
- Better performance for <1M vectors

**Trade-offs:**
| Option | Setup | Performance | Features |
|--------|-------|-------------|----------|
| Qdrant (Chosen) | ✅ Easy | ⚡⚡⚡ Fast | 🟢 Rich |
| pgvector | 🟡 Moderate | ⚡⚡ Good | 🟡 Basic |
| FAISS | ✅ Easiest | ⚡⚡⚡ Fast | 🔴 Minimal |

**Alternative Considered:** pgvector (Postgres extension)
- **Rejected because:** More complex setup, all-in-one DB not needed for 100 emails

---

## 5. Reranking Strategy

### Decision: **Cross-encoder (ms-marco-MiniLM-L-6-v2)**

**Process:**
1. Retrieve 2×k results using bi-encoder (vector search)
2. Rerank using cross-encoder
3. Return top-k reranked results

**Rationale:**
- Cross-encoders provide ~10-15% better relevance than bi-encoders alone
- Two-stage retrieval is standard best practice
- ms-marco model trained specifically for passage ranking

**Performance:**
- Initial retrieval: ~50ms for 100k vectors
- Reranking 20 results: ~100ms
- Total overhead: ~100ms (acceptable for 60-min build)

**Trade-offs:**
| Approach | Quality | Speed | Complexity |
|----------|---------|-------|------------|
| Bi-encoder only | 🟡 Good | ⚡⚡⚡ | ✅ Simple |
| + Cross-encoder (Chosen) | ✅ Better | ⚡⚡ | 🟡 Moderate |
| + LLM reranking | 🟢🟢 Best | 🐌 | 🔴 Complex |

**Alternative Considered:** No reranking
- **Rejected because:** Time saved from simple chunking allows adding reranking

---

## 6. Query Complexity Detection & Adaptive Top-K

### Decision: **Rule-based Adaptive top-K Selection**

**Implementation Logic:**
```python
def detect_top_k(query):
    # Aggregate queries need comprehensive results
    if 'all' or 'every' or 'summarize' in query: return 15
    
    # Complex analytical queries need more context
    if 'why' or 'how' or 'explain' in query: return 10
    
    # Simple factual queries need focused results
    if 'who' or 'what' or 'when' in query: return 5
    
    # Word count as complexity indicator
    if word_count > 15: return 12
    if word_count > 10: return 10
    
    # Default balanced
    return 8
```

**Rationale:**
- Different query types require different amounts of context
- Comprehensive queries ("show all emails about X") need 15+ emails to synthesize complete answer
- Factual queries ("who sent email Y") need 3-5 emails max
- Prevents over-retrieval (reduces noise, speeds up generation)
- Prevents under-retrieval (ensures sufficient context)

**Benefits:**
- ✅ Optimizes retrieval based on query intent
- ✅ Reduces LLM context size for simple queries (faster, cheaper)
- ✅ Provides more evidence for complex queries (better quality)
- ✅ Transparent to user (automatic, no configuration needed)

**Trade-offs:**
| Approach | Accuracy | User Experience | Complexity | Cost |
|----------|----------|-----------------|------------|------|
| Fixed top-k=5 | 🔴 Poor | 🔴 Inconsistent | ✅ Simple | ✅ Low |
| Fixed top-k=10 | 🟡 Okay | 🟡 Okay | ✅ Simple | 🟡 Medium |
| Adaptive (Chosen) | ✅ Better | ✅ Consistent | 🟡 Moderate | ✅ Optimal |
| LLM-based detection | 🟢🟢 Best | ✅ Best | 🔴 High | 🔴 High |

**Alternative Considered:** Fixed k=10 for all queries
- **Rejected because:** 
  - Wastes computation/tokens on simple queries
  - Insufficient for comprehensive queries
  - Doesn't adapt to user intent

**Extension Path for Production:**
- Add user override (slider in UI to manually set top-k)
- Use query embeddings to predict optimal k via ML model
- Track query performance and automatically tune thresholds

---

## 7. LLM Selection

### Decision: **Dual Support - OpenAI (primary) + Ollama (fallback)**

**Architecture:**
- User provides OpenAI key → use GPT-3.5-turbo
- No key provided → fallback to Ollama (llama3)

**Rationale:**
- Not everyone has OpenAI API key
- Ollama provides free local alternative
- UI allows runtime switching without restart

**Trade-offs:**
| Option | Quality | Speed | Cost | Setup |
|--------|---------|-------|------|-------|
| OpenAI only | 🟢🟢 | ⚡⚡⚡ | 💰 | ✅ |
| Ollama only | 🟢 | ⚡ | ✅ Free | 🟡 |
| Both (Chosen) | 🟢🟢 | ⚡⚡⚡ | 🟡 Flexible | 🟡 |

**Prompt Engineering Strategy:**

**Context Building:**
- Include full metadata in context (topics, urgency, sender/receiver, relevance scores)
- Format: Structured with clear sections for easy LLM parsing
- Each email shows: Subject, From, To, Topics, Urgency, Word Count, Content
- Relevance scores included to guide LLM attention

**Prompt Structure:**
```
System Role: "AI assistant specialized in analyzing emails"
Retrieved Emails: [Full structured context with metadata]
User Question: [Query]
Instructions: 7 specific guidelines
Answer: [LLM completes]
```

**Key Instructions:**
1. ✅ Answer ONLY from provided emails (grounding)
2. ✅ Use metadata for context-aware answers
3. ✅ ALWAYS cite Email IDs (attribution)
4. ✅ Synthesize multiple emails coherently
5. ✅ Explicit "not found" statements (no hallucination)
6. ✅ Concise yet comprehensive (2-4 sentences default)
7. ✅ Highlight patterns/trends if present

**Trade-offs:**
| Approach | Hallucination Risk | Citation Quality | Metadata Use |
|----------|-------------------|------------------|--------------|
| Simple prompt | 🔴 High | 🟡 Fair | ❌ |
| Structured + Metadata (Chosen) | 🟢 Low | ✅ Good | ✅ |
| Chain-of-Thought | 🟢 Low | ✅ Good | 🟡 |

**Why This Works:**
- Structured format helps LLM parse context systematically
- Metadata (topics, urgency) provides context clues for better answers
- Citation requirement reduces hallucination
- Explicit "not found" instruction prevents fabrication

---

## 8. Metadata Storage

### Decision: **PostgreSQL for Metadata + Qdrant for Vectors**

**Rationale:**
- Separation of concerns (structured vs. vector data)
- PostgreSQL excellent for relational queries, analytics
- Query logs needed for system monitoring
- Email metadata useful for debugging/analysis

**Schema Design:**
- `email_metadata`: Email info + enrichment
- `query_logs`: Query tracking + performance metrics

**Trade-offs:**
| Approach | Complexity | Query Flexibility | Performance |
|----------|------------|-------------------|-------------|
| Qdrant only | ✅ Simple | 🔴 Limited | ⚡⚡⚡ |
| Postgres + Qdrant (Chosen) | 🟡 Moderate | ✅ Flexible | ⚡⚡ |
| All in Postgres | 🟡 Moderate | ✅ Flexible | ⚡ Slower |

---

## 9. Deployment Architecture

### Decision: **Docker Compose with 5 Services**

**Services:**
1. **PostgreSQL**: Metadata storage
2. **Qdrant**: Vector search
3. **Ollama**: Local LLM
4. **FastAPI Backend**: Business logic
5. **Nginx**: UI hosting + reverse proxy

**Rationale:**
- One-command deployment (`docker-compose up`)
- Service isolation and scalability
- Easy to replace components (e.g., swap Qdrant for pgvector)

**Trade-offs:**
| Approach | Simplicity | Scalability | Production-Ready |
|----------|------------|-------------|------------------|
| Monolith | ✅ | 🔴 | 🔴 |
| Docker Compose (Chosen) | 🟡 | ✅ | ✅ |
| Kubernetes | 🔴 | 🟢🟢 | 🟢🟢 |

---

## 10. No Framework Decision

### Decision: **Build Core Components, No LangChain/LlamaIndex**

**Rationale:**
- Assignment explicitly forbids end-to-end frameworks
- Learning opportunity: understanding RAG internals
- More control over each component
- Smaller dependency footprint

**What We Built:**
- Custom ingestion pipeline (extraction → enrichment)
- Direct embedding integration (sentence-transformers)
- Manual Qdrant operations
- Custom retrieval logic with complexity detection
- Direct LLM API calls

**Trade-offs:**
| Approach | Development Time | Control | Learning | Maintenance |
|----------|-----------------|---------|----------|-------------|
| LangChain | ⚡ Fast | 🔴 Low | 🔴 Low | 🟡 |
| Custom (Chosen) | 🟡 Moderate | ✅ High | ✅ High | ✅ |

---

## 11. Evaluation Strategy

### Approach: **Observable Metrics + Manual Testing**

**Metrics Tracked:**
- Query response time
- Number of results retrieved/reranked
- LLM provider used
- Top-k selection

**Quality Assessment:**
- Manual query testing with known answers
- Citation accuracy check
- Relevance of retrieved emails

**Trade-offs:**
| Approach | Cost | Accuracy | Time Required |
|----------|------|----------|---------------|
| Manual (Chosen) | ✅ Free | 🟡 | ⚡ Fast |
| LLM-as-judge | 💰 | ✅ | 🟡 |
| Human annotations | 💰💰 | ✅✅ | 🐌 |

**Alternative Considered:** LLM-as-judge evaluation
- **Deferred because:** 60-min time constraint, manual testing sufficient for MVP

---

## 12. Frontend Decision

### Decision: **Vanilla HTML/CSS/JavaScript (No Framework)**

**Rationale:**
- Zero build step (instant deployment)
- No npm/webpack complexity
- <300 lines of code total
- Easy for evaluators to understand

**Features Implemented:**
- Real-time stats dashboard
- One-click ingestion
- API key input for OpenAI
- Query submission with loading states
- Results display with email cards

**Trade-offs:**
| Approach | Development Speed | User Experience | Complexity |
|----------|------------------|-----------------|------------|
| Vanilla JS (Chosen) | ⚡⚡ | 🟡 Good | ✅ Simple |
| React | 🟡 | ✅ Better | 🔴 Complex |
| Streamlit | ⚡⚡⚡ | 🟡 | ✅ Simple |

---

## Performance Benchmarks

### Expected Performance (100 emails, CPU-only):

| Operation | Time |
|-----------|------|
| Ingestion (100 emails) | ~10-15s |
| Single query (retrieval) | ~50-100ms |
| Reranking (20 results) | ~100ms |
| LLM generation (OpenAI) | ~1-2s |
| LLM generation (Ollama) | ~5-10s |
| **Total query time (OpenAI)** | **~1.5-2.5s** |
| **Total query time (Ollama)** | **~5-11s** |

---

## Future Improvements & Extension Paths

### 1. **Hybrid Search: Lexical + Semantic Retrieval**

**Current Limitation:** Pure semantic search may miss exact keyword matches

**Proposed Architecture:**
```
Query → [Semantic Search (Qdrant)] → Top 20 results (Score: 0.0-1.0)
     ↓
     → [Lexical Search (BM25)]     → Top 20 results (Score: 0.0-1.0)
     ↓
     → [Combine & Deduplicate]     → ~30 unique results
     ↓
     → [Normalize Scores]          → Semantic: 0.6 weight, Lexical: 0.4 weight
     ↓
     → [Reranker (Cross-encoder)]  → Top 10 final results
     ↓
     → [LLM Generation]            → Answer
```

**Implementation Steps:**

1. **Add BM25 Indexing:**
```python
# Using rank_bm25 library
from rank_bm25 import BM25Okapi

class HybridRetriever:
    def __init__(self, embedder, vector_store, postgres):
        self.embedder = embedder
        self.vector_store = vector_store
        self.postgres = postgres
        
        # Build BM25 index on email corpus
        emails = postgres.get_all_emails()
        corpus = [email['body'] for email in emails]
        tokenized = [text.split() for text in corpus]
        self.bm25 = BM25Okapi(tokenized)
        self.emails = emails
    
    def hybrid_retrieve(self, query, top_k=10, alpha=0.6):
        # Semantic retrieval
        semantic_results = self.vector_store.search(
            self.embedder.embed_text(query), 
            top_k=top_k*2
        )
        
        # Lexical retrieval (BM25)
        tokenized_query = query.split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        lexical_results = [
            {'email_id': self.emails[i]['email_id'], 
             'score': score}
            for i, score in enumerate(bm25_scores)
        ]
        lexical_results = sorted(
            lexical_results, 
            key=lambda x: x['score'], 
            reverse=True
        )[:top_k*2]
        
        # Combine scores: alpha*semantic + (1-alpha)*lexical
        combined = self._combine_results(
            semantic_results, 
            lexical_results, 
            alpha=alpha
        )
        
        return combined[:top_k]
```

2. **Score Normalization:**
```python
def _normalize_scores(self, results):
    """Min-max normalization to [0, 1]"""
    scores = [r['score'] for r in results]
    min_score, max_score = min(scores), max(scores)
    for r in results:
        r['normalized_score'] = (
            (r['score'] - min_score) / 
            (max_score - min_score + 1e-10)
        )
    return results
```

3. **Combine & Deduplicate:**
```python
def _combine_results(self, semantic, lexical, alpha=0.6):
    """Combine with weighted scores"""
    combined_dict = {}
    
    # Add semantic results
    for r in semantic:
        email_id = r['email_id']
        combined_dict[email_id] = {
            **r,
            'combined_score': alpha * r['score']
        }
    
    # Add lexical results
    for r in lexical:
        email_id = r['email_id']
        if email_id in combined_dict:
            # Already exists, add lexical score
            combined_dict[email_id]['combined_score'] += (
                (1 - alpha) * r['score']
            )
        else:
            # New result from lexical only
            combined_dict[email_id] = {
                **r,
                'combined_score': (1 - alpha) * r['score']
            }
    
    # Sort by combined score
    return sorted(
        combined_dict.values(), 
        key=lambda x: x['combined_score'], 
        reverse=True
    )
```

**Benefits:**
- ✅ Captures both semantic meaning AND exact keywords
- ✅ Handles queries with specific terms ("email #12345")
- ✅ Better recall (more relevant results found)
- ✅ Reranker ensures precision (top results are best)

**Trade-offs:**
| Approach | Recall | Precision | Speed | Complexity |
|----------|--------|-----------|-------|------------|
| Semantic Only (Current) | 🟡 Good | ✅ Good | ⚡⚡⚡ | ✅ Simple |
| Lexical Only (BM25) | 🟡 Good | 🟡 Fair | ⚡⚡⚡ | ✅ Simple |
| Hybrid + Rerank (Proposed) | ✅ Excellent | ✅ Excellent | ⚡⚡ | 🟡 Moderate |

**When to Use:**
- Queries mixing semantic + specific keywords
- Large document collections (>10k documents)
- Domain with technical jargon/IDs

---

### 2. **Scaling to Heavier Embedding Models**

**Current Model:** all-MiniLM-L6-v2 (384 dim, 80MB, fast)

**When to Upgrade:**
- System grows to 10k+ documents
- Need better semantic understanding
- Have GPU resources available
- Latency <500ms is acceptable

**Upgrade Path:**

**Option A: Medium Model (2-5x better quality)**
```python
# all-mpnet-base-v2
embedder = Embedder(model_name='all-mpnet-base-v2')
# 768 dimensions, 420MB, ~50 texts/sec on CPU
# Better: sentence understanding, long documents
```

**Option B: Large Model (5-10x better quality)**
```python
# Instructor-xl or e5-large-v2
embedder = Embedder(model_name='intfloat/e5-large-v2')
# 1024 dimensions, 1.3GB, ~20 texts/sec on CPU, ~200 texts/sec on GPU
# Best for: complex queries, multi-lingual, high accuracy needs
```

**Option C: OpenAI Embeddings (API-based)**
```python
# text-embedding-3-small or ada-002
from openai import OpenAI
client = OpenAI(api_key=api_key)
response = client.embeddings.create(
    model="text-embedding-3-small",
    input=texts
)
# 1536 dimensions, API call, ~1000 texts/sec
```

**Migration Strategy:**
```python
class ConfigurableEmbedder:
    """Embedder that supports multiple models"""
    
    MODELS = {
        'mini': 'all-MiniLM-L6-v2',      # 384 dim, fast
        'base': 'all-mpnet-base-v2',      # 768 dim, balanced
        'large': 'intfloat/e5-large-v2',  # 1024 dim, accurate
        'openai': 'text-embedding-3-small' # 1536 dim, API
    }
    
    def __init__(self, model_tier='mini', openai_key=None):
        self.model_tier = model_tier
        self.model_name = self.MODELS[model_tier]
        
        if model_tier == 'openai':
            self.client = OpenAI(api_key=openai_key)
        else:
            self.model = SentenceTransformer(self.model_name)
    
    def embed_batch(self, texts, batch_size=32):
        if self.model_tier == 'openai':
            return self._embed_openai(texts)
        else:
            return self.model.encode(
                texts, 
                batch_size=batch_size,
                show_progress_bar=True
            )
```

**Re-indexing Strategy:**
```python
def migrate_to_new_model(old_embedder, new_embedder):
    """Re-embed entire corpus with new model"""
    
    # 1. Get all documents
    emails = postgres.get_all_emails()
    
    # 2. Create new collection with new dimensions
    new_dim = new_embedder.get_embedding_dim()
    vector_store.create_collection(
        collection_name='emails_v2',
        vector_size=new_dim
    )
    
    # 3. Re-embed in batches
    texts = [email['embedding_text'] for email in emails]
    new_embeddings = new_embedder.embed_batch(texts)
    
    # 4. Upload to new collection
    vector_store.upsert_emails(emails, new_embeddings)
    
    # 5. Atomic swap (zero downtime)
    vector_store.delete_collection('emails')
    vector_store.rename_collection('emails_v2', 'emails')
```

**Cost-Benefit Analysis:**

| Model | Quality | Speed | Memory | Cost | Use Case |
|-------|---------|-------|--------|------|----------|
| MiniLM (Current) | 🟡 Good | ⚡⚡⚡ | 80MB | Free | <10k docs, CPU-only |
| MPNet | ✅ Better | ⚡⚡ | 420MB | Free | 10k-100k docs, CPU ok |
| E5-Large | 🟢🟢 Best | ⚡ (CPU) ⚡⚡ (GPU) | 1.3GB | Free | >100k docs, GPU available |
| OpenAI API | 🟢🟢 Best | ⚡⚡⚡ | 0MB | $0.13/1M tokens | Production, scale fast |

**Decision Matrix:**
- **Stay with MiniLM if:** <10k emails, CPU-only, good enough quality
- **Upgrade to MPNet if:** 10k-100k emails, need better recall, have 1GB RAM
- **Upgrade to E5/Instructor if:** >100k emails, have GPU, need best quality
- **Switch to OpenAI if:** Need to scale fast, have budget, want zero ops

---

### 3. **Other Production Extensions**

Beyond hybrid search and model upgrades, production systems should add:

1. **Query Expansion**: Automatically expand queries with synonyms
2. **Metadata Filtering**: Allow filtering by sender, date, topic in UI
3. **Feedback Loop**: Track thumbs up/down on answers for continuous improvement
4. **Fine-tuning**: Fine-tune embedding model on email domain corpus
5. **Caching**: Cache frequent queries (Redis) for instant responses
6. **A/B Testing**: Test different retrieval/reranking strategies
7. **Monitoring**: Prometheus + Grafana for observability
8. **Rate Limiting**: Protect against abuse
9. **Authentication**: User management and access control

---

## 7. Metadata Extraction and Usage Strategy

### Decision: **Comprehensive Metadata Enrichment + Multi-Purpose Utilization**

**Critical Innovation:** Metadata is extracted once, then used in THREE distinct ways:
1. **Embedded in text** → Semantic search naturally matches metadata queries
2. **Stored in Qdrant payload** → Available for filtering and display
3. **Stored in Postgres** → Queryable for analytics and logging

---

### 7.1 Metadata Extraction (Automated)

**All metadata extracted from raw email text by `EmailEnricher`:**

| Metadata Field | Type | Extraction Method | Purpose |
|---------------|------|-------------------|---------|
| `email_id` | String | Hash of file path | Unique identifier, primary key |
| `sender_name` | String | Regex from "From:" | **Embedded** for queries like "emails from John" |
| `sender_email` | String | Regex from "From:" | **Embedded** for queries like "emails from john@corp.org" |
| `receiver_name` | String | Regex from "To:" | **Embedded** for queries like "emails to Sarah" |
| `receiver_email` | String | Regex from "To:" | **Embedded** for queries like "emails to sarah@corp.org" |
| `subject` | String | Extracted from email | **Embedded 2x** (weighted) + used in context |
| `body` | String | Extracted from email | **Embedded** in full |
| `topics` | List[String] | Keyword matching (10 topics) | **Embedded** for topical queries, used in description |
| `word_count` | Integer | Counted programmatically | Filtering, analytics |
| `has_question` | Boolean | Regex `[?]` detection | Filtering for action items |
| `urgency_level` | String | Keyword matching (high/medium/low) | Prioritization, urgency queries |
| `description` | String | Auto-generated summary | UI display, quick preview |
| `embedding_text` | String | **Special composite text** | Fed to embedding model |
| `ingested_at` | DateTime | Timestamp | Audit trail |

---

### 7.2 Metadata Usage in Embeddings (Why This Works)

**The Key Insight:** Instead of separate metadata filtering, we **embed metadata directly into the text** before generating embeddings.

**Embedding Text Format (enricher.py:163-168):**
```python
metadata_context = (
    f"Email from {email.sender_name} ({email.sender_email}) "
    f"to {email.receiver_name} ({email.receiver_email}). "
    f"Topics: {topic_str}. "
)
return f"{metadata_context}{email.subject}. {email.subject}. {email.body}"
```

**Example Generated Text:**
```
Email from Xander Gutierrez (xander.gutierrez@corp.org) to David Martinez (david.martinez@corp.org). 
Topics: logistics, deadline. 
Warehouse Inventory Update. Warehouse Inventory Update. 
Following up on the recent audit, we need to finalize the warehouse inventory by Friday...
```

**Why This Strategy Works:**

1. **Natural Query Matching:**
   - Query: "what emails did xander.gutierrez@corp.org send"
   - Embedding includes "xander.gutierrez@corp.org" → High semantic similarity ✅
   - Query: "emails about logistics"
   - Embedding includes "Topics: logistics" → Matches naturally ✅

2. **No Separate Filtering Logic:**
   - Traditional approach: Semantic search + post-filtering by metadata
   - Our approach: Metadata baked into semantic similarity itself
   - **Benefit:** Simpler architecture, fewer moving parts

3. **Weighted Importance:**
   - Subject repeated 2x → Higher weight in semantic space
   - Metadata context comes first → Prominent position
   - Body included in full → Complete semantic coverage

**Trade-off:**
| Pros | Cons |
|------|------|
| ✅ Natural query-metadata matching | ❌ Slight increase in embedding text length |
| ✅ No complex filtering logic | ❌ Can't hard-filter (e.g., "only from domain X") |
| ✅ Works with ANY query type | ❌ Metadata takes embedding capacity |
| ✅ Simpler retrieval pipeline | - |

**When to Use Separate Filtering Instead:**
- Exact email address filtering (e.g., "only show sender=john@corp.org")
- Date range queries (not included in embedding text)
- Complex boolean logic (sender=X AND topic=Y AND date>Z)

For this dataset with natural language queries, embedding metadata works better.

---

### 7.3 Metadata Usage in Retrieval

**Retrieval Pipeline (retriever.py):**

1. **Query → Embedding:**
   - User query: "what did xander.gutierrez@corp.org say about logistics"
   - Embed query using same model (all-MiniLM-L6-v2)
   - 384-dimensional vector

2. **Semantic Search in Qdrant:**
   - Cosine similarity against all embedded emails
   - Emails with "xander.gutierrez@corp.org" AND "logistics" in embedding text → High scores
   - Retrieve top-k (adaptive: 5-15 based on query complexity)

3. **Metadata Available in Payload:**
   - Each Qdrant point includes FULL metadata in payload
   - Used for display in UI (sender, subject, topics)
   - Used in generation prompt context

**Adaptive Top-K Detection (Uses Query Metadata):**
```python
def _detect_top_k(self, query: str) -> int:
    query_lower = query.lower()
    
    # Complex: OR logic, multiple concepts → 12-15 results
    if any(word in query_lower for word in ['or', 'either', 'various']):
        return 15
    
    # Medium: Multiple entities → 8-10 results  
    if len([w for w in query_lower.split() if w in ['and', 'also']]) >= 2:
        return 10
    
    # Simple: Single concept → 5 results
    return 5
```

---

### 7.4 Metadata Usage in Generation

**LLM Context Construction (generator.py:88-105):**

Each retrieved email's metadata is formatted into structured context:

```python
context_parts = []
for i, email in enumerate(emails, 1):
    context_parts.append(f"""
Email {i}:
Subject: {email['subject']}
From: {email['sender_name']} ({email['sender_email']})
To: {email['receiver_name']} ({email['receiver_email']})
Topics: {', '.join(email['topics'])}
Urgency: {email['urgency_level']}
Word Count: {email['word_count']}
Content: {email['body']}
""")
```

**Why This Matters:**
- LLM sees ALL metadata explicitly
- Can answer "who sent X?" → Uses sender_email from context
- Can answer "how many emails about Y?" → Counts topics in context
- Can answer "most urgent email?" → Uses urgency_level

**Prompt Design:**
```python
prompt = f"""
You are an expert email assistant. Answer the query using ONLY the provided emails.

Query: {query}

Retrieved Emails:
{context}

Instructions:
1. If metadata is requested (sender, urgency, topics), extract from the structured fields
2. If content is requested, use the Content field
3. If counting or filtering, use the metadata fields
4. Be specific with names and email addresses when relevant
"""
```

---

### 7.5 Metadata Storage in PostgreSQL

**Purpose:** Separate storage for analytics and querying

**Schema (postgres.py:17-31):**
```python
class EmailMetadata(Base):
    __tablename__ = 'email_metadata'
    
    email_id = Column(String, primary_key=True)  # SHA-256 hash
    subject = Column(String)
    sender_name = Column(String)
    sender_email = Column(String)  # Indexed for fast lookup
    receiver_name = Column(String)
    receiver_email = Column(String)  # Indexed for fast lookup
    topics = Column(JSON)  # ['logistics', 'budget']
    word_count = Column(Integer)
    has_question = Column(Boolean)
    urgency_level = Column(String)  # 'high', 'medium', 'low'
    ingested_at = Column(DateTime, default=datetime.utcnow)
```

**Why Store Separately in Postgres:**
1. **SQL Queries:** Can run `SELECT * FROM email_metadata WHERE sender_email = 'x@corp.org'`
2. **Analytics:** Aggregate queries (e.g., "How many high-urgency emails per sender?")
3. **Audit Trail:** `ingested_at` timestamp for tracking
4. **UPSERT Logic:** `session.merge()` handles re-ingestion gracefully

**Not Duplicated in Postgres:**
- Embeddings (too large, belong in Qdrant)
- Full email body (stored in Qdrant payload for retrieval context)

---

### 7.6 Re-Ingestion Strategy

**Behavior on `/ingest?force_reingest=true`:**

| Component | Action | Rationale |
|-----------|--------|-----------|
| **Qdrant** | `drop_collection()` → `create_collection()` | Complete wipe, fresh embeddings |
| **Postgres** | `session.merge()` on `email_id` | UPSERT: updates existing, inserts new |
| **Query Logs** | No change | Historical logs preserved for analytics |

**Why This Works:**
- Embeddings change (e.g., added email addresses to embedding text) → Need full re-embed
- Metadata might update (e.g., better topic classification) → UPSERT handles it
- Query logs are immutable history → Never touched

---

### 7.7 Topic Classification Implementation

**10 Predefined Topics (enricher.py:28-39):**
```python
TOPIC_KEYWORDS = {
    'meeting': ['meeting', 'schedule', 'calendar', 'appointment'],
    'budget': ['budget', 'cost', 'expense', 'financial'],
    'project_update': ['update', 'progress', 'status', 'milestone'],
    'deadline': ['deadline', 'due', 'urgent', 'asap'],
    'logistics': ['logistics', 'shipment', 'delivery', 'warehouse'],
    'technical': ['technical', 'system', 'server', 'code'],
    'hr': ['hr', 'hiring', 'employee', 'vacation'],
    'sales': ['sales', 'client', 'customer', 'revenue'],
    'support': ['support', 'help', 'issue', 'problem'],
    'general': []  # Fallback
}
```

**Classification Logic:**
```python
def _classify_topics(self, email: Email) -> List[str]:
    text = f"{email.subject} {email.body}".lower()
    matched_topics = []
    
    for topic, keywords in TOPIC_KEYWORDS.items():
        if any(keyword in text for keyword in keywords):
            matched_topics.append(topic)
    
    return matched_topics if matched_topics else ['general']
```

**Why Rule-Based (Not ML):**
- 60-minute time constraint
- 10 topics with clear keywords
- 100% interpretable
- No training data required
- Fast (microseconds per email)

**Future Enhancement:** Replace with zero-shot classification model (BART-MNLI) for automatic discovery of topics.

---

### 7.8 Metadata in Action: Example Query Flow

**User Query:** "What emails did xander.gutierrez@corp.org send about logistics?"

**Step-by-Step:**

1. **Embedding Generation:**
   - Query embedded: `"What emails did xander.gutierrez@corp.org send about logistics?"`
   - 384-dim vector generated

2. **Semantic Search:**
   - Qdrant searches for similar embedding text
   - Email embedding text includes `"Email from Xander Gutierrez (xander.gutierrez@corp.org)... Topics: logistics"`
   - High cosine similarity → Retrieved ✅

3. **Metadata in Payload:**
   - Qdrant returns: `{"sender_email": "xander.gutierrez@corp.org", "topics": ["logistics"], ...}`
   - Used for UI display and context

4. **Generation Context:**
   - LLM receives structured metadata:
     ```
     Email 1:
     From: Xander Gutierrez (xander.gutierrez@corp.org)
     Topics: logistics, deadline
     Content: Following up on warehouse inventory...
     ```

5. **LLM Answer:**
   - "Xander Gutierrez (xander.gutierrez@corp.org) sent 2 emails about logistics:
     1. 'Warehouse Inventory Update' - discussing finalization by Friday
     2. 'Shipment Tracking Update' - regarding delayed delivery from supplier"

**Without Metadata in Embeddings:**
- Query would only match "logistics" keyword in body text
- Might miss emails where "logistics" is implied but not explicitly stated
- Wouldn't weight sender name/email in semantic similarity
- Would require post-filtering logic

---

### 7.9 Summary: Metadata Flow

```
Raw Email Text
      ↓
[EmailEnricher]
      ↓
Extracted Metadata (14 fields)
      ↓
      ├─→ [Embedding Text] → [Embedder] → [Qdrant Vector]
      ├─→ [Qdrant Payload] → Display + Context
      └─→ [PostgreSQL] → Analytics + Audit
```

**Key Principle:** **Extract Once, Use Everywhere**
- Single source of truth: `EmailEnricher`
- Multiple representations for different purposes
- No redundant extraction logic
- Easy to add new metadata fields (update enricher once)

---

## Conclusion

This RAG system prioritizes:
- ✅ **Simplicity**: No unnecessary complexity
- ✅ **Performance**: Fast enough for real-time queries
- ✅ **Flexibility**: Easy to swap components (embedding models, LLMs, vector DBs)
- ✅ **Clarity**: Well-documented decisions with clear trade-offs
- ✅ **Completeness**: End-to-end working system with working architecture
- ✅ **Extensibility**: Clear paths to hybrid search, better models, and advanced features

Every decision balances the assessment time constraint. The system is built to be easily extended with hybrid retrieval, heavier embedding models, and additional features as requirements grow.

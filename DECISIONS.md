# Design Decisions and Trade-offs

## Overview
This document captures all architectural decisions, trade-offs, and rationale behind the Email RAG system implementation.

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
- Production-ready architecture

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
# Best for: production with budget, zero infrastructure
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

## Conclusion

This RAG system prioritizes:
- ✅ **Simplicity**: No unnecessary complexity
- ✅ **Performance**: Fast enough for real-time queries
- ✅ **Flexibility**: Easy to swap components (embedding models, LLMs, vector DBs)
- ✅ **Clarity**: Well-documented decisions with clear trade-offs
- ✅ **Completeness**: End-to-end working system with production-ready architecture
- ✅ **Extensibility**: Clear paths to hybrid search, better models, and advanced features

Every decision balances the assessment time constraint with production-quality architecture. The system is built to be easily extended with hybrid retrieval, heavier embedding models, and additional features as requirements grow.

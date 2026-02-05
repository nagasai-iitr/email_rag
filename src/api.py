"""
FastAPI Backend
Main API server for the Email RAG system
"""

import time
import logging
from pathlib import Path
from typing import Optional, List
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .ingestion.extractor import EmailExtractor
from .ingestion.enricher import EmailEnricher
from .embedding.embedder import Embedder
from .db.postgres import PostgresManager
from .db.vector_store import VectorStore
from .retrieval.retriever import Retriever
from .retrieval.reranker import Reranker
from .generation.generator import Generator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Pydantic models
class QueryRequest(BaseModel):
    query: str
    openai_api_key: Optional[str] = None
    top_k: Optional[int] = None
    use_reranking: bool = True


class QueryResponse(BaseModel):
    answer: str
    retrieved_emails: List[dict]
    provider: str
    top_k_used: int
    complexity_explanation: str
    response_time_ms: float


class IngestRequest(BaseModel):
    force_reingest: bool = False


class IngestResponse(BaseModel):
    status: str
    emails_processed: int
    message: str


# Initialize FastAPI app
app = FastAPI(
    title="Email RAG System",
    description="Retrieval-Augmented Generation pipeline for email querying",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global components (initialized on startup)
embedder = None
postgres = None
vector_store = None
retriever = None
reranker = None
extractor = None
enricher = None


@app.on_event("startup")
async def startup_event():
    """Initialize components on startup"""
    global embedder, postgres, vector_store, retriever, reranker, extractor, enricher
    
    logger.info("🚀 Initializing Email RAG System components...")
    
    # Initialize components
    logger.info("📊 Loading embedder model (all-MiniLM-L6-v2)...")
    embedder = Embedder(model_name='all-MiniLM-L6-v2')
    
    logger.info("🗄️  Connecting to PostgreSQL...")
    postgres = PostgresManager()
    
    logger.info("🔍 Connecting to Qdrant vector store...")
    vector_store = VectorStore()
    
    logger.info("⚙️  Initializing retriever and reranker...")
    retriever = Retriever(embedder, vector_store)
    reranker = Reranker(model_name='cross-encoder/ms-marco-MiniLM-L-6-v2')
    
    logger.info("📧 Initializing email extractor and enricher...")
    extractor = EmailExtractor()
    enricher = EmailEnricher()
    
    logger.info("✅ Email RAG system initialized successfully")
    logger.info("🌐 API ready at http://0.0.0.0:8000")


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Email RAG System API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "stats": "/stats",
            "ingest": "/ingest",
            "query": "/query"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    # Check vector store
    qdrant_info = vector_store.get_collection_info()
    
    # Check postgres
    try:
        stats = postgres.get_stats()
        postgres_healthy = True
    except Exception:
        postgres_healthy = False
        stats = {}
    
    return {
        "status": "healthy",
        "components": {
            "embedder": "ready",
            "postgres": "healthy" if postgres_healthy else "unhealthy",
            "qdrant": "healthy" if qdrant_info.get('points_count', 0) >= 0 else "unhealthy"
        },
        "stats": stats
    }


@app.get("/stats")
async def get_stats():
    """Get system statistics"""
    # Postgres stats
    db_stats = postgres.get_stats()
    
    # Qdrant stats
    vector_stats = vector_store.get_collection_info()
    
    return {
        "database": db_stats,
        "vector_store": vector_stats
    }


@app.post("/ingest", response_model=IngestResponse)
async def ingest_emails(request: IngestRequest):
    """
    Ingest all emails from the emails/ directory
    
    Process:
    1. Extract emails
    2. Enrich with metadata
    3. Generate embeddings
    4. Store in Qdrant and Postgres
    """
    logger.info("📥 Starting email ingestion process...")
    try:
        # Check if already ingested
        collection_info = vector_store.get_collection_info()
        existing_count = collection_info.get('points_count', 0)
        
        if existing_count > 0 and not request.force_reingest:
            logger.info(f"⏭️  Skipping ingestion - {existing_count} emails already indexed")
            return IngestResponse(
                status="skipped",
                emails_processed=existing_count,
                message="Emails already ingested. Use force_reingest=true to re-ingest."
            )
        
        logger.info("🔍 Finding email files...")
        # Find email files
        emails_dir = Path("/app/emails")
        if not emails_dir.exists():
            emails_dir = Path("emails")  # For local testing
        
        email_files = sorted(emails_dir.glob("email_*.txt"))
        
        if not email_files:
            logger.error("❌ No email files found")
            raise HTTPException(status_code=404, detail="No email files found")
        
        logger.info(f"📧 Found {len(email_files)} email files")
        
        # Create collection
        logger.info("🔧 Creating/recreating Qdrant collection...")
        vector_store.create_collection(embedder.get_embedding_dim())
        
        # Process emails in batches
        logger.info("🔄 Extracting and enriching emails...")
        enriched_emails = []
        embedding_texts = []
        
        for i, email_file in enumerate(email_files, 1):
            if i % 10 == 0:
                logger.info(f"   Processed {i}/{len(email_files)} emails...")
            
            # Extract
            email = extractor.extract_from_file(email_file)
            
            # Enrich
            enriched = enricher.enrich(email)
            enriched_emails.append(enriched)
            embedding_texts.append(enriched['embedding_text'])
            
            # Store metadata in Postgres
            postgres.store_email_metadata(enriched)
        
        # Generate embeddings in batch
        logger.info(f"🧠 Generating embeddings for {len(embedding_texts)} emails...")
        embeddings = embedder.embed_batch(embedding_texts, batch_size=32)
        
        # Store in Qdrant
        logger.info("💾 Storing embeddings in Qdrant...")
        vector_store.upsert_emails(enriched_emails, embeddings)
        
        logger.info(f"✅ Successfully ingested {len(email_files)} emails")
        return IngestResponse(
            status="success",
            emails_processed=len(email_files),
            message=f"Successfully ingested {len(email_files)} emails"
        )
        
    except Exception as e:
        logger.error(f"❌ Ingestion failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


@app.post("/query", response_model=QueryResponse)
async def query_emails(request: QueryRequest):
    """
    Query the email database
    
    Process:
    1. Retrieve relevant emails using semantic search
    2. Optionally rerank results
    3. Generate answer using LLM
    4. Log query
    """
    start_time = time.time()
    logger.info(f"🔍 New query: '{request.query}'")
    
    try:
        # Initialize generator with API key if provided
        provider = "openai" if request.openai_api_key else "ollama"
        logger.info(f"🤖 Using LLM provider: {provider}")
        generator = Generator(openai_api_key=request.openai_api_key)
        
        # Retrieve emails
        # For reranking, retrieve 2x top_k then rerank down to top_k
        initial_k = (request.top_k * 2) if request.use_reranking and request.top_k else request.top_k
        logger.info(f"📊 Retrieving top {initial_k or 'auto'} emails from vector store...")
        retrieved_emails = retriever.retrieve(request.query, top_k=initial_k)
        
        # Determine actual top_k used
        if request.top_k is None:
            top_k_used = retriever._detect_top_k(request.query)
            logger.info(f"🎯 Auto-detected top_k: {top_k_used}")
            if request.use_reranking:
                retrieved_emails = retrieved_emails[:top_k_used * 2]
        else:
            top_k_used = request.top_k
        
        logger.info(f"✅ Retrieved {len(retrieved_emails)} emails")
        
        # Get complexity explanation
        complexity_explanation = retriever.get_complexity_explanation(request.query, top_k_used)
        
        # Rerank if requested
        if request.use_reranking and len(retrieved_emails) > 0:
            logger.info(f"🔄 Reranking {len(retrieved_emails)} emails to top {top_k_used}...")
            retrieved_emails = reranker.rerank(request.query, retrieved_emails, top_k=top_k_used)
            logger.info("✅ Reranking complete")
        
        # Generate answer
        logger.info(f"💬 Generating answer with {provider}...")
        result = generator.generate(request.query, retrieved_emails)
        
        # Calculate response time
        response_time_ms = (time.time() - start_time) * 1000
        logger.info(f"⏱️  Total response time: {response_time_ms:.0f}ms")
        
        # Log query
        postgres.log_query({
            'query_text': request.query,
            'top_k': top_k_used,
            'num_results_retrieved': len(retrieved_emails),
            'num_results_reranked': len(retrieved_emails) if request.use_reranking else 0,
            'response_time_ms': response_time_ms,
            'llm_provider': result['provider']
        })
        
        logger.info(f"✅ Query completed successfully")
        return QueryResponse(
            answer=result['answer'],
            retrieved_emails=retrieved_emails,
            provider=result['provider'],
            top_k_used=top_k_used,
            complexity_explanation=complexity_explanation,
            response_time_ms=response_time_ms
        )
        
    except Exception as e:
        logger.error(f"❌ Query failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

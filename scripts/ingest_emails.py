#!/usr/bin/env python3
"""Bulk Email Ingestion Script - Loads all emails into the system"""
import sys
import os
from pathlib import Path
import time

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.extractor import EmailExtractor
from src.ingestion.chunker import EmailChunker
from src.ingestion.enricher import EmailEnricher
from src.embedding.embedder import Embedder
from src.db.postgres import PostgresManager
from src.db.vector_store import VectorStore


def ingest_emails(emails_dir: str, batch_size: int = 10):
    """
    Ingest all emails from directory
    
    Args:
        emails_dir: Directory containing email .txt files
        batch_size: Number of emails to process in each batch
    """
    print("🚀 Starting bulk email ingestion...")
    print(f"📁 Source directory: {emails_dir}\n")
    
    start_time = time.time()
    
    # Initialize components
    print("🔧 Initializing components...")
    extractor = EmailExtractor()
    chunker = EmailChunker()
    enricher = EmailEnricher()
    embedder = Embedder(model_name='all-MiniLM-L6-v2')
    
    # Initialize databases
    host = os.getenv('POSTGRES_HOST', 'localhost')
    db = os.getenv('POSTGRES_DB', 'email_rag')
    user = os.getenv('POSTGRES_USER', 'raguser')
    password = os.getenv('POSTGRES_PASSWORD', 'ragpassword')
    connection_string = f'postgresql://{user}:{password}@{host}:5433/{db}'
    postgres_db = PostgresManager(connection_string=connection_string
    )
    
    vector_store = VectorStore(
        host=os.getenv("QDRANT_HOST", "localhost"),
        port=int(os.getenv("QDRANT_PORT", 6333)),
    )
    
    # Create collection
    vector_store.create_collection(vector_size=embedder.get_dimension())
    
    print("✓ Components initialized\n")
    
    # Find all email files
    email_files = sorted(Path(emails_dir).glob("email_*.txt"))
    total_files = len(email_files)
    
    if total_files == 0:
        print(f"❌ No email files found in {emails_dir}")
        return
    
    print(f"📧 Found {total_files} emails to ingest\n")
    
    # Process in batches
    ingested = 0
    errors = []
    batch_chunks = []
    
    for idx, email_file in enumerate(email_files, 1):
        try:
            # Extract
            email_data = extractor.extract_from_file(str(email_file))
            email_id = extractor.extract_email_id(str(email_file))
            email_data['email_id'] = email_id
            
            # Chunk
            chunks = chunker.chunk_email(email_data)
            
            # Enrich
            enriched_chunks = [enricher.enrich_chunk(chunk) for chunk in chunks]
            
            # Add to batch
            batch_chunks.extend(enriched_chunks)
            
            # Process batch when it reaches batch_size or last file
            if len(batch_chunks) >= batch_size or idx == total_files:
                # Embed batch
                embedded_chunks = embedder.embed_chunks(batch_chunks)
                
                # Store in Qdrant
                vector_store.insert_batch(embedded_chunks)
                
                # Store in Postgres
                for chunk in embedded_chunks:
                    postgres_db.insert_email(chunk)
                
                ingested += len(batch_chunks)
                print(f"✓ Processed {ingested}/{total_files} emails ({(ingested/total_files)*100:.1f}%)")
                
                # Clear batch
                batch_chunks = []
            
        except Exception as e:
            error_msg = f"{email_file.name}: {str(e)}"
            errors.append(error_msg)
            print(f"✗ Error: {error_msg}")
    
    # Summary
    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"✅ Ingestion Complete!")
    print(f"{'='*60}")
    print(f"📊 Summary:")
    print(f"   • Total files: {total_files}")
    print(f"   • Successfully ingested: {ingested}")
    print(f"   • Errors: {len(errors)}")
    print(f"   • Time elapsed: {elapsed:.2f}s")
    print(f"   • Average: {elapsed/total_files:.2f}s per email")
    
    if errors:
        print(f"\n⚠️  Errors encountered:")
        for error in errors[:10]:  # Show first 10 errors
            print(f"   • {error}")
        if len(errors) > 10:
            print(f"   ... and {len(errors) - 10} more")
    
    # Verify storage
    print(f"\n📦 Vector Store Info:")
    info = vector_store.get_collection_info()
    print(f"   • Collection: {info['name']}")
    print(f"   • Points: {info['points_count']}")
    print(f"   • Status: {info['status']}")
    
    print(f"\n✓ All emails are now searchable!")
    
    # Close connections
    postgres_db.close()


if __name__ == "__main__":
    # Get emails directory from command line or use default
    if len(sys.argv) > 1:
        emails_dir = sys.argv[1]
    else:
        # Default to ../emails relative to project root
        project_root = Path(__file__).parent.parent
        emails_dir = str(project_root / "emails")
    
    if not Path(emails_dir).exists():
        print(f"❌ Error: Directory not found: {emails_dir}")
        sys.exit(1)
    
    ingest_emails(emails_dir)

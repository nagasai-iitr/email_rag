"""
Qdrant Vector Store Manager
Handles vector storage and similarity search
"""

import os
from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
import numpy as np


class VectorStore:
    """Manager for Qdrant vector database operations"""
    
    COLLECTION_NAME = "emails"
    
    def __init__(self, host: Optional[str] = None, port: Optional[int] = None):
        """
        Initialize Qdrant vector store
        
        Args:
            host: Qdrant host (default: from env or localhost)
            port: Qdrant port (default: from env or 6333)
        """
        if host is None:
            host = os.getenv('QDRANT_HOST', 'localhost')
        if port is None:
            port = int(os.getenv('QDRANT_PORT', '6333'))
        
        self.client = QdrantClient(host=host, port=port)
        self.collection_name = self.COLLECTION_NAME
    
    def create_collection(self, vector_size: int) -> None:
        """
        Create or recreate the collection
        
        Args:
            vector_size: Dimension of vectors to store
        """
        # Check if collection exists
        collections = self.client.get_collections().collections
        collection_names = [col.name for col in collections]
        
        if self.collection_name in collection_names:
            # Delete existing collection
            self.client.delete_collection(self.collection_name)
        
        # Create new collection
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE  # Cosine similarity for semantic search
            )
        )
    
    def upsert_emails(self, emails: List[Dict[str, Any]], embeddings: np.ndarray) -> None:
        """
        Insert or update emails with their embeddings
        
        Args:
            emails: List of email dictionaries with metadata
            embeddings: Array of embeddings (shape: [num_emails, embedding_dim])
        """
        points = []
        
        for i, email in enumerate(emails):
            point = PointStruct(
                id=hash(email['email_id']) % (10 ** 10),  # Convert string ID to int
                vector=embeddings[i].tolist(),
                payload={
                    'email_id': email['email_id'],
                    'subject': email['subject'],
                    'sender_name': email['sender_name'],
                    'sender_email': email['sender_email'],
                    'receiver_name': email['receiver_name'],
                    'receiver_email': email['receiver_email'],
                    'body': email['body'],
                    'description': email['description'],
                    'topics': email['topics'],
                    'word_count': email['word_count'],
                    'has_question': email['has_question'],
                    'urgency_level': email['urgency_level']
                }
            )
            points.append(point)
        
        # Upsert in batches
        batch_size = 100
        for i in range(0, len(points), batch_size):
            batch = points[i:i + batch_size]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch
            )
    
    def search(self, query_vector: np.ndarray, top_k: int = 10, 
               filter_dict: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Search for similar emails
        
        Args:
            query_vector: Query embedding vector
            top_k: Number of results to return
            filter_dict: Optional filters (e.g., {'topics': 'budget'})
            
        Returns:
            List of search results with scores and metadata
        """
        # Build filter if provided
        query_filter = None
        if filter_dict:
            conditions = []
            for key, value in filter_dict.items():
                conditions.append(
                    FieldCondition(
                        key=key,
                        match=MatchValue(value=value)
                    )
                )
            if conditions:
                query_filter = Filter(must=conditions)
        
        # Search
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector.tolist(),
            limit=top_k,
            query_filter=query_filter
        )
        
        # Format results
        formatted_results = []
        for result in results:
            formatted_results.append({
                'email_id': result.payload['email_id'],
                'score': result.score,
                'subject': result.payload['subject'],
                'sender_name': result.payload['sender_name'],
                'sender_email': result.payload['sender_email'],
                'receiver_name': result.payload['receiver_name'],
                'receiver_email': result.payload['receiver_email'],
                'body': result.payload['body'],
                'description': result.payload['description'],
                'topics': result.payload['topics'],
                'word_count': result.payload['word_count'],
                'has_question': result.payload['has_question'],
                'urgency_level': result.payload['urgency_level']
            })
        
        return formatted_results
    
    def get_collection_info(self) -> Dict[str, Any]:
        """Get information about the collection"""
        try:
            info = self.client.get_collection(self.collection_name)
            return {
                'name': info.name,
                'vectors_count': info.vectors_count,
                'points_count': info.points_count,
                'status': info.status
            }
        except Exception as e:
            return {
                'error': str(e),
                'exists': False
            }

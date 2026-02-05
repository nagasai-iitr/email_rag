"""
Retriever
Handles semantic search and query complexity analysis
"""

import re
from typing import List, Dict, Any, Optional
from ..embedding.embedder import Embedder
from ..db.vector_store import VectorStore


class Retriever:
    """Retrieve relevant emails using semantic search"""
    
    def __init__(self, embedder: Embedder, vector_store: VectorStore):
        """
        Initialize retriever
        
        Args:
            embedder: Embedder instance for query encoding
            vector_store: Vector store for similarity search
        """
        self.embedder = embedder
        self.vector_store = vector_store
    
    def retrieve(self, query: str, top_k: Optional[int] = None, 
                 filter_dict: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Retrieve relevant emails for a query
        
        Args:
            query: User query string
            top_k: Number of results to retrieve (if None, auto-detect based on complexity)
            filter_dict: Optional metadata filters
            
        Returns:
            List of retrieved emails with scores
        """
        # Detect query complexity and adjust top_k
        if top_k is None:
            top_k = self._detect_top_k(query)
        
        # Embed query
        query_vector = self.embedder.embed_text(query)
        
        # Search vector store
        results = self.vector_store.search(
            query_vector=query_vector,
            top_k=top_k,
            filter_dict=filter_dict
        )
        
        return results
    
    def _detect_top_k(self, query: str) -> int:
        """
        Detect appropriate top_k based on query complexity
        
        Args:
            query: User query
            
        Returns:
            Recommended top_k value
            
        Decision logic:
        - Simple queries (who, what, when): k=5
        - Complex queries (why, how, explain): k=10
        - Aggregate queries (all, summarize, list): k=15
        - Default: k=10
        """
        query_lower = query.lower()
        
        # Aggregate/comprehensive queries
        aggregate_patterns = ['all', 'every', 'summarize', 'summary', 'list', 'overview']
        if any(pattern in query_lower for pattern in aggregate_patterns):
            return 15
        
        # Complex analytical queries
        complex_patterns = ['why', 'how', 'explain', 'analyze', 'compare', 'difference']
        if any(pattern in query_lower for pattern in complex_patterns):
            return 10
        
        # Simple factual queries
        simple_patterns = ['who', 'what', 'when', 'where', 'which']
        if any(pattern in query_lower for pattern in simple_patterns):
            return 5
        
        # Check query length as complexity indicator
        word_count = len(query.split())
        if word_count > 15:
            return 12
        elif word_count > 10:
            return 10
        else:
            return 8
    
    def get_complexity_explanation(self, query: str, top_k: int) -> str:
        """
        Get explanation of why a certain top_k was chosen
        
        Args:
            query: User query
            top_k: Selected top_k value
            
        Returns:
            Explanation string
        """
        query_lower = query.lower()
        
        if top_k >= 15:
            return "Comprehensive query detected - retrieving more contexts for complete answer"
        elif top_k >= 10:
            return "Complex analytical query - retrieving sufficient context for detailed answer"
        elif top_k <= 5:
            return "Simple factual query - retrieving focused results"
        else:
            return "Standard query - retrieving balanced context"


from typing import Optional

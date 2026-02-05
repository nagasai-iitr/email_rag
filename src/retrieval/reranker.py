"""
Reranker
Cross-encoder reranking for improved relevance
"""

from typing import List, Dict, Any
from sentence_transformers import CrossEncoder
import numpy as np


class Reranker:
    """Rerank retrieved results using cross-encoder"""
    
    def __init__(self, model_name: str = 'cross-encoder/ms-marco-MiniLM-L-6-v2'):
        """
        Initialize reranker with cross-encoder model
        
        Args:
            model_name: HuggingFace cross-encoder model
                       Default: ms-marco-MiniLM-L-6-v2 (fast, good for search)
        """
        self.model_name = model_name
        self.model = CrossEncoder(model_name)
    
    def rerank(self, query: str, results: List[Dict[str, Any]], 
               top_k: int = 10) -> List[Dict[str, Any]]:
        """
        Rerank results using cross-encoder
        
        Args:
            query: User query
            results: List of retrieved results
            top_k: Number of top results to return after reranking
            
        Returns:
            Reranked results with updated scores
            
        Process:
        1. Create query-document pairs
        2. Score each pair with cross-encoder
        3. Sort by cross-encoder score
        4. Return top_k
        """
        if not results:
            return []
        
        # Create pairs of (query, document)
        pairs = []
        for result in results:
            # Combine subject and body for scoring
            doc_text = f"{result['subject']}. {result['body']}"
            pairs.append([query, doc_text])
        
        # Score all pairs
        scores = self.model.predict(pairs)
        
        # Add reranker scores to results
        for i, result in enumerate(results):
            result['rerank_score'] = float(scores[i])
            result['original_score'] = result['score']  # Keep original vector similarity
        
        # Sort by rerank score
        reranked = sorted(results, key=lambda x: x['rerank_score'], reverse=True)
        
        # Return top_k
        return reranked[:top_k]
    
    def get_reranking_stats(self, original_results: List[Dict[str, Any]], 
                           reranked_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Get statistics about reranking impact
        
        Args:
            original_results: Results before reranking
            reranked_results: Results after reranking
            
        Returns:
            Dictionary with statistics
        """
        # Calculate how many positions changed
        original_ids = [r['email_id'] for r in original_results[:len(reranked_results)]]
        reranked_ids = [r['email_id'] for r in reranked_results]
        
        position_changes = sum(1 for i in range(len(reranked_ids)) 
                             if original_ids[i] != reranked_ids[i])
        
        return {
            'total_results': len(reranked_results),
            'position_changes': position_changes,
            'change_percentage': (position_changes / len(reranked_results) * 100) if reranked_results else 0
        }

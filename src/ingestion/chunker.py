"""Chunking Module - Handles document chunking strategy"""
from typing import List, Dict


class EmailChunker:
    """
    Chunks email documents for embedding.
    
    Strategy: Since emails are ~100-150 words, we treat each email as a single chunk.
    This preserves complete context and simplifies the pipeline.
    """
    
    def __init__(self, max_words: int = 200):
        """
        Initialize chunker
        
        Args:
            max_words: Maximum words per chunk (currently not used for splitting,
                      but kept for future extensibility)
        """
        self.max_words = max_words
    
    def chunk_email(self, email_data: Dict[str, str]) -> List[Dict[str, str]]:
        """
        Create chunks from email data.
        
        Current strategy: One email = One chunk
        
        Args:
            email_data: Dictionary with email fields
            
        Returns:
            List of chunks (currently always single chunk)
        """
        # Combine subject and body for the chunk content
        chunk_text = f"{email_data['subject']}\n\n{email_data['body']}"
        
        # Create single chunk with all metadata
        chunk = {
            'text': chunk_text,
            'subject': email_data['subject'],
            'from_name': email_data['from_name'],
            'from_email': email_data['from_email'],
            'to_name': email_data['to_name'],
            'to_email': email_data['to_email'],
            'body': email_data['body'],
            'source_file': email_data.get('source_file', 'unknown'),
            'word_count': len(chunk_text.split())
        }
        
        return [chunk]
    
    def should_split(self, text: str) -> bool:
        """
        Determine if text should be split into multiple chunks
        
        Currently returns False as emails are small enough to be single chunks
        """
        word_count = len(text.split())
        return word_count > self.max_words

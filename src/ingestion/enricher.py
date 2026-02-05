"""
Email Enricher
Adds metadata and generates descriptions for email chunks
"""

import re
from typing import Dict, Any, Optional
from .extractor import Email


class EmailEnricher:
    """Enrich emails with metadata and generated descriptions"""
    
    # Topic keywords for classification
    TOPIC_KEYWORDS = {
        'project_update': ['project', 'progress', 'update', 'milestone', 'development', 'status'],
        'meeting': ['meeting', 'schedule', 'discuss', 'agenda', 'call'],
        'budget': ['budget', 'cost', 'expense', 'financial', 'approval', 'funding'],
        'technical': ['technical', 'issue', 'error', 'system', 'bug', 'problem'],
        'client': ['client', 'customer', 'feedback', 'satisfaction'],
        'announcement': ['announce', 'team', 'changes', 'restructure'],
        'deadline': ['deadline', 'extension', 'delay', 'due date'],
        'training': ['training', 'workshop', 'development', 'learning'],
        'vendor': ['vendor', 'supplier', 'proposal', 'contract'],
        'review': ['review', 'performance', 'evaluation', 'assessment']
    }
    
    def enrich(self, email: Email) -> Dict[str, Any]:
        """
        Enrich email with metadata and description
        
        Args:
            email: Extracted email object
            
        Returns:
            Dictionary with enriched data
        """
        # Classify topic
        topics = self._classify_topics(email)
        
        # Generate description
        description = self._generate_description(email, topics)
        
        # Extract key information
        word_count = len(email.body.split())
        has_question = self._contains_question(email.body)
        urgency_level = self._detect_urgency(email.body)
        
        # Create enriched metadata
        enriched = {
            'email_id': email.email_id,
            'subject': email.subject,
            'sender_name': email.sender_name,
            'sender_email': email.sender_email,
            'receiver_name': email.receiver_name,
            'receiver_email': email.receiver_email,
            'body': email.body,
            'raw_text': email.raw_text,
            
            # Enriched metadata
            'description': description,
            'topics': topics,
            'word_count': word_count,
            'has_question': has_question,
            'urgency_level': urgency_level,
            
            # For embedding
            'embedding_text': self._create_embedding_text(email),
        }
        
        return enriched
    
    def _classify_topics(self, email: Email) -> list[str]:
        """
        Classify email into topics based on keywords
        
        Returns:
            List of matching topics
        """
        text = (email.subject + " " + email.body).lower()
        matched_topics = []
        
        for topic, keywords in self.TOPIC_KEYWORDS.items():
            if any(keyword in text for keyword in keywords):
                matched_topics.append(topic)
        
        return matched_topics if matched_topics else ['general']
    
    def _generate_description(self, email: Email, topics: list[str]) -> str:
        """
        Generate a concise description of the email
        
        Args:
            email: Email object
            topics: Classified topics
            
        Returns:
            Description string
        """
        # Extract first sentence or first 100 characters
        sentences = re.split(r'[.!?]+', email.body)
        first_sentence = sentences[0].strip() if sentences else email.body[:100]
        
        # Create description
        topic_str = ", ".join(topics) if topics else "general"
        description = f"Email about {topic_str} from {email.sender_name} to {email.receiver_name}. "
        description += f"Subject: {email.subject}. "
        description += f"Content preview: {first_sentence[:150]}..."
        
        return description
    
    def _contains_question(self, text: str) -> bool:
        """Check if email contains questions"""
        question_indicators = ['?', 'please', 'could you', 'would you', 'can you', 'let me know']
        text_lower = text.lower()
        return any(indicator in text_lower for indicator in question_indicators)
    
    def _detect_urgency(self, text: str) -> str:
        """
        Detect urgency level of email
        
        Returns:
            'high', 'medium', or 'low'
        """
        text_lower = text.lower()
        
        high_urgency = ['urgent', 'asap', 'immediately', 'critical', 'emergency']
        medium_urgency = ['soon', 'quickly', 'timely', 'important']
        
        if any(word in text_lower for word in high_urgency):
            return 'high'
        elif any(word in text_lower for word in medium_urgency):
            return 'medium'
        else:
            return 'low'
    
    def _create_embedding_text(self, email: Email) -> str:
        """
        Create optimized text for embedding
        Combines subject, metadata, and body with proper weighting
        
        STRATEGY: Include metadata IN the embedding text so semantic search
        naturally picks up queries about topics, senders, etc.
        
        Args:
            email: Email object
            
        Returns:
            Text optimized for embedding with metadata
        """
        # Classify topics first
        topics = self._classify_topics(email)
        topic_str = ", ".join(topics) if topics else "general"
        
        # Create metadata-enriched embedding text
        # Format: [Metadata Context] + [Subject (2x)] + [Body]
        metadata_context = (
            f"Email from {email.sender_name} to {email.receiver_name}. "
            f"Topics: {topic_str}. "
        )
        
        # Weight subject higher by repeating it (2x weight in semantic search)
        return f"{metadata_context}{email.subject}. {email.subject}. {email.body}"

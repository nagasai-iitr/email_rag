"""
PostgreSQL Database Manager
Handles metadata storage and query logging
"""

import os
from datetime import datetime
from typing import Dict, Any, List, Optional
from sqlalchemy import create_engine, Column, String, Integer, DateTime, Boolean, Float, JSON, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session

Base = declarative_base()


class EmailMetadata(Base):
    """Email metadata table"""
    __tablename__ = 'email_metadata'
    
    email_id = Column(String, primary_key=True)
    subject = Column(String)
    sender_name = Column(String)
    sender_email = Column(String)
    receiver_name = Column(String)
    receiver_email = Column(String)
    description = Column(Text)
    topics = Column(JSON)  # List of topics
    word_count = Column(Integer)
    has_question = Column(Boolean)
    urgency_level = Column(String)
    ingested_at = Column(DateTime, default=datetime.utcnow)


class QueryLog(Base):
    """Query logs table"""
    __tablename__ = 'query_logs'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    query_text = Column(Text)
    top_k = Column(Integer)
    num_results_retrieved = Column(Integer)
    num_results_reranked = Column(Integer)
    response_time_ms = Column(Float)
    llm_provider = Column(String)  # 'openai' or 'ollama'
    created_at = Column(DateTime, default=datetime.utcnow)
    query_metadata = Column(JSON)  # Additional metadata


class PostgresManager:
    """Manager for PostgreSQL operations"""
    
    def __init__(self, connection_string: Optional[str] = None):
        """
        Initialize PostgreSQL manager
        
        Args:
            connection_string: PostgreSQL connection string
                             If None, reads from environment variables
        """
        if connection_string is None:
            host = os.getenv('POSTGRES_HOST', 'localhost')
            db = os.getenv('POSTGRES_DB', 'email_rag')
            user = os.getenv('POSTGRES_USER', 'raguser')
            password = os.getenv('POSTGRES_PASSWORD', 'ragpassword')
            connection_string = f'postgresql://{user}:{password}@{host}:5432/{db}'
        
        self.engine = create_engine(connection_string)
        self.SessionLocal = sessionmaker(bind=self.engine)
        
        # Create tables
        Base.metadata.create_all(self.engine)
    
    def get_session(self) -> Session:
        """Get a new database session"""
        return self.SessionLocal()
    
    def store_email_metadata(self, email_data: Dict[str, Any]) -> None:
        """
        Store email metadata
        
        Args:
            email_data: Dictionary with email metadata
        """
        session = self.get_session()
        try:
            metadata = EmailMetadata(
                email_id=email_data['email_id'],
                subject=email_data['subject'],
                sender_name=email_data['sender_name'],
                sender_email=email_data['sender_email'],
                receiver_name=email_data['receiver_name'],
                receiver_email=email_data['receiver_email'],
                description=email_data['description'],
                topics=email_data['topics'],
                word_count=email_data['word_count'],
                has_question=email_data['has_question'],
                urgency_level=email_data['urgency_level']
            )
            session.merge(metadata)  # Use merge to handle duplicates
            session.commit()
        finally:
            session.close()
    
    def log_query(self, query_data: Dict[str, Any]) -> None:
        """
        Log a query
        
        Args:
            query_data: Dictionary with query information
        """
        session = self.get_session()
        try:
            log = QueryLog(
                query_text=query_data['query_text'],
                top_k=query_data.get('top_k'),
                num_results_retrieved=query_data.get('num_results_retrieved'),
                num_results_reranked=query_data.get('num_results_reranked'),
                response_time_ms=query_data.get('response_time_ms'),
                llm_provider=query_data.get('llm_provider'),
                metadata=query_data.get('metadata', {})
            )
            session.add(log)
            session.commit()
        finally:
            session.close()
    
    def get_email_metadata(self, email_id: str) -> Optional[Dict[str, Any]]:
        """Get metadata for a specific email"""
        session = self.get_session()
        try:
            metadata = session.query(EmailMetadata).filter_by(email_id=email_id).first()
            if metadata:
                return {
                    'email_id': metadata.email_id,
                    'subject': metadata.subject,
                    'sender_name': metadata.sender_name,
                    'sender_email': metadata.sender_email,
                    'receiver_name': metadata.receiver_name,
                    'receiver_email': metadata.receiver_email,
                    'description': metadata.description,
                    'topics': metadata.topics,
                    'word_count': metadata.word_count,
                    'has_question': metadata.has_question,
                    'urgency_level': metadata.urgency_level
                }
            return None
        finally:
            session.close()
    
    def get_stats(self) -> Dict[str, Any]:
        """Get database statistics"""
        session = self.get_session()
        try:
            total_emails = session.query(EmailMetadata).count()
            total_queries = session.query(QueryLog).count()
            
            return {
                'total_emails': total_emails,
                'total_queries': total_queries
            }
        finally:
            session.close()

"""
Generator
Generates answers using LLM with retrieved context
"""

import os
from typing import List, Dict, Any, Optional
import httpx
from openai import OpenAI


class Generator:
    """Generate answers using LLM (OpenAI or Ollama)"""
    
    def __init__(self, openai_api_key: Optional[str] = None):
        """
        Initialize generator
        
        Args:
            openai_api_key: OpenAI API key (if None, will use Ollama)
        """
        self.openai_api_key = openai_api_key
        self.openai_client = None
        self.ollama_base_url = f"http://{os.getenv('OLLAMA_HOST', 'localhost')}:{os.getenv('OLLAMA_PORT', '11434')}"
        
        if openai_api_key:
            self.openai_client = OpenAI(api_key=openai_api_key)
            self.provider = 'openai'
        else:
            self.provider = 'ollama'
    
    def generate(self, query: str, retrieved_emails: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Generate answer using retrieved emails as context
        
        Args:
            query: User query
            retrieved_emails: List of retrieved email documents
            
        Returns:
            Dictionary with answer and metadata
        """
        # Build context from retrieved emails
        context = self._build_context(retrieved_emails)
        
        # Build prompt
        prompt = self._build_prompt(query, context)
        
        # Generate answer
        if self.provider == 'openai':
            answer = self._generate_openai(prompt)
        else:
            answer = self._generate_ollama(prompt)
        
        return {
            'answer': answer,
            'context_emails': retrieved_emails,
            'provider': self.provider
        }
    
    def _build_context(self, emails: List[Dict[str, Any]]) -> str:
        """
        Build context string from retrieved emails with metadata
        
        Args:
            emails: List of email dictionaries
            
        Returns:
            Formatted context string with metadata
        """
        context_parts = []
        
        for i, email in enumerate(emails, 1):
            topics_str = ", ".join(email.get('topics', [])) if email.get('topics') else 'general'
            score_info = f"Relevance: {email.get('rerank_score', email.get('score', 0)):.3f}"
            
            context_parts.append(f"""
Email {i} (ID: {email['email_id']}, {score_info}):
Subject: {email['subject']}
From: {email['sender_name']} <{email['sender_email']}>
To: {email['receiver_name']} <{email['receiver_email']}>
Topics: {topics_str}
Urgency: {email.get('urgency_level', 'normal')}
Word Count: {email.get('word_count', 0)} words

Content:
{email['body']}
---
""")
        
        return "\n".join(context_parts)
    
    def _build_prompt(self, query: str, context: str) -> str:
        """
        Build RAG prompt with query and context
        
        Args:
            query: User query
            context: Retrieved context
            
        Returns:
            Complete prompt string
        """
        prompt = f"""You are a helpful AI assistant specialized in analyzing and answering questions about emails.

You have been provided with relevant emails retrieved from a database. Each email includes metadata (topics, sender, receiver, urgency) and content.

=== RETRIEVED EMAILS ===
{context}

=== USER QUESTION ===
{query}

=== INSTRUCTIONS ===
1. Answer based ONLY on the information in the retrieved emails above
2. Use metadata (topics, urgency, sender/receiver) to provide context-aware answers
3. ALWAYS cite Email IDs when referencing specific information (e.g., "According to Email 1...")
4. If multiple emails are relevant, synthesize information coherently
5. If the information is NOT in the provided emails, explicitly state: "The provided emails do not contain information about..."
6. Be concise yet comprehensive - aim for 2-4 sentences unless more detail is needed
7. If emails show patterns or trends, highlight them

=== ANSWER ==="""
        
        return prompt
    
    def _generate_openai(self, prompt: str, model: str = 'gpt-3.5-turbo') -> str:
        """
        Generate answer using OpenAI API
        
        Args:
            prompt: Complete prompt
            model: OpenAI model name
            
        Returns:
            Generated answer
        """
        try:
            response = self.openai_client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that answers questions based on provided email context."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=500
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error generating answer with OpenAI: {str(e)}"
    
    def _generate_ollama(self, prompt: str, model: str = 'llama3') -> str:
        """
        Generate answer using Ollama
        
        Args:
            prompt: Complete prompt
            model: Ollama model name
            
        Returns:
            Generated answer
        """
        try:
            # Very long timeout for llama3 - it's extremely slow on CPU (can take 2-3 minutes)
            with httpx.Client(timeout=600.0) as client:
                response = client.post(
                    f"{self.ollama_base_url}/api/generate",
                    json={
                        "model": model,
                        "prompt": prompt,
                        "stream": False
                    }
                )
                
                if response.status_code == 200:
                    return response.json()['response']
                else:
                    return f"Error: Ollama returned status {response.status_code}. Make sure Ollama is running and llama3 model is pulled."
        except httpx.TimeoutException:
            return "Error: Ollama request timed out after 10 minutes. The query might be too complex. Try using OpenAI API key for faster responses."
        except Exception as e:
            return f"Error connecting to Ollama: {str(e)}. Make sure Ollama service is running and has llama3 model pulled."
    
    def update_api_key(self, api_key: Optional[str]) -> None:
        """
        Update OpenAI API key and switch provider
        
        Args:
            api_key: New API key (None to switch to Ollama)
        """
        self.openai_api_key = api_key
        if api_key:
            self.openai_client = OpenAI(api_key=api_key)
            self.provider = 'openai'
        else:
            self.openai_client = None
            self.provider = 'ollama'

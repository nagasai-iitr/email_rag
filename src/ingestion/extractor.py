"""
Email Extractor
Parses email files and extracts structured information
"""

import re
from dataclasses import dataclass
from typing import Optional
from pathlib import Path


@dataclass
class Email:
    """Structured email data"""
    email_id: str
    subject: str
    sender_name: str
    sender_email: str
    receiver_name: str
    receiver_email: str
    body: str
    raw_text: str
    

class EmailExtractor:
    """Extract structured data from email files"""
    
    def __init__(self):
        self.email_pattern = re.compile(r'<(.+?)>')
        
    def extract_from_file(self, file_path: Path) -> Email:
        """
        Extract email data from a .txt file
        
        Args:
            file_path: Path to email file
            
        Returns:
            Email object with extracted data
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
            
        return self.extract_from_text(content, file_path.stem)
    
    def extract_from_text(self, text: str, email_id: str) -> Email:
        """
        Extract email data from text content
        
        Args:
            text: Raw email text
            email_id: Unique identifier for the email
            
        Returns:
            Email object with extracted data
        """
        lines = text.strip().split('\n')
        
        # Extract subject
        subject = self._extract_field(lines, 'Subject:')
        
        # Extract sender
        sender_line = self._extract_field(lines, 'From:')
        sender_name, sender_email = self._parse_email_line(sender_line)
        
        # Extract receiver
        receiver_line = self._extract_field(lines, 'To:')
        receiver_name, receiver_email = self._parse_email_line(receiver_line)
        
        # Extract body (everything after the header section)
        body_start = 0
        for i, line in enumerate(lines):
            if line.startswith('To:'):
                body_start = i + 1
                break
        
        # Skip empty lines after headers
        while body_start < len(lines) and not lines[body_start].strip():
            body_start += 1
            
        body = '\n'.join(lines[body_start:]).strip()
        
        return Email(
            email_id=email_id,
            subject=subject,
            sender_name=sender_name,
            sender_email=sender_email,
            receiver_name=receiver_name,
            receiver_email=receiver_email,
            body=body,
            raw_text=text
        )
    
    def _extract_field(self, lines: list[str], field_name: str) -> str:
        """Extract a field value from email lines"""
        for line in lines:
            if line.startswith(field_name):
                return line[len(field_name):].strip()
        return ""
    
    def _parse_email_line(self, line: str) -> tuple[str, str]:
        """
        Parse email line like 'John Doe <john.doe@example.com>'
        
        Returns:
            Tuple of (name, email)
        """
        match = self.email_pattern.search(line)
        if match:
            email = match.group(1)
            name = line[:match.start()].strip()
            return name, email
        return line.strip(), ""

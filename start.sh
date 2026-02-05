#!/bin/bash

# Startup script for Email RAG System
# This script starts all services and initializes Ollama

set -e  # Exit on error

echo "🚀 Starting Email RAG System..."
echo ""

# Check if docker-compose is available
if ! command -v docker-compose &> /dev/null; then
    echo "❌ Error: docker-compose is not installed"
    exit 1
fi

# Start all services
echo "📦 Starting Docker services..."
docker-compose up -d

# Wait for services to be ready
echo "⏳ Waiting for services to be ready..."
sleep 15

# Pull llama3 model in Ollama
echo "🤖 Pulling llama3 model in Ollama (this may take a few minutes)..."
docker exec email_rag_ollama ollama pull llama3 || echo "⚠️  Ollama model pull failed - will retry on first use"

# Check service health
echo ""
echo "🏥 Checking service health..."
if curl -s http://localhost:3000/api/health | python3 -m json.tool > /dev/null 2>&1; then
    echo "✅ Backend is healthy"
else
    echo "⚠️  Backend is starting up..."
fi

echo ""
echo "✅ Setup complete!"
echo ""
echo "📊 Access the application:"
echo "   UI:      http://localhost:3000"
echo "   API:     http://localhost:8000"
echo "   Docs:    http://localhost:8000/docs"
echo ""
echo "🔧 Service URLs:"
echo "   Qdrant:  http://localhost:6333/dashboard"
echo "   Postgres: localhost:5433 (user: raguser, db: email_rag)"
echo ""
echo "📝 Next steps:"
echo "   1. Open http://localhost:3000 in your browser"
echo "   2. Click 'Ingest All Emails' to load the dataset"
echo "   3. Start asking questions!"
echo ""
echo "💡 Tip: Ollama (local LLM) is slow. Enter an OpenAI API key in the UI for faster responses."
echo ""

# Frontend Integration with 2-Shot Backend

This frontend has been successfully adapted to work with the 2-shot backend approach using the `/ask` endpoint.

## Key Changes Made

### 1. Updated API Integration

- **Endpoint**: Changed from multiple endpoints to single `/ask` endpoint
- **Request Format**: Updated to match backend expectations:
  ```json
  {
    "query": "user question",
    "conversation_history": [
      { "role": "user/assistant", "content": "message" }
    ],
    "session_id": "unique_session_id"
  }
  ```

### 2. Response Handling

- **New Component**: Created `TwoShotResponse.tsx` to display:
  - Main answer text
  - Quality metrics (grounding, coverage)
  - Performance timings
  - Source citations with expandable details
- **Response Types**: Handles different response types:
  - `text` with citations (2-shot responses)
  - `product_suggestion` (when products are found)
  - `knowledge_blog` (when blog content is found)

### 3. UI Updates

- **Header**: Added "🚀 2-Shot RAG" indicator
- **Welcome Message**: Updated to mention 2-shot technology
- **Placeholder**: Updated input placeholder text
- **Conversation History**: Properly manages conversation context

### 4. Features

- **Citations**: Expandable source citations with scores
- **Performance Metrics**: Shows timing breakdown (rewrite, retrieve, assemble, generate)
- **Quality Indicators**: Visual indicators for response quality
- **Conversation Context**: Maintains conversation history for better responses

## How to Test

1. **Start the Backend**:

   ```bash
   cd backend
   python -m uvicorn app.api.main:app --reload --host 0.0.0.0 --port 8000
   ```

2. **Test Backend Connection**:

   ```bash
   cd frontend
   node test-backend.js
   ```

3. **Start the Frontend**:

   ```bash
   cd frontend
   npm start
   ```

4. **Test the Integration**:
   - Open http://localhost:3000
   - Ask questions like:
     - "What are some good sofa options for a living room?"
     - "Tell me about home decor trends"
     - "I need curtains for my bedroom"

## Response Format

The frontend now handles the 2-shot backend response format:

```json
{
  "answer": "Main response text",
  "citations": [
    {
      "id": "citation_id",
      "score": 0.85,
      "meta": {
        "title": "Source Title",
        "url": "https://example.com",
        "collection": "blog_chunks_v3",
        "text": "Source content..."
      }
    }
  ],
  "session_id": "session_123",
  "timings": {
    "rewrite_ms": 150,
    "retrieve_ms": 300,
    "assemble_ms": 50,
    "generate_ms": 200,
    "total_ms": 700
  },
  "quality_metrics": {
    "grounding": 0.85,
    "coverage": 0.75,
    "action": "continue"
  }
}
```

## Architecture

The integration follows the 2-shot approach:

1. **Query Rewrite & Routing**: Backend analyzes query and determines retrieval strategy
2. **Multi-Collection Retrieval**: Searches both blog and product collections
3. **Deterministic Assembly**: Combines results without additional LLM calls
4. **Final Generation**: Single LLM call to generate response
5. **Quality Evaluation**: Async evaluation of response quality

This provides fast, accurate responses with full transparency into the retrieval and generation process.

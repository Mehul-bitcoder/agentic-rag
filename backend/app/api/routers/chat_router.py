from __future__ import annotations

from typing import Dict, Any, Optional
from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel

from app.api.controllers.chat_controller import ChatController, ChatRequest, ChatResponse


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequestModel(BaseModel):
    query: str
    conversation_history: list[ChatMessage] = []
    session_id: str = "default"


class ChatResponseModel(BaseModel):
    answer: str
    blogs: list[Dict[str, Any]]
    products: list[Dict[str, Any]]
    session_id: str
    timings: Dict[str, float]
    quality_metrics: Optional[Dict[str, Any]] = None


class ChatRouter:
    """Router for chat-related endpoints."""

    def __init__(self):
        self.controller = ChatController()
        self.router = APIRouter(prefix="/ask", tags=["ask"])
        self._setup_routes()

    def _setup_routes(self):
        """Setup chat routes."""

        @self.router.post("", response_model=ChatResponseModel)
        async def ask_endpoint(
            request: ChatRequestModel, background_tasks: BackgroundTasks
        ) -> ChatResponseModel:
            """
            Main ask endpoint using 2-call hot path approach.

            - **query**: User's question or message
            - **conversation_history**: Previous messages in the conversation
            - **session_id**: Session identifier for conversation tracking
            """
            try:
                # Convert Pydantic models to controller models
                chat_request = ChatRequest(
                    query=request.query,
                    conversation_history=[
                        {"role": msg.role, "content": msg.content}
                        for msg in request.conversation_history
                    ],
                    session_id=request.session_id,
                )

                # Process through controller
                response = await self.controller.chat(chat_request)

                # Convert back to response model with optimized serialization
                response_data = {
                    "answer": response.answer,
                    "blogs": response.blogs,
                    "products": response.products,
                    "session_id": response.session_id,
                    "timings": response.timings,
                    "quality_metrics": response.quality_metrics,
                }

                # Use direct JSON response to avoid Pydantic serialization overhead
                from fastapi.responses import JSONResponse
                from fastapi.background import BackgroundTasks

                # Add background task that runs AFTER response is sent
                background_tasks.add_task(
                    self.controller.summarize_and_store_context,
                    request.session_id,
                    request.conversation_history,
                )

                return JSONResponse(content=response_data)

            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Ask processing failed: {str(e)}")

        @self.router.get("/health")
        async def health_check() -> Dict[str, str]:
            """Health check endpoint for ask service."""
            return {"status": "healthy", "service": "ask"}

        @self.router.get("/info")
        async def ask_info() -> Dict[str, Any]:
            """Get ask service information and capabilities."""
            return {
                "service": "agentic-rag-ask",
                "approach": "2-call-hot-path",
                "capabilities": [
                    "conversational-qa",
                    "multi-collection-retrieval",
                    "semantic-query-expansion",
                    "conversation-aware-routing",
                    "async-quality-evaluation",
                    "session-state-management",
                ],
                "collections": ["blog_chunks_v3", "products_v3"],
                "max_response_time_ms": 8000,
            }

        @self.router.get("/session/{session_id}")
        async def get_session(session_id: str) -> Dict[str, Any]:
            """Get session state and conversation history."""
            try:
                session_state = await self.controller.session_store.read(session_id)
                return {
                    "session_id": session_id,
                    "conversation_history": session_state.get("conversation_history", []),
                    "last_query": session_state.get("last_query"),
                    "last_response": session_state.get("last_response"),
                    "last_timings": session_state.get("last_timings"),
                }
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Failed to get session: {str(e)}")

        @self.router.delete("/session/{session_id}")
        async def clear_session(session_id: str) -> Dict[str, str]:
            """Clear session state and conversation history."""
            try:
                await self.controller.session_store.clear(session_id)
                return {"status": "cleared", "session_id": session_id}
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Failed to clear session: {str(e)}")

    def get_router(self) -> APIRouter:
        """Get the configured router."""
        return self.router

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional
from dataclasses import dataclass

from app.config import get_settings
from app.core.llm.client import LLMClient, Message
from app.core.llm.prompt_renderer import PromptRenderer
from app.core.agents import LLMGenerator, InformationRetriever, ResponseEvaluator
from app.services.conversation_memory import ConversationMemoryManager, MemoryType
from app.services.conversation_state_reducer import ConversationStateReducer
from app.services.category_alias_manager import CategoryAliasManager
import structlog as _structlog


@dataclass(frozen=True)
class ChatRequest:
    query: str
    conversation_history: Optional[List[Dict[str, str]]] = None
    session_id: Optional[str] = None


@dataclass(frozen=True)
class ChatResponse:
    answer: str  # Generic LLM answer (always present)
    blogs: List[Dict[str, Any]]  # Blog citations ONLY (when intent=blogs or mixed)
    products: List[Dict[str, Any]]  # Product data ONLY (when intent=products or mixed)
    session_id: str
    timings: Dict[str, float]
    quality_metrics: Optional[Dict[str, Any]] = None


class ChatController:
    """Controller for chat endpoints using the 2-call hot path approach."""

    def __init__(self):
        self.settings = get_settings()
        self.llm = LLMClient(
            api_key=self.settings.openai.api_key,
            model="gpt-4o-mini",  # Use faster model for generation
            request_timeout_seconds=self.settings.openai.timeout_seconds,
        )
        self.renderer = PromptRenderer(domain=self.settings.domain)
        self.retriever = InformationRetriever()
        self.generator = LLMGenerator(self.llm, self.renderer)
        self.session_store = ConversationMemoryManager(namespace="ask_session")
        self.state_reducer = ConversationStateReducer()
        self.category_manager = CategoryAliasManager()

    def deterministic_assemble(
        self,
        retrieved: List[Dict[str, Any]],
        *,
        token_budget_chars: int = 4000,
        max_items: int = 6,
    ) -> Dict[str, Any]:
        """Deterministic context assembly without LLM calls."""

        def source_id(p: Dict[str, Any]) -> str:
            payload = p.get("payload", {})
            return str(payload.get("source_id") or payload.get("url") or payload.get("path") or "")

        def product_key(p: Dict[str, Any]) -> str:
            """Create unique key for products to avoid duplicates."""
            payload = p.get("payload", {})
            if str(p.get("collection", "")).startswith("products"):
                # Use title + brand + category for product deduplication
                title = str(payload.get("title", "")).strip().lower()
                brand = str(payload.get("brand", "")).strip().lower()
                category = str(payload.get("category", "")).strip().lower()
                return f"{title}|{brand}|{category}"
            return str(payload.get("source_id") or payload.get("url") or payload.get("path") or "")

        taken_sources = set()
        taken_products = set()
        selected: List[Dict[str, Any]] = []
        for item in sorted(retrieved, key=lambda x: float(x.get("score", 0.0)), reverse=True):
            sid = source_id(item)
            pid = product_key(item)

            # Skip duplicates
            if sid and sid in taken_sources:
                continue
            if pid and pid in taken_products:
                continue

            selected.append(item)
            if sid:
                taken_sources.add(sid)
            if pid:
                taken_products.add(pid)
            if len(selected) >= max_items:
                break

        context_parts: List[str] = []
        blogs: List[Dict[str, Any]] = []
        products: List[Dict[str, Any]] = []
        used_ids: List[str] = []
        total_chars = 0

        for item in selected:
            payload = item.get("payload", {})
            text = str(payload.get("text") or payload.get("content") or payload.get("title") or "")
            snippet = text.strip()
            if not snippet:
                continue

            chunk = f"[CID:{item.get('id')}]\n{snippet}\n"
            if total_chars + len(chunk) > token_budget_chars:
                break

            context_parts.append(chunk)

            # Separate blogs and products based on collection
            if str(item.get("collection", "")).startswith("products"):
                # Ultra-optimized product metadata - minimal fields only
                product_meta = {
                    "title": payload.get("title", "")[:100],  # Truncate title
                    "price": payload.get("price", ""),
                    "image_url": payload.get("image_url") or payload.get("product_image"),
                    "description": payload.get("description", "")[
                        :200
                    ],  # Truncate description to 200 chars
                    "category": payload.get("category", "")[:50],  # Truncate category
                    "brand": payload.get("brand", "")[:50],  # Truncate brand
                }

                citation_data = {
                    "id": str(item.get("id")),
                    "score": float(item.get("score", 0.0)),
                    "meta": product_meta,
                }
                products.append(citation_data)
            else:
                # Optimized blog metadata - only essential fields
                blog_meta = {
                    "title": payload.get("title"),
                    "url": payload.get("url"),
                }

                citation_data = {
                    "id": str(item.get("id")),
                    "score": float(item.get("score", 0.0)),
                    "meta": blog_meta,
                }
                blogs.append(citation_data)

            used_ids.append(str(item.get("id")))
            total_chars += len(chunk)

        return {
            "context": "\n\n".join(context_parts),
            "blogs": blogs,
            "products": products,
            "used_ids": used_ids,
            "estimated_tokens": int(total_chars / 3.5),
            "unique_sources": len(taken_sources) if taken_sources else len(used_ids),
        }

    async def chat(self, request: ChatRequest) -> ChatResponse:
        """Main chat endpoint using 2-call hot path with professional conversation memory."""
        request_start = time.perf_counter()  # Start timing the entire request
        timings: Dict[str, float] = {}
        _log = _structlog.get_logger()

        # Log request start with timing
        t_start = time.perf_counter()
        try:
            _log.info(
                "ask_chat_start",
                session_id=request.session_id,
                query_preview=(request.query or "")[:200],
                history_len=len(request.conversation_history or []),
                request_start_ms=round((t_start - request_start) * 1000, 2),
            )
        except Exception:
            pass

        # Get conversation context using professional memory system
        context_start = time.perf_counter()
        _log.info("ask_context_retrieval_start")
        context, metadata = await self.state_reducer.get_context_for_query(
            session_id=request.session_id,
            current_query=request.query,
        )
        context_end = time.perf_counter()
        timings["context_ms"] = round((context_end - context_start) * 1000, 2)
        _log.info("ask_context_retrieval_complete", context_ms=timings["context_ms"])

        # Build conversation context string for query rewriting
        conversation_context = ""
        for msg in context:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            conversation_context += f"{role}: {content}\n"

        # 1) Optimized query rewrite + routing (LLM-based with speed optimizations)
        t0 = time.perf_counter()
        _log.info("ask_rewrite_start")

        # Optimized prompt for reliable slot extraction
        rewrite_system = (
            "Return: INTENT|ROUTE|CONF|Q|SLOTS\n"
            "INTENT: greeting|design_advice|product_search|out_of_domain\n"
            "ROUTE: blogs|products|both|none\n"
            "SLOTS: category=X,room=Y,style=Z,budget=N\n"
            "Classification Rules:\n"
            "- design_advice: asking for tips, ideas, how-to, styling advice\n"
            "- product_search: looking for specific products to buy\n"
            "Examples:\n"
            "hi→greeting|none|0.9||\n"
            "sofa→product_search|products|0.9|sofa|category=sofas\n"
            "modern rugs for living room→product_search|products|0.9|modern rugs for living room|category=rugs,style=modern,room=living room\n"
            "sofas under 50000→product_search|products|0.9|sofas under 50000|category=sofas,budget=50000\n"
            "kitchen design tips→design_advice|blogs|0.9|kitchen design tips|room=kitchen\n"
            "bathroom design ideas→design_advice|blogs|0.9|bathroom design ideas|room=bathroom\n"
            "living room color scheme→design_advice|blogs|0.9|living room color scheme|room=living room\n"
            "how to decorate bedroom→design_advice|blogs|0.9|how to decorate bedroom|room=bedroom\n"
            "weather→out_of_domain|none|0.9||\n"
            "Extract key details into slots. Return ONLY the pipe format."
        )

        # Smart truncation to prevent token overflow (preserve word boundaries)
        def truncate_at_word_boundary(text: str, max_chars: int = 300) -> str:
            """Truncate text at word boundaries to avoid breaking words."""
            if len(text) <= max_chars:
                return text

            # Find the last space before max_chars
            truncated = text[:max_chars]
            last_space = truncated.rfind(" ")

            if last_space > 0:
                return text[:last_space]
            else:
                # If no space found, just truncate (edge case)
                return text[:max_chars]

        def truncate_context_intelligently(context: List[Dict], max_chars: int = 800) -> List[Dict]:
            """Simple truncation - keep recent messages within char limit."""
            if not context:
                return []

            truncated = []
            total_chars = 0

            # Start from the end and work backwards
            for msg in reversed(context):
                # Simple truncation for long messages
                content = msg["content"]
                if len(content) > 400:
                    content = content[:400] + "..."

                msg_text = f"{msg['role']}: {content}"

                if total_chars + len(msg_text) <= max_chars:
                    truncated_msg = {**msg, "content": content}
                    truncated.insert(0, truncated_msg)
                    total_chars += len(msg_text)
                else:
                    break

            # Always include at least the last user message if possible
            if not truncated and context:
                last_msg = context[-1]
                content = (
                    last_msg["content"][:400] + "..."
                    if len(last_msg["content"]) > 400
                    else last_msg["content"]
                )
                truncated = [{**last_msg, "content": content}]

            return truncated

        async def summarize_and_store_context(session_id: str, full_context: List[Dict]) -> None:
            """Background task to summarize context and store in Redis."""
            try:
                import asyncio

                # Run in background - don't block the response
                async def summarize_context():
                    """LLM-based content summarization for storage."""
                    summarized_context = []

                    for msg in full_context:
                        content = msg["content"]
                        role = msg["role"]

                        if role == "user":
                            # Keep user messages as-is (usually short)
                            summary = content[:200] if len(content) > 200 else content
                        else:  # assistant
                            # For assistant messages, use LLM to summarize if long
                            if len(content) <= 150:
                                summary = content
                            else:
                                try:
                                    # LLM-based summarization
                                    summarization_prompt = f"""Summarize this home decor assistant response in 2-3 lines, preserving key information like room types, styles, products, and actionable advice:

{content}

Summary (2-3 lines max):"""

                                    summary_messages = [
                                        Message(
                                            role="system",
                                            content="You are a summarization expert. Extract key entities (rooms, styles, products) and main advice from home decor responses. Keep it concise but informative.",
                                        ),
                                        Message(role="user", content=summarization_prompt),
                                    ]

                                    # Use fast model for summarization
                                    fast_llm = LLMClient(
                                        api_key=self.settings.openai.api_key,
                                        model="gpt-4o-mini",
                                        request_timeout_seconds=10,
                                    )

                                    response = fast_llm.chat(
                                        summary_messages, temperature=0.3, max_tokens=100
                                    )
                                    summary = response["message"]["content"].strip()

                                    # Fallback to truncation if LLM fails
                                    if not summary or len(summary) > 300:
                                        summary = content[:150] + "..."

                                except Exception:
                                    # Fallback to simple truncation
                                    summary = content[:150] + "..."

                        summarized_context.append({**msg, "content": summary})

                    # Store in Redis (implement Redis storage here)
                    # For now, just log the summarization
                    _log.info(
                        "context_summarized_background",
                        session_id=session_id,
                        original_length=len(full_context),
                        summarized_length=len(summarized_context),
                    )

                # Run summarization in background task
                asyncio.create_task(summarize_context())

            except Exception as e:
                _log.error("context_summarization_error", error=str(e))

        async def extract_from_context_llm(slot_type: str, context: List[Dict]) -> Optional[str]:
            """Extract slot value from conversation context using LLM."""
            if not context:
                return None

            # Create context summary for LLM
            context_summary = []
            for msg in context[-3:]:  # Last 3 messages for efficiency
                role = msg.get("role", "user")
                content = msg.get("content", "")[:200]  # Truncate for efficiency
                context_summary.append(f"{role}: {content}")

            context_text = "\n".join(context_summary)

            # LLM-based slot extraction prompt
            extraction_prompt = f"""Extract the {slot_type} value from this conversation context. Return only the specific value, or "none" if not found.

Context:
{context_text}

Extract {slot_type}:"""

            try:
                extraction_messages = [
                    Message(
                        role="system",
                        content="You are a precise slot extractor. Return only the specific value requested, or 'none' if not found. Be concise.",
                    ),
                    Message(role="user", content=extraction_prompt),
                ]

                # Use fast model for extraction
                fast_llm = LLMClient(
                    api_key=self.settings.openai.api_key,
                    model="gpt-4o-mini",
                    request_timeout_seconds=5,
                )

                response = fast_llm.chat(extraction_messages, temperature=0.0, max_tokens=20)
                extracted_value = response["message"]["content"].strip().lower()

                # Return None if LLM says "none" or empty
                if extracted_value in ["none", "", "null", "n/a"]:
                    return None

                return extracted_value

            except Exception:
                return None

        async def resolve_placeholder_slots_llm(
            slots: Dict[str, str], context: List[Dict]
        ) -> Dict[str, str]:
            """Resolve placeholder slots using LLM-based context extraction."""
            resolved_slots = {}

            for key, value in slots.items():
                if value in ["X", "Y", "Z", "N"]:  # Placeholder values
                    # Try to extract from context using LLM
                    resolved_value = await extract_from_context_llm(key, context)
                    if resolved_value:
                        resolved_slots[key] = resolved_value
                else:
                    resolved_slots[key] = value

            return resolved_slots

        processed_query = truncate_at_word_boundary(request.query)

        # Context-aware query rewriting with conversation history
        truncated_context = truncate_context_intelligently(
            context, max_chars=1000
        )  # Increased from 500

        # Debug context retrieval
        try:
            _log.info(
                "ask_context_debug",
                original_context_length=len(context),
                truncated_context_length=len(truncated_context),
                context_preview=[
                    f"{msg.get('role', 'unknown')}: {msg.get('content', '')[:50]}..."
                    for msg in context[-2:]
                ],
            )
        except Exception:
            pass

        # Optimized system prompt with early exit for greetings
        available_categories = self.category_manager.get_category_examples()
        context_aware_rewrite_system = (
            "You are a context-aware query rewriter for a home decor assistant. "
            "ALWAYS use conversation history to understand references and extract relevant slots.\n\n"
            "EARLY EXIT RULE:\n"
            "If the query is a GREETING (hello, hi, hey, good morning, etc.) → Return: greeting|none|0.9|greeting||exit\n"
            "If the query is OUT_OF_DOMAIN (unrelated to home decor) → Return: out_of_domain|none|0.9|out_of_domain||exit\n"
            "This will skip all complex processing and provide a fast response.\n\n"
            "CONTEXT RULES:\n"
            "1. 'your suggestions', 'above', 'that', 'those', 'above tips', 'mentioned' → look at previous assistant responses\n"
            "2. Extract room, style, category, budget from BOTH current query AND conversation context\n"
            "3. Follow-ups: carry over missing slots (room, style, category, budget) from previous context\n"
            "4. Product searches: decide best retrieval strategy based on query type\n"
            "5. CRITICAL: If context mentions a room (bathroom, kitchen, etc.), extract room=ROOM_NAME\n"
            "6. CRITICAL: If context mentions room, also extract relevant category (bathroom→bath, kitchen→furniture)\n\n"
            "INTENT CLASSIFICATION:\n"
            "- design_advice: asking for tips, ideas, how-to, styling advice, design guidance, 'designs', 'design ideas', 'how to design', 'design tips'\n"
            "- product_search: looking for specific products to buy, product recommendations, 'show me products', 'buy', 'purchase', 'find products'\n"
            "CRITICAL: 'designs' and 'design ideas' should ALWAYS be design_advice, NOT product_search\n\n"
            f"AVAILABLE CATEGORIES: {available_categories}\n\n"
            "STRATEGY DECISION:\n"
            "- CATEGORY: Clean category requests with NO additional constraints\n"
            "- HYBRID: Category + additional constraints (brand, budget, style, room)\n"
            "- QUERY: ONLY when no relevant category found in CATEGORY_ALIASES\n\n"
            "CATEGORY-FIRST PROCESS:\n"
            "1. ALWAYS try to extract most relevant category from AVAILABLE CATEGORIES\n"
            "2. Category found + constraints → HYBRID strategy\n"
            "3. Category found + no constraints → CATEGORY strategy\n"
            "4. No category found → QUERY strategy\n\n"
            "EXAMPLES:\n"
            "'hello' → greeting|none|0.9|greeting||exit\n"
            "'what is the weather' → out_of_domain|none|0.9|out_of_domain||exit\n"
            "'kitchen design tips' → design_advice|blogs|0.9|kitchen design tips|room=kitchen|query\n"
            "'bathroom design ideas' → design_advice|blogs|0.9|bathroom design ideas|room=bathroom|query\n"
            "'living room color scheme' → design_advice|blogs|0.9|living room color scheme|room=living room|query\n"
            "'how to decorate bedroom' → design_advice|blogs|0.9|how to decorate bedroom|room=bedroom|query\n"
            "'I want rugs' → product_search|products|0.9|rugs|category=rugs|category\n"
            "'roohe brand rugs' → product_search|products|0.9|roohe brand rugs|category=rugs,brand=roohe|hybrid\n"
            "'sofas under 50000' → product_search|products|0.9|sofas under 50000|category=sofas,budget=50000|hybrid\n"
            "'modern sofas for living room' → product_search|products|0.9|modern sofas for living room|category=sofas,room=living room|hybrid\n"
            "'bathroom vanities' → product_search|products|0.9|bathroom vanities|category=bath|category\n"
            "'vintage brass chandelier' → product_search|products|0.9|vintage brass chandelier||query\n\n"
            "FOLLOW-UP EXAMPLES (with context):\n"
            "'are there any products for the above tips' (bathroom context) → product_search|products|0.9|bathroom products|room=bathroom,category=bath|hybrid\n"
            "'products that go with your suggestions' (bathroom context) → product_search|products|0.9|bathroom products|room=bathroom,category=bath|hybrid\n"
            "'show me products for that room' (living room context) → product_search|products|0.9|living room products|room=living room,category=furniture|hybrid\n\n"
            "FORMAT: INTENT|ROUTE|CONFIDENCE|QUERY|SLOTS|STRATEGY\n"
            "Where: INTENT=greeting|design_advice|product_search|out_of_domain, "
            "ROUTE=blogs|products|both|none|exit, CONFIDENCE=0.0-1.0, "
            "SLOTS=key=value pairs comma-separated, STRATEGY=category|query|hybrid|exit\n\n"
            "Return ONLY the pipe-separated line. No explanations, no headers, no other text."
        )

        # Build messages with context
        messages = [
            Message(role="system", content=context_aware_rewrite_system),
        ]

        # Add conversation context if available
        if truncated_context:
            for msg in truncated_context:
                messages.append(Message(role=msg["role"], content=msg["content"]))

        # Add current query
        messages.append(Message(role="user", content=processed_query))

        # Try using gpt-3.5-turbo for faster classification (if available)
        try:
            # Create a separate client for faster classification
            from app.core.llm.client import LLMClient

            fast_llm = LLMClient(
                api_key=self.settings.openai.api_key,
                model="gpt-3.5-turbo",  # Faster model for classification
                request_timeout_seconds=10,  # Shorter timeout
            )
            rw = fast_llm.chat(
                messages, temperature=0.0, max_tokens=32
            )  # Increased for multiple slots
            rw_text = rw["message"]["content"] or ""
        except Exception:
            # Fallback to regular model
            rw = self.llm.chat(
                messages, temperature=0.0, max_tokens=32
            )  # Increased for multiple slots
            rw_text = rw["message"]["content"] or ""
        try:
            _log.info("ask_rewrite_raw", rewrite_text=rw_text)
        except Exception:
            pass

        # Ultra-fast parsing with strict format validation - PIPE FORMAT ONLY
        def parse_fast_format(response_text):
            # Default values
            result = {
                "intent": "design_advice",
                "route": "blogs",
                "confidence": 0.7,
                "q": request.query,
                "v1": None,
                "v2": None,
                "slots": {},
                "strategy": "query",  # Default to query-based retrieval
            }

            try:
                # Clean the response text
                response_text = response_text.strip()

                # Find the pipe-separated line (should be the only line now)
                lines = response_text.split("\n")
                data_line = None

                for line in lines:
                    line = line.strip()
                    if (
                        "|" in line
                        and not line.startswith("INTENT")
                        and not line.startswith("Return:")
                    ):
                        data_line = line
                        break

                if not data_line:
                    # Fallback: try the original text
                    data_line = response_text

                # Parse pipe-separated format: INTENT|ROUTE|CONFIDENCE|QUERY|SLOTS
                if "|" in data_line:
                    parts = data_line.split("|")
                if len(parts) >= 2:
                    result["intent"] = parts[0].strip()
                    result["route"] = parts[1].strip()

                    # Parse confidence (3rd part)
                    if len(parts) > 2 and parts[2].strip():
                        try:
                            result["confidence"] = float(parts[2].strip())
                        except ValueError:
                            pass

                    # Parse query (4th part)
                    if len(parts) > 3 and parts[3].strip():
                        result["q"] = parts[3].strip()

                        # Parse slots (5th part)
                    if len(parts) > 4 and parts[4].strip():
                        slots_text = parts[4].strip()
                        if slots_text and "=" in slots_text:
                            slots_dict = {}
                            for slot in slots_text.split(","):
                                if "=" in slot:
                                    k, v = slot.split("=", 1)
                                    key = k.strip().lower()
                                    value = v.strip()
                                    if value:  # Only add non-empty values
                                        slots_dict[key] = value
                            result["slots"] = slots_dict

                        # Parse strategy (6th part)
                        if len(parts) > 5 and parts[5].strip():
                            strategy = parts[5].strip().lower()
                            if strategy in ["category", "query", "hybrid"]:
                                result["strategy"] = strategy
            except Exception:
                pass

            return result

        data = parse_fast_format(rw_text)
        intent = str(data.get("intent", "design_advice"))
        route = str(data.get("route", "blogs"))
        confidence = float(data.get("confidence", 0.7))
        main_q = str(data.get("q", request.query))
        alt_q = data.get("v1") or data.get("v2")
        raw_slots = dict(data.get("slots", {}))
        strategy = str(data.get("strategy", "query"))

        # Early exit for greetings and out-of-domain queries - skip all complex processing
        if (
            intent.lower() == "greeting" or intent.lower() == "out_of_domain"
        ) and strategy.lower() == "exit":
            t1 = time.perf_counter()
            timings["rewrite_ms"] = round((t1 - t0) * 1000, 2)

            # Fast response based on intent
            if intent.lower() == "greeting":
                response_system = (
                    "You are a friendly home decor assistant. Respond naturally to greetings and small talk. "
                    "Keep responses conversational and helpful. Ask about their room preferences, style, or budget. "
                    "Keep it brief and engaging."
                )
                default_answer = "Hello! How can I help you with your home decor today?"
            else:  # out_of_domain
                response_system = (
                    "You are a helpful assistant. Politely redirect out-of-domain queries back to home decor topics. "
                    "Be friendly but clear that you specialize in home decor and interior design. "
                    "Suggest how you can help with their home decor needs instead."
                )
                default_answer = "I specialize in home decor and interior design. How can I help you with your home decor needs today?"

            response_messages = [
                Message(role="system", content=response_system),
                Message(role="user", content=request.query),
            ]

            response = self.llm.chat(response_messages, temperature=0.7, max_tokens=150)
            answer = response["message"]["content"] or default_answer

            process_start = time.perf_counter()
            await self.state_reducer.process_turn(
                session_id=request.session_id,
                user_query=request.query,
                assistant_response=answer,
                entities=set(),
                topics=set(),
                intent=intent,
                complexity=0.1,
            )
            process_end = time.perf_counter()
            timings["process_turn_ms"] = round((process_end - process_start) * 1000, 2)

            # Add total request time
            request_end = time.perf_counter()
            timings["request_total_ms"] = round((request_end - request_start) * 1000, 2)

            try:
                _log.info("ask_early_exit", intent=intent, timings=timings)
            except Exception:
                pass

            return ChatResponse(
                answer=answer,
                blogs=[],
                products=[],
                session_id=request.session_id or "default",
                timings=timings,
                quality_metrics=None,
            )

        # Fallback: If greeting intent detected but no exit strategy, still skip retrieval
        if intent.lower() == "greeting" and strategy.lower() != "exit":
            t1 = time.perf_counter()
            timings["rewrite_ms"] = round((t1 - t0) * 1000, 2)

            # Fast greeting response
            greeting_system = (
                "You are a friendly home decor assistant. Respond naturally to greetings and small talk. "
                "Keep responses conversational and helpful. Ask about their room preferences, style, or budget. "
                "Keep it brief and engaging."
            )

            greeting_messages = [
                Message(role="system", content=greeting_system),
                Message(role="user", content=request.query),
            ]

            greeting_response = self.llm.chat(greeting_messages, temperature=0.7, max_tokens=150)
            greeting_answer = (
                greeting_response["message"]["content"]
                or "Hello! How can I help you with your home decor today?"
            )

            process_start = time.perf_counter()
            await self.state_reducer.process_turn(
                session_id=request.session_id,
                user_query=request.query,
                assistant_response=greeting_answer,
                entities=set(),
                topics=set(),
                intent=intent,
                complexity=0.1,
            )
            process_end = time.perf_counter()
            timings["process_turn_ms"] = round((process_end - process_start) * 1000, 2)

            # Add total request time
            request_end = time.perf_counter()
            timings["request_total_ms"] = round((request_end - request_start) * 1000, 2)

            try:
                _log.info("ask_greeting_fallback", timings=timings)
            except Exception:
                pass

            return ChatResponse(
                answer=greeting_answer,
                blogs=[],
                products=[],
                session_id=request.session_id or "default",
                timings=timings,
                quality_metrics=None,
            )

        # Debug logging for parsing
        try:
            _log.info(
                "ask_rewrite_debug",
                raw_response=rw_text,
                parsed_data=data,
                extracted_intent=intent,
                extracted_route=route,
                extracted_slots=raw_slots,
            )
        except Exception:
            pass

        # Apply fallback slot resolution using LLM-based context extraction
        slots = await resolve_placeholder_slots_llm(raw_slots, truncated_context)

        # Additional fallback: If no slots extracted but we have context, try to extract from context
        if len(slots) == 0 and intent == "product_search":
            # Even if truncated_context is empty, try with original context
            context_to_use = (
                truncated_context if truncated_context else context[-3:] if context else []
            )

            if context_to_use:
                try:
                    _log.info(
                        "ask_context_fallback",
                        message="No slots extracted, attempting context-based extraction",
                        context_length=len(context_to_use),
                        context_sample=context_to_use[-1] if context_to_use else None,
                    )

                    # Try to extract room from context
                    room_slot = await extract_from_context_llm("room", context_to_use)
                    if room_slot:
                        slots["room"] = room_slot

                    # Try to extract category from context if it's a product search
                    category_slot = await extract_from_context_llm("category", context_to_use)
                    if category_slot:
                        slots["category"] = category_slot

                    if slots:
                        _log.info("ask_context_fallback_success", extracted_slots=slots)
                except Exception:
                    pass

        # LLM-based category extraction fallback: Only if no category was extracted by the main rewriter
        if intent == "product_search" and not slots.get("category") and truncated_context:
            try:
                _log.info(
                    "ask_category_fallback",
                    message="No category extracted, attempting LLM-based extraction",
                )

                # Create context summary for category extraction
                context_summary = []
                for msg in truncated_context[-3:]:  # Last 3 messages
                    role = msg.get("role", "user")
                    content = msg.get("content", "")[:200]
                    context_summary.append(f"{role}: {content}")

                context_text = "\n".join(context_summary)
                available_categories = self.category_manager.get_category_examples()

                # LLM-based category extraction with available categories
                category_extraction_prompt = f"""Based on this conversation context, what product category would be most relevant for the user's request?

Available categories: {available_categories}

Context:
{context_text}

Return only ONE most relevant category name from the available list. Examples:
- bathroom decor → bath
- living room setup → furniture
- bedroom design → beds
- lighting discussion → lights

Category:"""

                extraction_messages = [
                    Message(
                        role="system",
                        content="You are a product category expert. Return only ONE relevant category name from the available list. Be concise.",
                    ),
                    Message(role="user", content=category_extraction_prompt),
                ]

                # Use fast model for extraction
                fast_llm = LLMClient(
                    api_key=self.settings.openai.api_key,
                    model="gpt-4o-mini",
                    request_timeout_seconds=5,
                )

                response = fast_llm.chat(extraction_messages, temperature=0.0, max_tokens=20)
                extracted_category = response["message"]["content"].strip().lower()

                # Parse extracted category
                if extracted_category and extracted_category not in ["none", "", "null", "n/a"]:
                    if self.category_manager.is_category_available(extracted_category):
                        slots["category"] = extracted_category
                        _log.info(
                            "ask_category_fallback_success", extracted_category=extracted_category
                        )

            except Exception:
                pass
        try:
            _log.info(
                "ask_rewrite_parsed",
                intent=intent,
                route=route,
                confidence=confidence,
                main_q=main_q,
                has_alt=bool(alt_q),
                raw_slots=raw_slots,
                resolved_slots=slots,
                context_length=len(truncated_context),
                llm_extraction_used=any(v in ["X", "Y", "Z", "N"] for v in raw_slots.values()),
            )
        except Exception:
            pass

        # Persist extracted slots into conversation memory as semantic preferences
        if slots:
            try:
                prefs_parts = []
                if slots.get("room"):
                    prefs_parts.append(f"room={slots['room']}")
                if slots.get("style"):
                    prefs_parts.append(f"style={slots['style']}")
                if slots.get("budget"):
                    prefs_parts.append(f"budget={slots['budget']}")
                if prefs_parts:
                    await self.state_reducer.memory_manager.add_memory(
                        session_id=request.session_id or "default",
                        content="; ".join(prefs_parts),
                        memory_type=MemoryType.SEMANTIC,
                    )
            except Exception:
                pass

        # Confidence-based micro-clarifier when routing is uncertain
        if confidence < 0.5 and intent.lower() not in {
            "greeting",
        }:
            t1 = time.perf_counter()
            timings["rewrite_ms"] = round((t1 - t0) * 1000, 2)

            # Use simple LLM completion for clarification
            clarification_system = (
                "You are a helpful home decor assistant. The user's request is a bit unclear. "
                "Ask a clarifying question to better understand what they need. Be friendly and specific. "
                "Ask about room type, style preferences, budget, or specific items they're looking for."
            )

            clarification_messages = [
                Message(role="system", content=clarification_system),
                Message(role="user", content=request.query),
            ]

            clarification_response = self.llm.chat(
                clarification_messages, temperature=0.7, max_tokens=100
            )
            clarification_answer = (
                clarification_response["message"]["content"]
                or "Could you tell me more about what you're looking for?"
            )

            process_start = time.perf_counter()
            await self.state_reducer.process_turn(
                session_id=request.session_id,
                user_query=request.query,
                assistant_response=clarification_answer,
                entities=set(),
                topics=set(),
                intent="clarification",
                complexity=0.2,
            )
            process_end = time.perf_counter()
            timings["process_turn_ms"] = round((process_end - process_start) * 1000, 2)

            # Add total request time
            request_end = time.perf_counter()
            timings["request_total_ms"] = round((request_end - request_start) * 1000, 2)

            try:
                _log.info("ask_probe_clarification")
            except Exception:
                pass
            return ChatResponse(
                answer=clarification_answer,
                blogs=[],
                products=[],
                session_id=request.session_id or "default",
                timings=timings,
                quality_metrics=None,
            )

        # Out-of-domain path: handle queries outside home decor scope
        if intent.lower() == "out_of_domain":
            t1 = time.perf_counter()
            timings["rewrite_ms"] = round((t1 - t0) * 1000, 2)

            # Add missing timing fields for early return paths
            timings["retrieve_ms"] = 0.0
            timings["assemble_ms"] = 0.0
            timings["generate_ms"] = 0.0

            # Process turn through professional conversation memory system
            process_start = time.perf_counter()
            await self.state_reducer.process_turn(
                session_id=request.session_id,
                user_query=request.query,
                assistant_response="I'm a home decor assistant and I cannot assist you with this query as it falls outside of my scope. I specialize in helping with home decoration, interior design, furniture selection, and styling advice using our own products and design expertise. How can I help you with your home decor needs today?",
                entities=set(),
                topics=set(),
                intent="out_of_domain",
                complexity=0.1,
            )
            process_end = time.perf_counter()
            timings["process_turn_ms"] = round((process_end - process_start) * 1000, 2)

            # Add total request time
            request_end = time.perf_counter()
            timings["request_total_ms"] = round((request_end - request_start) * 1000, 2)

            try:
                _log.info("ask_out_of_domain_path")
            except Exception:
                pass
            return ChatResponse(
                answer="I'm a home decor assistant and I cannot assist you with this query as it falls outside of my scope. I specialize in helping with home decoration, interior design, furniture selection, and styling advice using our own products and design expertise. How can I help you with your home decor needs today?",
                blogs=[],
                products=[],
                session_id=request.session_id or "default",
                timings=timings,
                quality_metrics=None,
            )

        # Smart query selection based on retrieval strategy
        if strategy == "category":
            # For category-based retrieval, use minimal query to avoid interference
            queries = ["products"]  # Generic query to let filters do the work
        elif strategy == "query":
            # For query-based retrieval, use the full LLM-generated query
            queries = [q for q in [main_q, alt_q] if q]
        elif strategy == "hybrid":
            # For hybrid, use the main query but keep it focused
            queries = [main_q] if main_q else ["products"]
        else:
            # Fallback to original behavior
            queries = [q for q in [main_q, alt_q] if q]
        t1 = time.perf_counter()
        timings["rewrite_ms"] = round((t1 - t0) * 1000, 2)

        # Determine collections and parameters
        collections_to_search = []
        if route == "products":
            collections_to_search = ["products_v3"]
        elif route == "both":
            collections_to_search = ["blog_chunks_v3", "products_v3"]
        else:
            collections_to_search = ["blog_chunks_v3"]

        # Conversation-aware retrieval parameters
        base_k = min(20, self.settings.retrieval.default_k)
        if len(collections_to_search) > 1:
            k_per_collection = max(8, base_k // 2)
        else:
            k_per_collection = base_k

        alpha = 0.7 if route == "products" else 0.6

        # 2) Multi-collection retrieval
        t2 = time.perf_counter()
        _log.info("ask_retrieval_start")
        all_items = []

        # Dynamic category expansion using CategoryAliasManager

        # Build retrieval filters from extracted slots
        filters: Dict[str, Any] = {}
        expanded_categories: List[str] = []
        try:
            if slots:
                # Filter by brand
                if isinstance(slots.get("brand"), str):
                    filters["brand"] = slots["brand"]

                # Filter by room (CRITICAL for context-aware retrieval)
                if isinstance(slots.get("room"), str):
                    room_value = slots["room"].strip().lower()
                    if room_value:
                        filters["inferred_room"] = room_value

                # Filter by category using dynamic category manager
                if isinstance(slots.get("category"), str):
                    category_value = slots["category"].strip().lower()

                    # Expand category using dynamic category manager
                    expanded_categories = self.category_manager.expand_category(category_value)
                    _log.info(
                        "ask_category_expansion_debug",
                        original_category=category_value,
                        expanded_categories=expanded_categories,
                        aliases_loaded=bool(self.category_manager._aliases),
                        available_categories=list(self.category_manager._aliases.keys())[
                            :5
                        ],  # First 5 for debug
                    )
                    if expanded_categories:  # Only add if categories are available
                        filters["categories"] = expanded_categories
                        _log.info(
                            "ask_category_expansion",
                            original_category=category_value,
                            expanded_categories=expanded_categories,
                        )
                    else:
                        # Category not available - will be handled in response
                        filters["unavailable_category"] = category_value

                # Filter by budget
                budget = slots.get("budget")
                if isinstance(budget, (int, float)):
                    filters["price_max"] = float(budget)
                elif isinstance(budget, str):
                    b = budget.strip().lower()
                    import re as _re

                    m = _re.search(r"(\d+[\.,]?\d*)\s*[-to]+\s*(\d+[\.,]?\d*)", b)
                    if m:
                        filters["price_min"] = float(m.group(1).replace(",", ""))
                        filters["price_max"] = float(m.group(2).replace(",", ""))
                    else:
                        m2 = _re.search(r"under\s*(\d+[\.,]?\d*)|<=?\s*(\d+[\.,]?\d*)", b)
                        if m2:
                            num = m2.group(1) or m2.group(2)
                            if num:
                                filters["price_max"] = float(num.replace(",", ""))
        except Exception:
            filters = {}

        # Smart retrieval strategy based on LLM decision
        _log.info("ask_retrieval_strategy", strategy=strategy, filters=filters)

        if strategy == "category":
            # Pure category-based filtering - use filters as-is
            if not filters.get("categories") and slots.get("room"):
                room = slots["room"].lower()
                room_categories = self.category_manager.get_room_categories(room)
                if room_categories:
                    filters["categories"] = room_categories
                    _log.info(
                        "ask_room_fallback_categories",
                        room=room,
                        applied_categories=room_categories,
                    )
        elif strategy == "query":
            # Pure query-based retrieval - clear category filters, use query
            if "categories" in filters:
                del filters["categories"]
            _log.info("ask_query_strategy", query=main_q, cleared_categories=True)
        elif strategy == "hybrid":
            # Hybrid approach - use both category filters AND query
            if not filters.get("categories") and slots.get("room"):
                room = slots["room"].lower()
                room_categories = self.category_manager.get_room_categories(room)
                if room_categories:
                    filters["categories"] = room_categories
            _log.info("ask_hybrid_strategy", query=main_q, filters=filters)

        # Debug filter application
        try:
            _log.info(
                "ask_retrieval_filters",
                extracted_slots=slots,
                applied_filters=filters,
                collections_to_search=collections_to_search,
            )
        except Exception:
            pass

        for collection in collections_to_search:
            retrieved = self.retriever.retrieve(
                collection=collection,
                queries=queries,
                k=k_per_collection,
                alpha=alpha,
                rerank_k=0,
                mmr=False,
                mmr_lambda=0.7,
                filters=filters if collection.startswith("products") else {},
            )
            items = retrieved.get("retrieved", [])
            for item in items:
                item["collection"] = collection
            all_items.extend(items)

        # Sort combined results by score
        all_items.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)
        items = all_items[: min(20, self.settings.retrieval.default_k)]

        # Generic safeguard: if product route but no product items matched filters, prefer blogs
        if route in {"products", "both"}:
            product_items = [
                it for it in items if str(it.get("collection") or "").startswith("products")
            ]
            if not product_items and route == "both":
                items = [
                    it for it in items if not str(it.get("collection") or "").startswith("products")
                ]

        t3 = time.perf_counter()
        timings["retrieve_ms"] = round((t3 - t2) * 1000, 2)
        _log.info("ask_retrieval_complete", retrieve_ms=timings["retrieve_ms"])

        # 3) Deterministic assembly
        t4 = time.perf_counter()
        _log.info("ask_assembly_start")
        assembled = self.deterministic_assemble(items, token_budget_chars=4000, max_items=6)
        t5 = time.perf_counter()
        timings["assemble_ms"] = round((t5 - t4) * 1000, 2)
        _log.info("ask_assembly_complete", assemble_ms=timings["assemble_ms"])

        # 4) Final generation with self-check
        t6 = time.perf_counter()
        _log.info("ask_generation_start")

        # Check for unavailable categories
        unavailable_category = filters.get("unavailable_category")
        if unavailable_category:
            # Return early with unavailable category message
            return ChatResponse(
                answer=f"I'm sorry, but we don't currently have {unavailable_category} products in our collection. We have furniture, lights, rugs, furnishing, and bath products available. Would you like to see products from any of these categories instead?",
                blogs=[],
                products=[],
                session_id=request.session_id or "default",
                timings=timings,
                quality_metrics=None,
            )

        # Optimize generation based on response type
        if assembled["products"] and not assembled["blogs"]:
            # Product-only response: Use shorter, focused generation
            enhanced_context = f"{assembled['context']}\n\nList the products briefly with key details and prices. Cite sources [1], [2], etc."
            max_tokens = 400  # Balanced for quality and speed
        else:
            # Blog or mixed response: Use optimized generation
            enhanced_context = (
                f"{assembled['context']}\n\n"
                f"Instructions: Answer the user's question using the provided context. "
                f"Cite sources with [1], [2], etc. If the context doesn't fully address the question, "
                f"acknowledge limitations and suggest what additional information might help."
            )
            max_tokens = 400  # Balanced for quality and speed

        answer = self.generator.generate(
            assembled_context=enhanced_context,
            query=request.query,
            blogs=assembled["blogs"],
            products=assembled["products"],
            style=intent,  # Pass the actual intent instead of "advice"
            enforce_json=False,  # Disabled to prevent malformed JSON
            max_tokens=max_tokens,
            temperature=0.4,  # Optimized for faster generation
        )
        t7 = time.perf_counter()
        timings["generate_ms"] = round((t7 - t6) * 1000, 2)
        _log.info("ask_generation_complete", generate_ms=timings["generate_ms"])

        # 5) Quality evaluation (DISABLED for performance)
        quality_metrics = None
        # Temporarily disabled to improve response time
        # Evaluation was taking 3.4+ seconds
        _log.info("ask_evaluation_disabled_for_performance")

        total_ms = sum(timings.values())
        timings["total_ms"] = round(total_ms, 2)
        _log.info("ask_pipeline_complete", total_ms=timings["total_ms"])

        # Process turn through professional conversation memory system
        t10 = time.perf_counter()
        _log.info("ask_state_processing_start")
        await self.state_reducer.process_turn(
            session_id=request.session_id,
            user_query=request.query,
            assistant_response=answer.answer,
            entities=set(),  # Could be extracted from query analysis
            topics=set(),  # Could be extracted from query analysis
            intent=None,  # Could be extracted from query analysis
            complexity=0.0,  # Could be calculated from query analysis
        )
        t11 = time.perf_counter()
        timings["process_turn_ms"] = round((t11 - t10) * 1000, 2)
        _log.info("ask_state_processing_complete", process_turn_ms=timings["process_turn_ms"])

        # Add total request time (what the frontend actually experiences)
        request_end = time.perf_counter()
        timings["request_total_ms"] = round((request_end - request_start) * 1000, 2)
        _log.info("ask_request_complete", request_total_ms=timings["request_total_ms"])

        # Build response
        t15 = time.perf_counter()
        # Optimize timings for frontend - only essential metrics
        optimized_timings = {
            "generate_ms": timings.get("generate_ms", 0),
            "total_ms": timings.get("total_ms", 0),
            "request_total_ms": timings.get("request_total_ms", 0),
        }

        response = ChatResponse(
            answer=answer.answer,
            blogs=assembled["blogs"],
            products=assembled["products"],
            session_id=request.session_id or "default",
            timings=optimized_timings,
            quality_metrics=None,  # Remove quality metrics to reduce response size
        )
        t16 = time.perf_counter()
        timings["response_build_ms"] = round((t16 - t15) * 1000, 2)
        timings["final_total_ms"] = round((t16 - request_start) * 1000, 2)
        _log.info(
            "ask_response_built",
            response_build_ms=timings["response_build_ms"],
            final_total_ms=timings["final_total_ms"],
        )

        return response

    async def summarize_and_store_context(
        self, session_id: str, conversation_history: List[Dict]
    ) -> None:
        """Background task to summarize context and store in Redis."""
        try:
            # Convert conversation history to the format expected by the summarization function
            context = []
            for msg in conversation_history:
                if hasattr(msg, "role") and hasattr(msg, "content"):
                    # ChatMessage Pydantic object
                    context.append({"role": msg.role, "content": msg.content})
                elif isinstance(msg, dict):
                    # Dictionary format
                    context.append(
                        {"role": msg.get("role", "user"), "content": msg.get("content", "")}
                    )
                else:
                    # Fallback
                    context.append({"role": "user", "content": str(msg)})

            # Run summarization in background
            async def summarize_context():
                """LLM-based content summarization for storage."""
                summarized_context = []

                for msg in context:
                    content = msg["content"]
                    role = msg["role"]

                    if role == "user":
                        # Keep user messages as-is (usually short)
                        summarized_context.append(msg)
                    elif role == "assistant" and len(content) > 200:
                        # Summarize long assistant responses
                        try:
                            summary_prompt = f"Summarize this home decor advice in 2-3 sentences: {content[:500]}..."
                            summary = await self.generator.generate_response(
                                summary_prompt, max_tokens=100
                            )
                            summarized_context.append(
                                {
                                    "role": "assistant",
                                    "content": summary.strip(),
                                    "original_length": len(content),
                                }
                            )
                        except Exception:
                            # Fallback: truncate if summarization fails
                            summarized_context.append(
                                {
                                    "role": "assistant",
                                    "content": content[:200] + "...",
                                    "original_length": len(content),
                                }
                            )
                    else:
                        # Keep short messages as-is
                        summarized_context.append(msg)

                # Store in Redis using the correct method
                try:
                    from app.services.conversation_memory import ConversationState

                    state = ConversationState(
                        session_id=session_id,
                        conversation_history=summarized_context,
                        last_summarized=time.time(),
                    )
                    await self.session_store.save_state(state)
                except Exception as e:
                    _structlog.get_logger().warning("redis_store_failed", error=str(e))

            # Run in background
            await summarize_context()

        except Exception as e:
            _structlog.get_logger().warning("background_summarization_failed", error=str(e))

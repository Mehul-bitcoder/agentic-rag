from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple
from datetime import datetime, timedelta

from app.services.redis_client import get_redis


class MemoryType(Enum):
    """Types of memory in the conversation system."""

    SHORT_TERM = "stm"  # Recent conversation turns
    LONG_TERM = "ltm"  # Summarized/semantic memories
    WORKING = "working"  # Current context window
    EPISODIC = "episodic"  # Specific events/interactions
    SEMANTIC = "semantic"  # Knowledge/facts
    PROCEDURAL = "procedural"  # How-to information


class MemoryPriority(Enum):
    """Priority levels for memory retention."""

    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


@dataclass(frozen=True)
class MemoryItem:
    """Individual memory item with metadata."""

    id: str
    content: str
    memory_type: MemoryType
    priority: MemoryPriority
    timestamp: datetime
    tags: Set[str] = field(default_factory=set)
    metadata: Dict[str, Any] = field(default_factory=dict)
    access_count: int = 0
    last_accessed: Optional[datetime] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "memory_type": self.memory_type.value,
            "priority": self.priority.value,
            "timestamp": self.timestamp.isoformat(),
            "tags": list(self.tags),
            "metadata": self.metadata,
            "access_count": self.access_count,
            "last_accessed": self.last_accessed.isoformat() if self.last_accessed else None,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> MemoryItem:
        return cls(
            id=data["id"],
            content=data["content"],
            memory_type=MemoryType(data["memory_type"]),
            priority=MemoryPriority(data["priority"]),
            timestamp=datetime.fromisoformat(data["timestamp"]),
            tags=set(data.get("tags", [])),
            metadata=data.get("metadata", {}),
            access_count=data.get("access_count", 0),
            last_accessed=(
                datetime.fromisoformat(data["last_accessed"]) if data.get("last_accessed") else None
            ),
        )


@dataclass(frozen=True)
class ConversationTurn:
    """Single conversation turn with context."""

    turn_id: str
    user_query: str
    assistant_response: str
    timestamp: datetime
    context_window: List[str] = field(default_factory=list)
    entities_mentioned: Set[str] = field(default_factory=set)
    topics: Set[str] = field(default_factory=set)
    intent: Optional[str] = None
    complexity: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "user_query": self.user_query,
            "assistant_response": self.assistant_response,
            "timestamp": self.timestamp.isoformat(),
            "context_window": self.context_window,
            "entities_mentioned": list(self.entities_mentioned),
            "topics": list(self.topics),
            "intent": self.intent,
            "complexity": self.complexity,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ConversationTurn:
        return cls(
            turn_id=data["turn_id"],
            user_query=data["user_query"],
            assistant_response=data["assistant_response"],
            timestamp=datetime.fromisoformat(data["timestamp"]),
            context_window=data.get("context_window", []),
            entities_mentioned=set(data.get("entities_mentioned", [])),
            topics=set(data.get("topics", [])),
            intent=data.get("intent"),
            complexity=data.get("complexity", 0.0),
        )


@dataclass(frozen=True)
class ConversationState:
    """Complete conversation state with STM/LTM architecture."""

    session_id: str
    created_at: datetime
    last_updated: datetime

    # Short-term memory (recent turns)
    stm_turns: List[ConversationTurn] = field(default_factory=list)
    stm_max_size: int = 10

    # Long-term memory (summarized/semantic)
    ltm_memories: List[MemoryItem] = field(default_factory=list)
    ltm_max_size: int = 100

    # Working memory (current context)
    working_context: List[str] = field(default_factory=list)
    working_max_size: int = 5

    # Referential resolution
    entity_references: Dict[str, str] = field(default_factory=dict)  # entity -> resolved_value
    selection_mapping: Dict[str, Any] = field(default_factory=dict)  # selections made

    # Session metadata
    user_preferences: Dict[str, Any] = field(default_factory=dict)
    conversation_summary: Optional[str] = None
    active_topics: Set[str] = field(default_factory=set)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "created_at": self.created_at.isoformat(),
            "last_updated": self.last_updated.isoformat(),
            "stm_turns": [turn.to_dict() for turn in self.stm_turns],
            "stm_max_size": self.stm_max_size,
            "ltm_memories": [memory.to_dict() for memory in self.ltm_memories],
            "ltm_max_size": self.ltm_max_size,
            "working_context": self.working_context,
            "working_max_size": self.working_max_size,
            "entity_references": self.entity_references,
            "selection_mapping": self.selection_mapping,
            "user_preferences": self.user_preferences,
            "conversation_summary": self.conversation_summary,
            "active_topics": list(self.active_topics),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ConversationState:
        return cls(
            session_id=data["session_id"],
            created_at=datetime.fromisoformat(data["created_at"]),
            last_updated=datetime.fromisoformat(data["last_updated"]),
            stm_turns=[ConversationTurn.from_dict(turn) for turn in data.get("stm_turns", [])],
            stm_max_size=data.get("stm_max_size", 10),
            ltm_memories=[MemoryItem.from_dict(memory) for memory in data.get("ltm_memories", [])],
            ltm_max_size=data.get("ltm_max_size", 100),
            working_context=data.get("working_context", []),
            working_max_size=data.get("working_max_size", 5),
            entity_references=data.get("entity_references", {}),
            selection_mapping=data.get("selection_mapping", {}),
            user_preferences=data.get("user_preferences", {}),
            conversation_summary=data.get("conversation_summary"),
            active_topics=set(data.get("active_topics", [])),
        )


class ConversationMemoryManager:
    """Professional-grade conversation memory manager with STM/LTM architecture."""

    def __init__(self, namespace: str = "conversation_memory"):
        self._ns = namespace
        self._redis = get_redis()

    def _key(self, session_id: str) -> str:
        return f"{self._ns}:{session_id}"

    async def get_state(self, session_id: str) -> Optional[ConversationState]:
        """Get conversation state from Redis."""
        try:
            data = await self._redis.get(self._key(session_id))
            if not data:
                return None
            return ConversationState.from_dict(json.loads(data))
        except Exception:
            return None

    async def save_state(self, state: ConversationState) -> None:
        """Save conversation state to Redis."""
        try:
            data = json.dumps(state.to_dict(), separators=(",", ":"))
            await self._redis.set(self._key(state.session_id), data)
        except Exception:
            pass

    async def add_turn(
        self,
        session_id: str,
        user_query: str,
        assistant_response: str,
        entities: Optional[Set[str]] = None,
        topics: Optional[Set[str]] = None,
        intent: Optional[str] = None,
        complexity: float = 0.0,
    ) -> ConversationState:
        """Add a new conversation turn and update state."""
        state = await self.get_state(session_id)
        if not state:
            state = ConversationState(
                session_id=session_id,
                created_at=datetime.now(),
                last_updated=datetime.now(),
            )

        # Create new turn
        turn = ConversationTurn(
            turn_id=f"{session_id}_{int(time.time())}",
            user_query=user_query,
            assistant_response=assistant_response,
            timestamp=datetime.now(),
            entities_mentioned=entities or set(),
            topics=topics or set(),
            intent=intent,
            complexity=complexity,
        )

        # Update STM (sliding window)
        new_stm_turns = state.stm_turns + [turn]
        if len(new_stm_turns) > state.stm_max_size:
            new_stm_turns = new_stm_turns[-state.stm_max_size :]

        # Update working context
        new_working_context = [user_query, assistant_response]
        if len(new_working_context) > state.working_max_size:
            new_working_context = new_working_context[-state.working_max_size :]

        # Update active topics
        new_active_topics = state.active_topics.union(topics or set())

        # Create updated state
        updated_state = ConversationState(
            session_id=state.session_id,
            created_at=state.created_at,
            last_updated=datetime.now(),
            stm_turns=new_stm_turns,
            stm_max_size=state.stm_max_size,
            ltm_memories=state.ltm_memories,
            ltm_max_size=state.ltm_max_size,
            working_context=new_working_context,
            working_max_size=state.working_max_size,
            entity_references=state.entity_references,
            selection_mapping=state.selection_mapping,
            user_preferences=state.user_preferences,
            conversation_summary=state.conversation_summary,
            active_topics=new_active_topics,
        )

        await self.save_state(updated_state)
        return updated_state

    async def add_memory(
        self,
        session_id: str,
        content: str,
        memory_type: MemoryType,
        priority: MemoryPriority = MemoryPriority.MEDIUM,
        tags: Optional[Set[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Add a memory item to LTM."""
        state = await self.get_state(session_id)
        if not state:
            return

        memory = MemoryItem(
            id=f"{session_id}_memory_{int(time.time())}",
            content=content,
            memory_type=memory_type,
            priority=priority,
            timestamp=datetime.now(),
            tags=tags or set(),
            metadata=metadata or {},
        )

        # Add to LTM and enforce size limit
        new_ltm_memories = state.ltm_memories + [memory]
        if len(new_ltm_memories) > state.ltm_max_size:
            # Remove oldest low-priority memories first
            new_ltm_memories.sort(key=lambda m: (m.priority.value, m.timestamp), reverse=True)
            new_ltm_memories = new_ltm_memories[: state.ltm_max_size]

        updated_state = ConversationState(
            session_id=state.session_id,
            created_at=state.created_at,
            last_updated=datetime.now(),
            stm_turns=state.stm_turns,
            stm_max_size=state.stm_max_size,
            ltm_memories=new_ltm_memories,
            ltm_max_size=state.ltm_max_size,
            working_context=state.working_context,
            working_max_size=state.working_max_size,
            entity_references=state.entity_references,
            selection_mapping=state.selection_mapping,
            user_preferences=state.user_preferences,
            conversation_summary=state.conversation_summary,
            active_topics=state.active_topics,
        )

        await self.save_state(updated_state)

    async def resolve_reference(
        self,
        session_id: str,
        entity: str,
        resolved_value: str,
    ) -> None:
        """Resolve entity reference for referential resolution."""
        state = await self.get_state(session_id)
        if not state:
            return

        updated_entity_references = state.entity_references.copy()
        updated_entity_references[entity] = resolved_value

        updated_state = ConversationState(
            session_id=state.session_id,
            created_at=state.created_at,
            last_updated=datetime.now(),
            stm_turns=state.stm_turns,
            stm_max_size=state.stm_max_size,
            ltm_memories=state.ltm_memories,
            ltm_max_size=state.ltm_max_size,
            working_context=state.working_context,
            working_max_size=state.working_max_size,
            entity_references=updated_entity_references,
            selection_mapping=state.selection_mapping,
            user_preferences=state.user_preferences,
            conversation_summary=state.conversation_summary,
            active_topics=state.active_topics,
        )

        await self.save_state(updated_state)

    async def get_conversation_context(
        self,
        session_id: str,
        max_turns: int = 5,
        include_ltm: bool = True,
    ) -> List[Dict[str, str]]:
        """Get conversation context for LLM input."""
        state = await self.get_state(session_id)
        if not state:
            return []

        context = []

        # Add recent STM turns
        recent_turns = state.stm_turns[-max_turns:]
        for turn in recent_turns:
            context.append({"role": "user", "content": turn.user_query})
            context.append({"role": "assistant", "content": turn.assistant_response})

        # Add relevant LTM memories if requested
        if include_ltm and state.ltm_memories:
            ltm_context = []
            for memory in state.ltm_memories[-3:]:  # Last 3 LTM memories
                ltm_context.append(f"[Memory: {memory.content}]")

            if ltm_context:
                context.append(
                    {"role": "system", "content": f"Relevant memories: {' '.join(ltm_context)}"}
                )

        return context

    async def clear_session(self, session_id: str) -> None:
        """Clear all conversation state for a session."""
        await self._redis.delete(self._key(session_id))

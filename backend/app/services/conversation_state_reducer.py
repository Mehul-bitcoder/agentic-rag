from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple
from datetime import datetime

from app.services.conversation_memory import (
    ConversationState,
    ConversationTurn,
    MemoryItem,
    MemoryType,
    MemoryPriority,
    ConversationMemoryManager,
)


@dataclass(frozen=True)
class StateTransition:
    """Represents a state transition with deterministic rules."""

    from_state: str
    to_state: str
    trigger: str
    conditions: Dict[str, Any]
    actions: List[str]


class ConversationStateReducer:
    """Deterministic state reducer for conversation lifecycle management."""

    def __init__(self):
        self.memory_manager = ConversationMemoryManager()

        # Define state transition rules
        self.transitions = [
            StateTransition(
                from_state="initial",
                to_state="active",
                trigger="first_query",
                conditions={"turn_count": 1},
                actions=["initialize_stm", "set_active_topics"],
            ),
            StateTransition(
                from_state="active",
                to_state="summarizing",
                trigger="turn_limit_reached",
                conditions={"stm_size": 10},
                actions=["summarize_stm", "move_to_ltm"],
            ),
            StateTransition(
                from_state="summarizing",
                to_state="active",
                trigger="summary_complete",
                conditions={"summary_created": True},
                actions=["clear_stm", "continue_conversation"],
            ),
            StateTransition(
                from_state="active",
                to_state="idle",
                trigger="inactivity",
                conditions={"last_activity_minutes": 30},
                actions=["compress_memory", "save_state"],
            ),
            StateTransition(
                from_state="idle",
                to_state="active",
                trigger="new_query",
                conditions={"has_new_query": True},
                actions=["restore_context", "resume_conversation"],
            ),
        ]

    async def process_turn(
        self,
        session_id: str,
        user_query: str,
        assistant_response: str,
        entities: Optional[Set[str]] = None,
        topics: Optional[Set[str]] = None,
        intent: Optional[str] = None,
        complexity: float = 0.0,
    ) -> ConversationState:
        """Process a conversation turn with deterministic state management."""

        # Get current state
        current_state = await self.memory_manager.get_state(session_id)

        # Determine current conversation state
        conversation_state = self._determine_conversation_state(current_state)

        # Apply state-specific processing
        processed_state = await self._apply_state_transitions(
            current_state, conversation_state, user_query, assistant_response
        )

        # Add the new turn
        updated_state = await self.memory_manager.add_turn(
            session_id=session_id,
            user_query=user_query,
            assistant_response=assistant_response,
            entities=entities,
            topics=topics,
            intent=intent,
            complexity=complexity,
        )

        # Apply post-turn processing
        final_state = await self._apply_post_turn_processing(updated_state)

        return final_state

    def _determine_conversation_state(self, state: Optional[ConversationState]) -> str:
        """Determine the current conversation state."""
        if not state:
            return "initial"

        if len(state.stm_turns) >= state.stm_max_size:
            return "summarizing"

        if state.last_updated:
            time_since_update = datetime.now() - state.last_updated
            if time_since_update.total_seconds() > 1800:  # 30 minutes
                return "idle"

        return "active"

    async def _apply_state_transitions(
        self,
        current_state: Optional[ConversationState],
        conversation_state: str,
        user_query: str,
        assistant_response: str,
    ) -> Optional[ConversationState]:
        """Apply deterministic state transitions."""

        if not current_state:
            return None

        # Find applicable transitions
        applicable_transitions = [t for t in self.transitions if t.from_state == conversation_state]

        for transition in applicable_transitions:
            if self._check_transition_conditions(current_state, transition):
                await self._execute_transition_actions(
                    current_state, transition, user_query, assistant_response
                )

        return current_state

    def _check_transition_conditions(
        self,
        state: ConversationState,
        transition: StateTransition,
    ) -> bool:
        """Check if transition conditions are met."""
        conditions = transition.conditions

        if "turn_count" in conditions:
            if len(state.stm_turns) != conditions["turn_count"]:
                return False

        if "stm_size" in conditions:
            if len(state.stm_turns) < conditions["stm_size"]:
                return False

        if "last_activity_minutes" in conditions:
            if state.last_updated:
                time_since_update = datetime.now() - state.last_updated
                if time_since_update.total_seconds() < conditions["last_activity_minutes"] * 60:
                    return False

        return True

    async def _execute_transition_actions(
        self,
        state: ConversationState,
        transition: StateTransition,
        user_query: str,
        assistant_response: str,
    ) -> None:
        """Execute transition actions."""
        for action in transition.actions:
            if action == "summarize_stm":
                await self._summarize_stm_to_ltm(state)
            elif action == "move_to_ltm":
                await self._move_important_turns_to_ltm(state)
            elif action == "clear_stm":
                await self._clear_stm(state)
            elif action == "compress_memory":
                await self._compress_memory(state)

    async def _summarize_stm_to_ltm(self, state: ConversationState) -> None:
        """Summarize STM turns and move to LTM."""
        if not state.stm_turns:
            return

        # Create summary of STM turns
        summary_content = self._create_conversation_summary(state.stm_turns)

        # Add as LTM memory
        await self.memory_manager.add_memory(
            session_id=state.session_id,
            content=summary_content,
            memory_type=MemoryType.EPISODIC,
            priority=MemoryPriority.HIGH,
            tags=state.active_topics,
            metadata={
                "turn_count": len(state.stm_turns),
                "time_span": f"{state.stm_turns[0].timestamp} to {state.stm_turns[-1].timestamp}",
                "topics": list(state.active_topics),
            },
        )

    def _create_conversation_summary(self, turns: List[ConversationTurn]) -> str:
        """Create a summary of conversation turns."""
        if not turns:
            return ""

        # Extract key information
        topics = set()
        entities = set()
        intents = []

        for turn in turns:
            topics.update(turn.topics)
            entities.update(turn.entities_mentioned)
            if turn.intent:
                intents.append(turn.intent)

        # Create structured summary
        summary_parts = [
            f"Conversation summary ({len(turns)} turns):",
            f"Topics discussed: {', '.join(topics) if topics else 'General conversation'}",
            f"Key entities: {', '.join(entities) if entities else 'None mentioned'}",
            f"Primary intents: {', '.join(set(intents)) if intents else 'Informational'}",
        ]

        return " | ".join(summary_parts)

    async def _move_important_turns_to_ltm(self, state: ConversationState) -> None:
        """Move high-priority turns to LTM."""
        for turn in state.stm_turns:
            if turn.complexity > 0.7 or len(turn.entities_mentioned) > 2:
                await self.memory_manager.add_memory(
                    session_id=state.session_id,
                    content=f"Q: {turn.user_query} | A: {turn.assistant_response}",
                    memory_type=MemoryType.EPISODIC,
                    priority=MemoryPriority.HIGH,
                    tags=turn.topics,
                    metadata={
                        "turn_id": turn.turn_id,
                        "intent": turn.intent,
                        "complexity": turn.complexity,
                        "entities": list(turn.entities_mentioned),
                    },
                )

    async def _clear_stm(self, state: ConversationState) -> None:
        """Clear STM after summarization."""
        # This would be handled by the memory manager when updating state
        pass

    async def _compress_memory(self, state: ConversationState) -> None:
        """Compress memory for idle sessions."""
        # Remove low-priority LTM memories
        high_priority_memories = [
            memory
            for memory in state.ltm_memories
            if memory.priority in [MemoryPriority.HIGH, MemoryPriority.CRITICAL]
        ]

        # Keep only recent high-priority memories
        if len(high_priority_memories) > 20:
            high_priority_memories.sort(key=lambda m: m.timestamp, reverse=True)
            high_priority_memories = high_priority_memories[:20]

        # Update state with compressed memory
        compressed_state = ConversationState(
            session_id=state.session_id,
            created_at=state.created_at,
            last_updated=datetime.now(),
            stm_turns=[],  # Clear STM for idle sessions
            stm_max_size=state.stm_max_size,
            ltm_memories=high_priority_memories,
            ltm_max_size=state.ltm_max_size,
            working_context=[],  # Clear working context
            working_max_size=state.working_max_size,
            entity_references=state.entity_references,
            selection_mapping=state.selection_mapping,
            user_preferences=state.user_preferences,
            conversation_summary=state.conversation_summary,
            active_topics=set(),  # Clear active topics
        )

        await self.memory_manager.save_state(compressed_state)

    async def _apply_post_turn_processing(self, state: ConversationState) -> ConversationState:
        """Apply post-turn processing rules."""

        # Update entity references based on current turn
        latest_turn = state.stm_turns[-1] if state.stm_turns else None
        if latest_turn:
            updated_entity_references = state.entity_references.copy()

            # Add new entity references
            for entity in latest_turn.entities_mentioned:
                if entity not in updated_entity_references:
                    updated_entity_references[entity] = entity  # Default resolution

            # Create updated state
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

            await self.memory_manager.save_state(updated_state)
            return updated_state

        return state

    async def get_context_for_query(
        self,
        session_id: str,
        current_query: str,
        max_context_length: int = 4000,
    ) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
        """Get optimized context for current query."""

        state = await self.memory_manager.get_state(session_id)
        if not state:
            return [], {}

        context = []
        metadata = {
            "session_id": session_id,
            "conversation_state": self._determine_conversation_state(state),
            "stm_turns": len(state.stm_turns),
            "ltm_memories": len(state.ltm_memories),
            "active_topics": list(state.active_topics),
        }

        # Add recent STM turns
        recent_turns = state.stm_turns[-5:]  # Last 5 turns
        for turn in recent_turns:
            context.append({"role": "user", "content": turn.user_query})
            context.append({"role": "assistant", "content": turn.assistant_response})

        # Add relevant LTM memories
        relevant_memories = self._find_relevant_memories(state.ltm_memories, current_query)
        if relevant_memories:
            memory_context = "Relevant memories: " + " | ".join(
                [memory.content for memory in relevant_memories[:3]]
            )
            context.append({"role": "system", "content": memory_context})

        # Add entity resolution context
        if state.entity_references:
            entity_context = "Entity references: " + ", ".join(
                [f"{entity} -> {resolved}" for entity, resolved in state.entity_references.items()]
            )
            context.append({"role": "system", "content": entity_context})

        return context, metadata

    def _find_relevant_memories(
        self,
        memories: List[MemoryItem],
        query: str,
    ) -> List[MemoryItem]:
        """Find memories relevant to current query."""
        query_lower = query.lower()
        relevant_memories = []

        for memory in memories:
            # Check content relevance
            if any(word in memory.content.lower() for word in query_lower.split()):
                relevant_memories.append(memory)
            # Check tag relevance
            elif any(tag.lower() in query_lower for tag in memory.tags):
                relevant_memories.append(memory)

        # Sort by priority and recency
        relevant_memories.sort(key=lambda m: (m.priority.value, m.timestamp), reverse=True)

        return relevant_memories

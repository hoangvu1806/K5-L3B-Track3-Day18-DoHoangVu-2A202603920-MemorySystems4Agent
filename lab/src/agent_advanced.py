from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    answer_from_facts,
    estimate_tokens,
    extract_profile_updates,
    extract_profile_updates_with_confidence,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: within-session memory + persistent `User.md` + compact memory.

    Optional bonus controls:
    - B1: filters extracted facts using `self.config.confidence_threshold`.
    - B2: controlled memory decay when `decay_half_life` is set (disabled by default for core).
    """

    def __init__(
        self,
        config: LabConfig | None = None,
        force_offline: bool = False,
        *,
        decay_half_life: int | None = None,
        decay_min_strength: float = 0.35,
        decay_pinned_fields: set[str] | None = None,
    ) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_scopes: dict[str, set[str]] = {}
        self.decay_half_life = decay_half_life
        self.decay_min_strength = decay_min_strength
        self.decay_pinned_fields = set(decay_pinned_fields) if decay_pinned_fields else set()
        self._user_steps: dict[str, int] = {}
        self.rejected_low_confidence: list[tuple[str, str, float]] = []
        self.pruned_by_decay: dict[str, list[str]] = {}
        self.langchain_agent = None

    def _scope_thread(self, user_id: str, thread_id: str) -> str:
        scoped = f"{user_id}::{thread_id}"
        self._thread_scopes.setdefault(thread_id, set()).add(scoped)
        return scoped

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        scopes = self._thread_scopes.get(thread_id)
        if not scopes:
            return self.compact_memory.compaction_count(thread_id)
        return sum(self.compact_memory.compaction_count(scoped) for scoped in scopes)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        step = self._user_steps.get(user_id, 0) + 1
        self._user_steps[user_id] = step

        scored = extract_profile_updates_with_confidence(message)
        updates: dict[str, str] = {}
        for key, (value, conf) in scored.items():
            if conf >= self.config.confidence_threshold:
                updates[key] = value
            else:
                self.rejected_low_confidence.append((key, value, conf))

        if updates:
            self.profile_store.upsert_facts(user_id, updates)
            if self.decay_half_life is not None:
                self.profile_store.record_fact_access(user_id, updates.keys(), step)

        if self.decay_half_life is not None:
            pruned = self.profile_store.apply_decay(
                user_id,
                current_step=step,
                half_life=self.decay_half_life,
                min_strength=self.decay_min_strength,
                pinned_fields=self.decay_pinned_fields,
            )
            if pruned:
                self.pruned_by_decay.setdefault(user_id, []).extend(pruned)

        scoped = self._scope_thread(user_id, thread_id)
        self.compact_memory.append(scoped, "user", message)

        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        reply_text = self._offline_response(user_id, thread_id, message)

        self.compact_memory.append(scoped, "assistant", reply_text)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0)
            + estimate_tokens(message)
            + estimate_tokens(reply_text)
        )
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        )

        return {
            "response": reply_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        scoped = self._scope_thread(user_id, thread_id)
        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(scoped)
        summary_text = str(ctx.get("summary", ""))
        messages = ctx.get("messages", [])

        total = estimate_tokens(profile_text) + estimate_tokens(summary_text)
        if isinstance(messages, list):
            for msg in messages:
                total += estimate_tokens(msg.get("content", ""))
        return total

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        facts = self.profile_store.read_facts(user_id)
        if not facts:
            raw_profile = self.profile_store.read_text(user_id)
            if raw_profile:
                facts = extract_profile_updates(raw_profile, min_confidence=self.config.confidence_threshold)

        answer = answer_from_facts(
            message,
            facts,
            empty_reply="Mình chưa có thông tin này trong hồ sơ hiện tại.",
        )
        if answer is not None:
            if self.decay_half_life is not None:
                step = self._user_steps.get(user_id, 1)
                recalled_keys = [k for k, v in facts.items() if v and v.casefold() in answer.casefold()]
                self.profile_store.record_fact_access(user_id, recalled_keys, step)
            return answer
        return "Đã ghi nhận thông tin."

    def _maybe_build_langchain_agent(self):
        raise NotImplementedError

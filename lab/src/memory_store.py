from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Iterable

from vi_text import find_known_locations, normalize_text, split_sentences

PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_LABEL_TO_FIELD = {normalize_text(v).casefold(): k for k, v in PROFILE_FIELDS.items()}
_LABEL_TO_FIELD.update({k.casefold(): k for k in PROFILE_FIELDS})

_QUESTION_RE = re.compile(
    r"(?:\?\s*$"
    r"|\b(?:là gì|tên gì|ở đâu|làm nghề gì|nghề gì|nuôi con gì|phải không|đúng không"
    r"|như thế nào|đâu mới là|bạn có biết|có sống ở|có ở .* không"
    r"|nhắc lại (?:giúp|xem)|thử nhớ lại|bạn có thể nhắc lại)\b)",
    re.IGNORECASE,
)

_CLAUSE_SPLIT_RE = re.compile(
    r"(?:\s*[,;]\s*|\s+(?:nhưng|chứ|mặc dù|tuy nhiên|dù|còn)\s+)",
    re.IGNORECASE,
)

_NEGATION_OR_NOISE_RE = re.compile(
    r"\b(?:không còn|không sống|không ở|không phải|không làm|chứ không|đừng nói|đừng lấy"
    r"|chỉ là câu đùa|câu đùa|đùa với|chỉ là nơi|nơi đi họp|đi họp|bay ra họp|đi công tác"
    r"|ví dụ cũ|thông tin cũ|nghề cũ|lúc đầu|trước đó|trước đây|nhắc lại .* như ví dụ)\b",
    re.IGNORECASE,
)

_RESIDENCY_CUE_RE = re.compile(
    r"\b(?:sống ở|đang ở|hiện ở|vẫn ở|mình ở|tôi ở|em ở|nơi ở|chuyển (?:sang|ra|vào|lên|xuống|về|đến|tới)"
    r"|cập nhật từ|đang làm việc ở)\b",
    re.IGNORECASE,
)

_FALLBACK_LOCATION_RE = re.compile(
    r"(?:sống ở|đang ở|hiện ở|vẫn ở|nơi ở(?:\s+hiện\s+tại)?\s+là|"
    r"chuyển\s+(?:sang|ra|vào|lên|xuống|về|đến|tới)(?:\s+sống)?(?:\s+ở)?)\s+"
    r"([A-ZÀ-Ỹ][\wÀ-ỹ.\-]*(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ.\-]*){0,3})",
)

_NAME_PATTERNS = (
    re.compile(
        r"\b(?:mình|tôi|em)\s+tên(?:\s+là)?\s+([^\.,;!?\n]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\btên\s+(?:của\s+)?(?:mình|tôi|em)\s+là\s+([^\.,;!?\n]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:^|[:;,]\s*)tên\s+([A-ZÀ-Ỹ][\wÀ-ỹ]*(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ]*){0,3})",
    ),
)

_PROFESSION_PATTERNS = (
    re.compile(
        r"\b(?:đang\s+làm|vẫn\s+làm|và\s+làm|mình\s+làm|tôi\s+làm|em\s+làm|chuyển\s+sang(?:\s+làm)?)\s+([^,\.;!?\n]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bnghề(?:\s+nghiệp)?(?:\s+của\s+(?:mình|tôi|em)|\s+hiện\s+tại)?(?:\s+(?:thì\s+)?(?:vẫn|hiện))?\s+là\s+([^,\.;!?\n]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:^|[:;,]\s*)nghề\s+(?!nghiệp\b)([^,\.;!?\n]+)",
        re.IGNORECASE,
    ),
)

_NON_PROFESSION_PREFIXES = (
    "việc", "sạch", "gì", "theo", "sai", "đúng", "thế", "vậy", "như",
    "bài", "lab", "test", "lại", "gọn", "nó", "được", "thêm", "một",
    "nghiệp", "cũ", "mới", "của", "hiện", "này", "đó", "sống", "ở",
)

_STYLE_CUE_RE = re.compile(
    r"(?:(?:style|kiểu|cách)\s+(?:trả lời|giải thích|trình bày)[^:\.;!?\n]*[:\-]?\s*"
    r"|(?:muốn|hãy)\s+(?:bạn\s+)?(?:trả lời|giải thích|giữ câu trả lời|câu trả lời)\s+)"
    r"([^\.;!?\n]+)",
    re.IGNORECASE,
)

_STYLE_TRAITS_RE = re.compile(
    r"\b(?:ngắn gọn|ngắn|gọn|bullet|ví dụ|cấu trúc|trade-off|rõ ý|thực tế|thực chiến"
    r"|chi tiết|súc tích|định lượng|so sánh|trực tiếp|từng bước)\b",
    re.IGNORECASE,
)

_DRINK_PATTERNS = (
    re.compile(r"\bđồ uống yêu thích(?:\s+của\s+(?:mình|tôi|em))?\s+là\s+([^\.;!?\n]+)", re.IGNORECASE),
    re.compile(r"\b(?:mình|tôi|em)\s+(?:vẫn\s+|thích\s+|hay\s+)?uống\s+([^\.;!?\n]+)", re.IGNORECASE),
)

_FOOD_PATTERNS = (
    re.compile(r"\bmón(?:\s+ăn)?\s+yêu\s+thích(?:\s+của\s+(?:mình|tôi|em))?\s+là\s+([^\.;!?\n]+)", re.IGNORECASE),
    re.compile(r"\b(?:mình|tôi|em)\s+thích\s+ăn\s+([^\.;!?\n]+)", re.IGNORECASE),
)

_PET_PATTERNS = (
    re.compile(r"\b(?:mình|tôi|em)\s+(?:đang\s+)?nuôi\s+(?:một\s+)?(?:bé\s+|con\s+|chú\s+)?([^\.;!?\n]+)", re.IGNORECASE),
    re.compile(r"\bthú cưng(?:\s+của\s+(?:mình|tôi|em))?\s+là\s+([^\.;!?\n]+)", re.IGNORECASE),
)

_INTEREST_PATTERNS = (
    re.compile(r"\b(?:mình|tôi|em)\s+(?:đang\s+)?quan tâm(?:\s+nhiều)?\s+(?:đến|tới)\s+([^\.;!?\n]+)", re.IGNORECASE),
    re.compile(r"(?<!cách\s)(?<!kiểu\s)\b(?:mình|tôi|em)\s+(?:còn\s+|vẫn\s+)?thích\s+([^\.;!?\n]+)", re.IGNORECASE),
)

_INTEREST_SKIP_RE = re.compile(
    r"^(?:cách|kiểu|tin\b|câu trả lời|style|trả lời|giải thích|ăn\b|uống\b|so sánh|các câu trả lời|hơn\b)",
    re.IGNORECASE,
)

_MULTI_VALUE_FIELDS = {"response_style", "interests"}
_CORRECTION_CUE_RE = re.compile(r"\b(?:không còn|đổi sang|chuyển sang|chuyển ra|chuyển vào|chuyển về|thay vì|đính chính)\b", re.IGNORECASE)
_LOW_CONFIDENCE_RE = re.compile(
    r"\b(?:có lẽ|hình như|chắc là|chắc sẽ|đang cân nhắc|đang tính|dự định|tính chuyển"
    r"|có thể sẽ|tạm thời|chưa chắc|không chắc|nghe nói|hơi muốn)\b",
    re.IGNORECASE,
)

_RECALL_INTENT_RE = re.compile(
    r"(?:\?\s*$"
    r"|\b(?:nhắc lại|tóm tắt|mô tả|nhớ lại|cho mình biết|bạn nhớ gì|bạn có biết|bạn biết .* là ai"
    r"|là gì|tên gì|ở đâu|nghề gì|con gì|như thế nào|đâu mới là)\b)",
    re.IGNORECASE,
)

_FIELD_QUERY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("name", re.compile(r"\b(?:tên|là ai)\b", re.IGNORECASE)),
    ("location", re.compile(r"\b(?:ở đâu|nơi ở|nơi sống|sống ở|đang sống|đang ở|còn ở|địa chỉ)\b", re.IGNORECASE)),
    ("profession", re.compile(r"\b(?:nghề|công việc|làm nghề)\b", re.IGNORECASE)),
    ("response_style", re.compile(r"\b(?:style|kiểu trả lời|cách trả lời|phong cách)\b", re.IGNORECASE)),
    ("interests", re.compile(r"\b(?:quan tâm|sở thích|kỹ thuật)\b", re.IGNORECASE)),
    ("favorite_drink", re.compile(r"\b(?:đồ uống|uống)\b", re.IGNORECASE)),
    ("favorite_food", re.compile(r"\b(?:món ăn|món)\b", re.IGNORECASE)),
    ("pet", re.compile(r"\b(?:nuôi|thú cưng|con gì)\b", re.IGNORECASE)),
)


def is_recall_query(message: str) -> bool:
    text = normalize_text(message)
    return bool(text and _RECALL_INTENT_RE.search(text))


def answer_from_facts(message: str, facts: dict[str, str], empty_reply: str) -> str | None:
    """Answer a recall question deterministically from a fact dict, or return None if not a query."""
    text = normalize_text(message)
    if not is_recall_query(text):
        return None

    requested = [field for field, pat in _FIELD_QUERY_PATTERNS if pat.search(text)]
    if not requested and re.search(r"\b(?:tóm tắt|mô tả|nhớ gì|nhắc lại|về mình)\b", text, re.IGNORECASE):
        requested = [k for k in PROFILE_FIELDS if k in facts]

    if not requested:
        return empty_reply

    matched = [f"{PROFILE_FIELDS[k]}: {facts[k]}" for k in requested if facts.get(k)]
    if not matched:
        return empty_reply
    return "; ".join(matched) + "."


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from normalized character length."""
    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    return max(1, math.ceil(len(cleaned) / 4))


def _clean_tail(value: str, stop_pattern: str) -> str:
    cleaned = re.split(stop_pattern, value, maxsplit=1, flags=re.IGNORECASE)[0]
    return normalize_text(cleaned).strip(" ,;:-.")


def _is_question(sentence: str) -> bool:
    return bool(_QUESTION_RE.search(sentence))


def _extract_name(sentence: str) -> str | None:
    if _NEGATION_OR_NOISE_RE.search(sentence):
        return None
    for pattern in _NAME_PATTERNS:
        match = pattern.search(sentence)
        if not match:
            continue
        candidate = _clean_tail(
            match.group(1),
            r"\s*(?:,|;|\bvà\b|\bhiện\b|\bđang\b|\bở\b|\blàm\b|\bnghề\b|\bnơi\b|\bthích\b|\bmuốn\b|\bnhé\b)",
        )
        if candidate and len(candidate) <= 50:
            return candidate
    return None


def _extract_location(sentence: str) -> str | None:
    # Handle explicit "từ <old> sang/ra/vào/lên/xuống/về/đến/tới <new>" transitions first
    move_match = re.search(
        r"\btừ\b.+\b(?:sang|ra|vào|lên|xuống|về|đến|tới)\b(.+)",
        sentence,
        re.IGNORECASE,
    )
    if move_match and not re.search(r"\b(?:đùa|đừng lấy|ví dụ cũ)\b", sentence, re.IGNORECASE):
        locs = find_known_locations(move_match.group(1))
        if locs:
            return locs[0][0]

    for clause in _CLAUSE_SPLIT_RE.split(sentence):
        clause = normalize_text(clause)
        if not clause or _NEGATION_OR_NOISE_RE.search(clause):
            continue
        if not _RESIDENCY_CUE_RE.search(clause):
            continue
        locs = find_known_locations(clause)
        if locs:
            return locs[-1][0]
        match = _FALLBACK_LOCATION_RE.search(clause)
        if match:
            return normalize_text(match.group(1))
    return None


def _extract_profession(sentence: str) -> str | None:
    for clause in _CLAUSE_SPLIT_RE.split(sentence):
        clause = normalize_text(clause)
        if not clause or _NEGATION_OR_NOISE_RE.search(clause):
            continue
        if re.search(r"\b(?:nếu|giả sử|ví dụ|rất giống)\b", clause, re.IGNORECASE):
            continue
        for pattern in _PROFESSION_PATTERNS:
            match = pattern.search(clause)
            if not match:
                continue
            candidate = _clean_tail(
                match.group(1),
                r"\s*(?:,|;|\bcho\b|\bở\b|\btại\b|\bvới\b|\bđể\b|\bnữa\b|\bnhé\b|\bnha\b|\bvà\b|\bkhông đổi\b|\bchứ\b)",
            )
            low = candidate.casefold()
            if not candidate or len(candidate) > 60:
                continue
            if any(low == p or low.startswith(p + " ") for p in _NON_PROFESSION_PREFIXES):
                continue
            return candidate
    return None


def _extract_first(sentence: str, patterns: tuple[re.Pattern[str], ...], stop_pattern: str) -> str | None:
    if _NEGATION_OR_NOISE_RE.search(sentence):
        return None
    for pattern in patterns:
        match = pattern.search(sentence)
        if not match:
            continue
        candidate = _clean_tail(match.group(1), stop_pattern)
        if candidate and len(candidate) <= 80:
            return candidate
    return None


def _extract_style(sentence: str) -> str | None:
    if re.search(r"\b(?:không thích|đừng lấy|ví dụ cũ)\b", sentence, re.IGNORECASE):
        if not re.search(r"\b(?:hãy trả lời|trả lời)\b", sentence, re.IGNORECASE):
            return None
    match = _STYLE_CUE_RE.search(sentence)
    if not match:
        return None
    candidate = _clean_tail(
        match.group(1),
        r"\s*(?:\bnhư mình từng nhắc\b|\bkhi nói về\b|\bkhi có thể\b|\bnhé\b)",
    )
    if not candidate or not _STYLE_TRAITS_RE.search(candidate):
        return None
    return candidate


def _extract_interests(sentence: str) -> str | None:
    if re.search(r"\b(?:không thích|chỉ là câu đùa|câu đùa)\b", sentence, re.IGNORECASE):
        return None
    for pattern in _INTEREST_PATTERNS:
        match = pattern.search(sentence)
        if not match:
            continue
        candidate = _clean_tail(
            match.group(1),
            r"\s*(?:\bvì\b|\bnên\b|\bnhưng\b|\bđể\b|\bnhé\b|\bvà cách\b)",
        )
        if not candidate or _INTEREST_SKIP_RE.search(candidate):
            continue
        if len(candidate) <= 100:
            return candidate
    return None


def merge_profile_value(field_name: str, existing: str | None, new_value: str, replace: bool = False) -> str:
    """Merge multi-valued fields cleanly while overwriting single-valued fields."""
    new_clean = normalize_text(new_value)
    if not existing or replace or field_name not in _MULTI_VALUE_FIELDS:
        return new_clean
    old_clean = normalize_text(existing)
    if new_clean.casefold() in old_clean.casefold():
        return old_clean
    if old_clean.casefold() in new_clean.casefold():
        return new_clean
    parts = [p.strip() for p in old_clean.split(";") if p.strip()]
    if any(new_clean.casefold() == p.casefold() for p in parts):
        return old_clean
    parts.append(new_clean)
    return "; ".join(parts[-3:])


@dataclass
class UserProfileStore:
    """Persistent storage for per-user `User.md` files."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        raw = (user_id or "").strip()
        if not raw or raw in {".", ".."} or any(ch in raw for ch in ("/", "\\", ":", "\x00")) or ".." in raw:
            raise ValueError(f"Unsafe user_id: {user_id!r}")

        if re.fullmatch(r"[A-Za-z0-9._-]+", raw):
            folder = raw
        else:
            slug = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._-") or "user"
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
            folder = f"{slug}_{digest}"

        root_resolved = self.root_dir.resolve()
        candidate = (self.root_dir / folder / "User.md")
        if not candidate.resolve().is_relative_to(root_resolved):
            raise ValueError(f"User path escapes profile root: {user_id!r}")
        return candidate

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        content = self.read_text(user_id)
        if search_text not in content:
            return False
        updated = content.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def read_facts(self, user_id: str) -> dict[str, str]:
        text = self.read_text(user_id)
        if not text:
            return {}
        facts: dict[str, str] = {}
        for line in text.splitlines():
            match = re.match(r"^\s*-\s*([^:]+):\s*(.+?)\s*$", line)
            if not match:
                continue
            raw_key = normalize_text(match.group(1)).casefold()
            value = normalize_text(match.group(2))
            field_key = _LABEL_TO_FIELD.get(raw_key)
            if field_key and value:
                facts[field_key] = value
        return facts

    def upsert_facts(self, user_id: str, updates: dict[str, str], replace_fields: set[str] | None = None) -> Path | None:
        if not updates:
            return None
        facts = self.read_facts(user_id)
        replace_set = replace_fields or set()
        for key, value in updates.items():
            if not value:
                continue
            facts[key] = merge_profile_value(key, facts.get(key), value, replace=key in replace_set)
        return self.write_text(user_id, format_profile_markdown(facts))

    def _meta_path_for(self, user_id: str) -> Path:
        return self.path_for(user_id).parent / "memory_meta.json"

    def read_fact_metadata(self, user_id: str) -> dict[str, dict[str, int]]:
        meta_path = self._meta_path_for(user_id)
        if not meta_path.exists():
            return {}
        return json.loads(meta_path.read_text(encoding="utf-8"))

    def record_fact_access(self, user_id: str, keys: Iterable[str], step: int) -> None:
        key_list = [k for k in keys if k]
        if not key_list:
            return
        meta = self.read_fact_metadata(user_id)
        for key in key_list:
            entry = meta.get(key, {"last_step": step, "hits": 0})
            entry["last_step"] = max(int(entry.get("last_step", 0)), int(step))
            entry["hits"] = int(entry.get("hits", 0)) + 1
            meta[key] = entry
        meta_path = self._meta_path_for(user_id)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")

    def apply_decay(
        self,
        user_id: str,
        current_step: int,
        half_life: int = 12,
        min_strength: float = 0.35,
        pinned_fields: set[str] | None = None,
    ) -> list[str]:
        """Prune unreinforced stale facts whose retention score falls below `min_strength`."""
        facts = self.read_facts(user_id)
        if not facts:
            return []
        meta = self.read_fact_metadata(user_id)
        pinned = pinned_fields or set()
        pruned: list[str] = []

        for key in list(facts.keys()):
            if key in pinned:
                continue
            entry = meta.get(key)
            if not entry:
                continue
            strength = fact_retention_score(
                last_step=int(entry.get("last_step", 0)),
                hits=int(entry.get("hits", 1)),
                current_step=current_step,
                half_life=half_life,
            )
            if strength < min_strength:
                del facts[key]
                meta.pop(key, None)
                pruned.append(key)

        if pruned:
            self.write_text(user_id, format_profile_markdown(facts))
            meta_path = self._meta_path_for(user_id)
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
        return sorted(pruned)


def fact_retention_score(last_step: int, hits: int, current_step: int, half_life: int) -> float:
    """Deterministic time + frequency retention score in (0, 1]."""
    elapsed = max(0, current_step - last_step)
    hl = max(1, half_life)
    time_decay = 2.0 ** (-elapsed / hl)
    frequency_boost = 1.0 + 0.25 * math.log1p(max(0, hits))
    return min(1.0, time_decay * frequency_boost)


def format_profile_markdown(facts: dict[str, str]) -> str:
    lines = ["# User Profile", ""]
    for key, label in PROFILE_FIELDS.items():
        if key in facts and facts[key]:
            lines.append(f"- {label}: {facts[key]}")
    for key, value in facts.items():
        if key not in PROFILE_FIELDS and value:
            lines.append(f"- {key}: {value}")
    return "\n".join(lines) + "\n"


def _sentence_confidence(sentence: str, is_correction: bool) -> float:
    if _LOW_CONFIDENCE_RE.search(sentence):
        return 0.45
    if is_correction:
        return 0.95
    return 0.90


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """Extract candidate facts paired with deterministic confidence scores in [0, 1]."""
    scored: dict[str, tuple[str, float]] = {}
    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue
        is_correction = bool(_CORRECTION_CUE_RE.search(sentence))
        conf = _sentence_confidence(sentence, is_correction)

        candidates = {
            "name": _extract_name(sentence),
            "location": _extract_location(sentence),
            "profession": _extract_profession(sentence),
            "response_style": _extract_style(sentence),
            "favorite_drink": _extract_first(sentence, _DRINK_PATTERNS, r"\s*(?:,|;|\bnhư cũ\b|\bnhưng\b|\bmỗi ngày\b|\bnhé\b)"),
            "favorite_food": _extract_first(sentence, _FOOD_PATTERNS, r"\s*(?:,|;|\bnhưng\b|\bvà\b|\bnhé\b)"),
            "pet": _extract_first(sentence, _PET_PATTERNS, r"\s*(?:\bvì\b|\bnên\b|\bnhưng\b|\bnhé\b)"),
            "interests": _extract_interests(sentence),
        }

        for key, value in candidates.items():
            if not value:
                continue
            if key in _MULTI_VALUE_FIELDS and key in scored:
                prev_val, prev_conf = scored[key]
                merged = merge_profile_value(key, prev_val, value, replace=is_correction)
                scored[key] = (merged, max(prev_conf, conf))
            else:
                scored[key] = (value, conf)

    return scored


def extract_profile_updates(message: str, min_confidence: float = 0.7) -> dict[str, str]:
    """Extract stable profile facts meeting `min_confidence`, ignoring questions and noise."""
    scored = extract_profile_updates_with_confidence(message)
    return {key: val for key, (val, conf) in scored.items() if conf >= min_confidence}


def _truncate_snippet(text: str, max_chars: int = 90) -> str:
    cleaned = normalize_text(text)
    first_sentence = split_sentences(cleaned)[0] if cleaned else ""
    snippet = first_sentence or cleaned
    if len(snippet) > max_chars:
        snippet = snippet[: max_chars - 3].rstrip() + "..."
    return snippet


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages preserving extracted facts and concise notes."""
    if not messages:
        return ""

    facts: dict[str, str] = {}
    notes: list[str] = []
    seen_notes: set[str] = set()

    for msg in messages:
        role = msg.get("role", "user")
        content = normalize_text(msg.get("content", ""))
        if not content:
            continue
        if role == "user":
            for key, value in extract_profile_updates(content).items():
                facts[key] = merge_profile_value(key, facts.get(key), value)
        snippet = _truncate_snippet(content)
        norm_key = snippet.casefold()
        if snippet and norm_key not in seen_notes:
            seen_notes.add(norm_key)
            notes.append(f"{role}: {snippet}")

    parts: list[str] = []
    if facts:
        fact_line = "; ".join(f"{PROFILE_FIELDS.get(k, k)}={v}" for k, v in facts.items())
        parts.append(f"Facts: {fact_line}")
    if notes:
        parts.append("Notes: " + " | ".join(notes[:max_items]))
    return "\n".join(parts)


@dataclass
class CompactMemoryManager:
    """Per-thread short-term memory with automatic compaction into a rolling summary."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
                "_facts": {},
                "_notes": [],
            }
        return self.state[thread_id]

    def _thread_tokens(self, thread_state: dict[str, object]) -> int:
        summary_text = str(thread_state["summary"])
        messages = thread_state["messages"]
        assert isinstance(messages, list)
        total = estimate_tokens(summary_text)
        for msg in messages:
            total += estimate_tokens(msg.get("content", ""))
        return total

    def _rebuild_summary(self, thread_state: dict[str, object], older: list[dict[str, str]], max_notes: int = 4) -> str:
        facts = thread_state["_facts"]
        notes = thread_state["_notes"]
        assert isinstance(facts, dict) and isinstance(notes, list)

        seen = {n.casefold() for n in notes}
        for msg in older:
            role = msg.get("role", "user")
            content = normalize_text(msg.get("content", ""))
            if not content:
                continue
            if role == "user":
                for key, value in extract_profile_updates(content).items():
                    facts[key] = merge_profile_value(key, facts.get(key), value)
            snippet = _truncate_snippet(content)
            entry = f"{role}: {snippet}"
            if snippet and entry.casefold() not in seen:
                seen.add(entry.casefold())
                notes.append(entry)

        if len(notes) > max_notes:
            notes[:] = [notes[0], *notes[-(max_notes - 1):]] if max_notes > 1 else notes[-1:]

        parts: list[str] = []
        if facts:
            fact_line = "; ".join(f"{PROFILE_FIELDS.get(k, k)}={v}" for k, v in facts.items())
            parts.append(f"Facts: {fact_line}")
        if notes:
            parts.append("Notes: " + " | ".join(notes))
        return "\n".join(parts)

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread_state = self._ensure_thread(thread_id)
        messages = thread_state["messages"]
        assert isinstance(messages, list)
        messages.append({"role": role, "content": content})

        keep = max(0, self.keep_messages)
        if self._thread_tokens(thread_state) > self.threshold_tokens and len(messages) > keep:
            split_idx = len(messages) - keep
            older = messages[:split_idx]
            recent = messages[split_idx:]
            if older:
                thread_state["summary"] = self._rebuild_summary(thread_state, older)
                thread_state["messages"] = recent
                thread_state["compactions"] = int(thread_state["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread_state = self.state.get(thread_id)
        if not thread_state:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": list(thread_state["messages"]),
            "summary": str(thread_state["summary"]),
            "compactions": int(thread_state["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        thread_state = self.state.get(thread_id)
        if not thread_state:
            return 0
        return int(thread_state["compactions"])

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config
from memory_store import CompactMemoryManager, UserProfileStore


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path) -> LabConfig:
    """Build an isolated offline config pointing state_dir into tmp_path."""
    base = load_config(Path(__file__).resolve().parents[3])
    return replace(
        base,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify User.md supports read, write, single-occurrence edit, size, and user isolation."""
    store = UserProfileStore(tmp_path / "profiles")

    assert store.read_text("minh_quan") == ""
    assert store.file_size("minh_quan") == 0

    written = store.write_text("minh_quan", "- Nơi ở hiện tại: Cần Thơ\n- Ghi chú: Cần Thơ\n")
    store.write_text("thu_ha", "- Nơi ở hiện tại: Quy Nhơn\n")

    assert written == store.path_for("minh_quan")
    assert store.file_size("minh_quan") == len("- Nơi ở hiện tại: Cần Thơ\n- Ghi chú: Cần Thơ\n".encode("utf-8"))

    # edit_text replaces only the first occurrence
    assert store.edit_text("minh_quan", "Cần Thơ", "Đà Lạt") is True
    assert store.read_text("minh_quan") == "- Nơi ở hiện tại: Đà Lạt\n- Ghi chú: Cần Thơ\n"
    assert store.edit_text("minh_quan", "không tồn tại", "Huế") is False

    # Other user's profile remains untouched
    assert store.read_text("thu_ha") == "- Nơi ở hiện tại: Quy Nhơn\n"


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction, keep recent messages, and preserve older facts."""
    cfg = make_config(tmp_path)
    manager = CompactMemoryManager(
        threshold_tokens=cfg.compact_threshold_tokens,
        keep_messages=cfg.compact_keep_messages,
    )

    manager.append("thread-long", "user", "Mình tên là Trần Minh Quân và sống ở Cần Thơ.")
    for idx in range(12):
        manager.append(
            "thread-long",
            "user",
            f"Ghi chú dài số {idx}: " + ("chi tiết kỹ thuật về hàng đợi và bộ nhớ đệm " * 10),
        )
    manager.append("thread-long", "user", "Tin gần nhất thứ nhất.")
    manager.append("thread-long", "user", "Tin gần nhất thứ hai.")

    ctx = manager.context("thread-long")
    assert manager.compaction_count("thread-long") >= 2
    assert ctx["compactions"] == manager.compaction_count("thread-long")
    assert len(ctx["messages"]) == cfg.compact_keep_messages
    assert [m["content"] for m in ctx["messages"]] == [
        "Tin gần nhất thứ nhất.",
        "Tin gần nhất thứ hai.",
    ]
    assert "trần minh quân" in _norm(str(ctx["summary"]))
    assert manager.compaction_count("thread-other") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify Advanced recalls across new threads and restarts while Baseline forgets."""
    cfg_base = make_config(tmp_path / "base")
    cfg_adv = make_config(tmp_path / "adv")

    baseline = BaselineAgent(cfg_base, force_offline=True)
    advanced = AdvancedAgent(cfg_adv, force_offline=True)

    intro = "Mình tên là Bảo Ngọc. Mình sống ở Quy Nhơn và làm data engineer. Đồ uống yêu thích là trà đào."
    baseline.reply("bao_ngoc", "session-1", intro)
    advanced.reply("bao_ngoc", "session-1", intro)

    # Baseline remembers inside the same thread
    same_thread_base = _norm(baseline.reply("bao_ngoc", "session-1", "Mình tên gì?")["response"])
    assert "bảo ngọc" in same_thread_base

    # Baseline forgets in a fresh thread and creates no User.md
    fresh_base = _norm(
        baseline.reply("bao_ngoc", "session-2", "Mình tên gì, ở đâu và làm nghề gì?")["response"]
    )
    assert "bảo ngọc" not in fresh_base
    assert "quy nhơn" not in fresh_base
    assert baseline.memory_file_size("bao_ngoc") == 0

    # Advanced persists to disk and recalls after a fresh instance restart
    assert advanced.memory_file_size("bao_ngoc") > 0
    restarted = AdvancedAgent(cfg_adv, force_offline=True)
    fresh_adv = _norm(
        restarted.reply(
            "bao_ngoc",
            "session-2",
            "Mình tên gì, đang ở đâu, làm nghề gì và đồ uống yêu thích là gì?",
        )["response"]
    )
    assert "bảo ngọc" in fresh_adv
    assert "quy nhơn" in fresh_adv
    assert "data engineer" in fresh_adv
    assert "trà đào" in fresh_adv


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Verify compaction keeps Advanced prompt load lower than Baseline on a long thread."""
    cfg_base = make_config(tmp_path / "base")
    cfg_adv = make_config(tmp_path / "adv")

    baseline = BaselineAgent(cfg_base, force_offline=True)
    advanced = AdvancedAgent(cfg_adv, force_offline=True)

    for idx in range(28):
        msg = f"Lượt {idx}: " + ("phân tích kiến trúc hệ thống phân tán và đo lường độ trễ " * 10)
        baseline.reply("stress_user", "long-thread", msg)
        advanced.reply("stress_user", "long-thread", msg)

    assert baseline.compaction_count("long-thread") == 0
    assert advanced.compaction_count("long-thread") > 0
    assert 0 < advanced.prompt_token_usage("long-thread") < baseline.prompt_token_usage("long-thread")


def test_out_of_dataset_correction_noise_and_isolation(tmp_path: Path) -> None:
    """Verify correction overwrites old facts, ignores jokes/business trips, and isolates users."""
    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("user_x", "t1", "Mình tên là Gia Huy. Mình đang sống ở Vinh và làm QA engineer.")
    agent.reply("user_x", "t1", "Mình không còn ở Vinh nữa, giờ mình chuyển sang sống ở Cần Thơ.")
    agent.reply("user_x", "t1", "Mình không còn làm QA engineer, giờ chuyển sang security engineer.")
    agent.reply("user_x", "t1", "Tokyo chỉ là nơi đi họp, mình không sống ở đó.")
    agent.reply("user_x", "t1", "CEO chỉ là câu đùa, nghề của mình vẫn là security engineer.")
    agent.reply("user_x", "t2", "Mình có còn ở Vinh không?")

    agent.reply("user_y", "t1", "Mình tên là Thanh Trúc. Mình ở Hải Phòng và làm designer.")

    ans_x = _norm(agent.reply("user_x", "fresh-x", "Hiện tại mình tên gì, ở đâu và làm nghề gì?")["response"])
    assert "gia huy" in ans_x
    assert "cần thơ" in ans_x
    assert "security engineer" in ans_x
    assert "vinh" not in ans_x
    assert "tokyo" not in ans_x
    assert "qa engineer" not in ans_x
    assert "ceo" not in ans_x
    assert "thanh trúc" not in ans_x

    ans_y = _norm(agent.reply("user_y", "fresh-y", "Mình tên gì, ở đâu và làm nghề gì?")["response"])
    assert "thanh trúc" in ans_y
    assert "hải phòng" in ans_y
    assert "designer" in ans_y
    assert "gia huy" not in ans_y


@pytest.mark.parametrize("bad_id", ["../escape", "..\\escape", "C:/secret", ""])
def test_profile_store_rejects_unsafe_user_id(tmp_path: Path, bad_id: str) -> None:
    """Verify UserProfileStore blocks unsafe path traversal user IDs."""
    store = UserProfileStore(tmp_path / "profiles")
    with pytest.raises(ValueError):
        store.path_for(bad_id)


def test_directional_relocation_and_earliest_note_retention(tmp_path: Path) -> None:
    """Verify directional Vietnamese relocation verbs and earliest non-profile note retention."""
    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)
    agent.reply("u_dir", "t1", "Mình đang sống ở Cần Thơ.")
    agent.reply("u_dir", "t1", "Mình mới chuyển từ Cần Thơ ra Hà Nội.")
    ans = _norm(agent.reply("u_dir", "t2", "Hiện tại mình đang ở đâu?")["response"])
    assert "hà nội" in ans and "cần thơ" not in ans

    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    manager.append("th", "user", "Mốc dự án khởi đầu: hoàn thiện module phân tích log nội bộ.")
    for idx in range(15):
        manager.append("th", "user", f"Nhật ký kỹ thuật vòng {idx}: " + ("đo độ trễ bộ nhớ đệm " * 12))
    assert manager.compaction_count("th") >= 2
    assert "phân tích log" in _norm(str(manager.context("th")["summary"]))


def test_bonus_b1_confidence_threshold_filters_speculative_updates(tmp_path: Path) -> None:
    """Bonus B1: compare low threshold (0.3) vs default threshold (0.7) on hedged statements."""
    low_cfg = replace(make_config(tmp_path / "low"), confidence_threshold=0.3)
    strict_cfg = replace(make_config(tmp_path / "strict"), confidence_threshold=0.7)

    low_agent = AdvancedAgent(low_cfg, force_offline=True)
    strict_agent = AdvancedAgent(strict_cfg, force_offline=True)

    turns = [
        "Mình đang sống ở Huế và làm backend engineer.",
        "Có lẽ sắp tới mình sẽ chuyển sang sống ở Đà Lạt.",
        "Mình đang tính chuyển sang làm data scientist.",
    ]
    for msg in turns:
        low_agent.reply("u_conf", "t1", msg)
        strict_agent.reply("u_conf", "t1", msg)

    low_ans = _norm(low_agent.reply("u_conf", "fresh", "Hiện tại mình ở đâu và làm nghề gì?")["response"])
    strict_ans = _norm(strict_agent.reply("u_conf", "fresh", "Hiện tại mình ở đâu và làm nghề gì?")["response"])

    # Threshold 0.3 accepts hedged guesses (0.45) and overwrites stable facts
    assert "đà lạt" in low_ans and "data scientist" in low_ans

    # Threshold 0.7 rejects hedged guesses and preserves confirmed facts
    assert "huế" in strict_ans and "backend engineer" in strict_ans
    assert "đà lạt" not in strict_ans and "data scientist" not in strict_ans
    assert len(strict_agent.rejected_low_confidence) >= 2


def test_bonus_b2_controlled_memory_decay_time_and_frequency(tmp_path: Path) -> None:
    """Bonus B2: deterministic time+frequency decay prunes stale facts while keeping reinforced/pinned ones."""
    cfg_decay = make_config(tmp_path / "decay")
    cfg_no_decay = make_config(tmp_path / "no_decay")

    decayed = AdvancedAgent(
        cfg_decay,
        force_offline=True,
        decay_half_life=6,
        decay_min_strength=0.35,
        decay_pinned_fields={"name"},
    )
    baseline_adv = AdvancedAgent(cfg_no_decay, force_offline=True)

    intro = "Mình tên là Hoài Nam. Mình sống ở Huế. Món ăn yêu thích là bún bò."
    decayed.reply("u_decay", "t0", intro)
    baseline_adv.reply("u_decay", "t0", intro)
    initial_size = decayed.memory_file_size("u_decay")

    # Advance 14 turns, periodically reinforcing location while leaving favorite_food untouched
    for step in range(1, 15):
        if step in (5, 10):
            decayed.reply("u_decay", f"t{step}", "Hiện tại mình đang ở đâu?")
            baseline_adv.reply("u_decay", f"t{step}", "Hiện tại mình đang ở đâu?")
        else:
            decayed.reply("u_decay", f"t{step}", f"Lượt trao đổi kỹ thuật số {step}.")
            baseline_adv.reply("u_decay", f"t{step}", f"Lượt trao đổi kỹ thuật số {step}.")

    # After decay: unreinforced favorite_food is pruned, file size shrinks, pinned+reinforced survive
    assert "favorite_food" in decayed.pruned_by_decay.get("u_decay", [])
    assert decayed.memory_file_size("u_decay") < initial_size

    ans_decayed = _norm(
        decayed.reply("u_decay", "fresh", "Mình tên gì, ở đâu và món ăn yêu thích là gì?")["response"]
    )
    ans_no_decay = _norm(
        baseline_adv.reply("u_decay", "fresh", "Mình tên gì, ở đâu và món ăn yêu thích là gì?")["response"]
    )

    assert "hoài nam" in ans_decayed and "huế" in ans_decayed
    assert "bún bò" not in ans_decayed  # Forgotten due to decay (trade-off/risk)
    assert "bún bò" in ans_no_decay     # Preserved without decay

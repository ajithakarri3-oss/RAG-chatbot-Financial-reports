"""Epic 8 tests: ConversationManager (Story 8.1)."""
from __future__ import annotations


def test_add_and_get_history() -> None:
    from memory.conversation import ConversationManager

    cm = ConversationManager()
    cm.add_turn(question="What was revenue?", answer="Revenue was $100M [Source 1].")
    cm.add_turn(question="And profit?", answer="Profit was $20M [Source 2].")

    history = cm.get_history_for_prompt(max_turns=5)
    assert "What was revenue?" in history
    assert "Revenue was $100M" in history
    assert "And profit?" in history
    assert "Profit was $20M" in history


def test_get_history_respects_max_turns() -> None:
    from memory.conversation import ConversationManager

    cm = ConversationManager()
    for i in range(10):
        cm.add_turn(question=f"Question {i}", answer=f"Answer {i}")

    history = cm.get_history_for_prompt(max_turns=3)
    # Only last 3 turns should appear
    assert "Question 9" in history
    assert "Question 8" in history
    assert "Question 7" in history
    assert "Question 0" not in history


def test_get_known_entities_extracts_source_refs() -> None:
    from memory.conversation import ConversationManager

    cm = ConversationManager()
    cm.add_turn(
        question="What was Acme revenue?",
        answer="Revenue was $100M [Source 1].",
        sources=[{"company": "acme", "year": 2024}],
    )
    cm.add_turn(
        question="Compare with Zephyr",
        answer="Zephyr had $50M [Source 2].",
        sources=[{"company": "zephyr", "year": 2023}],
    )

    entities = cm.get_known_entities()
    assert "acme" in entities["companies"]
    assert "zephyr" in entities["companies"]
    assert 2024 in entities["years"]
    assert 2023 in entities["years"]


def test_reset_clears_history() -> None:
    from memory.conversation import ConversationManager

    cm = ConversationManager()
    cm.add_turn(question="Q", answer="A")
    cm.reset()

    history = cm.get_history_for_prompt()
    assert history == "" or history.strip() == ""
    assert cm.get_known_entities() == {"companies": set(), "years": set()}


def test_empty_history_returns_empty_string() -> None:
    from memory.conversation import ConversationManager

    cm = ConversationManager()
    assert cm.get_history_for_prompt() == ""


def test_turns_are_ordered() -> None:
    from memory.conversation import ConversationManager

    cm = ConversationManager()
    cm.add_turn(question="First", answer="A1")
    cm.add_turn(question="Second", answer="A2")
    cm.add_turn(question="Third", answer="A3")

    history = cm.get_history_for_prompt(max_turns=5)
    pos_first = history.index("First")
    pos_second = history.index("Second")
    pos_third = history.index("Third")
    assert pos_first < pos_second < pos_third

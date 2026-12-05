from scholaragent.agents import Writer
from scholaragent.skills import list_skills, load_skill


def test_skills_are_discovered():
    names = [name for name, _ in list_skills()]
    assert names == ["literature-review", "method-comparison"]


def test_load_skill_returns_instructions():
    assert "Every claim cites" in load_skill("literature-review").instructions


def test_writer_picks_comparison_skill_for_vs_questions():
    assert Writer.choose_skill("LoRA vs adapters for fine-tuning") == "method-comparison"
    assert Writer.choose_skill("How do parameter-efficient methods work?") == "literature-review"

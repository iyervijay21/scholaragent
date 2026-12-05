"""Skills: Markdown playbooks an agent loads only when it needs them.

Each skill lives in skills/<name>/SKILL.md with a YAML-style header
(name, description) followed by instructions. Agents see the short list of
names and descriptions, then load the full text of the one they need.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SKILLS_DIR = Path(__file__).parent / "skills"


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    instructions: str


def _parse(path: Path) -> Skill:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---"):
        raise ValueError(f"{path} is missing its header")
    _, header, body = text.split("---", 2)
    meta = {}
    for line in header.strip().splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip().strip('"')
    return Skill(meta["name"], meta.get("description", ""), body.strip())


def list_skills(skills_dir: Path = SKILLS_DIR) -> list[tuple[str, str]]:
    return sorted((s.name, s.description) for s in map(_parse, skills_dir.glob("*/SKILL.md")))


def load_skill(name: str, skills_dir: Path = SKILLS_DIR) -> Skill:
    for path in skills_dir.glob("*/SKILL.md"):
        skill = _parse(path)
        if skill.name == name:
            return skill
    raise KeyError(f"Unknown skill: {name}")

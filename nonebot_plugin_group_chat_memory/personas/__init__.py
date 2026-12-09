from __future__ import annotations

from dataclasses import dataclass

from . import mantou as _mantou
from . import naluo as _naluo


@dataclass(frozen=True)
class Persona:
    """一个可切换的群聊人格；prompt 为 None 时使用配置里的自定义提示词。"""

    key: str
    name: str
    aliases: frozenset[str]
    prompt: str | None = None


MANTOU = Persona(_mantou.KEY, _mantou.NAME, _mantou.ALIASES)
NALUO = Persona(_naluo.KEY, _naluo.NAME, _naluo.ALIASES, _naluo.PROMPT)

PERSONAS: dict[str, Persona] = {persona.key: persona for persona in (MANTOU, NALUO)}
DEFAULT_PERSONA = MANTOU.key


def resolve_persona(value: str) -> Persona | None:
    """按 key、显示名或别名查找人格；找不到返回 None。"""
    text = value.strip().lower()
    if not text:
        return None
    for persona in PERSONAS.values():
        if text == persona.key or text == persona.name.lower() or text in persona.aliases:
            return persona
    return None


def persona_name(key: str) -> str:
    """人格显示名；未知人格回退到默认人格。"""
    persona = PERSONAS.get(key) or PERSONAS[DEFAULT_PERSONA]
    return persona.name


def persona_prompt(key: str, fallback: str) -> str:
    """返回该人格的系统提示词。

    “馒头”没有固定提示词，使用传入的 fallback（配置里的自定义提示词，或内置默认）。
    有独立人格文件的人设始终使用文件内容。
    """
    persona = PERSONAS.get(key) or PERSONAS[DEFAULT_PERSONA]
    if persona.prompt is not None:
        return persona.prompt
    return fallback

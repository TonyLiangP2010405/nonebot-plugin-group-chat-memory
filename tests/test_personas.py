from __future__ import annotations

from nonebot_plugin_group_chat_memory.config import DEFAULT_SYSTEM_PROMPT, Config
from nonebot_plugin_group_chat_memory.personas import (
    DEFAULT_PERSONA,
    PERSONAS,
    persona_name,
    persona_prompt,
    resolve_persona,
)
from nonebot_plugin_group_chat_memory.personas.mantou import PROMPT as MANTOU_PROMPT


def test_default_persona_is_mantou():
    assert DEFAULT_PERSONA == "mantou"
    assert persona_name(DEFAULT_PERSONA) == "馒头"
    assert set(PERSONAS) == {"mantou", "naluo"}


def test_resolve_persona_by_key_name_and_alias():
    assert resolve_persona("mantou").key == "mantou"
    assert resolve_persona("馒头").key == "mantou"
    assert resolve_persona("naluo").key == "naluo"
    assert resolve_persona("nalo").key == "naluo"
    assert resolve_persona("娜洛").key == "naluo"
    assert resolve_persona(" 娜洛咖啡 ").key == "naluo"
    assert resolve_persona("野咖啡").key == "naluo"
    assert resolve_persona("") is None
    assert resolve_persona("不存在的人") is None


def test_mantou_prompt_uses_fallback_and_default_matches_config():
    assert persona_prompt("mantou", "自定义提示词") == "自定义提示词"
    assert persona_prompt("unknown", "自定义提示词") == "自定义提示词"
    assert DEFAULT_SYSTEM_PROMPT == MANTOU_PROMPT
    assert "馒头" in Config().group_chat_memory_system_prompt


def test_naluo_prompt_is_fixed_and_keeps_character_traits():
    prompt = persona_prompt("naluo", "自定义提示词")

    assert "娜洛" in prompt
    assert "野咖啡" in prompt
    assert "恶魔角" in prompt
    assert "火山灰翼" in prompt
    assert "人类" in prompt
    assert "风铃" in prompt
    assert "青绿色" in prompt
    assert "自定义提示词" not in prompt


def test_persona_name_falls_back_for_unknown_key():
    assert persona_name("unknown") == "馒头"

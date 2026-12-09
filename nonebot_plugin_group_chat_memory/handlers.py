from __future__ import annotations

import asyncio
import base64
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Annotated
from urllib.parse import urlparse
from weakref import WeakKeyDictionary

from nonebot import get_driver, on_command, on_message
from nonebot import logger as nonebot_logger
from nonebot.adapters.onebot.v11 import (
    Bot,
    GroupMessageEvent,
    Message,
    MessageEvent,
    MessageSegment,
    PrivateMessageEvent,
)
from nonebot.exception import StopPropagation
from nonebot.params import CommandArg
from nonebot.permission import SUPERUSER

from .api import ChatAPIError, ChatClient, EmbeddingClient
from .bilibili import BilibiliClient, BilibiliVideo, decide_video, video_card_text
from .config import (
    DEFAULT_TTS_VOICE_ID,
    TTS_VOICES,
    get_settings,
)
from .context import ContextBuilder
from .meme import MemeProvider
from .memory import MemoryWriter
from .models import Message as MemoryMessage
from .personas import (
    PERSONAS,
    persona_name,
    persona_prompt,
    resolve_persona,
)
from .replies import ReplyCoordinator
from .store import MemoryStore
from .tts import TTSClient

logger = logging.getLogger(__name__)

GENERIC_REPLY_ERROR = "暂时无法生成回复，请稍后再试。"
PERMISSION_DENIED = "仅 SUPERUSER 可执行此命令。"
INVALID_PROBABILITY = "概率需为 0～100 的数字，最多一位小数。"
INVALID_HOURLY_LIMIT = "每小时请求上限必须是 1 到 10000 的整数。"
INVALID_SUPERUSER_REPLY_SWITCH = "开关参数只能是“开”或“关”。"
INVALID_MEME_SWITCH = "开关参数只能是“开”或“关”。"
INVALID_GROUP_SWITCH = "开关参数只能是“开”或“关”。"
GROUP_DISABLED_NOTICE = "本群的群聊功能已关闭，先发送 /群聊开关 开 恢复。"
MEME_GLOBALLY_DISABLED = (
    "全局表情包已被 GROUP_CHAT_MEMORY_MEME_ENABLED=false 关闭，先在 .env 中打开。"
)
ALWAYS_REPLY_USAGE = (
    "用法：/必回名单｜/必回名单 添加 @群友 123456｜"
    "/必回名单 删除 @群友｜/必回名单 清空"
)
VOICE_LIST_USAGE = (
    "用法：/语音名单｜/语音名单 添加 @群友 123456｜"
    "/语音名单 删除 @群友｜/语音名单 清空"
)
VOICE_USAGE = "请引用一条文字消息，再发送 /语音。"
VOICE_NOT_CONFIGURED = "语音合成未配置，请 SUPERUSER 私聊发送 /设置语音密钥。"
INVALID_VOICE_ID = "语音音色只能是 stella（女声）或 tide（男声）。"
VOICE_ALIASES = {
    "stella": "stella",
    "女声": "stella",
    "女": "stella",
    "tide": "tide",
    "男声": "tide",
    "男": "tide",
}
ALWAYS_REPLY_ADD = {"添加", "加", "add"}
ALWAYS_REPLY_REMOVE = {"删除", "移除", "删", "remove", "del"}
ALWAYS_REPLY_CLEAR = {"清空", "clear"}
CANCEL_WORDS = {"取消", "退出", "cancel", "q"}
QQ_PATTERN = re.compile(r"\d{5,12}")
PRIVATE_DRAFT_TTL = 300.0
PRIVATE_GROUP_CHOICE_LIMIT = 50
CANCEL_NOTICE = "已取消必回名单操作。"
VOICE_CANCEL_NOTICE = "已取消语音名单操作。"
NO_KNOWN_GROUP = "还没有任何群的聊天记录，先在群里用一次机器人再试。"
SWITCH_ON = {"开", "开启", "on", "1", "true"}
SWITCH_OFF = {"关", "关闭", "off", "0", "false"}
RATE_LIMIT_NOTICE = "本群本小时请求次数已用完，请稍后再来。"
PROBABILITY_PATTERN = re.compile(r"(?:100(?:\.0)?|\d{1,2}(?:\.\d)?)")
SECRET_COMMAND_LOG_PATTERN = re.compile(
    r"(设置聊天密钥|设置向量密钥|设置语音密钥)\s+[^\r\n]*"
)


def _redact_secret_command_logs(record) -> None:
    record["message"] = SECRET_COMMAND_LOG_PATTERN.sub(r"\1 ****", record["message"])


nonebot_logger.configure(patcher=_redact_secret_command_logs)

config = get_settings()
store = MemoryStore(config)
embedding_client = EmbeddingClient(config)
writer = MemoryWriter(config, store, embedding_client)
context_builder = ContextBuilder(config, store, embedding_client)
chat_client = ChatClient(config)
tts_client = TTSClient(config)
meme_provider: MemeProvider


def _refresh_meme_provider() -> None:
    global meme_provider
    meme_provider = MemeProvider(
        enabled=config.group_chat_memory_meme_enabled,
        api_url=config.group_chat_memory_meme_api_url,
        api_id=config.group_chat_memory_apihz_id,
        api_key=config.group_chat_memory_apihz_key.get_secret_value(),
    )


_refresh_meme_provider()
_bots: dict[int, Bot] = {}


async def startup() -> None:
    await store.open()
    config.apply_runtime_config(await store.get_runtime_config())
    _refresh_meme_provider()
    writer.start()


async def shutdown() -> None:
    try:
        try:
            try:
                await writer.flush(timeout=5)
            except asyncio.TimeoutError:
                logger.warning("关闭插件时等待记忆写入超时，将保留未完成数据供下次启动恢复。")
        finally:
            await writer.close()
    finally:
        try:
            await coordinator.close()
        finally:
            await store.close()


def _record_segment(audio: bytes) -> MessageSegment:
    """把 WAV 音频编码成 OneBot 语音消息段。"""
    encoded = base64.b64encode(audio).decode()
    return MessageSegment.record(f"base64://{encoded}")


def _voice_label(voice_id: str) -> str:
    return TTS_VOICES.get(voice_id.strip().lower(), TTS_VOICES[DEFAULT_TTS_VOICE_ID])


def _voice_configured() -> bool:
    return bool(config.group_chat_memory_tts_api_key.get_secret_value().strip())


async def _record_bot_reply(bot: Bot, group_id: int, text: str) -> None:
    await writer.record(
        MemoryMessage(
            group_id=group_id,
            user_id=int(bot.self_id),
            display_name="Bot",
            text=text,
            is_bot=True,
        )
    )


async def _group_system_prompt(group_id: int) -> str:
    """把当前群选择的人格转换成系统提示词。"""
    key = await store.get_persona(group_id)
    return persona_prompt(key, config.group_chat_memory_system_prompt)


async def _reply_permissions(group_id: int, user_id: int) -> tuple[bool, bool]:
    """返回 (能否语音, 能否视频)；两项都只由 /语音名单 决定。"""
    member = await store.is_voice_member(group_id, user_id)
    return member, member


async def _synthesize(text: str) -> bytes | None:
    try:
        return await tts_client.synthesize(
            text, voice_id=config.group_chat_memory_tts_voice_id
        )
    except Exception as exc:
        logger.warning("语音合成失败：%s", type(exc).__name__)
        return None


async def _send_voice(bot: Bot, group_id: int, text: str) -> bool:
    """合成并发送语音；任一步失败都返回 False，由调用方退回文字。"""
    audio = await _synthesize(text)
    if audio is None:
        return False
    try:
        await bot.send_group_msg(group_id=group_id, message=_record_segment(audio))
    except Exception as exc:
        logger.warning("群 %s 的语音发送失败：%s", group_id, type(exc).__name__)
        return False
    return True


async def _find_video(current_text: str, response: str) -> BilibiliVideo | None:
    """先让模型判断要不要配视频，再按它给的关键词搜 B站；任何一步失败都返回 None。"""
    cue = await decide_video(chat_client, current_text, response)
    if cue is None:
        return None
    try:
        return await bilibili_client.search(cue.keyword)
    except Exception as exc:
        logger.warning("B站视频搜索失败：%s", type(exc).__name__)
        return None


def _video_message(video: BilibiliVideo) -> Message:
    """视频卡片：标题/UP/数据/链接，能拿到封面就一起发。"""
    segments = [MessageSegment.text(video_card_text(video))]
    if video.cover:
        segments.append(MessageSegment.image(video.cover))
    return Message(segments)


async def reply(group_id: int, message: MemoryMessage) -> None:
    bot = _bots[group_id]
    try:
        context = await context_builder.build(
            group_id, message.text, system_prompt=await _group_system_prompt(group_id)
        )
        response = await chat_client.complete(
            context, message.text, session_id=f"group:{group_id}"
        )
    except Exception as exc:
        status = f" HTTP {exc.status_code}" if isinstance(exc, ChatAPIError) else ""
        logger.error("群 %s 的聊天回复失败：%s%s", group_id, type(exc).__name__, status)
        await bot.send_group_msg(
            group_id=group_id, message=MessageSegment.text(GENERIC_REPLY_ERROR)
        )
        return

    voice_member, video_member = await _reply_permissions(group_id, message.user_id)
    mode = coordinator.choose_reply_mode(
        voice_available=voice_member and _voice_configured(),
        video_available=video_member and config.group_chat_memory_video_enabled,
    )
    if mode == "voice":
        if await _send_voice(bot, group_id, response):
            await _record_bot_reply(bot, group_id, response)
            return
        mode = "text"
    if mode == "video":
        video = await _find_video(message.text, response)
        if video is not None:
            try:
                await bot.send_group_msg(
                    group_id=group_id, message=_video_message(video)
                )
            except Exception as exc:
                logger.warning(
                    "群 %s 的 B站视频发送失败：%s", group_id, type(exc).__name__
                )
            else:
                await _record_bot_reply(bot, group_id, video_card_text(video))
                return
        mode = "text"

    if mode == "quote" and message.message_id is not None:
        outgoing: Message | MessageSegment = Message(
            [MessageSegment.reply(message.message_id), MessageSegment.text(response)]
        )
    else:
        outgoing = MessageSegment.text(response)
    await bot.send_group_msg(group_id=group_id, message=outgoing)
    if message.attach_meme and await store.get_meme_enabled(group_id):
        try:
            image_url = await meme_provider.fetch(response)
            if image_url:
                await bot.send_group_msg(group_id=group_id, message=MessageSegment.image(image_url))
        except Exception as exc:
            logger.warning("群 %s 的表情包发送失败：%s", group_id, type(exc).__name__)
    await _record_bot_reply(bot, group_id, response)


coordinator = ReplyCoordinator(store, reply)
bilibili_client = BilibiliClient()


async def _eligible_group_message(bot: Bot, event: GroupMessageEvent) -> bool:
    if not isinstance(event, GroupMessageEvent):
        return False
    if event.anonymous is not None:
        return False
    if event.user_id in {event.self_id, int(bot.self_id)}:
        return False
    return event.user_id not in config.group_chat_memory_ignored_qq


@dataclass
class _PrivateDraft:
    """私聊里“选群 → 填 QQ”两步交互的临时状态。"""

    step: str
    expires_at: float
    groups: tuple[int, ...] = ()
    group_id: int | None = None
    kind: str = "always_reply"


_private_drafts: dict[int, _PrivateDraft] = {}


def _private_message(event: MessageEvent) -> bool:
    return isinstance(event, PrivateMessageEvent)


def _looks_like_command(text: str) -> bool:
    starts = get_driver().config.command_start or {"/"}
    return any(start and text.startswith(start) for start in starts)


def _pending_private_draft(event: MessageEvent) -> bool:
    if not isinstance(event, PrivateMessageEvent):
        return False
    draft = _private_drafts.get(event.user_id)
    if draft is None:
        return False
    if draft.expires_at <= time.monotonic():
        _private_drafts.pop(event.user_id, None)
        return False
    return not _looks_like_command(event.get_plaintext().strip())


async def _group_names(bot: Bot) -> dict[int, str]:
    """尽力取群名；取不到时返回空表，列表里只显示群号。"""
    try:
        groups = await bot.get_group_list()
    except Exception as exc:
        logger.warning("读取群列表失败：%s", type(exc).__name__)
        return {}
    names: dict[int, str] = {}
    for item in groups:
        try:
            names[int(item["group_id"])] = str(item.get("group_name") or "")
        except (KeyError, TypeError, ValueError):
            continue
    return names


def _group_choice_list(
    group_ids: tuple[int, ...], names: dict[int, str], *, label: str = "必回名单"
) -> str:
    lines = [f"请选择要设置{label}的群："]
    for index, group_id in enumerate(group_ids, start=1):
        name = names.get(group_id)
        lines.append(
            f"{index}. {name}（{group_id}）" if name else f"{index}. {group_id}"
        )
    lines.append("回复序号或群号进行选择，回复“取消”退出。")
    return "\n".join(lines)


def _member_prompt(group_id: int, *, label: str = "必回名单") -> str:
    return (
        f"已选择群 {group_id}。\n"
        f"请发送要加入{label}的 QQ 号，多个用空格、逗号或换行分隔，回复“取消”退出。"
    )


def _select_group(draft: _PrivateDraft, text: str) -> int | None:
    if not text.isdigit():
        return None
    value = int(text)
    if value in draft.groups:
        return value
    if 1 <= value <= len(draft.groups):
        return draft.groups[value - 1]
    return None


settings_locks: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = WeakKeyDictionary()


def _settings_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    if (lock := settings_locks.get(loop)) is None:
        lock = asyncio.Lock()
        settings_locks[loop] = lock
    return lock


async def apply_setting(key: str, value: str) -> None:
    async with _settings_lock():
        values = {
            "chat_base_url": config.group_chat_memory_chat_base_url,
            "chat_api_key": config.group_chat_memory_chat_api_key.get_secret_value(),
            "chat_model": config.group_chat_memory_chat_model,
            "embedding_api_key": config.group_chat_memory_embedding_api_key.get_secret_value(),
            "tts_api_key": config.group_chat_memory_tts_api_key.get_secret_value(),
            "tts_voice_id": config.group_chat_memory_tts_voice_id,
            "apihz_id": config.group_chat_memory_apihz_id,
            "apihz_key": config.group_chat_memory_apihz_key.get_secret_value(),
        }
        values[key] = value
        await store.set_runtime_config(key, value)
        config.apply_runtime_config(values)
        if key in {"apihz_id", "apihz_key"}:
            _refresh_meme_provider()


chat_url_matcher = on_command("设置聊天地址", priority=-1001, block=True)
chat_key_matcher = on_command("设置聊天密钥", priority=-1001, block=True)
chat_model_matcher = on_command("设置聊天模型", priority=-1001, block=True)
embedding_key_matcher = on_command("设置向量密钥", priority=-1001, block=True)
voice_key_matcher = on_command("设置语音密钥", priority=-1001, block=True)
voice_id_matcher = on_command("设置语音音色", priority=-1001, block=True)
meme_id_matcher = on_command("设置表情包ID", priority=-1001, block=True)
meme_key_matcher = on_command("设置表情包密钥", priority=-1001, block=True)
model_config_matcher = on_command("模型配置", priority=-1001, block=True)


def _valid_http_url(value: str) -> bool:
    if any(
        character.isspace() or ord(character) < 32 or ord(character) == 127
        for character in value
    ):
        return False
    try:
        parsed = urlparse(value)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            return False
        _ = parsed.port
    except ValueError:
        return False
    return True


async def _handle_setting(matcher, bot: Bot, event: MessageEvent, args: Message, key: str) -> None:
    if not isinstance(event, PrivateMessageEvent):
        await matcher.finish("请在私聊中设置模型配置。")
    if not await SUPERUSER(bot, event):
        await matcher.finish(PERMISSION_DENIED)

    value = args.extract_plain_text().strip()
    if not value:
        await matcher.finish("配置参数不能为空。")
    if key == "chat_base_url" and not _valid_http_url(value):
        await matcher.finish("聊天 API 地址需为有效的 http(s) URL。")
    if key == "apihz_id" and not value.isdigit():
        await matcher.finish("接口 ID 必须是数字。")
    try:
        await apply_setting(key, value)
    except Exception as exc:
        logger.error("保存模型配置失败：%s", type(exc).__name__)
        await matcher.finish("配置保存失败，请稍后再试。")
    await matcher.finish("模型配置已更新。")


@chat_url_matcher.handle()
async def handle_chat_url(
    bot: Bot, event: MessageEvent, args: Annotated[Message, CommandArg()]
) -> None:
    await _handle_setting(chat_url_matcher, bot, event, args, "chat_base_url")


@chat_key_matcher.handle()
async def handle_chat_key(
    bot: Bot, event: MessageEvent, args: Annotated[Message, CommandArg()]
) -> None:
    await _handle_setting(chat_key_matcher, bot, event, args, "chat_api_key")


@chat_model_matcher.handle()
async def handle_chat_model(
    bot: Bot, event: MessageEvent, args: Annotated[Message, CommandArg()]
) -> None:
    await _handle_setting(chat_model_matcher, bot, event, args, "chat_model")


@embedding_key_matcher.handle()
async def handle_embedding_key(
    bot: Bot, event: MessageEvent, args: Annotated[Message, CommandArg()]
) -> None:
    await _handle_setting(embedding_key_matcher, bot, event, args, "embedding_api_key")


@voice_key_matcher.handle()
async def handle_voice_key(
    bot: Bot, event: MessageEvent, args: Annotated[Message, CommandArg()]
) -> None:
    await _handle_setting(voice_key_matcher, bot, event, args, "tts_api_key")


@voice_id_matcher.handle()
async def handle_voice_id(
    bot: Bot,
    event: MessageEvent,
    args: Annotated[Message, CommandArg()],
) -> None:
    if not isinstance(event, PrivateMessageEvent):
        await voice_id_matcher.finish("请在私聊中设置语音音色。")
    if not await SUPERUSER(bot, event):
        await voice_id_matcher.finish(PERMISSION_DENIED)

    text = args.extract_plain_text().strip().lower()
    if not text:
        await voice_id_matcher.finish(
            f"当前语音音色：{_voice_label(config.group_chat_memory_tts_voice_id)}"
        )
    voice_id = VOICE_ALIASES.get(text)
    if voice_id is None:
        await voice_id_matcher.finish(INVALID_VOICE_ID)
    try:
        await apply_setting("tts_voice_id", voice_id)
    except Exception as exc:
        logger.error("保存语音音色失败：%s", type(exc).__name__)
        await voice_id_matcher.finish("配置保存失败，请稍后再试。")
    await voice_id_matcher.finish(f"语音音色已设置为：{_voice_label(voice_id)}。")


@meme_id_matcher.handle()
async def handle_meme_id(
    bot: Bot, event: MessageEvent, args: Annotated[Message, CommandArg()]
) -> None:
    await _handle_setting(meme_id_matcher, bot, event, args, "apihz_id")


@meme_key_matcher.handle()
async def handle_meme_key(
    bot: Bot, event: MessageEvent, args: Annotated[Message, CommandArg()]
) -> None:
    await _handle_setting(meme_key_matcher, bot, event, args, "apihz_key")


@model_config_matcher.handle()
async def handle_model_config(bot: Bot, event: MessageEvent) -> None:
    if not await SUPERUSER(bot, event):
        await model_config_matcher.finish(PERMISSION_DENIED)

    def status(secret: str) -> str:
        return "已配置（****）" if secret else "未配置"

    await model_config_matcher.finish(
        f"聊天地址：{config.group_chat_memory_chat_base_url or '未配置'}\n"
        f"聊天模型：{config.group_chat_memory_chat_model}\n"
        f"聊天密钥：{status(config.group_chat_memory_chat_api_key.get_secret_value())}\n"
        "Embedding 密钥："
        f"{status(config.group_chat_memory_embedding_api_key.get_secret_value())}\n"
        f"语音密钥：{status(config.group_chat_memory_tts_api_key.get_secret_value())}\n"
        f"语音音色：{_voice_label(config.group_chat_memory_tts_voice_id)}\n"
        f"接口 ID：{config.group_chat_memory_apihz_id or '未配置'}\n"
        f"接口密钥：{status(config.group_chat_memory_apihz_key.get_secret_value())}"
    )


probability_matcher = on_command(
    "回复概率", rule=_eligible_group_message, priority=-1001, block=True
)
clear_matcher = on_command(
    "清空群记忆", rule=_eligible_group_message, priority=-1001, block=True
)
hourly_limit_matcher = on_command(
    "每小时次数", rule=_eligible_group_message, priority=-1001, block=True
)
meme_switch_matcher = on_command(
    "表情包开关", rule=_eligible_group_message, priority=-1001, block=True
)
group_switch_matcher = on_command(
    "群聊开关",
    aliases={"插件开关"},
    rule=_eligible_group_message,
    priority=-1001,
    block=True,
)
persona_matcher = on_command(
    "人格",
    aliases={"切换人格"},
    rule=_eligible_group_message,
    priority=-1001,
    block=True,
)
superuser_reply_matcher = on_command(
    "超管必回", rule=_eligible_group_message, priority=-1001, block=True
)
always_reply_matcher = on_command(
    "必回名单", rule=_eligible_group_message, priority=-1001, block=True
)
voice_list_matcher = on_command(
    "语音名单", rule=_eligible_group_message, priority=-1001, block=True
)
voice_matcher = on_command(
    "语音", rule=_eligible_group_message, priority=-1001, block=True
)
private_always_reply_matcher = on_command(
    "必回名单", rule=_private_message, priority=-1001, block=True
)
private_voice_list_matcher = on_command(
    "语音名单", rule=_private_message, priority=-1001, block=True
)
private_draft_matcher = on_message(
    rule=_pending_private_draft, priority=-1001, block=True
)
group_message_matcher = on_message(rule=_eligible_group_message, priority=-1000, block=False)


@probability_matcher.handle()
async def handle_probability(
    bot: Bot,
    event: GroupMessageEvent,
    args: Annotated[Message, CommandArg()],
) -> None:
    if not await SUPERUSER(bot, event):
        await probability_matcher.finish(PERMISSION_DENIED)

    text = args.extract_plain_text().strip()
    if not text:
        probability = await store.get_probability(event.group_id)
        await probability_matcher.finish(f"当前群随机回复概率：{probability:.1f}%")
    if PROBABILITY_PATTERN.fullmatch(text) is None:
        await probability_matcher.finish(INVALID_PROBABILITY)

    probability = float(text)
    await store.set_probability(event.group_id, probability)
    await probability_matcher.finish(f"已设置当前群随机回复概率：{probability:.1f}%")


@clear_matcher.handle()
async def handle_clear(bot: Bot, event: GroupMessageEvent) -> None:
    if not await SUPERUSER(bot, event):
        await clear_matcher.finish(PERMISSION_DENIED)
    await store.clear_group(event.group_id)
    await clear_matcher.finish("已清空当前群记忆。")


@hourly_limit_matcher.handle()
async def handle_hourly_limit(
    bot: Bot,
    event: GroupMessageEvent,
    args: Annotated[Message, CommandArg()],
) -> None:
    if not await SUPERUSER(bot, event):
        await hourly_limit_matcher.finish(PERMISSION_DENIED)

    text = args.extract_plain_text().strip()
    if not text:
        limit = await store.get_hourly_limit(event.group_id)
        await hourly_limit_matcher.finish(f"当前群每小时请求上限：{limit} 次")
    if not text.isdigit() or not 1 <= int(text) <= 10000:
        await hourly_limit_matcher.finish(INVALID_HOURLY_LIMIT)

    limit = int(text)
    await store.set_hourly_limit(event.group_id, limit)
    await hourly_limit_matcher.finish(f"已设置当前群每小时请求上限：{limit} 次")


@superuser_reply_matcher.handle()
async def handle_superuser_reply_switch(
    bot: Bot,
    event: GroupMessageEvent,
    args: Annotated[Message, CommandArg()],
) -> None:
    if not await SUPERUSER(bot, event):
        await superuser_reply_matcher.finish(PERMISSION_DENIED)

    text = args.extract_plain_text().strip().lower()
    if not text:
        enabled = await store.get_superuser_always_reply(event.group_id)
        await superuser_reply_matcher.finish(
            f"当前群 SUPERUSER 必定触发：{'已开启' if enabled else '已关闭'}"
        )
    if text in SWITCH_ON:
        await store.set_superuser_always_reply(event.group_id, True)
        await superuser_reply_matcher.finish("已开启当前群 SUPERUSER 必定触发。")
    if text in SWITCH_OFF:
        await store.set_superuser_always_reply(event.group_id, False)
        await superuser_reply_matcher.finish("已关闭当前群 SUPERUSER 必定触发。")
    await superuser_reply_matcher.finish(INVALID_SUPERUSER_REPLY_SWITCH)


@meme_switch_matcher.handle()
async def handle_meme_switch(
    bot: Bot,
    event: GroupMessageEvent,
    args: Annotated[Message, CommandArg()],
) -> None:
    if not await SUPERUSER(bot, event):
        await meme_switch_matcher.finish(PERMISSION_DENIED)

    text = args.extract_plain_text().strip().lower()
    if not text:
        enabled = await store.get_meme_enabled(event.group_id)
        await meme_switch_matcher.finish(
            f"当前群表情包：{'已开启' if enabled else '已关闭'}"
        )
    if text in SWITCH_ON:
        if not config.group_chat_memory_meme_enabled:
            await meme_switch_matcher.finish(MEME_GLOBALLY_DISABLED)
        await store.set_meme_enabled(event.group_id, True)
        await meme_switch_matcher.finish("已开启当前群表情包。")
    if text in SWITCH_OFF:
        await store.set_meme_enabled(event.group_id, False)
        await meme_switch_matcher.finish("已关闭当前群表情包。")
    await meme_switch_matcher.finish(INVALID_MEME_SWITCH)


@group_switch_matcher.handle()
async def handle_group_switch(
    bot: Bot,
    event: GroupMessageEvent,
    args: Annotated[Message, CommandArg()],
) -> None:
    if not await SUPERUSER(bot, event):
        await group_switch_matcher.finish(PERMISSION_DENIED)

    text = args.extract_plain_text().strip().lower()
    if not text:
        enabled = await store.get_group_enabled(event.group_id)
        await group_switch_matcher.finish(
            f"当前群群聊功能：{'已开启' if enabled else '已关闭'}"
        )
    if text in SWITCH_ON:
        await store.set_group_enabled(event.group_id, True)
        await group_switch_matcher.finish("已开启当前群群聊功能。")
    if text in SWITCH_OFF:
        await store.set_group_enabled(event.group_id, False)
        await group_switch_matcher.finish(
            "已关闭当前群群聊功能，本群不再记录消息，也不再回复。"
        )
    await group_switch_matcher.finish(INVALID_GROUP_SWITCH)


@persona_matcher.handle()
async def handle_persona(
    bot: Bot,
    event: GroupMessageEvent,
    args: Annotated[Message, CommandArg()],
) -> None:
    if not await SUPERUSER(bot, event):
        await persona_matcher.finish(PERMISSION_DENIED)

    names = "、".join(persona.name for persona in PERSONAS.values())
    text = args.extract_plain_text().strip()
    if not text:
        current = await store.get_persona(event.group_id)
        await persona_matcher.finish(
            f"当前群人格：{persona_name(current)}\n可切换：{names}"
        )

    persona = resolve_persona(text)
    if persona is None:
        await persona_matcher.finish(f"没有这个人格，可用：{names}。")

    await store.set_persona(event.group_id, persona.key)
    await persona_matcher.finish(f"已切换当前群人格：{persona.name}。")


def _target_user_ids(args: Message) -> list[int]:
    """从命令参数中提取目标 QQ：支持 @ 群友和直接写号码。"""
    targets: list[int] = []
    for segment in args:
        if segment.type == "at":
            qq = str(segment.data.get("qq", ""))
            if qq.isdigit() and int(qq) not in targets:
                targets.append(int(qq))
        elif segment.type == "text":
            for token in str(segment.data.get("text", "")).split():
                if token.isdigit() and int(token) not in targets:
                    targets.append(int(token))
    return targets


async def _handle_member_list(
    matcher, event: GroupMessageEvent, args: Message, *, kind: str
) -> None:
    if kind == "voice":
        label = "语音名单"
        usage = VOICE_LIST_USAGE
        list_members = store.list_voice_member
        add_member = store.add_voice_member
        remove_member = store.remove_voice_member
        clear_members = store.clear_voice_member
    else:
        label = "必回名单"
        usage = ALWAYS_REPLY_USAGE
        list_members = store.list_always_reply
        add_member = store.add_always_reply
        remove_member = store.remove_always_reply
        clear_members = store.clear_always_reply

    parts = args.extract_plain_text().strip().split()
    action = parts[0] if parts else ""
    if not action:
        members = await list_members(event.group_id)
        if not members:
            await matcher.finish(f"本群{label}为空。")
        lines = [f"本群{label}（{len(members)} 人）："]
        lines.extend(
            f"{user_id}（{name}）" if name else str(user_id) for user_id, name in members
        )
        await matcher.finish("\n".join(lines))

    targets = _target_user_ids(args)
    if action in ALWAYS_REPLY_CLEAR:
        removed = await clear_members(event.group_id)
        if removed == 0:
            await matcher.finish(f"本群{label}本来就是空的。")
        await matcher.finish(f"已清空本群{label}（{removed} 人）。")

    if action in ALWAYS_REPLY_ADD:
        if not targets:
            await matcher.finish(usage)
        added = 0
        for user_id in targets:
            if await add_member(event.group_id, user_id):
                added += 1
        skipped = len(targets) - added
        if added == 0:
            await matcher.finish(f"这些群友已经在{label}里了。")
        suffix = f"，{skipped} 人原本已在名单中" if skipped else ""
        await matcher.finish(f"已加入{label}：{added} 人{suffix}。")

    if action in ALWAYS_REPLY_REMOVE:
        if not targets:
            await matcher.finish(usage)
        removed = 0
        for user_id in targets:
            if await remove_member(event.group_id, user_id):
                removed += 1
        if removed == 0:
            await matcher.finish(f"这些群友本来就不在{label}里。")
        skipped = len(targets) - removed
        suffix = f"，{skipped} 人原本就不在名单中" if skipped else ""
        await matcher.finish(f"已移出{label}：{removed} 人{suffix}。")

    await matcher.finish(usage)


@always_reply_matcher.handle()
async def handle_always_reply(
    bot: Bot,
    event: GroupMessageEvent,
    args: Annotated[Message, CommandArg()],
) -> None:
    if not await SUPERUSER(bot, event):
        await always_reply_matcher.finish(PERMISSION_DENIED)
    await _handle_member_list(always_reply_matcher, event, args, kind="always_reply")


@voice_list_matcher.handle()
async def handle_voice_list(
    bot: Bot,
    event: GroupMessageEvent,
    args: Annotated[Message, CommandArg()],
) -> None:
    if not await SUPERUSER(bot, event):
        await voice_list_matcher.finish(PERMISSION_DENIED)
    await _handle_member_list(voice_list_matcher, event, args, kind="voice")


@voice_matcher.handle()
async def handle_voice(bot: Bot, event: GroupMessageEvent) -> None:
    if not await SUPERUSER(bot, event):
        await voice_matcher.finish(PERMISSION_DENIED)
    if not await store.get_group_enabled(event.group_id):
        await voice_matcher.finish(GROUP_DISABLED_NOTICE)
    if not _voice_configured():
        await voice_matcher.finish(VOICE_NOT_CONFIGURED)
    if event.reply is None:
        await voice_matcher.finish(VOICE_USAGE)

    source = event.reply.message.extract_plain_text().strip()
    if not source:
        await voice_matcher.finish("被引用的消息里没有可朗读的文字。")

    _bots[event.group_id] = bot
    try:
        context = await context_builder.build(
            event.group_id, source, system_prompt=await _group_system_prompt(event.group_id)
        )
        response = await chat_client.complete(
            context, source, session_id=f"group:{event.group_id}"
        )
    except Exception as exc:
        status = f" HTTP {exc.status_code}" if isinstance(exc, ChatAPIError) else ""
        logger.error("群 %s 的语音回复生成失败：%s%s", event.group_id, type(exc).__name__, status)
        await voice_matcher.finish(GENERIC_REPLY_ERROR)

    audio = await _synthesize(response)
    if audio is not None:
        try:
            await bot.send_group_msg(
                group_id=event.group_id, message=_record_segment(audio)
            )
        except Exception as exc:
            logger.warning(
                "群 %s 的语音发送失败：%s", event.group_id, type(exc).__name__
            )
            audio = None
    if audio is None:
        await bot.send_group_msg(
            group_id=event.group_id, message=MessageSegment.text(response)
        )
    await _record_bot_reply(bot, event.group_id, response)


def _draft_label(kind: str) -> str:
    return "语音名单" if kind == "voice" else "必回名单"


def _draft_cancel_notice(kind: str) -> str:
    return VOICE_CANCEL_NOTICE if kind == "voice" else CANCEL_NOTICE


async def _start_private_member_draft(
    matcher,
    bot: Bot,
    event: PrivateMessageEvent,
    args: Message,
    *,
    kind: str,
) -> None:
    if not await SUPERUSER(bot, event):
        await matcher.finish(PERMISSION_DENIED)

    text = args.extract_plain_text().strip()
    if text.lower() in CANCEL_WORDS:
        _private_drafts.pop(event.user_id, None)
        await matcher.finish(_draft_cancel_notice(kind))

    groups = await store.list_groups()
    if not groups:
        await matcher.finish(NO_KNOWN_GROUP)

    group_ids = tuple(group_id for group_id, _, _ in groups)[
        :PRIVATE_GROUP_CHOICE_LIMIT
    ]
    _private_drafts[event.user_id] = _PrivateDraft(
        step="group",
        expires_at=time.monotonic() + PRIVATE_DRAFT_TTL,
        groups=group_ids,
        kind=kind,
    )
    names = await _group_names(bot)
    await matcher.finish(
        _group_choice_list(group_ids, names, label=_draft_label(kind))
    )


@private_always_reply_matcher.handle()
async def handle_private_always_reply(
    bot: Bot,
    event: PrivateMessageEvent,
    args: Annotated[Message, CommandArg()],
) -> None:
    await _start_private_member_draft(
        private_always_reply_matcher, bot, event, args, kind="always_reply"
    )


@private_voice_list_matcher.handle()
async def handle_private_voice_list(
    bot: Bot,
    event: PrivateMessageEvent,
    args: Annotated[Message, CommandArg()],
) -> None:
    await _start_private_member_draft(
        private_voice_list_matcher, bot, event, args, kind="voice"
    )


@private_draft_matcher.handle()
async def handle_private_draft(bot: Bot, event: PrivateMessageEvent) -> None:
    draft = _private_drafts.get(event.user_id)
    if draft is None:
        await private_draft_matcher.finish()
    if not await SUPERUSER(bot, event):
        _private_drafts.pop(event.user_id, None)
        await private_draft_matcher.finish(PERMISSION_DENIED)

    label = _draft_label(draft.kind)
    text = event.get_plaintext().strip()
    if text.lower() in CANCEL_WORDS:
        _private_drafts.pop(event.user_id, None)
        await private_draft_matcher.finish(_draft_cancel_notice(draft.kind))

    if draft.step == "group":
        group_id = _select_group(draft, text)
        if group_id is None:
            await private_draft_matcher.finish(
                "没有匹配的群，请重新回复序号或群号，回复“取消”退出。"
            )
        draft.group_id = group_id
        draft.step = "member"
        draft.expires_at = time.monotonic() + PRIVATE_DRAFT_TTL
        await private_draft_matcher.finish(_member_prompt(group_id, label=label))

    targets = list(dict.fromkeys(int(qq) for qq in QQ_PATTERN.findall(text)))
    if not targets:
        await private_draft_matcher.finish(
            "没识别到 QQ 号，请重新发送，回复“取消”退出。"
        )

    group_id = draft.group_id
    if group_id is None:
        _private_drafts.pop(event.user_id, None)
        await private_draft_matcher.finish(_draft_cancel_notice(draft.kind))

    add_member = (
        store.add_voice_member if draft.kind == "voice" else store.add_always_reply
    )
    added = 0
    for user_id in targets:
        if await add_member(group_id, user_id):
            added += 1
    _private_drafts.pop(event.user_id, None)
    skipped = len(targets) - added
    suffix = f"，{skipped} 人原本已在名单中" if skipped else ""
    await private_draft_matcher.finish(
        f"已加入群 {group_id} 的{label}：{added} 人{suffix}。"
    )


@group_message_matcher.handle()
async def handle_group_message(bot: Bot, event: GroupMessageEvent) -> None:
    if not await store.get_group_enabled(event.group_id):
        return
    explicit_at = any(
        segment.type == "at" and segment.data.get("qq") == str(bot.self_id)
        for segment in event.message
    )
    directed = explicit_at or (
        event.reply is not None and event.reply.sender.user_id == int(bot.self_id)
    )
    allowed_types = {"text", "at", "reply"}
    if any(segment.type not in allowed_types for segment in event.message):
        return

    text = event.message.extract_plain_text().strip()
    if not text:
        return

    memory_message = MemoryMessage(
        group_id=event.group_id,
        user_id=event.user_id,
        display_name=event.sender.card or event.sender.nickname or str(event.user_id),
        text=text,
        created_at=datetime.fromtimestamp(event.time, timezone.utc),
        message_id=event.message_id,
    )
    await writer.record(memory_message)

    # 只有 /必回名单 中的成员和 SUPERUSER 会触发回复; 其他人只写记忆。
    superuser = await SUPERUSER(bot, event)
    if not superuser and not await store.is_always_reply(
        event.group_id, event.user_id
    ):
        return

    _bots[event.group_id] = bot
    if directed:
        if await store.consume_request_slot(event.group_id):
            coordinator.submit(event.group_id, memory_message, explicit=True)
        else:
            await bot.send_group_msg(
                group_id=event.group_id, message=MessageSegment.text(RATE_LIMIT_NOTICE)
            )
        raise StopPropagation
    if event.reply is not None:
        return
    if any(segment.type != "text" for segment in event.message):
        return

    if superuser and await store.get_superuser_always_reply(event.group_id):
        memory_message.attach_meme = True
        coordinator.submit(event.group_id, memory_message, explicit=False)
        return

    if not await coordinator.should_random_reply(event.group_id):
        return
    if not await store.consume_request_slot(event.group_id):
        return
    memory_message.attach_meme = True
    coordinator.submit(event.group_id, memory_message, explicit=False)


driver = get_driver()
driver.on_startup(startup)
driver.on_shutdown(shutdown)

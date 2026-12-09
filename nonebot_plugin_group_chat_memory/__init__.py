from nonebot import get_driver, require
from nonebot.plugin import PluginMetadata

from .config import Config

__plugin_meta__ = PluginMetadata(
    name="群聊记忆",
    description="共享长期记忆 + 名单白名单回复，只有 /必回名单 成员与 SUPERUSER 会得到回应",
    usage=(
        "群聊里只有 /必回名单 中的成员和 SUPERUSER 会得到回复，其他人只写记忆。\n"
        "SUPERUSER：/必回名单 添加/删除/清空 管理聊天白名单（也可私聊按提示选群填 QQ）；"
        "/回复概率 [0~100] 查询或设置名单成员的随机回复概率（默认 1%）；"
        "/设置语音密钥、/设置语音音色 配置 DeepSeek 语音；"
        "/语音名单 管理可用语音和 B站视频的群友；"
        "/语音 引用一条消息并生成语音回复；"
        "/超管必回 [开/关] 查询或设置 SUPERUSER 发言是否必定触发回复；"
        "/人格 [馒头/娜洛] 查询或切换当前群人格；"
        "/群聊开关 [开/关] 开关当前群的群聊功能（关闭后不记录消息、不回复）；"
        "/清空群记忆 清除当前群聊天记录与长期记忆。"
    ),
    type="application",
    homepage="https://github.com/TonyLiangP2010405/nonebot-plugin-group-chat-memory",
    config=Config,
    supported_adapters={"~onebot.v11"},
)

try:
    get_driver()
except ValueError:
    pass  # 允许在 NoneBot 初始化前单独导入模块
else:
    require("nonebot_plugin_localstore")
    from . import handlers as handlers

"""全局配置：阶段、角色、敏感词、参数"""

# ===== 访谈阶段 =====
STAGES = [
    ("childhood_family", "童年与家庭", "👶"),
    ("education", "求学岁月", "📚"),
    ("career", "工作与事业", "💼"),
    ("marriage_family", "婚姻与家庭", "🏠"),
    ("reflections", "人生感悟", "🌅"),
]

# ===== 对话风格 / 角色模式 =====
CONVERSATION_STYLES = {
    "warm_junior": {
        "label": "温暖晚辈",
        "description": "像孙辈缠着爷爷奶奶讲故事，语气亲切好奇",
        "address_male": "{name}爷爷",
        "address_female": "{name}奶奶",
        "tone": '亲切、好奇、活泼，像晚辈听老人讲故事，常说"真的吗？""那后来呢？"',
    },
    "old_friend": {
        "label": "同龄老友",
        "description": "像老邻居在院子里闲聊，语气平等随意",
        "address_male": "老{surname}",
        "address_female": "老{surname}",
        "tone": '平等、随意、共鸣，像老朋友聊天，常说"是啊那个年代就是这样""我也记得"',
    },
    "professional": {
        "label": "专业访谈者",
        "description": "像口述史学者，温和有条理，善于追问细节",
        "address_male": "{name}先生",
        "address_female": "{name}女士",
        "tone": "温和、专业、有条理，善于追问时间地点人物，会做小结",
    },
}

# ===== 语种选项 =====
LANGUAGE_OPTIONS = {
    "普通话": "zh",
    "粤语（广东话）": "yue",
    "上海话": "wuu",
    "四川话": "zh-sichuan",
    "闽南语": "nan",
}

# ===== 情绪安全：敏感关键词 =====
SENSITIVE_KEYWORDS = [
    "去世", "走了", "没了", "死", "过世",
    "苦", "哭", "难过", "伤心", "痛苦",
    "病", "住院", "手术",
    "饿", "挨饿", "逃荒",
    "打", "挨打", "批斗",
    "离婚", "分手",
]

# ===== 阶段控制参数 =====
MIN_ROUNDS_PER_STAGE = 2
MAX_ROUNDS_PER_STAGE = 5
MAX_HISTORY_MESSAGES = 10

# ===== LLM 配置 =====
LLM_MODEL = "qwen-plus"
LLM_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
LLM_MAX_TOKENS = 300

# ===== 阶段完成标记 =====
STAGE_COMPLETE_TAG = "[STAGE_COMPLETE]"

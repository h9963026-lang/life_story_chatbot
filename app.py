"""
忆述 — AI 人生故事聊天机器人
主 Streamlit 应用入口

AI Integration:
  - LLM 对话引导（Qwen via DashScope OpenAI-compatible API）
  - RAG 检索增强（Chroma + sentence-transformers）
  - 情感安全检测（敏感关键词 → 安抚模式）
  - TTS 语音合成（DashScope SamBert）
  - ASR 语音识别（DashScope Paraformer）
  - 自动标签提取 + 风格匹配生成传记
"""

import asyncio
import glob
import json
import os
import re
import struct
import tempfile
import threading
import time
from collections import Counter
from datetime import datetime

import streamlit as st
from openai import OpenAI

from config import (
    CONVERSATION_STYLES,
    LANGUAGE_OPTIONS,
    LLM_BASE_URL,
    LLM_MAX_TOKENS,
    LLM_MODEL,
    MAX_HISTORY_MESSAGES,
    MAX_ROUNDS_PER_STAGE,
    MIN_ROUNDS_PER_STAGE,
    SENSITIVE_KEYWORDS,
    STAGE_COMPLETE_TAG,
    STAGES,
)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(page_title="忆述 — 您的人生故事", page_icon="📖", layout="centered")

# ---------------------------------------------------------------------------
# 中式古典水墨风格 CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Noto+Serif+SC:wght@400;600;700;900&family=ZCOOL+XiaoWei&family=Ma+Shan+Zheng&display=swap');

    /* ── 全局背景与字体 ── */
    .stApp {
        background-color: #f5f0e8 !important;
        background-image:
            radial-gradient(circle at 20% 20%, rgba(139,111,58,0.04) 0%, transparent 50%),
            radial-gradient(circle at 80% 80%, rgba(139,111,58,0.04) 0%, transparent 50%);
    }
    html, body, .stApp, .stMarkdown, p, div {
        font-family: 'Noto Serif SC', 'STSong', 'SimSun', serif !important;
        color: #3a2a18;
    }

    /* ── 顶部栏隐藏 ── */
    #MainMenu, footer, header { visibility: hidden; }
    .stDeployButton { display: none; }

    /* ── 侧边栏 ── */
    section[data-testid="stSidebar"] {
        background: #2c2416 !important;
        border-right: 1px solid #5a4030 !important;
    }
    section[data-testid="stSidebar"] * {
        color: #e8d5b0 !important;
        font-family: 'Noto Serif SC', serif !important;
        font-size: 15px !important;
    }
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #f0d9a8 !important;
        font-size: 18px !important;
        letter-spacing: 3px;
        border-bottom: 1px solid #5a4030;
        padding-bottom: 8px;
        margin-bottom: 12px;
    }
    section[data-testid="stSidebar"] hr {
        border-color: #5a4030 !important;
    }

    /* ── 按钮 ── */
    .stButton button {
        background: #fffdf5 !important;
        color: #5a3e28 !important;
        border: 1.5px solid #c4a060 !important;
        border-radius: 4px !important;
        font-family: 'Noto Serif SC', serif !important;
        font-size: 16px !important;
        font-weight: 700 !important;
        letter-spacing: 3px !important;
        padding: 0.65em 1.4em !important;
        min-height: 46px !important;
        transition: all 0.2s ease;
        box-shadow: 0 2px 6px rgba(139,111,58,0.12);
    }
    .stButton button:hover {
        background: #f0e8d8 !important;
        color: #2c2416 !important;
        border-color: #8b6f3a !important;
        box-shadow: 0 4px 12px rgba(139,111,58,0.2);
    }

    /* ── 表单提交按钮 ── */
    .stFormSubmitButton > button {
        background: #fffdf5 !important;
        color: #5a3e28 !important;
        border: 1.5px solid #c4a060 !important;
        border-radius: 4px !important;
        font-family: 'Noto Serif SC', serif !important;
        font-size: 18px !important;
        font-weight: 700 !important;
        letter-spacing: 4px !important;
        width: 100% !important;
        padding: 0.75em !important;
        min-height: 52px !important;
        box-shadow: 0 2px 6px rgba(139,111,58,0.12);
        transition: all 0.2s ease;
    }
    .stFormSubmitButton > button:hover {
        background: #f0e8d8 !important;
        color: #2c2416 !important;
        border-color: #8b6f3a !important;
    }

    /* ── 输入框 ── */
    .stTextInput input, .stTextArea textarea {
        background: #fffdf5 !important;
        border: none !important;
        border-bottom: 1px solid #c4a060 !important;
        border-radius: 0 !important;
        font-family: 'Noto Serif SC', serif !important;
        font-size: 17px !important;
        color: #3a2a18 !important;
        padding: 0.6em 0.4em !important;
    }
    .stTextInput input:focus, .stTextArea textarea:focus {
        border-bottom-color: #8b6f3a !important;
        box-shadow: none !important;
    }
    .stTextInput label, .stTextArea label {
        font-family: 'Noto Serif SC', serif !important;
        font-size: 15px !important;
        color: #6b4f2a !important;
        font-weight: 600 !important;
        letter-spacing: 1px;
    }

    /* ── Radio / Selectbox ── */
    .stRadio label, .stSelectbox label {
        font-family: 'Noto Serif SC', serif !important;
        font-size: 16px !important;
        color: #5a3e28 !important;
    }
    .stSelectbox > div > div {
        background: #fffdf5 !important;
        border: 1px solid #c4a060 !important;
        border-radius: 4px !important;
        font-family: 'Noto Serif SC', serif !important;
        color: #3a2a18 !important;
    }

    /* ── 聊天气泡 ── */
    .stChatMessage {
        font-size: 18px !important;
        line-height: 1.9 !important;
        font-family: 'Noto Serif SC', serif !important;
    }
    [data-testid="stChatMessageContent"] {
        background: #fffdf5 !important;
        border-left: 3px solid #8b6f3a !important;
        border-radius: 0 8px 8px 0 !important;
        padding: 14px 18px !important;
        font-size: 18px !important;
        color: #3a2a18 !important;
    }
    /* 用户气泡 */
    [data-testid="stChatMessageContent"]:has(~ [data-testid="stChatMessageAvatarUser"]),
    .stChatMessage.user [data-testid="stChatMessageContent"] {
        background: #2c2416 !important;
        border-left: 3px solid #c4a060 !important;
        color: #f0d9a8 !important;
    }
    .stChatInputContainer textarea {
        font-family: 'Noto Serif SC', serif !important;
        font-size: 17px !important;
        background: #fffdf5 !important;
        border: 1px solid #c4a060 !important;
        border-radius: 4px !important;
        color: #3a2a18 !important;
    }

    /* ── Expander ── */
    .stExpander {
        border: 1px solid #d4b896 !important;
        border-radius: 4px !important;
        background: #fffdf5 !important;
    }
    .stExpander > details { background: #fffdf5 !important; }
    .stExpander summary {
        font-family: 'Noto Serif SC', serif !important;
        font-size: 16px !important;
        color: #5a3e28 !important;
        background: #f0e8d8 !important;
    }

    /* ── 语音录音组件 ── */
    [data-testid="stAudioInput"] {
        background: #fffdf5 !important;
        border: 1px solid #d4b896 !important;
        border-radius: 8px !important;
    }
    [data-testid="stAudioInput"] > div,
    [data-testid="stAudioInput"] audio,
    [data-testid="stAudioInput"] * {
        background: #fffdf5 !important;
    }
    /* 录音停止按钮（黑色方块）改为金棕色 */
    [data-testid="stAudioInput"] button,
    [data-testid="stAudioInput"] [role="button"] {
        background: #c4a060 !important;
        border-radius: 4px !important;
        border: none !important;
    }

    /* ── 聊天输入框底部 ── */
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div,
    [data-testid="stBottom"] * {
        background: #f5f0e8 !important;
    }
    [data-testid="stBottom"] textarea {
        background: #fffdf5 !important;
        color: #3a2a18 !important;
        border: 1px solid #c4a060 !important;
        border-radius: 8px !important;
        caret-color: #8b6f3a !important;
    }
    [data-testid="stBottom"] button,
    [data-testid="stChatInputSubmitButton"] {
        background: #c4a060 !important;
        border-radius: 6px !important;
        color: #2c2416 !important;
        border: none !important;
    }

    /* ── 侧边栏开关按钮 ── */
    [data-testid="collapsedControl"] {
        background: #c4a060 !important;
        border-radius: 0 4px 4px 0 !important;
    }
    [data-testid="collapsedControl"] svg { color: #2c2416 !important; }

    /* ── Metric ── */
    [data-testid="stMetricValue"] {
        font-family: 'Noto Serif SC', serif !important;
        font-size: 30px !important;
        color: #8b6f3a !important;
    }
    [data-testid="stMetricLabel"] {
        font-family: 'Noto Serif SC', serif !important;
        color: #9a7a5a !important;
        letter-spacing: 1px;
    }

    /* ── 进度条 ── */
    .stProgress > div > div {
        height: 8px !important;
        border-radius: 0 !important;
        background: linear-gradient(90deg, #8b6f3a, #c4a060) !important;
    }
    .stProgress > div {
        background: #e8dcc8 !important;
        border-radius: 0 !important;
    }

    /* ── Markdown 标题 ── */
    .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
        font-family: 'Noto Serif SC', serif !important;
        color: #2c2416 !important;
        letter-spacing: 2px;
    }
    .stMarkdown h1 { font-size: 26px !important; border-bottom: 2px solid #8b6f3a; padding-bottom: 8px; }
    .stMarkdown h2 { font-size: 20px !important; border-bottom: 1px solid #d4b896; padding-bottom: 6px; }
    .stMarkdown { font-size: 17px !important; line-height: 1.9 !important; }

    /* ── Download / 下载按钮 ── */
    .stDownloadButton > button {
        background: #fffdf5 !important;
        color: #5a3e28 !important;
        border: 1px solid #c4a060 !important;
        border-radius: 4px !important;
        font-family: 'Noto Serif SC', serif !important;
        font-size: 15px !important;
        letter-spacing: 2px !important;
    }
    .stDownloadButton > button:hover {
        background: #8b6f3a !important;
        color: #fffdf5 !important;
    }

    /* ── Success / Error 提示 ── */
    .stAlert {
        border-radius: 4px !important;
        font-family: 'Noto Serif SC', serif !important;
        font-size: 16px !important;
    }

    /* ── 卷轴装饰分隔线 ── */
    hr { border: none; border-top: 1px solid #d4b896; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# LLM client (cached)
# ---------------------------------------------------------------------------
@st.cache_resource
def get_llm_client():
    api_key = st.secrets.get("DASHSCOPE_API_KEY", "")
    if not api_key or api_key == "your_dashscope_api_key_here":
        return None
    return OpenAI(base_url=LLM_BASE_URL, api_key=api_key)


# ---------------------------------------------------------------------------
# RAG: load vector store (cached)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_vectorstore():
    base = os.path.dirname(os.path.abspath(__file__))
    chroma_dir = os.path.join(base, "chroma_db")
    if not os.path.exists(chroma_dir):
        return None
    from langchain_community.vectorstores import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return Chroma(persist_directory=chroma_dir, embedding_function=embeddings)


# ---------------------------------------------------------------------------
# RAG retrieval helpers
# ---------------------------------------------------------------------------
def retrieve_interview_tips(query: str, k: int = 2) -> str:
    vs = load_vectorstore()
    if vs is None:
        return ""
    results = vs.similarity_search(query, k=k, filter={"type": "interview"})
    return "\n".join(doc.page_content for doc in results)


def retrieve_memoir_samples(query: str, k: int = 3) -> str:
    vs = load_vectorstore()
    if vs is None:
        return ""
    results = vs.similarity_search(query, k=k, filter={"type": "memoir"})
    return "\n".join(doc.page_content for doc in results)


# ---------------------------------------------------------------------------
# TTS helper — uses DashScope SamBert via dashscope SDK
# Falls back gracefully if unavailable
# ---------------------------------------------------------------------------
def synthesize_speech(text: str):
    """Return wav bytes or None if TTS is unavailable."""
    try:
        import dashscope
        from dashscope.audio.tts import SpeechSynthesizer

        dashscope.api_key = st.secrets.get("DASHSCOPE_API_KEY", "")
        result = SpeechSynthesizer.call(
            model="sambert-zhichu-v1",
            text=text,
            sample_rate=16000,
            format="wav",
        )
        if result and result.get_audio_data():
            return result.get_audio_data()
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------
def init_session():
    defaults = {
        "page": "welcome",
        "user_info": {},
        "style_key": "warm_junior",
        "language": "普通话",
        "stage_idx": 0,
        "stage_rounds": 0,
        "messages": [],
        "stage_contents": {s[0]: [] for s in STAGES},
        "memoir_text": "",
        "custom_stages": [],  # [(key, name)] 用户自定义的阶段
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def get_all_stages():
    """返回默认阶段 + 用户自定义阶段的完整列表"""
    custom = st.session_state.get("custom_stages", [])
    return list(STAGES) + [(key, name, "✏️") for key, name in custom]


init_session()

# 后台预热 RAG（避免首次对话时 spinner 出现在聊天气泡内）
if not st.session_state.get("_rag_warmed"):
    threading.Thread(target=load_vectorstore, daemon=True).start()
    st.session_state["_rag_warmed"] = True

# ---------------------------------------------------------------------------
# User data persistence
# ---------------------------------------------------------------------------
USER_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "user_data")
os.makedirs(USER_DATA_DIR, exist_ok=True)


def _user_file_path(name: str) -> str:
    safe = re.sub(r'[^\w\u4e00-\u9fff]', '_', name.strip())
    return os.path.join(USER_DATA_DIR, f"{safe}.json")


def save_user_progress():
    """Save current session to a JSON file keyed by user name."""
    info = st.session_state.get("user_info", {})
    name = info.get("name", "")
    if not name:
        return
    data = {
        "user_info": info,
        "style_key": st.session_state.style_key,
        "language": st.session_state.language,
        "stage_idx": st.session_state.stage_idx,
        "stage_rounds": st.session_state.stage_rounds,
        "messages": st.session_state.messages,
        "stage_contents": st.session_state.stage_contents,
        "memoir_text": st.session_state.memoir_text,
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    with open(_user_file_path(name), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_user_progress(name: str) -> bool:
    """Load saved progress for a user. Returns True if found."""
    path = _user_file_path(name)
    if not os.path.exists(path):
        return False
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for key in ("user_info", "style_key", "language", "stage_idx",
                "stage_rounds", "messages", "stage_contents", "memoir_text"):
        if key in data:
            st.session_state[key] = data[key]
    st.session_state.page = "voice_chat"
    return True


def list_saved_users() -> list:
    """Return list of (name, saved_at, stage_idx, file_path) for all saved users."""
    users = []
    for fp in glob.glob(os.path.join(USER_DATA_DIR, "*.json")):
        try:
            with open(fp, "r", encoding="utf-8") as f:
                data = json.load(f)
            info = data.get("user_info", {})
            name = info.get("name", "未知")
            saved_at = data.get("saved_at", "")
            stage_idx = data.get("stage_idx", 0)
            users.append((name, saved_at, stage_idx, fp))
        except Exception:
            continue
    users.sort(key=lambda x: x[1], reverse=True)
    return users


def delete_user_data(file_path: str):
    """Delete a saved user file."""
    if os.path.exists(file_path):
        os.remove(file_path)


# ---------------------------------------------------------------------------
# Helper: get address for user
# ---------------------------------------------------------------------------
def get_address() -> str:
    info = st.session_state.user_info
    name = info.get("name", "您")
    gender = info.get("gender", "")
    style = CONVERSATION_STYLES[st.session_state.style_key]

    surname = name[0] if name else ""
    if gender == "女":
        template = style["address_female"]
    else:
        template = style["address_male"]
    return template.format(name=name, surname=surname)


# ---------------------------------------------------------------------------
# Helper: detect emotional sensitivity
# ---------------------------------------------------------------------------
def is_sensitive(text: str) -> bool:
    return any(kw in text for kw in SENSITIVE_KEYWORDS)


# ---------------------------------------------------------------------------
# Build system prompt for chat
# ---------------------------------------------------------------------------
def build_system_prompt(extra_emotional_care: bool = False) -> str:
    info = st.session_state.user_info
    style = CONVERSATION_STYLES[st.session_state.style_key]
    stage_key, stage_name, _ = STAGES[st.session_state.stage_idx]
    address = get_address()

    # Core identity
    parts = [
        f"你是一位人生故事访谈者，角色风格：{style['tone']}。",
        f"称呼对方为「{address}」。",
        f"当前访谈阶段：{stage_name}。",
    ]

    # User background (concise)
    bg_items = []
    if info.get("name"):
        bg_items.append(f"姓名：{info['name']}")
    if info.get("birthplace"):
        bg_items.append(f"籍贯：{info['birthplace']}")
    if info.get("occupation"):
        bg_items.append(f"职业：{info['occupation']}")
    if info.get("birth_date"):
        bg_items.append(f"出生：{info['birth_date']}")
    if bg_items:
        parts.append("用户背景：" + "，".join(bg_items) + "。")

    # Language hint
    lang = st.session_state.language
    if lang != "普通话":
        parts.append(f"用户可能夹杂{lang}表达，请理解并用普通话回复。")

    # RAG interview tips
    tips = retrieve_interview_tips(stage_name)
    if tips:
        parts.append(f"参考引导技巧：{tips[:300]}")

    # Rules
    parts.append(
        '规则：1）每次只问一个问题，不用"和""以及"连接多个问题；'
        "2）回复控制在100字以内；3）不用markdown和emoji；"
        "4）觉得当前阶段可以结束时在回复末尾加[STAGE_COMPLETE]。"
    )

    if extra_emotional_care:
        parts.append(
            "注意：用户可能正在经历情绪波动，请以倾听和安抚为主，"
            '说"谢谢您告诉我这些""这段经历一定很不容易"之类的话，减少追问。'
        )

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# LLM chat call
# ---------------------------------------------------------------------------
def chat_with_llm_stream(user_input: str):
    """Generator that yields chunks for streaming display."""
    client = get_llm_client()
    if client is None:
        yield "（API Key 未配置，请在 .streamlit/secrets.toml 中设置 DASHSCOPE_API_KEY）"
        return

    emotional = is_sensitive(user_input)
    system_prompt = build_system_prompt(extra_emotional_care=emotional)

    api_messages = [{"role": "system", "content": system_prompt}]
    recent = st.session_state.messages[-(MAX_HISTORY_MESSAGES):]
    for msg in recent:
        api_messages.append({"role": msg["role"], "content": msg["content"]})
    api_messages.append({"role": "user", "content": user_input})

    try:
        stream = client.chat.completions.create(
            model=LLM_MODEL,
            messages=api_messages,
            max_tokens=LLM_MAX_TOKENS,
            temperature=0.8,
            stream=True,
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    except Exception as e:
        yield f"（调用出错：{e}）"


# ---------------------------------------------------------------------------
# Stage control logic
# ---------------------------------------------------------------------------
def handle_stage_transition(reply: str) -> str:
    """Process stage tags and advance if needed. Returns cleaned reply."""
    clean = reply.replace(STAGE_COMPLETE_TAG, "").strip()
    has_tag = STAGE_COMPLETE_TAG in reply
    rounds = st.session_state.stage_rounds

    should_advance = False
    if has_tag and rounds >= MIN_ROUNDS_PER_STAGE:
        should_advance = True
    elif rounds >= MAX_ROUNDS_PER_STAGE:
        should_advance = True
    elif rounds >= (MAX_ROUNDS_PER_STAGE - 1) and not has_tag:
        # Backend nudge at penultimate round
        should_advance = True

    if should_advance and st.session_state.stage_idx < len(STAGES) - 1:
        st.session_state.stage_idx += 1
        st.session_state.stage_rounds = 0
        next_stage_name = STAGES[st.session_state.stage_idx][1]
        clean += f"\n\n好的，接下来我们聊聊关于「{next_stage_name}」的故事吧。"
    elif should_advance and st.session_state.stage_idx >= len(STAGES) - 1:
        # All stages done
        st.session_state.page = "memoir"

    return clean


# ---------------------------------------------------------------------------
# Memoir generation
# ---------------------------------------------------------------------------
def _extract_life_facts(client, raw_text: str, name: str) -> str:
    """第零步：从原始对话中提取真正的生平事实，过滤掉测试语句和无关内容。"""
    prompt = f"""以下是一位名叫「{name}」的老人与AI的对话记录原文。

请从中提取所有与这位老人**真实人生经历**相关的内容，包括：
- 童年、家庭、居住地
- 求学经历
- 工作、职业
- 婚姻、子女
- 人生感悟、重要事件

请忽略以下无关内容（不要提取）：
- 测试性语句（如"你好你好"、"能听到我说话吗"、"你是什么模型"等）
- 与人生故事无关的闲聊
- 技术性指令（如"把自传输出给我看"）
- AI 的提问（只提取老人说的内容）

输出格式：按主题分点列出老人提到的真实信息，每点一行，只写事实，不要评价。
如果没有足够的生平信息，直接输出：「暂无有效生平信息」

对话原文：
{raw_text[:4000]}"""

    try:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=800,
            temperature=0.2,
        )
        return resp.choices[0].message.content or ""
    except Exception:
        return raw_text


def generate_memoir() -> str:
    client = get_llm_client()
    if client is None:
        return "（API Key 未配置）"

    info = st.session_state.user_info
    name = info.get("name", "")

    # Gather all content
    all_content = []
    for stage_key, stage_name, *_ in get_all_stages():
        entries = st.session_state.stage_contents.get(stage_key, [])
        if entries:
            all_content.append(f"【{stage_name}】")
            all_content.extend(entries)
    raw_text = "\n".join(all_content)

    # 兜底：从 voice_store 直接拿实时对话
    if not raw_text.strip():
        import voice_store as _vs2
        fallback_conv = list(_vs2.conversation)
        if fallback_conv:
            raw_text = "\n".join(
                f"{'老人' if item['role']=='user' else 'AI访谈者'}：{item['text']}"
                for item in fallback_conv if item["text"].strip()
            )

    if not raw_text.strip():
        return "（没有找到对话内容，请先完成语音对话再生成传记）"

    oral_text = raw_text

    # Step 1: Extract structured tags
    tag_prompt = (
        "根据以下口述内容，提取结构化标签（用逗号分隔）：\n"
        "- 人生类型（如：工人/教师/农民/军人/移民/商人）\n"
        "- 时代背景（如：40后/50后/60后）\n"
        "- 地域特征（如：城市/农村/海外）\n"
        "- 叙事基调（如：朴实/文雅/豪迈/细腻）\n\n"
        f"口述内容：\n{oral_text[:2000]}\n\n"
        "只输出标签，不要其他内容。"
    )
    try:
        tag_resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": tag_prompt}],
            max_tokens=100,
            temperature=0.3,
        )
        tags = tag_resp.choices[0].message.content or ""
    except Exception:
        tags = ""

    # Step 2: Retrieve matching memoir samples using tags
    memoir_refs = retrieve_memoir_samples(tags, k=3) if tags else ""

    # Step 3: Generate memoir
    bg_lines = []
    if info.get("name"):
        bg_lines.append(f"姓名：{info['name']}")
    if info.get("gender"):
        bg_lines.append(f"性别：{info['gender']}")
    if info.get("birth_date"):
        bg_lines.append(f"出生年月：{info['birth_date']}")
    if info.get("birthplace"):
        bg_lines.append(f"籍贯：{info['birthplace']}")
    if info.get("occupation"):
        bg_lines.append(f"职业：{info['occupation']}")
    bg_text = "\n".join(bg_lines)

    memoir_prompt = f"""你是一位有温度的传记作家。请根据下方【口述内容】，将老人说过的话**改写**成流畅自然的第一人称传记散文。

你的任务是**将对话转化为文学叙述**，不是复述对话。具体来说：
- 把「AI：你小时候住哪里？老人：住高楼大厦」→ 写成「我从小住在高楼大厦里……」
- 把「老人：摸鱼摸得很快乐」→ 写成「日子虽然平淡，但我总能找到自己的乐趣——哪怕只是摸摸鱼，也觉得快活。」
- 把简短的回答扩展成有画面感的叙述，但只用老人提到的信息，不添加没说过的事实

约束：
1. 所有事实必须来自老人说过的内容，不能虚构人名、地名、年份、情节
2. 老人说"不记得""可能有吧"这类模糊回答，不要当成确切事实写进传记，可以略去
3. 内容少就写短，几段即可，不凑字数
4. AI访谈者的问题只用来理解上下文，不要写进传记

【基本信息】
{bg_text}

【口述内容（AI问题仅供参考，老人的回答是素材来源）】
{oral_text}

【格式】
- 大标题用 `# [姓名]的人生故事`（标准Markdown，#号开头）
- 题记用 `> 题记内容`（引用块格式）
- 章节标题用 `## 章节名`（##号开头，如 `## 高楼边的海滩`）
- 正文第一人称散文，语言温暖朴实，保留口语感
- 最后一句简短结语
- 严格使用标准Markdown格式，不要用「」书名号作为标题"""

    try:
        memoir_resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": memoir_prompt}],
            max_tokens=4000,
            temperature=0.7,
        )
        result = memoir_resp.choices[0].message.content or ""
        if not result.strip():
            return "（生成失败：模型返回空内容）"
        return result
    except Exception as e:
        import traceback
        print(f"[memoir] 生成出错: {e}\n{traceback.format_exc()}")
        return f"（生成出错：{e}）"


# ===================================================================
# 豆包 RealtimeAPI 语音对话代理
# ===================================================================

import voice_store as _vs

_voice_state: dict = {
    "started": False,
    "port": 8765,
}


def _get_sid() -> str:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        ctx = get_script_run_ctx()
        return ctx.session_id if ctx else "default"
    except Exception:
        return "default"


def _vconv_add(sid: str, role: str, text: str):
    with _vs.lock:
        conv = _vs.conversations.setdefault(sid, [])
        if conv and conv[-1]["role"] == role:
            conv[-1]["text"] += text
        else:
            conv.append({"role": role, "text": text})


def _vconv_get(sid: str = None):
    if sid is None:
        sid = _get_sid()
    with _vs.lock:
        return list(_vs.conversations.get(sid, []))


def _vconv_clear(sid: str = None):
    if sid is None:
        sid = _get_sid()
    with _vs.lock:
        _vs.conversations[sid] = []


def _parse_volc_frame(data: bytes) -> dict:
    """
    Parse Volcengine RealtimeAPI binary frame.
    Wire format:
      [0]   0x11 = proto v1, header 1 word (4 bytes)
      [1]   msg_type(hi4) | flags(lo4)
      [2]   serialization(hi4) | compression(lo4)
      [3]   reserved
      optional (if flags & 0x4): event_id (4 bytes)
      optional (if event_id <= 52): connect_id_size(4) + connect_id(N)
      optional (if event_id > 52):  session_id_size(4) + session_id(N)
      payload_size (4 bytes) + payload (N bytes)
    """
    if len(data) < 4:
        return {}
    try:
        byte0, byte1, byte2 = data[0], data[1], data[2]
        header_size   = (byte0 & 0xF) * 4
        flags         = byte1 & 0xF
        serialization = (byte2 >> 4) & 0xF
        offset = header_size

        event_id = None
        if flags & 0x4:
            if offset + 4 > len(data):
                return {}
            event_id = struct.unpack_from(">I", data, offset)[0]
            offset += 4

        if event_id is not None:
            if event_id <= 52:
                # connect-level event: has connect_id field
                if offset + 4 <= len(data):
                    cid_sz = struct.unpack_from(">I", data, offset)[0]
                    offset += 4
                    if offset + cid_sz <= len(data):
                        offset += cid_sz
            else:
                # session-level event: has session_id field
                if offset + 4 <= len(data):
                    sid_sz = struct.unpack_from(">I", data, offset)[0]
                    offset += 4
                    if offset + sid_sz <= len(data):
                        offset += sid_sz

        if offset + 4 > len(data):
            return {"event_id": event_id}

        payload_sz = struct.unpack_from(">I", data, offset)[0]
        offset += 4
        payload = None
        if payload_sz > 0 and offset + payload_sz <= len(data):
            raw = data[offset: offset + payload_sz]
            if serialization == 1:
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except Exception:
                    payload = None
            else:
                payload = raw
        return {"event_id": event_id, "payload": payload}
    except Exception:
        return {}


def _start_voice_proxy(app_id: str, access_key: str) -> bool:
    if _vs.proxy_started:
        return True
    try:
        import websockets  # noqa
    except ImportError:
        return False

    port = _voice_state["proxy_port"] = _voice_state["port"]

    async def _handle(client_ws):
        import urllib.parse
        raw_path = getattr(client_ws, 'path', '/')
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(raw_path).query)
        sid = qs.get('sid', ['default'])[0]

        headers = {
            "X-Api-App-ID": app_id,
            "X-Api-Access-Key": access_key,
            "X-Api-Resource-Id": "volc.speech.dialog",
            "X-Api-App-Key": "PlgvMymc7f3tQnJ6",
        }
        try:
            volc_cm = websockets.connect(
                "wss://openspeech.bytedance.com/api/v3/realtime/dialogue",
                additional_headers=headers,
                max_size=10 * 1024 * 1024,
            )
            async with volc_cm as volc_ws:
                async def c2v():
                    async for msg in client_ws:
                        await volc_ws.send(msg)

                async def v2c():
                    async for msg in volc_ws:
                        if isinstance(msg, bytes):
                            f = _parse_volc_frame(msg)
                            eid, p = f.get("event_id"), f.get("payload")
                            # 打印所有收到的事件，帮助调试
                            if eid == 451 and p:   # ASRResponse
                                for r in p.get("results", []):
                                    text = r.get("text", "").strip()
                                    if not text:
                                        continue
                                    # 豆包 RealtimeAPI 不发 is_interim=False
                                    # 用 is_soft_finished=True 或 endpoint=True 判断最终结果
                                    is_final = (
                                        r.get("is_soft_finished") is True or
                                        p.get("extra", {}).get("endpoint") is True or
                                        not r.get("is_interim", True)
                                    )
                                    if is_final:
                                        print(f"[VoiceProxy] USER [{sid}]: {text}")
                                        _vconv_add(sid, "user", text)
                            elif eid == 550 and p:  # ChatResponse
                                if p.get("content"):
                                    print(f"[VoiceProxy] ASSISTANT [{sid}]: {p['content']}")
                                    _vconv_add(sid, "assistant", p["content"])
                        await client_ws.send(msg)

                tasks = [asyncio.create_task(c2v()), asyncio.create_task(v2c())]
                done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for tk in pending:
                    tk.cancel()
        except Exception as e:
            print(f"[VoiceProxy] {e}")

    def _run():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        async def _serve():
            async with websockets.serve(_handle, "localhost", port):
                await asyncio.Future()

        try:
            loop.run_until_complete(_serve())
        except Exception as e:
            print(f"[VoiceProxy] serve error: {e}")

    t = threading.Thread(target=_run, daemon=True, name="voice-proxy")
    t.start()
    time.sleep(1.0)
    _vs.proxy_started = True
    return True


def _build_voice_html(port: int, address: str, system_role: str, opening: str = "", session_id: str = "default") -> str:
    html = """<!DOCTYPE html><html><head><meta charset="UTF-8">
<style>
*{box-sizing:border-box;margin:0;padding:0;}
body{font-family:'Noto Serif SC','STSong',serif;background:#f5f0e8;padding:14px;color:#3a2a18;}
#status{background:#2c2416;color:#f0d9a8;padding:14px 18px;border-radius:4px;font-size:15px;
  min-height:52px;display:flex;align-items:center;gap:12px;margin-bottom:16px;letter-spacing:1px;}
#dot{width:12px;height:12px;border-radius:50%;background:#9a7a5a;flex-shrink:0;transition:background 0.3s;}
#dot.listening{background:#c4a060;animation:pulse 1s infinite;}
#dot.speaking{background:#8b3a3a;animation:pulse 0.5s infinite;}
#dot.ai{background:#7a9a6a;animation:pulse 0.8s infinite;}
@keyframes pulse{0%,100%{opacity:1;}50%{opacity:0.3;}}
.ctrl{display:flex;gap:10px;}
#startBtn{flex:1;background:#c4a060;color:#2c2416;border:1px solid #8b6f3a;border-radius:4px;
  font-size:17px;font-family:serif;padding:14px;cursor:pointer;letter-spacing:3px;font-weight:700;
  transition:all 0.2s;}
#startBtn.active{background:#7a5030;color:#ffd4a0;border-color:#7a5030;letter-spacing:2px;}
#startBtn:disabled{opacity:0.4;cursor:not-allowed;}
#endBtn{background:#2c2416;color:#f0d9a8;border:1px solid #8b6f3a;border-radius:4px;
  font-size:14px;font-family:serif;padding:14px 16px;cursor:pointer;white-space:nowrap;}
#endBtn:hover{background:#5a3a20;}
#vol{height:4px;background:#e8dcc8;border-radius:2px;margin-top:8px;}
#vf{height:100%;background:linear-gradient(90deg,#8b6f3a,#c4a060);width:0%;transition:width 0.05s;border-radius:2px;}
#tip{font-size:12px;color:#9a7a5a;text-align:center;margin-top:8px;line-height:1.6;}
</style></head><body>
<div id="status"><div id="dot"></div><span id="statusText">🔌 正在连接语音服务...</span></div>
<div class="ctrl">
  <button id="startBtn" onclick="toggleSession()" disabled>🎙️ 开始对话</button>
  <button id="endBtn" onclick="finishAll()">结束 ✓</button>
</div>
<div id="vol"><div id="vf"></div></div>
<div id="tip">点击「开始对话」→ 直接说话，停顿后 AI 自动回复<br>说话时 AI 会自动停止，无需任何按键</div>
<script>
const PROXY='__PROXY__';
const SYSROLE=__SYSROLE__;
const OPENING=__OPENING__;
const SID=(()=>'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g,c=>{const r=Math.random()*16|0;return(c=='x'?r:(r&3|8)).toString(16);}))();
let ws,audioCtx,micStream,processor,gainNode;
let sessionActive=false,pcmBuf=new Int16Array(0);
let playingSrcs=[];
const CHUNK=320;

function setStatus(text,dotClass=''){
  document.getElementById('statusText').textContent=text;
  const d=document.getElementById('dot');
  d.className=dotClass;
}
function addMsg(role,text,interim=false){
  // 语音模式不显示文字气泡，内容由Python侧对话记录展示
}

function buildFrame(mt,fl,sr,eid,payload){
  const enc=new TextEncoder(),isSess=eid>52;
  let pb;
  if(payload instanceof Int16Array)pb=new Uint8Array(payload.buffer,payload.byteOffset,payload.byteLength);
  else if(payload instanceof ArrayBuffer)pb=new Uint8Array(payload);
  else pb=enc.encode(typeof payload==='string'?payload:JSON.stringify(payload));
  const sid=isSess?enc.encode(SID):null;
  let sz=4+4;if(sid)sz+=4+sid.length;sz+=4+pb.length;
  const buf=new ArrayBuffer(sz);const dv=new DataView(buf);const u8=new Uint8Array(buf);let o=0;
  dv.setUint8(o++,0x11);dv.setUint8(o++,(mt<<4)|fl);dv.setUint8(o++,(sr<<4));dv.setUint8(o++,0);
  dv.setUint32(o,eid,false);o+=4;
  if(sid){dv.setUint32(o,sid.length,false);o+=4;u8.set(sid,o);o+=sid.length;}
  dv.setUint32(o,pb.length,false);o+=4;u8.set(pb,o);
  return buf;
}
function sendEvent(eid,p){if(!ws||ws.readyState!==1)return;ws.send(buildFrame(1,4,1,eid,p));}
function sendAudio(d){if(!ws||ws.readyState!==1||!sessionActive)return;ws.send(buildFrame(2,4,0,200,d));}

function parseFrame(buf){
  const dv=new DataView(buf),u8=new Uint8Array(buf);let o=0;
  const b2=dv.getUint8(o+2);o+=4;
  const fl=dv.getUint8(1)&0xF,sr=(b2>>4)&0xF;
  let eid=null;if(fl&4){eid=dv.getUint32(o,false);o+=4;}
  if(eid&&eid>52){const ss=dv.getUint32(o,false);o+=4+ss;}
  if(o+4>buf.byteLength)return{eid,sr,payload:null};
  const psz=dv.getUint32(o,false);o+=4;
  let payload=null;
  if(psz>0){const pb=u8.slice(o,o+psz);if(sr===1)try{payload=JSON.parse(new TextDecoder().decode(pb));}catch(e){}else payload=buf.slice(o,o+psz);}
  return{eid,sr,payload};
}

function stopAllAudio(){
  playingSrcs.forEach(s=>{try{s.stop();}catch(e){}});
  playingSrcs=[];
  if(audioCtx)audioCtx.currentTime;
  window._nextPlay=0;
}

function playPCM(abuf){
  if(!audioCtx)return;
  const i16=new Int16Array(abuf),f32=new Float32Array(i16.length);
  for(let i=0;i<i16.length;i++)f32[i]=i16[i]/32768;
  const ab=audioCtx.createBuffer(1,f32.length,24000);ab.copyToChannel(f32,0);
  const src=audioCtx.createBufferSource();src.buffer=ab;src.connect(audioCtx.destination);
  const now=audioCtx.currentTime;
  const t=Math.max(window._nextPlay||now,now+0.02);
  src.start(t);window._nextPlay=t+ab.duration;
  playingSrcs.push(src);
  src.onended=()=>{playingSrcs=playingSrcs.filter(x=>x!==src);};
}

function onMsg(buf){
  const{eid,sr,payload}=parseFrame(buf);
  switch(eid){
    case 50:setStatus('✅ 连接成功，初始化会话...');sendStartSession();break;
    case 51:setStatus('❌ 连接失败: '+(payload?.error||''));break;
    case 150:
      setStatus('💬 准备就绪，点击开始对话','');
      document.getElementById('startBtn').disabled=false;
      break;
    case 153:setStatus('❌ 会话失败: '+(payload?.error||''));break;
    // ASRInfo = 用户开口，打断AI播放
    case 450:
      stopAllAudio();
      setStatus('🎤 正在聆听您说话...','listening');
      break;
    case 451:
      if(payload?.results?.length){const r=payload.results[0];addMsg('user',r.text,r.is_interim);}
      break;
    case 459:setStatus('⏳ AI 思考中...','');break;
    case 350:
      if(payload?.text)addMsg('assistant',payload.text);
      setStatus('🔊 AI 正在回复...','ai');
      break;
    case 352:if(payload instanceof ArrayBuffer)playPCM(payload);break;
    case 359:
      setStatus('🎤 请继续说话，我在听...','listening');
      break;
    case 599:setStatus('⚠️ '+(payload?.message||'发生错误'));break;
  }
}

function connect(){
  try{
    ws=new WebSocket(PROXY);ws.binaryType='arraybuffer';
    ws.onopen=()=>{
      setStatus('🔗 已连接，握手中...');
      audioCtx=new(window.AudioContext||window.webkitAudioContext)({sampleRate:16000});
      window._nextPlay=0;
      ws.send(buildFrame(1,4,1,1,{}));
    };
    ws.onmessage=e=>{if(e.data instanceof ArrayBuffer)onMsg(e.data);};
    ws.onerror=()=>setStatus('❌ 连接错误，请刷新重试');
    ws.onclose=()=>{setStatus('🔌 已断开');document.getElementById('startBtn').disabled=true;};
  }catch(e){setStatus('❌ '+e.message);}
}

function sendStartSession(){
  sendEvent(100,{
    tts:{speaker:'zh_female_vv_jupiter_bigtts',
         audio_config:{channel:1,format:'pcm_s16le',sample_rate:24000}},
    asr:{extra:{end_smooth_window_ms:1500}},
    dialog:{bot_name:'忆述',system_role:SYSROLE,
            speaking_style:'语速稍慢，语气温暖亲切，像在陪老人聊天',
            extra:{model:'1.2.1.1',input_mod:'keep_alive',strict_audit:false}}
  });
}

async function startListening(){
  try{
    if(audioCtx.state==='suspended')await audioCtx.resume();
    micStream=await navigator.mediaDevices.getUserMedia(
      {audio:{channelCount:1,sampleRate:16000,echoCancellation:true,noiseSuppression:true}});
    const src=audioCtx.createMediaStreamSource(micStream);
    processor=audioCtx.createScriptProcessor(512,1,1);
    gainNode=audioCtx.createGain();gainNode.gain.value=0;
    src.connect(processor);processor.connect(gainNode);gainNode.connect(audioCtx.destination);
    processor.onaudioprocess=ev=>{
      if(!sessionActive)return;
      const f32=ev.inputBuffer.getChannelData(0);
      const rms=Math.sqrt(f32.reduce((s,x)=>s+x*x,0)/f32.length);
      document.getElementById('vf').style.width=(Math.min(rms*800,100))+'%';
      const i16=new Int16Array(f32.length);
      for(let i=0;i<f32.length;i++)i16[i]=Math.max(-32768,Math.min(32767,f32[i]*32768));
      const c=new Int16Array(pcmBuf.length+i16.length);c.set(pcmBuf);c.set(i16,pcmBuf.length);pcmBuf=c;
      while(pcmBuf.length>=CHUNK){sendAudio(pcmBuf.slice(0,CHUNK));pcmBuf=pcmBuf.slice(CHUNK);}
    };
    sessionActive=true;
  }catch(e){setStatus('❌ 麦克风错误: '+e.message);}
}

function stopListening(){
  sessionActive=false;
  document.getElementById('vf').style.width='0%';
  micStream?.getTracks().forEach(t=>t.stop());micStream=null;
  processor?.disconnect();processor=null;
}

let firstStart=true;
async function toggleSession(){
  const btn=document.getElementById('startBtn');
  if(sessionActive){
    stopListening();
    btn.textContent='🎙️ 继续对话';btn.classList.remove('active');
    setStatus('⏸️ 已暂停，点击继续');
  } else {
    btn.textContent='⏸ 暂停';btn.classList.add('active');
    setStatus('🎤 正在聆听您说话...','listening');
    await startListening();
    // 第一次点击时，让 AI 主动问第一个问题
    if(firstStart && OPENING){
      firstStart=false;
      setTimeout(()=>sendEvent(300,{content:OPENING}), 300);
    }
  }
}

function finishAll(){
  stopListening();stopAllAudio();
  try{sendEvent(102,{});}catch(e){}
  setTimeout(()=>ws?.close(),500);
  setStatus('✅ 对话已结束，可点击「生成传记」或继续聊下一话题');
  document.getElementById('startBtn').disabled=true;
}

connect();
</script></body></html>"""
    return (html
            .replace("__PROXY__", f"ws://localhost:{port}?sid={session_id}")
            .replace("__SYSROLE__", json.dumps(system_role))
            .replace("__OPENING__", json.dumps(opening)))


# ===================================================================
# PAGE: Intake form
# ===================================================================
def page_intake():
    st.markdown("""
    <div style="text-align:center; padding: 28px 0 20px; border-bottom: 2px solid #8b6f3a; margin-bottom: 28px;">
        <div style="font-size:42px; font-family:'Noto Serif SC',serif; font-weight:900; color:#2c2416; letter-spacing:10px;">忆 述</div>
        <div style="width:60px; height:2px; background:linear-gradient(90deg,#8b6f3a,#c4a060,#8b6f3a); margin:12px auto;"></div>
        <div style="font-size:15px; color:#9a7a5a; letter-spacing:4px; font-family:'Noto Serif SC',serif;">人生故事 · 口述成书</div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("🔙 返回首页"):
        st.session_state.page = "welcome"
        st.rerun()

    # Show saved sessions if any
    saved_users = list_saved_users()
    if saved_users:
        st.markdown("### 继续上次的对话")
        for name, saved_at, stage_idx, fp in saved_users:
            completed = min(stage_idx, len(STAGES) - 1)
            stage_name = STAGES[completed][1]
            col1, col2, col3 = st.columns([3, 1, 1])
            with col1:
                st.markdown(f"**{name}** — 进度：{stage_name}（{saved_at}）")
            with col2:
                if st.button("继续", key=f"resume_{fp}"):
                    load_user_progress(name)
                    st.rerun()
            with col3:
                if st.button("删除", key=f"delete_{fp}"):
                    delete_user_data(fp)
                    st.rerun()
        st.markdown("---")

    st.markdown("### 在开始之前，让我先认识一下您")
    st.markdown("---")

    with st.form("intake_form"):
        col1, col2 = st.columns(2)
        with col1:
            name = st.text_input("您的姓名或称呼 *", placeholder="例如：王秀兰")
            gender = st.radio("性别 *", ["女", "男"], horizontal=True)
            birth_date = st.text_input("出生年月", placeholder="例如：1948年3月")
        with col2:
            birthplace = st.text_input("出生地 / 籍贯", placeholder="例如：上海")
            occupation = st.text_input("主要职业", placeholder="例如：纺织厂工人")

        st.markdown("---")

        style_labels = [v["label"] for v in CONVERSATION_STYLES.values()]
        style_keys = list(CONVERSATION_STYLES.keys())
        style_desc = [v["description"] for v in CONVERSATION_STYLES.values()]

        style_choice = st.radio(
            "您希望 AI 以什么方式和您聊天？ *",
            style_labels,
            captions=style_desc,
            horizontal=True,
        )

        language = st.radio(
            "您习惯说哪种话？ *",
            list(LANGUAGE_OPTIONS.keys()),
            horizontal=True,
        )

        submitted = st.form_submit_button("好的，开始聊天吧！", use_container_width=True)

        if submitted:
            if not name.strip():
                st.error("请填写您的姓名或称呼")
                return
            st.session_state.user_info = {
                "name": name.strip(),
                "gender": gender,
                "birth_date": birth_date.strip(),
                "birthplace": birthplace.strip(),
                "occupation": occupation.strip(),
            }
            st.session_state.style_key = style_keys[style_labels.index(style_choice)]
            st.session_state.language = language
            st.session_state.page = "voice_chat"

            # Generate opening message
            address = get_address()
            stage_name = STAGES[0][1]
            opening = (
                f"{address}，您好！很高兴能和您聊天。"
                f"今天我们慢慢聊，不着急。"
                f"先从小时候的事说起吧——您还记得小时候住的地方是什么样的吗？"
            )
            st.session_state.messages.append({"role": "assistant", "content": opening})
            save_user_progress()
            st.rerun()


# ===================================================================
# PAGE: Chat
# ===================================================================
def page_chat():
    # --- Sidebar ---
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center; padding:16px 0 12px;">
            <div style="font-size:22px; font-weight:900; color:#f0d9a8; letter-spacing:6px; font-family:'Noto Serif SC',serif;">忆 述</div>
            <div style="width:40px; height:1px; background:#8b6f3a; margin:8px auto;"></div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("🏠 返回首页", use_container_width=True):
            st.session_state.page = "welcome"
            st.rerun()

        # Style display
        style = CONVERSATION_STYLES[st.session_state.style_key]
        st.markdown(f"**对话模式：** {style['label']}")

        # Style switcher
        style_labels = [v["label"] for v in CONVERSATION_STYLES.values()]
        style_keys = list(CONVERSATION_STYLES.keys())
        current_idx = style_keys.index(st.session_state.style_key)
        new_style = st.selectbox(
            "切换模式",
            style_labels,
            index=current_idx,
            label_visibility="collapsed",
        )
        new_key = style_keys[style_labels.index(new_style)]
        if new_key != st.session_state.style_key:
            st.session_state.style_key = new_key
            st.rerun()

        st.markdown("---")

        # Progress
        st.markdown("**访谈进度**")
        for i, (key, name, icon) in enumerate(STAGES):
            if i < st.session_state.stage_idx:
                st.markdown(f"✅ {name}")
            elif i == st.session_state.stage_idx:
                st.markdown(f"🔵 {name}（进行中）")
            else:
                st.markdown(f"⚪ {name}")

        # Skip current stage button
        if st.session_state.stage_idx < len(STAGES) - 1:
            current_stage_name = STAGES[st.session_state.stage_idx][1]
            if st.button(f"⏭️ 跳过「{current_stage_name}」", use_container_width=True,
                         help="如果这个阶段不适用于您（如没有上学经历），可以跳过"):
                st.session_state.stage_idx += 1
                st.session_state.stage_rounds = 0
                next_name = STAGES[st.session_state.stage_idx][1]
                skip_msg = f"好的，我们跳过这个部分。接下来聊聊关于「{next_name}」的故事吧。"
                st.session_state.messages.append({"role": "assistant", "content": skip_msg})
                save_user_progress()
                st.rerun()

        st.markdown("---")

        # Generate button — available as long as there is some content
        has_content = any(st.session_state.stage_contents.get(s[0]) for s in STAGES)
        if has_content:
            all_done = st.session_state.stage_idx >= len(STAGES) - 1 and st.session_state.stage_rounds >= MIN_ROUNDS_PER_STAGE
            btn_label = "📝 生成我的人生故事" if all_done else "📝 先用已有内容生成故事"
            if st.button(btn_label, use_container_width=True):
                st.session_state.page = "memoir"
                st.rerun()

        st.markdown("---")
        if st.button("🎙️ 切换语音对话", use_container_width=True,
                     help="使用豆包实时语音，支持方言"):
            st.session_state.page = "voice_chat"
            st.rerun()

        if st.button("🔄 重新开始", use_container_width=True):
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.rerun()

    # --- Chat area ---
    col_title, col_voice = st.columns([4, 1])
    with col_title:
        st.markdown("## 📖 忆述 — 和我聊聊您的故事")
    with col_voice:
        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
        if st.button("🎙️ 语音模式", use_container_width=True):
            st.session_state.page = "voice_chat"
            st.rerun()

    # Inline progress bar (visible without opening sidebar)
    total = len(STAGES)
    done = st.session_state.stage_idx
    stage_name = STAGES[min(done, total-1)][1]
    st.markdown(
        f"""<div style="display:flex; align-items:center; gap:12px; margin-bottom:8px;">
        <div style="flex:1; background:#e8dcc8; border-radius:0; height:6px;">
            <div style="width:{int(done/total*100)}%; background:linear-gradient(90deg,#8b6f3a,#c4a060); height:6px;"></div>
        </div>
        <div style="font-size:13px; color:#9a7a5a; white-space:nowrap; font-family:'Noto Serif SC',serif;">
            当前：{stage_name} &nbsp;({done}/{total})
        </div></div>""",
        unsafe_allow_html=True
    )

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Audio input — stores result in session_state to survive rerun
    # 语音输入 — 使用浏览器内置 Web Speech API，无需 API key
    st.components.v1.html("""
    <div style="font-family:'Noto Serif SC',serif; padding:4px 0;">
        <button id="micBtn" onclick="toggleSpeech()" style="
            background:#c4a060; color:#2c2416; border:1px solid #8b6f3a;
            border-radius:4px; padding:10px 20px; font-size:16px;
            cursor:pointer; letter-spacing:2px; font-family:serif;">
            🎤 按住说话
        </button>
        <span id="statusText" style="margin-left:12px; color:#9a7a5a; font-size:14px;"></span>
        <div id="resultBox" style="margin-top:8px; color:#3a2a18; font-size:16px; min-height:24px;"></div>
    </div>
    <script>
    let recognition = null;
    let isListening = false;

    function toggleSpeech() {
        if (!('webkitSpeechRecognition' in window) && !('SpeechRecognition' in window)) {
            document.getElementById('statusText').innerText = '此浏览器不支持语音识别，请用 Chrome';
            return;
        }
        if (isListening) {
            recognition.stop();
            return;
        }
        const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
        recognition = new SR();
        recognition.lang = 'zh-CN';
        recognition.continuous = false;
        recognition.interimResults = true;

        recognition.onstart = () => {
            isListening = true;
            document.getElementById('micBtn').innerText = '⏹ 停止录音';
            document.getElementById('micBtn').style.background = '#8b6f3a';
            document.getElementById('statusText').innerText = '正在聆听...';
        };
        recognition.onresult = (e) => {
            let transcript = '';
            for (let i = e.resultIndex; i < e.results.length; i++) {
                transcript += e.results[i][0].transcript;
            }
            document.getElementById('resultBox').innerText = '识别中：' + transcript;
            if (e.results[e.results.length-1].isFinal) {
                // Send to Streamlit via URL param trick
                const input = window.parent.document.querySelector('textarea[data-testid="stChatInputTextArea"]');
                if (input) {
                    const nativeInputValueSetter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, 'value').set;
                    nativeInputValueSetter.call(input, transcript);
                    input.dispatchEvent(new Event('input', { bubbles: true }));
                    document.getElementById('resultBox').innerText = '✓ 已填入：' + transcript;
                }
            }
        };
        recognition.onerror = (e) => {
            document.getElementById('statusText').innerText = '识别出错：' + e.error;
        };
        recognition.onend = () => {
            isListening = false;
            document.getElementById('micBtn').innerText = '🎤 按住说话';
            document.getElementById('micBtn').style.background = '#c4a060';
            document.getElementById('statusText').innerText = '识别完成，请按回车发送';
        };
        recognition.start();
    }
    </script>
    """, height=120)

    # Text input
    user_input = st.chat_input("请在这里输入，或使用上方语音输入...")

    # Use pending audio transcription if no text input
    if not user_input and st.session_state.get("pending_audio_text"):
        user_input = st.session_state.pop("pending_audio_text")
        st.session_state.pop("last_audio_key", None)

    if user_input:
        # Save user message
        st.session_state.messages.append({"role": "user", "content": user_input})

        # Store by stage
        stage_key = STAGES[st.session_state.stage_idx][0]
        st.session_state.stage_contents[stage_key].append(user_input)
        st.session_state.stage_rounds += 1

        with st.chat_message("user"):
            st.markdown(user_input)

        # Get AI reply with streaming
        with st.chat_message("assistant"):
            raw_reply = st.write_stream(chat_with_llm_stream(user_input))
            if raw_reply is None:
                raw_reply = ""
            reply = handle_stage_transition(raw_reply)

            # If stage transition added extra text, show it
            if reply != raw_reply:
                transition_text = reply[len(raw_reply):]
                if transition_text.strip():
                    st.markdown(transition_text)

            # TTS playback
            audio_bytes = synthesize_speech(reply)
            if audio_bytes:
                st.audio(audio_bytes, format="audio/wav", autoplay=True)

        st.session_state.messages.append({"role": "assistant", "content": reply})

        # Auto-save after each turn
        save_user_progress()

        # Check if we moved to memoir page
        if st.session_state.page == "memoir":
            st.rerun()


# ---------------------------------------------------------------------------
# Audio transcription (STT)
# ---------------------------------------------------------------------------
def transcribe_audio(audio_data):
    """Transcribe audio via DashScope Paraformer SDK (international endpoint)."""
    import dashscope
    from dashscope.audio.asr import Recognition

    api_key = st.secrets.get("DASHSCOPE_API_KEY", "")
    if not api_key:
        raise RuntimeError("未配置 DASHSCOPE_API_KEY")

    dashscope.api_key = api_key
    # 使用默认节点（国际 key 在默认节点也可用）

    # 保存为临时文件
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        audio_data.seek(0)
        f.write(audio_data.read())
        tmp_path = f.name

    try:
        recognition = Recognition(
            model="paraformer-realtime-v2",
            format="wav",
            sample_rate=16000,
            language_hints=["zh"],
            callback=None,
        )
        result = recognition.call(tmp_path)
    finally:
        os.unlink(tmp_path)

    if result and result.status_code == 200:
        sentences = (result.output or {}).get("sentence", [])
        text = "".join(s.get("text", "") for s in sentences)
        if text:
            return text
        raise RuntimeError("识别结果为空")
    else:
        raise RuntimeError(f"ASR 返回错误 {result.status_code if result else 'None'}: {result.message if result else ''}")


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------
def _md_to_html(md_text: str) -> str:
    """将 Markdown 转成 HTML，支持标准 Markdown 标题和 LLM 常见变体格式。"""
    import html as html_mod

    def process_inline(s: str) -> str:
        """处理行内格式：加粗、斜体"""
        s = html_mod.escape(s)
        s = re.sub(r'\*\*(.*?)\*\*', lambda m: f"<b>{m.group(1)}</b>", s)
        s = re.sub(r'\*(.*?)\*', lambda m: f"<i>{m.group(1)}</i>", s)
        return s

    lines = md_text.split("\n")
    result = []
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        i += 1

        if not s:
            result.append("<br>")
            continue

        # 标准 Markdown 标题
        if s.startswith("### "):
            result.append(f"<h3>{process_inline(s[4:])}</h3>")
        elif s.startswith("## "):
            result.append(f"<h2>{process_inline(s[3:])}</h2>")
        elif s.startswith("# "):
            result.append(f"<h1>{process_inline(s[2:])}</h1>")
        # 引用块
        elif s.startswith("> "):
            result.append(f"<blockquote>{process_inline(s[2:])}</blockquote>")
        # LLM 有时输出 「标题」 作为独立行（书名号包裹，较短）
        elif re.match(r'^[「『](.+)[」』]$', s) and len(s) < 40:
            inner = s[1:-1]
            result.append(f"<h1>{html_mod.escape(inner)}</h1>")
        # **题记**: 格式
        elif re.match(r'^\*\*题记\*\*[：:](.*)', s):
            m = re.match(r'^\*\*题记\*\*[：:](.*)', s)
            result.append(f"<blockquote><b>题记：</b>{process_inline(m.group(1).strip())}</blockquote>")
        else:
            result.append(f"<p>{process_inline(s)}</p>")

    return "\n".join(result)


def _parse_md_lines(md_text: str):
    """Parse markdown into a list of (level, text) tuples.
    level: 0=body, 1=h1, 2=h2, 3=h3, etc."""
    lines = []
    for raw in md_text.split("\n"):
        stripped = raw.strip()
        if not stripped:
            lines.append((0, ""))
            continue
        if stripped.startswith("###"):
            lines.append((3, stripped.lstrip("#").strip()))
        elif stripped.startswith("##"):
            lines.append((2, stripped.lstrip("#").strip()))
        elif stripped.startswith("#"):
            lines.append((1, stripped.lstrip("#").strip()))
        else:
            lines.append((0, stripped))
    return lines


def export_to_word(md_text: str, user_name: str) -> bytes:
    """Convert markdown memoir to a Word .docx file."""
    import io
    from docx import Document
    from docx.shared import Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    doc = Document()

    # Set default font for Chinese
    style = doc.styles["Normal"]
    style.font.name = "宋体"
    style.font.size = Pt(12)

    for level, text in _parse_md_lines(md_text):
        if not text and level == 0:
            doc.add_paragraph("")
            continue
        if level == 1:
            p = doc.add_heading(text, level=1)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif level == 2:
            doc.add_heading(text, level=2)
        elif level == 3:
            doc.add_heading(text, level=3)
        else:
            # Handle bold **text**
            p = doc.add_paragraph()
            parts = re.split(r'(\*\*.*?\*\*)', text)
            for part in parts:
                if part.startswith("**") and part.endswith("**"):
                    run = p.add_run(part[2:-2])
                    run.bold = True
                else:
                    p.add_run(part)

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def export_to_pdf(md_text: str, user_name: str) -> bytes:
    """Convert markdown memoir to a PDF file with Chinese support using reportlab."""
    import io
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.enums import TA_CENTER, TA_LEFT
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
                            leftMargin=60, rightMargin=60,
                            topMargin=50, bottomMargin=50)

    # Register Chinese font — try bundled TTF first, fallback to CID font
    font_name = "STSong-Light"  # fallback CID font (built into reportlab)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ttf_path = os.path.join(base_dir, "NotoSansSC-Regular.ttf")
    try:
        if os.path.exists(ttf_path):
            pdfmetrics.registerFont(TTFont("NotoSC", ttf_path))
            font_name = "NotoSC"
        else:
            pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    except Exception:
        try:
            pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
        except Exception:
            font_name = "Helvetica"

    # Define styles
    style_title = ParagraphStyle("Title", fontName=font_name, fontSize=22,
                                  leading=30, alignment=TA_CENTER, spaceAfter=16)
    style_h2 = ParagraphStyle("H2", fontName=font_name, fontSize=16,
                               leading=24, alignment=TA_LEFT, spaceAfter=10,
                               spaceBefore=16)
    style_h3 = ParagraphStyle("H3", fontName=font_name, fontSize=14,
                               leading=20, alignment=TA_LEFT, spaceAfter=8,
                               spaceBefore=12)
    style_body = ParagraphStyle("Body", fontName=font_name, fontSize=12,
                                 leading=20, alignment=TA_LEFT, spaceAfter=6)

    story = []
    for level, text in _parse_md_lines(md_text):
        if not text and level == 0:
            story.append(Spacer(1, 6))
            continue
        # Clean markdown formatting for PDF
        clean = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', text)
        if level == 1:
            story.append(Paragraph(clean, style_title))
        elif level == 2:
            story.append(Paragraph(clean, style_h2))
        elif level == 3:
            story.append(Paragraph(clean, style_h3))
        else:
            story.append(Paragraph(clean, style_body))

    doc.build(story)
    return buf.getvalue()


# ===================================================================
# PAGE: Memoir display
# ===================================================================
def page_memoir():
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center; padding:16px 0 12px;">
            <div style="font-size:22px; font-weight:900; color:#f0d9a8; letter-spacing:6px; font-family:'Noto Serif SC',serif;">忆 述</div>
            <div style="width:40px; height:1px; background:#8b6f3a; margin:8px auto;"></div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("🔙 返回继续对话", use_container_width=True):
            st.session_state.memoir_text = ""
            st.session_state.page = "voice_chat"
            st.rerun()
        if st.button("🔄 重新开始", use_container_width=True):
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.rerun()

    col_back, col_restart, _ = st.columns([1, 1, 3])
    with col_back:
        if st.button("← 返回对话", use_container_width=True):
            st.session_state.memoir_text = ""
            st.session_state.page = "voice_chat"
            st.rerun()
    with col_restart:
        if st.button("🏠 返回首页", use_container_width=True):
            st.session_state.page = "welcome"
            st.rerun()

    st.markdown("## 📖 您的人生故事")

    if not st.session_state.memoir_text:
        with st.spinner("正在为您撰写人生故事，请稍候..."):
            st.session_state.memoir_text = generate_memoir()
            save_user_progress()

    # 字体选择
    font_choice = st.radio(
        "字体风格",
        ["宋体（正文）", "楷体（书法）"],
        horizontal=True,
        label_visibility="collapsed",
        key="memoir_font",
    )
    font_map = {
        "宋体（正文）": "'Noto Serif SC', serif",
        "楷体（书法）": "'Ma Shan Zheng', serif",
    }
    font_css = font_map[font_choice]

    memoir_text = st.session_state.memoir_text

    # 判断是否是错误/提示信息（以括号或##开头）
    stripped = memoir_text.strip()
    is_error = stripped.startswith("（") or stripped.startswith("##内容不足")

    if is_error:
        st.info(stripped.strip("（）"))
        st.markdown("""
        > **提示**：对话内容越丰富，传记越真实准确。建议多聊几个话题再生成。
        """)
    else:
        # 内容较少时给友好提示
        word_count = len(stripped)
        if word_count < 200:
            st.info("💡 目前传记篇幅较短，对话内容越丰富，传记会越详尽——可以继续聊完其他话题再重新生成。")

        html_content = f"""<!DOCTYPE html><html><head><meta charset="UTF-8">
<link href="https://fonts.googleapis.com/css2?family=Noto+Serif+SC:wght@400;700;900&family=Ma+Shan+Zheng&display=swap" rel="stylesheet">
<style>
body {{ margin:0; padding:0; background:transparent; }}
.memoir-body {{ font-family: {font_css}; font-size:17px; line-height:2; color:#2c1f0e; padding:4px 8px; }}
.memoir-body h1 {{ font-size:26px; font-weight:900; color:#2c1f0e; border-bottom:2px solid #8b6f3a; padding-bottom:10px; margin:8px 0 20px; }}
.memoir-body h2 {{ font-size:20px; font-weight:700; color:#3a2a18; border-bottom:1px solid #d4b896; padding-bottom:4px; margin-top:28px; }}
.memoir-body h3 {{ font-size:17px; font-weight:600; margin-top:18px; }}
.memoir-body blockquote {{ border-left:3px solid #c4a060; padding-left:16px; color:#6b4f2a; font-style:italic; margin:16px 0; }}
.memoir-body p {{ text-indent:2em; margin-bottom:12px; }}
</style></head><body>
<div class="memoir-body">{_md_to_html(memoir_text)}</div>
</body></html>"""
        # 根据内容长度估算高度
        estimated_height = max(400, len(memoir_text) * 1.2)
        st.components.v1.html(html_content, height=int(estimated_height), scrolling=True)

    # Download buttons
    st.markdown("---")
    st.markdown("### 下载我的人生故事")
    user_name = st.session_state.user_info.get("name", "我的")
    col1, col2, col3 = st.columns(3)

    with col1:
        word_bytes = export_to_word(st.session_state.memoir_text, user_name)
        st.download_button(
            label="📄 Word 文档",
            data=word_bytes,
            file_name=f"{user_name}的人生故事.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            use_container_width=True,
        )
    with col2:
        pdf_bytes = export_to_pdf(st.session_state.memoir_text, user_name)
        st.download_button(
            label="📕 PDF 文档",
            data=pdf_bytes,
            file_name=f"{user_name}的人生故事.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    with col3:
        st.download_button(
            label="📝 Markdown",
            data=st.session_state.memoir_text,
            file_name=f"{user_name}的人生故事.md",
            mime="text/markdown",
            use_container_width=True,
        )


_CARD_CSS = """
<style>
.feature-card {
    background: #FFF5EB;
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 12px;
    border-left: 4px solid #D4956A;
}
.feature-card h4 { margin: 0 0 6px 0; color: #8B6914; font-size: 1.05em; }
.feature-card p { margin: 0; color: #5A4A3A; font-size: 0.95em; line-height: 1.6; }
.audience-card {
    background: #F5EDE4;
    border-radius: 12px;
    padding: 14px 18px;
    text-align: center;
}
.audience-card .icon { font-size: 2em; }
.audience-card .label { font-weight: bold; color: #6B5B4F; margin: 4px 0 2px; }
.audience-card .desc { font-size: 0.9em; color: #8B7D6B; }
</style>
"""


# ===================================================================
# PAGE: Welcome / About (Campaign Strategy + AI Integration showcase)
# ===================================================================
def page_welcome():
    st.markdown(_CARD_CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div style="text-align: center; padding: 16px 0 8px;">
            <h1 style="font-size: 2.5em; color: #D4956A; margin-bottom: 0;">📖 忆述</h1>
            <p style="font-size: 1.2em; color: #6B5B4F; margin-top: 4px;">
                每一段人生，都值得被温柔地记录
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Campaign core message — compact
    st.markdown(
        """
        <div style="background: #FFF0E0; border-radius: 14px; padding: 18px 24px; margin: 8px 0 16px;">
            <p style="font-size: 1.05em; color: #5A4A3A; line-height: 1.8; margin: 0;">
                很多老人一辈子的故事，从未被完整地记录下来。子女忙碌、老人不善书写，珍贵的记忆正在随时间消逝。<br>
                <b>「忆述」</b> 是一款专为老年人设计的 AI 人生故事助手 ——
                通过温暖的对话引导老人回忆，最终自动生成一本属于他们的 <b>个人传记</b>。
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # AI features — card layout
    st.markdown("#### AI 技术如何让这一切成为可能？")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            <div class="feature-card">
                <h4>🤖 智能对话引导</h4>
                <p>AI 根据童年、求学、工作、家庭、感悟五个阶段逐步引导，像一位耐心的晚辈在听故事。不适用的阶段可以跳过。</p>
            </div>
            <div class="feature-card">
                <h4>🔍 检索增强生成（RAG）</h4>
                <p>参考专业口述史采访技巧和优秀回忆录范本，让提问更专业，传记文风更真实。</p>
            </div>
            <div class="feature-card">
                <h4>🎭 情感安全守护</h4>
                <p>实时检测敏感话题（离世、疾病等），自动切换安抚模式，保护老人情绪。</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="feature-card">
                <h4>🎤 语音交互</h4>
                <p>支持语音输入（ASR），老人不用打字；AI 回复可朗读（TTS），像真人在对话。</p>
            </div>
            <div class="feature-card">
                <h4>📝 自动传记生成</h4>
                <p>AI 自动提取标签、匹配文风范本，生成结构完整的第一人称个人传记，支持导出 Word / PDF。</p>
            </div>
            <div class="feature-card">
                <h4>💾 随时保存进度</h4>
                <p>聊累了随时暂停，下次继续。所有对话自动保存，不会丢失。</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Target audience — card row
    st.markdown("#### 适合谁使用？")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            '<div class="audience-card"><div class="icon">🧓</div>'
            '<div class="label">60 岁以上老年人</div>'
            '<div class="desc">想记录自己一生的故事</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="audience-card"><div class="icon">👨\u200d👩\u200d👧</div>'
            '<div class="label">子女 / 家属</div>'
            '<div class="desc">帮助父母留下珍贵回忆</div></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="audience-card"><div class="icon">🏥</div>'
            '<div class="label">养老机构 / 社区</div>'
            '<div class="desc">为老人提供有温度的服务</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("")  # spacing

    st.markdown("""
    <style>
    .start-btn > div > button {
        background: #1a120a !important;
        color: #e8c97a !important;
        border: 1px solid #8b6f3a !important;
        font-size: 20px !important;
        letter-spacing: 5px !important;
        font-weight: 700 !important;
        padding: 1em !important;
        border-radius: 4px !important;
        box-shadow: inset 0 0 0 1px rgba(232,201,122,0.2), 0 4px 16px rgba(0,0,0,0.3) !important;
        transition: all 0.25s ease !important;
    }
    .start-btn > div > button:hover {
        background: #2c1f0e !important;
        color: #f5dfa0 !important;
        border-color: #c4a060 !important;
        box-shadow: inset 0 0 0 1px rgba(232,201,122,0.4), 0 6px 20px rgba(0,0,0,0.4) !important;
    }
    </style>
    """, unsafe_allow_html=True)

    _, mid, _ = st.columns([0.5, 3, 0.5])
    with mid:
        with st.container():
            st.markdown('<div class="start-btn">', unsafe_allow_html=True)
            if st.button("✦ 开始记录我的故事 ✦", use_container_width=True):
                st.session_state.page = "intake"
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

    # Admin: 通过 URL 参数 ?admin=1 访问，不在首页显示
    params = st.query_params
    if params.get("admin") == "1":
        admin_pw = st.text_input("管理员密码", type="password", key="admin_pw",
                                  label_visibility="collapsed", placeholder="请输入管理员密码")
        if admin_pw == st.secrets.get("ADMIN_PASSWORD", "admin123"):
            if st.button("进入数据面板"):
                st.session_state.page = "dashboard"
                st.rerun()
        elif admin_pw:
            st.error("密码错误")


# ===================================================================
# PAGE: Evaluation Dashboard (Campaign Evaluation metrics)
# ===================================================================
def page_dashboard():
    st.markdown("## 📊 忆述 — 使用数据与评估")

    saved_users = list_saved_users()

    if not saved_users:
        st.info("暂无用户数据。开始第一次对话后，这里将显示使用统计。")
        if st.button("🔙 返回首页", use_container_width=True):
            st.session_state.page = "welcome"
            st.rerun()
        return

    # --- Key metrics ---
    st.markdown("### 核心指标")
    total_users = len(saved_users)
    completed_users = sum(1 for _, _, idx, _ in saved_users if idx >= len(STAGES) - 1)
    completion_rate = completed_users / total_users * 100 if total_users else 0

    # Load all user data for detailed stats
    total_messages = 0
    total_user_words = 0
    stage_distribution = Counter()
    style_distribution = Counter()

    for name, _, _, fp in saved_users:
        try:
            with open(fp, "r", encoding="utf-8") as f:
                data = json.load(f)
            msgs = data.get("messages", [])
            total_messages += len(msgs)
            # Count user words
            for msg in msgs:
                if msg.get("role") == "user":
                    total_user_words += len(msg.get("content", ""))
            # Stage distribution
            stage_idx = data.get("stage_idx", 0)
            if stage_idx < len(STAGES):
                stage_distribution[STAGES[stage_idx][1]] += 1
            # Style distribution
            sk = data.get("style_key", "warm_junior")
            if sk in CONVERSATION_STYLES:
                style_distribution[CONVERSATION_STYLES[sk]["label"]] += 1
        except Exception:
            continue

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("总用户数", total_users)
    with col2:
        st.metric("完成全部阶段", completed_users)
    with col3:
        st.metric("完成率", f"{completion_rate:.0f}%")
    with col4:
        avg_words = total_user_words // total_users if total_users else 0
        st.metric("人均口述字数", f"{avg_words}")

    st.markdown("---")

    # --- Charts (using altair for horizontal bars, no rotated text) ---
    st.markdown("### 详细分析")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**用户当前进度分布**")
        if stage_distribution:
            import altair as alt
            import pandas as pd
            df_stage = pd.DataFrame(
                list(stage_distribution.items()),
                columns=["阶段", "人数"]
            )
            chart = alt.Chart(df_stage).mark_bar(color="#D4956A").encode(
                y=alt.Y("阶段:N", sort="-x", title=""),
                x=alt.X("人数:Q", title="人数"),
            ).properties(height=200)
            st.altair_chart(chart, use_container_width=True)
        else:
            st.info("暂无数据")

    with col2:
        st.markdown("**对话风格偏好**")
        if style_distribution:
            import altair as alt
            import pandas as pd
            df_style = pd.DataFrame(
                list(style_distribution.items()),
                columns=["风格", "人数"]
            )
            chart = alt.Chart(df_style).mark_bar(color="#8B6914").encode(
                y=alt.Y("风格:N", sort="-x", title=""),
                x=alt.X("人数:Q", title="人数"),
            ).properties(height=200)
            st.altair_chart(chart, use_container_width=True)
        else:
            st.info("暂无数据")

    st.markdown("---")

    # --- User list ---
    st.markdown("### 用户列表")
    for name, saved_at, stage_idx, fp in saved_users:
        completed = min(stage_idx, len(STAGES) - 1)
        stage_name = STAGES[completed][1]
        progress = (completed + 1) / len(STAGES)
        col1, col2 = st.columns([3, 1])
        with col1:
            st.markdown(f"**{name}** — {stage_name}（{saved_at}）")
            st.progress(progress)
        with col2:
            if st.button("继续", key=f"dash_resume_{fp}"):
                load_user_progress(name)
                st.rerun()

    st.markdown("---")

    # --- AI effectiveness notes ---
    st.markdown("### AI 效能评估")
    st.markdown(
        f"""
        | 评估维度 | 指标 | 当前数据 |
        |---------|------|---------|
        | **覆盖率** | 有多少用户完成了全部访谈阶段 | {completed_users}/{total_users}（{completion_rate:.0f}%）|
        | **参与深度** | 平均每位用户的口述字数 | {avg_words} 字 |
        | **对话总量** | 系统总共产生的对话消息数 | {total_messages} 条 |
        | **情感安全** | 敏感话题检测 + 自动安抚模式 | 已启用 |
        | **多风格适配** | 用户可选择对话风格 | {len(style_distribution)} 种在用 |
        """
    )

    if st.button("🔙 返回首页", use_container_width=True):
        st.session_state.page = "welcome"
        st.rerun()


# ===================================================================
# PAGE: Voice chat (豆包 RealtimeAPI)
# ===================================================================
def page_voice_chat():
    st.markdown("""
    <div style="text-align:center;padding:20px 0 14px;border-bottom:2px solid #8b6f3a;margin-bottom:20px;">
        <div style="font-size:34px;font-family:'Noto Serif SC',serif;font-weight:900;color:#2c2416;letter-spacing:8px;">忆 述</div>
        <div style="width:50px;height:2px;background:linear-gradient(90deg,#8b6f3a,#c4a060,#8b6f3a);margin:10px auto;"></div>
        <div style="font-size:13px;color:#9a7a5a;letter-spacing:3px;font-family:'Noto Serif SC',serif;">语音对话模式</div>
    </div>
    """, unsafe_allow_html=True)

    col_home, col_text, col_redo, col_restart = st.columns([1, 1, 1, 1])
    with col_home:
        if st.button("🏠 首页", use_container_width=True):
            st.session_state.page = "welcome"
            st.rerun()
    with col_text:
        if st.button("📝 文字模式", use_container_width=True):
            st.session_state.page = "chat"
            st.rerun()
    with col_redo:
        if st.button("🔄 补充重说", use_container_width=True,
                     help="清空本次录音，重说的内容会追加到已有记录"):
            _vconv_clear()
            st.rerun()
    with col_restart:
        if st.button("🗑️ 全部重说", use_container_width=True,
                     help="清空本次录音，同时清掉本话题已保存的内容，完全重来"):
            _vconv_clear()
            stage_key = all_stages[min(st.session_state.get("stage_idx", 0), len(all_stages)-1)][0]
            st.session_state.stage_contents[stage_key] = []
            st.rerun()

    app_id = st.secrets.get("VOLC_APP_ID", "")
    access_key = st.secrets.get("VOLC_ACCESS_KEY", "")

    if not app_id or not access_key:
        st.error("请在 .streamlit/secrets.toml 中配置 VOLC_APP_ID 和 VOLC_ACCESS_KEY")
        return

    if not _start_voice_proxy(app_id, access_key):
        st.error("语音服务启动失败，请运行：pip install websockets")
        return

    info = st.session_state.get("user_info", {})
    name = info.get("name", "您")
    gender = info.get("gender", "")
    stage_idx = st.session_state.get("stage_idx", 0)
    all_stages = get_all_stages()
    stage_idx = min(stage_idx, len(all_stages) - 1)
    stage_name = all_stages[stage_idx][1]
    address = f"{name}奶奶" if gender == "女" else f"{name}爷爷"

    # 构建老人背景信息
    bg_parts = []
    if info.get("birth_date"):
        bg_parts.append(f"出生于{info['birth_date']}")
    if info.get("birthplace"):
        bg_parts.append(f"籍贯{info['birthplace']}")
    if info.get("occupation"):
        bg_parts.append(f"职业是{info['occupation']}")
    bg_str = "，".join(bg_parts) if bg_parts else ""

    # 每个阶段对应的引导问题
    stage_questions = {
        "童年与家庭": f"小时候住在哪里、家里有几个兄弟姐妹、父母是做什么的、童年最深的记忆是什么",
        "求学岁月": f"在哪里上学、读到几年级、印象最深的老师或同学、那时候上学有什么特别的故事",
        "工作与事业": f"第一份工作是什么、在哪里工作过、工作中遇到的困难和成就、印象最深的同事或经历",
        "婚姻与家庭": f"怎么认识另一半的、结婚时的情形、子女的情况、家庭生活中最温暖的时刻",
        "人生感悟": f"这一生中最骄傲的事、最大的遗憾、对年轻人的寄语、人生中最重要的事是什么",
    }
    stage_guide = stage_questions.get(stage_name, f"请围绕「{stage_name}」这个话题，询问老人相关的具体经历、故事和感受")

    # 语言提示
    lang = st.session_state.get("language", "普通话")
    lang_map = {
        "普通话": "普通话",
        "粤语（广东话）": "粤语",
        "上海话": "上海话",
        "四川话": "四川话",
        "闽南语": "闽南语",
    }
    lang_name = lang_map.get(lang, lang)
    if lang != "普通话":
        lang_hint = (
            f"这位老人习惯说{lang_name}，请你直接用{lang_name}与老人交流，"
            f"让对话更亲切自然。如果某些词汇没有对应的{lang_name}表达，可以夹杂普通话。"
        )
    else:
        lang_hint = "用普通话与老人交流。"

    system_role = (
        f"你是一位温暖耐心的人生故事访谈者，正在帮助一位老人记录人生故事。\n"
        f"你要采访的人叫「{address}」。{bg_str}。\n"
        f"当前访谈主题是「{stage_name}」，重点围绕以下方向提问：{stage_guide}。\n"
        f"语言：{lang_hint}\n"
        f"规则：\n"
        f"1. 每次只问一个简短的具体问题，不超过30个字\n"
        f"2. 语气温暖亲切，像家人聊天一样自然\n"
        f"3. 认真回应老人说的内容，再引导下一个问题\n"
        f"4. 如果老人跑题或说不记得，温和地换个角度引导\n"
        f"5. 不要说\"好的\"\"明白了\"这类客套话，直接自然地回应"
    )

    # 每个阶段的开场问题
    opening_questions = {
        "童年与家庭": f"{address}，您好！很高兴今天能和您聊聊天。我想先从您小时候说起——您记得小时候住在哪里吗？那时候家里是什么样子的？",
        "求学岁月": f"{address}，我们来聊聊您读书的那段岁月吧。您是在哪里上学的呢？",
        "工作与事业": f"{address}，现在我想听您说说工作的故事。您还记得第一份工作是什么时候开始的吗？",
        "婚姻与家庭": f"{address}，接下来我们聊聊您的家庭吧。您是怎么认识您另一半的呢？",
        "人生感悟": f"{address}，最后我想请您说说，回顾这一生，您觉得最让您骄傲的是什么事情呢？",
    }
    opening = opening_questions.get(stage_name,
        f"{address}，您好！很高兴今天能和您聊聊天，我们慢慢聊，不着急。")

    # 语言提示条
    if lang != "普通话":
        st.markdown(
            f"""<div style="background:#f0e8d8;border-left:3px solid #c4a060;
            padding:8px 14px;border-radius:0 4px 4px 0;font-size:14px;
            color:#6b4f2a;font-family:'Noto Serif SC',serif;margin-bottom:8px;">
            🗣️ AI 会用<b>{lang_name}</b>和您交流，请放心说您习惯的话
            </div>""",
            unsafe_allow_html=True,
        )

    # 阶段进度条（含自定义阶段）
    bars = "".join(
        f'<div title="{all_stages[i][1]}" style="flex:1;height:6px;border-radius:3px;'
        f'background:{"#8b6f3a" if i<stage_idx else "#c4a060" if i==stage_idx else "#e8dcc8"}'
        f';cursor:default"></div>'
        for i in range(len(all_stages))
    )
    st.markdown(
        f"""<div style="margin-bottom:12px;">
        <div style="font-size:13px;color:#9a7a5a;font-family:'Noto Serif SC',serif;margin-bottom:6px;">
            访谈进度：第 {stage_idx+1} / {len(all_stages)} 话题 · 当前：<b style="color:#5a3e28">{stage_name}</b>
        </div>
        <div style="display:flex;gap:4px;">{bars}</div>
        </div>""",
        unsafe_allow_html=True,
    )

    _sid = _get_sid()
    st.components.v1.html(
        _build_voice_html(_voice_state["port"], address, system_role, opening, _sid),
        height=220,
        scrolling=False,
    )

    st.markdown("---")

    conv = _vconv_get()

    # 操作按钮行
    def _save_current_stage():
        latest_conv = _vconv_get()
        if latest_conv:
            stage_key = all_stages[stage_idx][0]
            qa_text = "\n".join(
                f"{'老人' if item['role']=='user' else 'AI访谈者'}：{item['text']}"
                for item in latest_conv if item["text"].strip()
            )
            existing = st.session_state.stage_contents.get(stage_key, [])
            st.session_state.stage_contents[stage_key] = existing + [qa_text]
            save_user_progress()

    is_first = stage_idx == 0
    is_last = stage_idx >= len(all_stages) - 1

    col1, col2, col3, col4 = st.columns([1, 1, 1, 1])
    with col1:
        if st.button("👁 预览记录", use_container_width=True,
                     help="查看本阶段已同步的对话内容"):
            st.session_state["show_conv_preview"] = not st.session_state.get("show_conv_preview", False)
            st.rerun()
    with col2:
        if not is_first:
            if st.button("← 上一话题", use_container_width=True,
                         help=f"返回「{all_stages[stage_idx-1][1]}」补充内容"):
                _save_current_stage()
                _vconv_clear()
                st.session_state.stage_idx -= 1
                st.session_state.stage_rounds = 0
                st.rerun()
    with col3:
        if not is_last:
            if st.button("下一话题 →", use_container_width=True,
                         help=f"进入「{all_stages[stage_idx+1][1]}」"):
                _save_current_stage()
                _vconv_clear()
                st.session_state.stage_idx += 1
                st.session_state.stage_rounds = 0
                st.rerun()
    with col4:
        if st.button("📝 生成传记", use_container_width=True):
            _save_current_stage()
            if not any(st.session_state.stage_contents.get(s[0]) for s in all_stages):
                st.warning("请先完成至少一个话题的语音对话。")
                st.stop()
            st.session_state.memoir_text = ""
            st.session_state.page = "memoir"
            st.rerun()

    # 自定义话题入口
    with st.expander("➕ 添加自定义话题", expanded=False):
        with st.form("add_topic_form", clear_on_submit=True):
            new_topic = st.text_input("话题名称",
                                      placeholder="例如：我的爱好、难忘的旅行、与子孙的故事",
                                      label_visibility="collapsed")
            submitted = st.form_submit_button("添加", use_container_width=True)
            if submitted:
                if new_topic.strip():
                    topic_key = f"custom_{len(st.session_state.custom_stages)}"
                    st.session_state.custom_stages.append((topic_key, new_topic.strip()))
                    st.session_state.stage_contents[topic_key] = []
                    st.success(f"已添加「{new_topic.strip()}」")
                    st.rerun()
                else:
                    st.warning("请输入话题名称")

    # 对话记录预览（点击「预览记录」才展开）
    if st.session_state.get("show_conv_preview", False):
        st.markdown("### 📝 本阶段对话记录")
        # 每次展开时重新取最新数据
        latest_conv = _vconv_get()
        if not latest_conv:
            st.info("暂无记录。请先完成语音对话。")
        else:
            st.success(f"共 {len(latest_conv)} 条对话记录")
            for item in latest_conv:
                with st.chat_message(item["role"]):
                    st.write(item["text"])

    # 已完成阶段汇总
    completed = [(STAGES[i][1], st.session_state.stage_contents.get(STAGES[i][0], []))
                 for i in range(stage_idx) if st.session_state.stage_contents.get(STAGES[i][0])]
    if completed:
        with st.expander(f"📚 已完成的阶段（{len(completed)} 个）", expanded=False):
            for sname, contents in completed:
                st.markdown(f"**{sname}**：已保存 {sum(len(c) for c in contents)} 字")


# ===================================================================
# Main router
# ===================================================================
def main():
    page = st.session_state.get("page", "welcome")
    if page == "welcome":
        page_welcome()
    elif page == "intake":
        page_intake()
    elif page == "chat":
        page_chat()
    elif page == "voice_chat":
        page_voice_chat()
    elif page == "memoir":
        page_memoir()
    elif page == "dashboard":
        page_dashboard()


if __name__ == "__main__":
    main()

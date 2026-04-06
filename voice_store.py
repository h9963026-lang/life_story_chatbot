"""
独立模块存储语音对话状态。
Python 每个进程只 import 一次，数据不随 Streamlit rerun 重置。
支持多用户并发：conversations 按 session_id 隔离。
"""
import threading

lock = threading.Lock()
conversations: dict = {}  # {session_id: [{role, text}]}
proxy_started: bool = False

"""Streamlit 聊天界面 — 客服 RAG 智能体

功能：
  - 文本/图片输入，调用 FastAPI /chat 接口
  - 侧边栏：品牌信息 + 历史会话管理
  - 底部面板：输入框 + 上传图片 + 发送按钮
  - 可展开查看检索到的知识块
"""
import ast
import base64
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import requests
from requests.exceptions import ProxyError, RequestException
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.conversation_history import (
    create_session_id, ensure_history_root, get_history_root,
    load_session_history, save_session_history,
)

st.set_page_config(page_title="客服RAG智能体", page_icon="🤖", layout="wide",
                   initial_sidebar_state="expanded")

# ══════════════════ CSS ══════════════════
st.markdown("""<style>
    .block-container { max-width: 960px; padding-top: 0; padding-bottom: 120px; }
    div[data-testid="stChatMessage"] { padding: 0.05rem 0; }
    div[data-testid="stChatMessageContent"] { border-radius: 10px; padding: 0.8rem 1rem; background: #fff; }
    .stButton button { border-radius: 8px; min-height: 2.2rem; font-size: 0.83rem; }
    section[data-testid="stSidebar"] .block-container { padding-top: 1rem; }
    .bottom-panel {
        background: var(--background-color);
        border-top: 1px solid color-mix(in srgb, var(--text-color) 12%, transparent);
        padding: 0.6rem 0 0.8rem; margin-top: 1rem;
    }
    .bottom-panel input[type="text"] { border-radius: 10px !important; padding: 0.7rem 1rem !important; font-size: 0.95rem !important; }
    @media (max-width: 760px) { .bottom-panel { left: 0; } }
</style>""", unsafe_allow_html=True)

ensure_history_root()

# ══════════════════ 配置 ══════════════════
API_BASE_URL = os.getenv("CHAT_API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
API_TOKEN = os.getenv("CHAT_API_TOKEN", "test-token")
API_TIMEOUT = float(os.getenv("CHAT_API_TIMEOUT_SECONDS", "120"))

# ══════════════════ 工具函数 ══════════════════
@st.cache_resource(show_spinner=False)
def _http() -> requests.Session:
    return requests.Session()

def call_api(question: str, sid: str, images: list[str] | None = None) -> tuple[str, str, str]:
    r = _http().post(f"{API_BASE_URL}/chat",
        headers={"Authorization": f"Bearer {API_TOKEN}", "Content-Type": "application/json"},
        json={"question": question, "images": images or [], "session_id": sid, "stream": False},
        timeout=API_TIMEOUT)
    r.raise_for_status()
    d = r.json().get("data", {})
    return str(d.get("answer", "")).strip(), str(d.get("session_id") or sid), str(d.get("prompt", ""))

def _msg_pairs(msgs): return min(sum(1 for m in msgs if m["role"]=="user"), sum(1 for m in msgs if m["role"]=="assistant"))
def _first_user(msgs):
    for m in msgs:
        if m.get("role")=="user" and m.get("content"): return re.sub(r"\s+"," ",str(m["content"])).strip()[:34]
    return "新会话"

def _read_history(fp):
    try:
        with open(fp,encoding="utf-8") as f: return json.load(f).get("messages",[])
    except: return []

@st.cache_data(ttl=10, show_spinner=False)
def _list_sessions(root, limit=30):
    if not os.path.isdir(root): return []
    entries=[]
    for e in os.scandir(root):
        if e.name.endswith(".json") and e.is_file():
            try: entries.append((e.stat().st_mtime,e.name[:-5],e.path))
            except OSError: pass
    entries.sort(key=lambda x:x[0],reverse=True)
    sess=[]
    for mtime,sid,fp in entries[:limit]:
        msgs=_read_history(fp)
        sess.append({"id":sid,"short":sid[:8],"updated":datetime.fromtimestamp(mtime).strftime("%m/%d %H:%M"),
                     "title":_first_user(msgs)[:30],"turns":_msg_pairs(msgs),"total":len(msgs)})
    return sess

def parse_context(prompt_str):
    try: ctx=ast.literal_eval(prompt_str).get("context","")
    except: return ""
    if not ctx: return "(无知识块上下文)"
    # 块框架格式（文本路径）
    parts=re.split(r"(?=─── 【Top)",ctx)
    if len(parts)>1:
        blocks=[]
        for part in parts:
            m=re.search(r"─── (.+?) ───",part)
            if m:
                body=re.sub(r"─── 块结束 ───\s*$","",part[m.end():]).strip()
                # HTML-escape <PIC:xxx> 标签防止被浏览器隐藏
                body = re.sub(r"<PIC:([^>]+)>", r"`<PIC:\1>`", body)
                blocks.append(f"**{m.group(1)}**\n\n{body}")
        return "\n\n---\n".join(blocks) if blocks else "(未检索到知识块)"
    # 纯文本格式（多模态路径）
    ctx = re.sub(r"<PIC:([^>]+)>", r"`<PIC:\1>`", ctx)
    return f"**检索上下文**\n\n{ctx}"

def _err(exc):
    if isinstance(exc,ProxyError): return "网络代理连接失败，请检查 VPN/代理设置。"
    if isinstance(exc,RequestException): return f"服务请求失败：{exc}"
    return f"错误：{exc}"

# ══════════════════ 状态 ══════════════════
if "sid" not in st.session_state: st.session_state.sid=create_session_id()
if "msgs" not in st.session_state: st.session_state.msgs=load_session_history(st.session_state.sid)
if "ctx" not in st.session_state: st.session_state.ctx={}
if "_submitted" not in st.session_state: st.session_state._submitted=""
if "_count" not in st.session_state: st.session_state._count=0  # 用于清空输入框

# ══════════════════ 侧边栏 ══════════════════
with st.sidebar:
    st.markdown("<h2 style='margin-bottom:0'>🤖 客服RAG智能体</h2>", unsafe_allow_html=True)
    st.markdown("<h3 style='margin-top:0;color:var(--primary-color)'>运动控制队</h3>", unsafe_allow_html=True)
    st.divider()
    st.caption(f"💬 {_msg_pairs(st.session_state.msgs)} 轮对话 · {len(st.session_state.msgs)} 条消息")

    if st.button("➕ 新会话", use_container_width=True):
        st.session_state.sid = create_session_id(); st.session_state.msgs = []; st.session_state.ctx = {}
        st.session_state._submitted = ""; st.session_state._count = 0; st.rerun()

    st.divider()
    st.markdown("### 📋 历史会话")
    sessions = _list_sessions(get_history_root())
    for s in sessions[:25]:
        active = s["id"] == st.session_state.sid
        prefix = "🔵" if active else "○"
        if st.button(f"{prefix} {s['title'][:20]}\n{s['updated']} · {s['turns']}轮",
                     key=s["id"], use_container_width=True,
                     type="primary" if active else "secondary"):
            st.session_state.sid = s["id"]
            st.session_state.msgs = load_session_history(s["id"])
            st.session_state.ctx = {}
            st.rerun()

# ══════════════════ 聊天消息 ══════════════════
if not st.session_state.msgs:
    st.markdown("<div style='height:30vh'></div>", unsafe_allow_html=True)
for idx, msg in enumerate(st.session_state.msgs):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and idx in st.session_state.ctx:
            with st.expander("📚 检索到的知识块", expanded=False):
                st.markdown(parse_context(st.session_state.ctx[idx]))

# ══════════════════ 底部面板 ══════════════════
st.markdown('<div style="position:fixed;bottom:0;left:18rem;right:0;z-index:100;background:var(--background-color);border-top:1px solid #e5e7eb;padding:0.5rem 1.5rem 0.8rem;max-width:960px;margin:0 auto;">', unsafe_allow_html=True)

# ══════════════════ 底部输入区 ══════════════════
with st.form(key=f"chat_form_{st.session_state._count}", clear_on_submit=True):
    c1, c2, c3 = st.columns([5, 1, 1.5])
    with c1:
        prompt = st.text_input(
            "输入问题", key=f"chat_input_{st.session_state._count}",
            placeholder="💬 输入产品问题...",
            label_visibility="collapsed",
        )
    with c2:
        submitted = st.form_submit_button("📤 发送", use_container_width=True, type="primary")
    with c3:
        uploaded = st.file_uploader("上传图片", type=["png","jpg","jpeg","webp"],
                                    accept_multiple_files=True, key=f"upimg_{st.session_state._count}",
                                    label_visibility="collapsed")

st.markdown('</div>', unsafe_allow_html=True)

# ══════════════════ 图片处理 ══════════════════
images_b64: list[str] = []
if uploaded:
    for f in uploaded[:3]:
        b64 = base64.b64encode(f.read()).decode()
        ext = f.name.rsplit(".",1)[-1].lower() if "." in f.name else "png"
        images_b64.append(f"data:image/{ext};base64,{b64}")
    if images_b64: st.caption(f"已选 {len(images_b64)} 张")

# ══════════════════ 发送逻辑 ══════════════════
if submitted and prompt:
    display = prompt
    if images_b64: display += f"\n\n*(已上传 {len(images_b64)} 张图片)*"
    st.session_state.msgs.append({"role":"user","content":display})

    with st.spinner("正在请求..."):
        try:
            answer, new_sid, prompt_raw = call_api(prompt, st.session_state.sid, images_b64)
            st.session_state.sid = new_sid or st.session_state.sid
        except Exception as exc:
            answer, prompt_raw = _err(exc), None

    st.session_state.msgs.append({"role":"assistant","content":answer})
    if prompt_raw:
        st.session_state.ctx[len(st.session_state.msgs) - 1] = prompt_raw
    st.session_state._count += 1
    save_session_history(st.session_state.sid, st.session_state.msgs)
    _list_sessions.clear()
    st.rerun()

# -*- coding: utf-8 -*-
"""
中国药典智能问答系统 — Web UI 主应用
======================================
基于 Streamlit 构建的可视化交互界面。

功能页面：
  1. 智能问答 — 流式对话、多轮上下文、引用展示
  2. 检索查询 — 独立检索引擎、来源查看
  3. 药品浏览 — 药典收录药品列表
  4. 系统统计 — 索引/模型/性能指标
  5. 关于系统 — 架构说明与使用指南

启动方式：
  streamlit run src/webui/app.py
  或
  python scripts/run/run_webui.py
"""
import sys
import os
import json
import math
import html
import time
import uuid
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

# 确保 src 目录在 Python 路径中
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from webui.styles import GLOBAL_CSS
from webui.api_client import APIClient
from webui.components import (
    ICONS,
    render_header,
    render_hero,
    render_status_card,
    render_source_card,
    render_citations,
    render_disclaimer,
    render_stat_card,
    render_latency_badge,
    render_typing_indicator,
    render_empty_state,
    render_drug_badge,
    render_consistency_warning,
    render_feature_card,
    render_user_message,
    render_assistant_meta,
    render_reference_images,
)

# ============================================================
# 页面配置
# ============================================================

# 静态资源目录（SVG 头像/图标）
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
LOGO_SVG = ASSETS_DIR / "logo.svg"
AVATAR_AI_SVG = ASSETS_DIR / "avatar-ai.svg"
AVATAR_USER_SVG = ASSETS_DIR / "avatar-user.svg"


def _svg_data_uri(path: Path) -> str:
    """读取 SVG 文件并转为 base64 data URI（用于 HTML <img>，规避静态服务问题）"""
    import base64
    return "data:image/svg+xml;base64," + base64.b64encode(path.read_bytes()).decode()


LOGO_DATA_URI = _svg_data_uri(LOGO_SVG)

st.set_page_config(
    page_title="中国药典智能问答系统",
    page_icon=str(LOGO_SVG),
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "基于 RAG 架构的《中国药典》2020年版一部智能问答系统",
    },
)

# 注入全局 CSS
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

# ============================================================
# 全局初始化
# ============================================================

API_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000")


def resolve_user_id() -> str:
    """匿名用户标识：URL 参数 ?uid= 优先，没有则生成并写回地址栏。

    ⚠️ 这不是认证，只用于把会话/记忆归到不同身份下：
    同一浏览器刷新仍是同一身份，换无痕窗口则是新的身份。
    """
    uid = st.query_params.get("uid")
    if not uid:
        uid = "u_" + uuid.uuid4().hex[:8]
        st.query_params["uid"] = uid
    return uid


@st.cache_resource
def get_api_client(user_id: str) -> APIClient:
    """获取 API 客户端（按 user_id 缓存，各自持有独立的请求会话）"""
    return APIClient(API_BASE_URL, user_id=user_id)


def init_session_state():
    """初始化 Session State"""
    if "messages" not in st.session_state:
        st.session_state.messages = []  # 聊天历史 [{"role": ..., "content": ..., "sources": ...}]
    if "session_id" not in st.session_state:
        st.session_state.session_id = None  # 后端会话 ID
    if "current_page" not in st.session_state:
        st.session_state.current_page = "智能问答"
    if "show_sources" not in st.session_state:
        st.session_state.show_sources = {}  # {msg_index: bool} 控制每条消息的来源展开
    if "started" not in st.session_state:
        st.session_state.started = False  # 是否已进入对话（用于控制欢迎区）
    if "conversations" not in st.session_state:
        st.session_state.conversations = []
    if "active_key" not in st.session_state:
        st.session_state.active_key = None
    if not st.session_state.conversations:
        _new_conversation()


def _hydrate_conversation(conv: dict):
    """从后端拉取会话完整消息（历史会话首次打开时调用）。

    后端在内存没有该会话时会自动从库恢复；拉不到就标记已加载，
    避免每次刷新都重试。
    """
    try:
        detail = api.get_session(conv["session_id"])
        conv["messages"] = [
            {"role": m.get("role"), "content": m.get("content", "")}
            for m in (detail.get("history") or [])
            if m.get("role") in ("user", "assistant")
        ]
    except Exception:
        pass
    conv["loaded"] = True


def _load_history_conversations():
    """启动时按当前身份从后端拉历史会话列表（每个浏览器会话只拉一次）"""
    if st.session_state.get("history_loaded"):
        return
    st.session_state.history_loaded = True
    try:
        data = api.list_sessions()
    except Exception:
        return
    items = [s for s in (data.get("sessions") or []) if s.get("turns")]
    if not items:
        return
    convs = []
    for s in items:
        convs.append({
            "key": f"c_{uuid.uuid4().hex[:6]}",
            "session_id": s["session_id"],
            "title": (s.get("title") or "").strip() or "历史会话",
            "messages": [],
            "loaded": False,
        })
    st.session_state.conversations = convs
    # 默认打开最近的一个会话，直接看到上次聊到的内容
    _switch_conversation(convs[0]["key"])


def _new_conversation():
    """新建本地会话并切换过去；后端会话在首次提问时懒创建"""
    conv = {
        "key": f"c_{uuid.uuid4().hex[:6]}",
        "session_id": None,
        "title": "新会话",
        "messages": [],
    }
    st.session_state.conversations.insert(0, conv)
    st.session_state.active_key = conv["key"]
    st.session_state.messages = conv["messages"]
    st.session_state.session_id = None
    st.session_state.show_sources = {}
    st.session_state.started = False


def get_active_conversation():
    """返回当前会话 dict（不存在则 None）"""
    key = st.session_state.get("active_key")
    for conv in st.session_state.conversations:
        if conv["key"] == key:
            return conv
    return None


def _switch_conversation(key: str):
    """切换到指定会话，恢复其消息与后端 session"""
    for conv in st.session_state.conversations:
        if conv["key"] == key:
            # 历史会话懒加载：首次打开时从后端拉完整消息
            if conv.get("session_id") and not conv.get("loaded") and not conv["messages"]:
                _hydrate_conversation(conv)
            st.session_state.active_key = key
            st.session_state.messages = conv["messages"]
            st.session_state.session_id = conv["session_id"]
            st.session_state.show_sources = {}
            st.session_state.started = bool(conv["messages"])
            return


def _delete_conversation(conv: dict):
    """删除会话（后端 + 本地），必要时回退到其他会话"""
    if conv.get("session_id"):
        try:
            api.delete_session(conv["session_id"])
        except Exception:
            pass
    st.session_state.conversations = [
        c for c in st.session_state.conversations if c["key"] != conv["key"]
    ]
    if st.session_state.get("active_key") == conv["key"]:
        if st.session_state.conversations:
            _switch_conversation(st.session_state.conversations[0]["key"])
        else:
            _new_conversation()


def _fetch_reference_images(query: str, sources=None):
    """根据问句/来源药名取 3 张形态参考图；失败则静默跳过。"""
    q = ""
    if sources:
        q = (sources[0] or {}).get("drug_name") or ""
    q = q or (query or "")
    if not q:
        return [], "", ""
    try:
        data = api.reference_images(q, limit=3)
        return (
            data.get("images") or [],
            data.get("drug_name") or "",
            data.get("disclaimer") or "",
        )
    except Exception:
        return [], "", ""


def _mark_started(*_args):
    """chat_input 提交回调：在脚本重跑前标记进入对话，欢迎区当帧即消失"""
    st.session_state.started = True


def _asr_api_port() -> str:
    from urllib.parse import urlparse
    parsed = urlparse(API_BASE_URL)
    if parsed.port:
        return str(parsed.port)
    return "443" if parsed.scheme == "https" else "8002"


_CHAT_MIC_JS = r"""
(function () {
  if (window.__cmMicInit) {
    if (typeof window.__cmMicMount === "function") window.__cmMicMount();
    return;
  }
  window.__cmMicInit = true;
  var apiPort = __API_PORT__;
  var apiBase = location.protocol + "//" + location.hostname + ":" + apiPort;
  var MIC_SVG = '<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><rect x="9" y="2.5" width="6" height="11" rx="3" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M6.5 11a5.5 5.5 0 0 0 11 0" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M12 16.5V21" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>';
  var rec = null;
  var recTimer = null;
  var busy = false;

  function toast(msg) {
    var el = document.getElementById("cm-mic-toast");
    if (!el) {
      el = document.createElement("div");
      el.id = "cm-mic-toast";
      document.body.appendChild(el);
    }
    el.textContent = msg;
    el.classList.add("show");
    setTimeout(function () { el.classList.remove("show"); }, 3200);
  }

  function setChatText(text) {
    var ta = document.querySelector('[data-testid="stChatInputTextArea"]')
      || document.querySelector('[data-testid="stChatInput"] textarea');
    if (!ta) return;
    var desc = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value");
    if (desc && desc.set) desc.set.call(ta, text);
    else ta.value = text;
    ta.dispatchEvent(new Event("input", { bubbles: true }));
    ta.dispatchEvent(new Event("change", { bubbles: true }));
    ta.focus();
  }

  function transcribe(blob, name) {
    busy = true;
    toast("正在识别…");
    var fd = new FormData();
    fd.append("file", blob, name);
    fetch(apiBase + "/api/v1/asr", { method: "POST", body: fd })
      .then(function (res) {
        return res.json().then(function (body) { return { res: res, body: body || {} }; })
          .catch(function () { return { res: res, body: {} }; });
      })
      .then(function (pack) {
        if (!pack.res.ok) {
          var detail = pack.body.detail || pack.body.message || ("HTTP " + pack.res.status);
          toast(typeof detail === "string" ? detail : "识别失败");
          return;
        }
        var text = (pack.body.text || "").trim();
        if (!text) { toast("没听清，请再说一次"); return; }
        var ta = document.querySelector('[data-testid="stChatInputTextArea"]')
          || document.querySelector('[data-testid="stChatInput"] textarea');
        var prev = ((ta && ta.value) || "").trim();
        setChatText(prev ? prev + text : text);
        toast("已填入，可修改后发送");
      })
      .catch(function () {
        toast("识别失败，请确认后端已启动，并同时转发 8002 端口");
      })
      .then(function () {
        busy = false;
        var btn = document.getElementById("cm-mic-btn");
        if (btn) btn.classList.remove("on");
      });
  }

  function encodeWav(float32, sampleRate) {
    var n = float32.length;
    var buf = new ArrayBuffer(44 + n * 2);
    var view = new DataView(buf);
    function wstr(off, s) { for (var i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); }
    wstr(0, "RIFF");
    view.setUint32(4, 36 + n * 2, true);
    wstr(8, "WAVE");
    wstr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    wstr(36, "data");
    view.setUint32(40, n * 2, true);
    var off = 44;
    for (var i = 0; i < n; i++) {
      var s = Math.max(-1, Math.min(1, float32[i]));
      view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      off += 2;
    }
    return new Blob([buf], { type: "audio/wav" });
  }

  function startRec(btn) {
    var host = location.hostname;
    var local = host === "127.0.0.1" || host === "localhost" || host === "[::1]";
    if (!window.isSecureContext && !local) {
      toast("请用 http://127.0.0.1:8501 打开（把 8501 转到本机）。局域网 IP 浏览器禁止麦克风。");
      return;
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      toast("当前浏览器不支持麦克风");
      return;
    }
    navigator.mediaDevices.getUserMedia({ audio: true }).then(function (stream) {
      var Ctx = window.AudioContext || window.webkitAudioContext;
      var ctx = new Ctx();
      var src = ctx.createMediaStreamSource(stream);
      var proc = ctx.createScriptProcessor(4096, 1, 1);
      var chunks = [];
      proc.onaudioprocess = function (e) {
        chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
      };
      var mute = ctx.createGain();
      mute.gain.value = 0;
      src.connect(proc);
      proc.connect(mute);
      mute.connect(ctx.destination);
      rec = { stream: stream, ctx: ctx, proc: proc, mute: mute, chunks: chunks };
      btn.classList.add("on");
      btn.title = "再点结束录音";
      toast("正在录音，再点麦克风结束");
      recTimer = setTimeout(function () { stopRec(btn); }, 30000);
    }).catch(function (err) {
      var name = (err && err.name) || "";
      if (name === "NotAllowedError" || name === "PermissionDeniedError") {
        toast("浏览器拒绝了麦克风，请在地址栏允许麦克风权限");
      } else if (name === "SecurityError" || name === "NotSupportedError") {
        toast("请用 http://127.0.0.1:8501 打开，不要用局域网 IP");
      } else {
        toast("无法打开麦克风：" + (err && err.message ? err.message : name));
      }
    });
  }

  function stopRec(btn) {
    if (recTimer) { clearTimeout(recTimer); recTimer = null; }
    var session = rec;
    rec = null;
    btn.classList.remove("on");
    btn.title = "语音转文字";
    if (!session) return;
    try { session.proc.disconnect(); } catch (e) {}
    try { session.mute.disconnect(); } catch (e) {}
    session.stream.getTracks().forEach(function (t) { t.stop(); });
    try { session.ctx.close(); } catch (e) {}
    var total = session.chunks.reduce(function (n, a) { return n + a.length; }, 0);
    if (total < 1600) { toast("没录到声音"); return; }
    var pcm = new Float32Array(total);
    var o = 0;
    for (var i = 0; i < session.chunks.length; i++) {
      pcm.set(session.chunks[i], o);
      o += session.chunks[i].length;
    }
    transcribe(encodeWav(pcm, session.ctx.sampleRate || 16000), "record.wav");
  }

  function onMicClick(e) {
    e.preventDefault();
    e.stopPropagation();
    var btn = e.currentTarget;
    if (busy) return;
    if (rec) stopRec(btn);
    else startRec(btn);
  }

  function mount() {
    var send = document.querySelector('[data-testid="stChatInputSubmitButton"]');
    if (!send) return;
    var btn = document.getElementById("cm-mic-btn");
    if (btn && send.parentNode && send.parentNode.contains(btn)) return;
    if (btn) btn.remove();
    btn = document.createElement("button");
    btn.id = "cm-mic-btn";
    btn.type = "button";
    btn.title = "语音转文字";
    btn.setAttribute("aria-label", "语音转文字");
    btn.innerHTML = MIC_SVG;
    btn.addEventListener("click", onMicClick);
    send.parentNode.insertBefore(btn, send);
  }

  window.__cmMicMount = mount;
  mount();
  if (!window.__cmMicObs) {
    window.__cmMicObs = new MutationObserver(mount);
    window.__cmMicObs.observe(document.body, { childList: true, subtree: true });
  }
})();
"""


def _mount_chat_mic() -> None:
    """把麦克风嵌进提问胶囊：脚本注入父页面，避免 iframe 抢手势导致改成上传。"""
    port = _asr_api_port()
    payload = json.dumps(_CHAT_MIC_JS.replace("__API_PORT__", json.dumps(port)))
    with st.container(key="mic_boot"):
        components.html(
            "<!DOCTYPE html><html><body><script>(function(){"
            "var d=window.parent.document;"
            "var old=d.getElementById('cm-mic-script');"
            "if(old) old.remove();"
            "var s=d.createElement('script');"
            "s.id='cm-mic-script';"
            "s.text=" + payload + ";"
            "d.documentElement.appendChild(s);"
            "})();</script></body></html>",
            height=0,
            scrolling=False,
        )


def _home_submit(*args):
    """
    首页内联输入框的提交回调。

    首页与对话页用的是两个不同位置的 chat_input，重跑后组件实例不同，
    值会丢失，因此在回调里先把内容写入 pending_question 再交给对话页。
    """
    st.session_state.started = True
    value = args[0] if args else None
    if not isinstance(value, str):
        value = st.session_state.get("home_chat_input")
    if isinstance(value, str) and value.strip():
        st.session_state.pending_question = value.strip()


init_session_state()
USER_ID = resolve_user_id()
api = get_api_client(USER_ID)
# 启动时恢复历史会话列表（身份不变时，重启/刷新后仍能看到并续聊旧会话）
_load_history_conversations()


# ============================================================
# 侧边栏
# ============================================================

with st.sidebar:
    st.markdown(
        f'<div class="sidebar-brand">'
        f'<img class="sidebar-logo" src="{LOGO_DATA_URI}" alt="中国药典智能问答系统" />'
        f'<div class="sidebar-title">中国药典</div>'
        f'<div class="sidebar-sub">智能问答系统 · v1.0</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # 当前匿名身份（换无痕窗口即换身份，用于验证会话/记忆隔离）
    st.caption(f"当前身份：{USER_ID}")

    # 页面导航（按钮式：不依赖 radio 的内部 DOM，选中态完全可控）
    NAV_ITEMS = ["智能问答", "检索查询", "药品浏览", "系统统计", "关于系统"]
    NAV_KEYS = {
        "智能问答": "nav_chat",
        "检索查询": "nav_search",
        "药品浏览": "nav_leaf",
        "系统统计": "nav_activity",
        "关于系统": "nav_info",
    }

    with st.container(key="sidenav"):
        for item in NAV_ITEMS:
            is_active = st.session_state.current_page == item
            key = NAV_KEYS[item] + ("_active" if is_active else "")
            if st.button(
                item,
                key=key,
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                st.session_state.current_page = item
                st.rerun()

    page = st.session_state.current_page

    st.markdown("---")

    # API 连接状态卡片
    st.markdown("#### 系统状态")
    try:
        health = api.health()
        render_status_card(health)
    except Exception:
        render_status_card(None)

    st.markdown("---")

    # 会话管理（仅问答页面显示）
    if page == "智能问答":
        st.markdown("#### 会话管理")
        if st.button("＋ 新建会话", use_container_width=True):
            _new_conversation()
            st.rerun()

        active = get_active_conversation()
        for conv in st.session_state.conversations[:20]:
            is_active = active is not None and conv["key"] == active["key"]
            title = (conv.get("title") or "新会话")[:12]
            label = f"● {title}" if is_active else title
            c1, c2 = st.columns([5, 1], gap="small")
            if c1.button(label, key=f"conv_{conv['key']}", use_container_width=True):
                _switch_conversation(conv["key"])
                st.rerun()
            if c2.button("", icon=":material/delete:", key=f"del_{conv['key']}", help="删除会话"):
                _delete_conversation(conv)
                st.rerun()

        st.caption("提问框里发送按钮左侧的麦克风可语音转文字。")

        if active and active.get("session_id"):
            turns = len(active["messages"]) // 2
            st.caption(f"当前会话 `{active['session_id'][:16]}…` · {turns} 轮")
        else:
            st.caption("新会话：提问后自动创建后端会话")

        st.markdown("---")
        st.markdown("#### 用药档案")
        st.caption("对话里提到的过敏、在服药等会记在这里，回答时会参考。可删除。")
        try:
            fact_data = api.list_facts()
            facts = fact_data.get("facts") or []
        except Exception:
            facts = []
        if not facts:
            st.caption("暂无记录")
        for fact in facts:
            fc1, fc2 = st.columns([5, 1], gap="small")
            tag = fact.get("type_label") or "其他"
            fc1.markdown(f"**{tag}**　{fact.get('content', '')}")
            if fc2.button("", icon=":material/delete:", key=f"fact_{fact['id']}", help="从档案中删除"):
                try:
                    api.delete_fact(fact["id"])
                except Exception:
                    pass
                st.rerun()


# ============================================================
# 页面 1：智能问答
# ============================================================

def render_chat_page():
    """渲染智能问答页面"""
    # 保证 messages 始终指向当前会话的消息列表（rerun 后引用可能失效）
    _conv = get_active_conversation()
    if _conv is not None and st.session_state.messages is not _conv["messages"]:
        _conv["messages"] = st.session_state.messages

    pending = st.session_state.pop("pending_question", None)

    # 首页：无历史、未进入对话、且本次没有待发送问题时才展示
    welcome = (
        not st.session_state.messages
        and not st.session_state.started
        and not pending
    )

    if welcome:
        # 首页整体垂直居中：hero → 输入框 → 示例问题，一屏内不滚动
        with st.container(key="home"):
            render_hero(LOGO_DATA_URI)

            # 在容器内调用 → chat_input 内联显示在页面中间，而不是固定底部
            user_input = st.chat_input(
                "给《中国药典》提问…",
                key="home_chat_input",
                on_submit=_home_submit,
            )
            _mount_chat_mic()

            example_questions = [
                "人参的性味归经是什么？",
                "黄芪的功能与主治有哪些？",
                "当归的用法用量是怎样的？",
                "麻黄的注意事项是什么？",
            ]
            # 容器 key → CSS 类 .st-key-example_grid，样式作用域精确可控
            with st.container(key="example_grid"):
                for row_start in range(0, len(example_questions), 2):
                    cols = st.columns(2, gap="small")
                    for i, q in enumerate(example_questions[row_start:row_start + 2]):
                        if cols[i].button(q, key=f"example_{row_start + i}", use_container_width=True):
                            st.session_state.pending_question = q
                            st.session_state.started = True
                            st.rerun()

    # 显示聊天历史：用户消息右对齐、助手消息左对齐卡片
    with st.container(key="chat_thread"):
        for idx, msg in enumerate(st.session_state.messages):
            if msg["role"] == "user":
                render_user_message(msg["content"])
                continue

            with st.container(key=f"amsg_h_{idx}"):
                st.markdown(msg["content"])

                if msg.get("citations"):
                    render_citations(msg["citations"])

                if msg.get("consistency_issues"):
                    render_consistency_warning(msg["consistency_issues"])

                if msg.get("sources"):
                    with st.expander(f"查看 {len(msg['sources'])} 条药典来源", expanded=False):
                        max_score = max((s.get("score", 0) for s in msg["sources"]), default=0)
                        for j, src in enumerate(msg["sources"], 1):
                            render_source_card(src, j, max_score)

                render_reference_images(
                    msg.get("images"),
                    drug_name=msg.get("image_drug") or "",
                    disclaimer=msg.get("image_disclaimer") or "",
                )

                render_assistant_meta(
                    latency_ms=msg.get("latency_ms", 0),
                    dialogue_turn=msg.get("dialogue_turn", 0),
                    original_query=msg.get("original_query", ""),
                    resolved_query=msg.get("resolved_query", ""),
                )

    # 对话态：输入框固定在页面底部（首页已在上方内联渲染）
    if not welcome:
        # 流式生成期间脚本尚未结束，Streamlit 会保留上一帧的首页 DOM（置灰），
        # 这里主动注入 CSS 立即隐藏，避免提问后 hero / 示例问题残留在页面上方
        st.markdown(
            '<style>[class*="st-key-home"]{display:none !important;}</style>',
            unsafe_allow_html=True,
        )
        user_input = st.chat_input(
            "给《中国药典》提问…",
            key="chat_input",
            on_submit=_mark_started,
        )
        _mount_chat_mic()

    if pending and not user_input:
        user_input = pending
        st.session_state.started = True

    answered = False
    if user_input:
        # 显示用户消息
        st.session_state.messages.append({
            "role": "user",
            "content": user_input,
        })
        render_user_message(user_input)

        # 流式生成回答（左侧卡片气泡，头像由 CSS 伪元素绘制）
        with st.container(key="amsg_live"):
            placeholder = st.empty()
            full_response = ""

            # 显示打字动画
            with placeholder:
                render_typing_indicator()

            try:
                # 流式获取回答
                collected_content = ""
                final_session_id = st.session_state.session_id
                sources = []
                citations = []
                latency_ms = 0
                consistency_issues = []
                resolved_query = user_input
                dialogue_turn = 0

                # 流式节流：每个分片都重排整段 Markdown 会持续改变内容高度，
                # 长回答时滚动位置会被反复拽动，这里每 3 个分片刷新一次。
                stream_tick = 0
                for event in api.chat_stream(
                    user_input,
                    session_id=st.session_state.session_id,
                ):
                    if "content" in event and "rejected" not in event:
                        collected_content += event["content"]
                        stream_tick += 1
                        if stream_tick % 3 == 0:
                            placeholder.markdown(collected_content + "▌")
                    elif "rejected" in event:
                        collected_content = event["content"]
                        placeholder.markdown(collected_content)
                        # 保存拒绝回答到历史，保持消息一致性
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": collected_content,
                            "sources": [],
                            "citations": [],
                            "latency_ms": 0,
                            "dialogue_turn": 0,
                            "resolved_query": user_input,
                            "original_query": user_input,
                            "consistency_issues": [],
                        })
                        # 拒绝回答同样要绑定会话，避免下次提问又新建后端会话
                        st.session_state.session_id = event.get(
                            "session_id", st.session_state.session_id
                        )
                        conv = get_active_conversation()
                        if conv is not None:
                            conv["session_id"] = st.session_state.session_id
                            if not conv.get("title") or conv["title"] == "新会话":
                                conv["title"] = user_input[:12]
                            conv["messages"] = st.session_state.messages
                        return
                    elif "done" in event:
                        final_session_id = event.get("session_id", final_session_id)
                        # 流式结束时获取来源、引用等元数据
                        sources = event.get("sources", [])
                        citations = event.get("citations", [])
                        latency_ms = event.get("latency_ms", 0)
                        consistency_issues = event.get("consistency_issues", [])
                        resolved_query = event.get("resolved_query", user_input)
                        dialogue_turn = event.get("dialogue_turn", 0)
                    elif "error" in event:
                        placeholder.error(f"生成失败: {event['error']}")
                        return

                full_response = collected_content
                placeholder.markdown(full_response)

                # 更新会话 ID，并回写当前会话条目（标题取首问前 12 字）
                st.session_state.session_id = final_session_id
                conv = get_active_conversation()
                if conv is not None:
                    conv["session_id"] = final_session_id
                    if not conv.get("title") or conv["title"] == "新会话":
                        conv["title"] = user_input[:12]
                    conv["messages"] = st.session_state.messages

                # 显示引用
                if citations:
                    render_citations(citations)

                # 显示一致性警告
                if consistency_issues:
                    render_consistency_warning(consistency_issues)

                # 显示来源（可折叠）
                if sources:
                    with st.expander(f"查看 {len(sources)} 条药典来源", expanded=False):
                        max_score = max((s.get("score", 0) for s in sources), default=0)
                        for j, src in enumerate(sources, 1):
                            render_source_card(src, j, max_score)

                images, image_drug, image_disclaimer = _fetch_reference_images(
                    resolved_query or user_input, sources
                )
                render_reference_images(
                    images, drug_name=image_drug, disclaimer=image_disclaimer
                )

                # 元信息（耗时 / 轮次 / 指代消解 / 安全提示）
                render_assistant_meta(
                    latency_ms=latency_ms,
                    dialogue_turn=dialogue_turn,
                    original_query=user_input,
                    resolved_query=resolved_query,
                )

                # 保存到历史
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": full_response,
                    "sources": sources,
                    "citations": citations,
                    "latency_ms": latency_ms,
                    "dialogue_turn": dialogue_turn if latency_ms else len(st.session_state.messages) // 2,
                    "resolved_query": resolved_query,
                    "original_query": user_input,
                    "consistency_issues": consistency_issues,
                    "images": images,
                    "image_drug": image_drug,
                    "image_disclaimer": image_disclaimer,
                })
                answered = True

            except Exception as e:
                # 如果流式失败，尝试同步接口
                try:
                    placeholder.info("流式连接失败，切换到同步模式...")
                    result = api.chat(
                        user_input,
                        session_id=st.session_state.session_id,
                        return_sources=True,
                    )

                    full_response = result["answer"]
                    st.session_state.session_id = result["session_id"]

                    placeholder.markdown(full_response)

                    # 显示来源
                    sources = result.get("sources", [])
                    citations = result.get("citations", [])
                    latency_ms = result.get("latency_ms", 0)
                    consistency_issues = result.get("consistency_issues", [])

                    if citations:
                        render_citations(citations)

                    if consistency_issues:
                        render_consistency_warning(consistency_issues)

                    if sources:
                        with st.expander(f"查看 {len(sources)} 条药典来源", expanded=False):
                            max_score = max((s.get("score", 0) for s in sources), default=0)
                            for j, src in enumerate(sources, 1):
                                render_source_card(src, j, max_score)

                    images, image_drug, image_disclaimer = _fetch_reference_images(
                        result.get("resolved_query") or user_input, sources
                    )
                    render_reference_images(
                        images, drug_name=image_drug, disclaimer=image_disclaimer
                    )

                    render_assistant_meta(
                        latency_ms=latency_ms,
                        dialogue_turn=result.get("dialogue_turn", 1),
                        original_query=user_input,
                        resolved_query=result.get("resolved_query", ""),
                    )

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": full_response,
                        "sources": sources,
                        "citations": citations,
                        "latency_ms": latency_ms,
                        "dialogue_turn": result.get("dialogue_turn", 1),
                        "resolved_query": result.get("resolved_query", user_input),
                        "original_query": user_input,
                        "consistency_issues": consistency_issues,
                        "images": images,
                        "image_drug": image_drug,
                        "image_disclaimer": image_disclaimer,
                    })
                    answered = True

                except Exception as e2:
                    placeholder.error(f"问答失败: {e2}")

    # 回答完成后再 rerun 一次：让侧边栏的会话标题 / 会话 ID / 轮次即时刷新
    if answered:
        st.rerun()


# ============================================================
# 页面 2：检索查询
# ============================================================

def render_search_page():
    """渲染检索查询页面"""
    render_header(
        "检索查询",
        "直接使用混合检索引擎（向量 + BM25 + RRF）查询药典内容",
        eyebrow="SEARCH · HYBRID RETRIEVAL",
    )

    # 查询输入
    col1, col2, col3 = st.columns([3, 1, 1])

    with col1:
        query = st.text_input(
            "查询关键词",
            placeholder="例如：人参 性味归经",
            label_visibility="collapsed",
        )

    with col2:
        drug_filter = st.text_input(
            "药品过滤",
            placeholder="药品名（可选）",
            label_visibility="collapsed",
        )

    with col3:
        top_k = st.number_input(
            "返回数量",
            min_value=1,
            max_value=30,
            value=5,
            label_visibility="collapsed",
        )

    # 章节过滤
    section_options = [
        "", "来源", "性状", "鉴别", "检查", "浸出物", "含量测定",
        "性味与归经", "功能与主治", "用法与用量", "注意", "炮制",
        "贮藏", "规格", "制剂",
    ]
    section_filter = st.selectbox("章节过滤（可选）", section_options, index=0)

    if st.button("检索", type="primary", use_container_width=False):
        if not query.strip():
            st.warning("请输入查询关键词")
            return

        with st.spinner("正在检索..."):
            try:
                result = api.search(
                    q=query,
                    drug=drug_filter if drug_filter else None,
                    section=section_filter if section_filter else None,
                    top_k=top_k,
                )

                st.markdown("---")

                # 结果统计
                col1, col2, col3 = st.columns(3)
                with col1:
                    render_stat_card(str(result["total"]), "检索结果数")
                with col2:
                    render_stat_card(f"{result['latency_ms']}", "耗时(ms)")
                with col3:
                    avg_score = (
                        sum(r["score"] for r in result["results"]) / len(result["results"])
                        if result["results"] else 0
                    )
                    render_stat_card(f"{avg_score:.4f}", "平均相似度")

                st.markdown("---")

                # 结果列表
                if result["results"]:
                    max_score = max((r.get("score", 0) for r in result["results"]), default=0)
                    for i, r in enumerate(result["results"], 1):
                        render_source_card(r, i, max_score)
                else:
                    render_empty_state("未找到相关结果", "请尝试其他关键词或调整过滤条件")

            except Exception as e:
                st.error(f"检索失败: {e}")


# ============================================================
# 页面 3：药品浏览
# ============================================================

def _graph_label_lines(text: str, width: int = 4, max_lines: int = 2) -> list:
    """圈内排字：每行约 4 个汉字，最多两行。"""
    t = (text or "").strip()
    if not t:
        return [""]
    if len(t) <= width:
        return [t]
    lines = [t[i:i + width] for i in range(0, min(len(t), width * max_lines), width)]
    if len(t) > width * max_lines:
        lines[-1] = lines[-1][:-1] + "…"
    return lines


def _svg_circle_label(x: float, y: float, lines: list, fill: str, size: int) -> str:
    n = max(len(lines), 1)
    line_h = size + 2
    start = y - (n - 1) * line_h / 2 + size / 3
    parts = []
    for i, line in enumerate(lines):
        parts.append(
            f'<text x="{x:.1f}" y="{start + i * line_h:.1f}" text-anchor="middle" '
            f'font-size="{size}" fill="{fill}" pointer-events="none">'
            f'{html.escape(line)}</text>'
        )
    return "".join(parts)


def _render_drug_graph_svg(graph: dict) -> str:
    """中心 + 周围节点；药名/病证写在圆内。周围节点可点击切换中心。"""
    nodes = graph.get("nodes") or []
    center = graph.get("center") or {}
    others = [n for n in nodes if n.get("relation") != "center"]
    w, h, cx, cy, radius = 760, 520, 380, 260, 200
    color = {
        "disease": "#b45309",
        "drug": "#2d6a4f",
        "flavor": "#a16207",
        "meridian": "#1d4ed8",
        "effect": "#7c3aed",
        "other": "#64748b",
        "graph": "#1b4332",
    }
    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" '
        f'style="background:#FAF8F1;border:1px solid #E0DDD5;border-radius:16px;">'
    ]
    pos = {f"{center.get('kind')}:{center.get('name')}": (cx, cy)}
    n = max(len(others), 1)
    sat_r = 28 if len(others) > 16 else 38
    for i, node in enumerate(others):
        ang = 2 * math.pi * i / n - math.pi / 2
        x = cx + radius * math.cos(ang)
        y = cy + radius * math.sin(ang)
        pos[node["id"]] = (x, y)
    rel_cn = {
        "treats": "主治",
        "treated_by": "可由",
        "ingredient": "组成",
        "in_formula": "入方",
        "入方": "入方",
        "contraindication": "配伍禁忌",
        "flavor": "性味",
        "meridian": "归经",
        "effect": "功效",
        "attention": "注意",
        "process": "炮制",
        "source": "来源",
        "usage": "用法",
        "主治": "主治",
        "组成": "组成",
        "功效": "功效",
        "性味": "性味",
        "归经": "归经",
    }
    drawn = set()
    label_items = []
    for edge in graph.get("edges") or []:
        a, b = pos.get(edge.get("source")), pos.get(edge.get("target"))
        if not a or not b:
            continue
        key = tuple(sorted((edge.get("source"), edge.get("target"))))
        if key in drawn:
            continue
        drawn.add(key)
        parts.append(
            f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" '
            f'stroke="#B7D4C2" stroke-width="1.8"/>'
        )
        name = (edge.get("label") or rel_cn.get(edge.get("relation"), "") or edge.get("relation") or "").strip()
        if name:
            t = 0.55
            lx = a[0] + (b[0] - a[0]) * t
            ly = a[1] + (b[1] - a[1]) * t
            label_items.append((lx, ly, name))
    if not (graph.get("edges") or []):
        for node in others:
            x, y = pos[node["id"]]
            parts.append(
                f'<line x1="{cx}" y1="{cy}" x2="{x:.1f}" y2="{y:.1f}" '
                f'stroke="#B7D4C2" stroke-width="2"/>'
            )
            name = rel_cn.get(node.get("relation"), node.get("hint") or "")
            if name:
                label_items.append((cx + (x - cx) * 0.55, cy + (y - cy) * 0.55, name))
    for lx, ly, name in label_items:
        safe = html.escape(name)
        parts.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="middle" dominant-baseline="middle" '
            f'font-size="11" fill="#2D6A4F" stroke="#FAF8F1" stroke-width="4" '
            f'paint-order="stroke">{safe}</text>'
        )
    for node in others:
        x, y = pos[node["id"]]
        stroke = color.get(node.get("kind"), "#2d6a4f")
        label = node.get("label") or ""
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{sat_r}" fill="#fff" '
            f'stroke="{stroke}" stroke-width="2.5"/>'
        )
        parts.append(_svg_circle_label(
            x, y, _graph_label_lines(label, 4, 2), "#1B4332", 10
        ))
    hub_fill = {
        "disease": "#B45309",
        "graph": "#1B4332",
    }.get(center.get("kind"), "#2D6A4F")
    hub_name = center.get("name") or ""
    parts.append(f'<circle cx="{cx}" cy="{cy}" r="52" fill="{hub_fill}"/>')
    parts.append(_svg_circle_label(
        cx, cy, _graph_label_lines(hub_name, 4, 2), "#fff", 13
    ))
    parts.append("</svg>")
    return "".join(parts)


def render_drugs_page():
    """渲染药品浏览页面"""
    render_header(
        "药品浏览",
        "浏览药典药品；知识图谱默认展示全库枢纽，也可按药名或病证展开",
        eyebrow="PHARMACOPOEIA · 2020",
    )

    if "pending_graph" in st.session_state:
        st.session_state.graph_query = st.session_state.pop("pending_graph")

    st.markdown("#### 知识图谱")
    graph_q = st.text_input(
        "输入药品或病证（留空看全库总览）",
        placeholder="例如：人参、感冒、咽喉肿痛",
        key="graph_query",
    )
    try:
        graph = api.drug_graph(graph_q.strip())
        center = graph.get("center") or {}
        stats = graph.get("stats") or {}
        st.markdown(
            _render_drug_graph_svg(graph),
            unsafe_allow_html=True,
        )
        st.caption(
            f"{center.get('pinyin') or ''} {center.get('latin') or ''} · "
            f"{center.get('category') or ''}。连线上为关系名；绿药 / 橙病证 / 紫功效 / 蓝归经 / 黄性味。"
            "点下方节点名称可切换中心。"
        )
        if stats:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("实体", stats.get("nodes", 0))
            c2.metric("关系", stats.get("edges", 0))
            c3.metric("药品", stats.get("drugs", 0))
            c4.metric("病证", stats.get("diseases", 0))
        if center.get("overview"):
            st.info(center["overview"])
        neighbors = [
            n for n in (graph.get("nodes") or []) if n.get("relation") != "center"
        ]
        choices = []
        if center.get("kind") != "graph":
            choices.append("全库总览")
        choices.extend(n["label"] for n in neighbors)
        if choices:
            if hasattr(st, "pills"):
                picked = st.pills("点击节点", choices, key=f"graph_pills_{center.get('name')}")
                if picked == "全库总览":
                    st.session_state.pending_graph = ""
                    st.rerun()
                elif picked:
                    st.session_state.pending_graph = picked
                    st.rerun()
            else:
                cols = st.columns(min(4, len(choices)))
                for i, name in enumerate(choices):
                    with cols[i % len(cols)]:
                        if st.button(name, key=f"g_{center.get('name')}_{name}"):
                            st.session_state.pending_graph = (
                                "" if name == "全库总览" else name
                            )
                            st.rerun()
        sections = center.get("sections") or []
        if sections:
            title = {
                "graph": "关系类型",
                "disease": "相连药品",
            }.get(center.get("kind"), "相连关系")
            with st.expander(title, expanded=center.get("kind") == "graph"):
                for sec in sections:
                    st.markdown(f"**{sec.get('name')}**  \n{sec.get('preview') or ''}")
    except Exception as e:
        st.warning(f"未找到图谱：{e}")

    st.markdown("---")

    # 搜索框
    col1, col2 = st.columns([3, 1])

    with col1:
        keyword = st.text_input(
            "搜索药品",
            placeholder="输入药品名（支持模糊匹配）",
            label_visibility="collapsed",
        )

    with col2:
        limit = st.number_input(
            "显示数量",
            min_value=10,
            max_value=1000,
            value=100,
            step=50,
            label_visibility="collapsed",
        )

    if st.button("查询", type="primary"):
        with st.spinner("正在加载药品列表..."):
            try:
                result = api.list_drugs(
                    keyword=keyword if keyword else None,
                    limit=limit,
                )

                total = result["total"]
                drugs = result["drugs"]

                st.markdown(f"**共找到 {total} 种药品**")
                st.markdown("---")

                if drugs:
                    # 使用网格布局展示药品标签
                    cols_per_row = 6
                    for i in range(0, len(drugs), cols_per_row):
                        cols = st.columns(cols_per_row)
                        for j, drug in enumerate(drugs[i:i + cols_per_row]):
                            with cols[j]:
                                render_drug_badge(drug)

                    # 如果结果太多，提示
                    if total > limit:
                        st.info(f"仅显示前 {limit} 种，共 {total} 种药品。请增加显示数量或使用搜索过滤。")
                else:
                    render_empty_state("未找到匹配的药品", "请尝试其他关键词")

            except Exception as e:
                st.error(f"查询失败: {e}")
    else:
        # 默认显示提示
        render_empty_state(
            "点击「查询」按钮浏览全部药品",
            "也可以在上方输入关键词进行搜索",
        )


# ============================================================
# 页面 4：系统统计
# ============================================================

def render_stats_page():
    """渲染系统统计页面"""
    render_header(
        "系统统计",
        "药典知识库索引状态与系统运行指标",
        eyebrow="SYSTEM · METRICS",
    )

    try:
        stats = api.stats()
        health = api.health()

        # 核心指标
        st.markdown("### 核心指标")
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            render_stat_card(str(stats["total_chunks"]), "知识切片(Chunks)", "doc")
        with col2:
            render_stat_card(str(stats["total_drugs"]), "收录药品", "leaf")
        with col3:
            render_stat_card(str(health.get("chunks_count", 0)), "向量索引", "database")
        with col4:
            render_stat_card(health.get("model", "N/A"), "LLM 模型", "chip")

        st.markdown("---")

        # 索引状态
        st.markdown("### 索引状态")
        idx_status = stats.get("index_status", {})
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("向量索引", idx_status.get("vector_index", "N/A"))
        with col2:
            st.metric("BM25 索引", idx_status.get("bm25_index", "N/A"))
        with col3:
            st.metric("元数据库", idx_status.get("metadata_store", "N/A"))

        st.markdown("---")

        # 按分类统计
        st.markdown("### 按分类统计")
        by_category = stats.get("by_category", {})
        if by_category:
            cat_data = [{"分类": k, "数量": v} for k, v in sorted(by_category.items(), key=lambda x: -x[1])]
            st.dataframe(cat_data, use_container_width=True, hide_index=True)

        st.markdown("---")

        # 按 Chunk 类型统计
        st.markdown("### 按 Chunk 类型统计")
        by_chunk_type = stats.get("by_chunk_type", {})
        if by_chunk_type:
            type_data = [{"类型": k, "数量": v} for k, v in sorted(by_chunk_type.items(), key=lambda x: -x[1])]
            st.dataframe(type_data, use_container_width=True, hide_index=True)
        else:
            st.info("暂无 Chunk 类型统计数据")

    except Exception as e:
        st.error(f"获取统计信息失败: {e}")
        st.caption("请确保后端 API 服务正在运行")


# ============================================================
# 页面 5：关于系统
# ============================================================

def render_about_page():
    """渲染关于系统页面"""
    render_header(
        "关于系统",
        "中国药典智能问答系统 — 基于 RAG 架构的知识检索与生成",
        eyebrow="ABOUT · RAG PIPELINE",
    )

    # 模型名以实际配置为准（.env 中的 LLM_MODEL），不在页面里硬编码
    try:
        from config import LLM_MODEL as _llm_model
    except ImportError:
        _llm_model = "N/A"

    st.markdown(
        f"""
        ### 系统简介

        本系统基于 **RAG（Retrieval-Augmented Generation，检索增强生成）** 架构，
        以《中国药典》2020年版一部为知识来源，为用户提供准确、可溯源的中医药智能问答服务。

        ### 技术架构（五阶段流水线）

        | 阶段 | 模块 | 说明 |
        |------|------|------|
        | **阶段一** | 数据工程 | .docx 解析 → OCR 清洗 → 结构化提取 → 智能切片 |
        | **阶段二** | 索引构建 | BGE 向量化 + Chroma 存储 + BM25 关键词索引 |
        | **阶段三** | 检索引擎 | 向量+BM25 混合检索 → RRF 融合 → BGE 重排 |
        | **阶段四** | 生成引擎 | 指代消解 → Prompt 工程 → {_llm_model} 生成 → 后处理 |
        | **阶段五** | API 服务 | FastAPI RESTful + SSE 流式 + 会话管理 |

        ### 数据来源

        - **知识库**：《中华人民共和国药典》2020年版一部
        - **收录范围**：药材和饮片、植物油脂和提取物、成方制剂和单味制剂
        - **切片策略**：三级切分（药品级 → 章节级 → 滑动窗口级）

        ### 技术栈

        | 组件 | 选型 |
        |------|------|
        | Embedding | BAAI/bge-large-zh-v1.5 |
        | 向量数据库 | Chroma |
        | 关键词检索 | Rank BM25 |
        | 重排模型 | BAAI/bge-reranker-v2-m3 |
        | LLM | {_llm_model} |
        | 后端 | FastAPI + Uvicorn |
        | 前端 | Streamlit |

        ### 使用指南

        1. **智能问答**：在输入框中输入问题，系统会自动检索药典并生成回答
        2. **多轮对话**：系统支持上下文理解，可以追问"它的用法用量呢？"
        3. **检索来源**：点击回答下方的"检索来源"可查看引用的药典原文
        4. **检索查询**：在"检索查询"页面可直接使用检索引擎，无需 LLM 生成
        5. **药品浏览**：在"药品浏览"页面可查看药典收录的所有药品
        """
    )

    # 核心特性卡片网格
    st.markdown("### 核心特性")
    features = [
        ("git-branch", "混合检索", "向量语义检索 + BM25 关键词检索，RRF 算法融合排序"),
        ("spark", "精准重排", "BGE-Reranker 跨编码器对候选结果二次排序"),
        ("history", "多轮对话", "基于 LLM 的指代消解，支持追问与上下文继承"),
        ("bookmark", "引用标注", "回答自动标注药典出处，确保可溯源性"),
        ("check", "一致性校验", "数值/单位一致性检查，降低 LLM 幻觉风险"),
        ("shield", "用药安全", "自动附加用药安全提醒，引导遵医嘱"),
    ]
    for row_start in range(0, len(features), 2):
        cols = st.columns(2)
        for i, (icon, title, desc) in enumerate(features[row_start:row_start + 2]):
            with cols[i]:
                render_feature_card(icon, title, desc)

    st.markdown("---")

    st.markdown(
        f"""
        <div class="medical-disclaimer">
            {ICONS['shield']}
            <div>
                <strong>免责声明</strong>：本系统提供的信息仅供参考和学习使用，
                不构成医疗建议。具体用药请遵医嘱，切勿自行用药。
                系统回答基于《中国药典》原文，但可能存在检索或生成偏差。
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# 页面路由
# ============================================================

PAGES = {
    "智能问答": render_chat_page,
    "检索查询": render_search_page,
    "药品浏览": render_drugs_page,
    "系统统计": render_stats_page,
    "关于系统": render_about_page,
}

# 渲染当前页面
current = st.session_state.current_page
if current in PAGES:
    PAGES[current]()

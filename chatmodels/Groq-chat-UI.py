import streamlit as st
from dotenv import load_dotenv
load_dotenv()

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage


# ---------- Page config ----------
st.set_page_config(
    page_title="Groq Chat",
    page_icon="🪶",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ---------- Model (cached) ----------
@st.cache_resource
def get_model():
    return init_chat_model(
        model="llama-3.1-8b-instant",
        model_provider="groq",
        temperature=0.7
    )

model = get_model()

# ---------- Mode definitions ----------
MODES = [
    {"id": 1, "name": "Humorous",     "emoji": "😂", "desc": "Jokes, wit, and puns on tap",   "prompt": "You are a humorous AI model."},
    {"id": 2, "name": "Sad",          "emoji": "😢", "desc": "Melancholic and reflective",     "prompt": "You are a sad AI model."},
    {"id": 3, "name": "Professional", "emoji": "💼", "desc": "Formal, sharp, to the point",    "prompt": "You are a professional AI model."},
    {"id": 4, "name": "Angry",        "emoji": "😠", "desc": "Sarcastic and short-tempered",   "prompt": "You are an angry and sarcastic AI model."},
    {"id": 5, "name": "Helpful",      "emoji": "🤝", "desc": "Practical, supportive answers",  "prompt": "You are a helpful and practical AI model."},
]
MODE_BY_ID = {m["id"]: m for m in MODES}

# ---------- Session state ----------
if "mode_id" not in st.session_state:
    st.session_state.mode_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_action" not in st.session_state:
    st.session_state.pending_action = None  # None | "switch" | "clear"
if "last_error" not in st.session_state:
    st.session_state.last_error = False

def has_real_content():
    return any(isinstance(m, (HumanMessage, AIMessage)) for m in st.session_state.messages)

def request_switch_mode():
    if has_real_content():
        st.session_state.pending_action = "switch"
    else:
        st.session_state.mode_id = None
        st.session_state.messages = []

def request_clear_chat():
    if has_real_content():
        st.session_state.pending_action = "clear"
    else:
        pass  # nothing to clear

def confirm_pending():
    if st.session_state.pending_action == "switch":
        st.session_state.mode_id = None
        st.session_state.messages = []
    elif st.session_state.pending_action == "clear":
        current = MODE_BY_ID[st.session_state.mode_id]
        st.session_state.messages = [SystemMessage(content=current["prompt"])]
    st.session_state.pending_action = None

def cancel_pending():
    st.session_state.pending_action = None

# ---------- Styling ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');

:root {
    --brass: #b8874f;
    --brass-dark: #9c6f3d;
    --ink: #3a3226;
    --parchment: #f6f1e7;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: radial-gradient(circle at 20% 0%, #fdf6ec 0%, #f4ede1 45%, #ece3d3 100%);
}

header[data-testid="stHeader"] {background: transparent;}

/* ---- Sidebar ---- */
section[data-testid="stSidebar"] {
    background: #fbf5e9 !important;
    border-right: 1px solid #e7ddc9;
}

section[data-testid="stSidebar"] * {
    color: var(--ink) !important;
}

.sidebar-brand {
    font-family: 'Fraunces', serif;
    font-size: 1.5rem;
    font-weight: 700;
    color: var(--ink) !important;
    margin-bottom: 0.1rem;
}

.sidebar-tagline {
    color: #8a8072 !important;
    font-size: 0.82rem;
    margin-bottom: 1.2rem;
}

.sidebar-section-label {
    text-transform: uppercase;
    letter-spacing: 0.06em;
    font-size: 0.72rem;
    color: #a89d8a !important;
    font-weight: 600;
    margin: 1rem 0 0.5rem 0;
}

.sidebar-mode-card {
    background: #ffffff;
    border: 1px solid #e7ddc9;
    border-left: 3px solid var(--brass);
    border-radius: 14px;
    padding: 0.8rem 1rem;
    margin-bottom: 0.6rem;
}

.sidebar-mode-card .mode-emoji { font-size: 1.4rem; }
.sidebar-mode-card .mode-name { font-weight: 700; font-size: 0.95rem; }

.sidebar-footer {
    position: fixed;
    bottom: 1.2rem;
    font-size: 0.75rem;
    color: #a89d8a !important;
}

/* ---- Header ---- */
.header-wrap {
    text-align: center;
    margin-bottom: 1.4rem;
}

.chat-title {
    font-family: 'Fraunces', serif;
    font-size: 2.4rem;
    font-weight: 700;
    color: var(--ink);
    letter-spacing: -0.5px;
    margin-bottom: 0.3rem;
}

.chat-subtitle {
    color: #8a8072;
    font-size: 0.95rem;
    margin-bottom: 0.8rem;
}

.model-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: #ffffff;
    border: 1px solid #e7ddc9;
    border-radius: 999px;
    padding: 0.3rem 0.9rem;
    font-size: 0.8rem;
    color: var(--brass-dark);
    font-weight: 600;
    box-shadow: 0 1px 3px rgba(58, 50, 38, 0.06);
}

.model-badge .dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #4caf6d;
    box-shadow: 0 0 0 3px rgba(76, 175, 109, 0.18);
}

/* ---- Mode picker cards ---- */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #ffffff;
    border-radius: 18px !important;
    border: 1.5px solid #e7ddc9 !important;
    transition: border-color 0.15s ease, transform 0.15s ease, box-shadow 0.15s ease;
    box-shadow: 0 2px 8px rgba(58, 50, 38, 0.05);
}

div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: var(--brass) !important;
    transform: translateY(-3px);
    box-shadow: 0 8px 20px rgba(184, 135, 79, 0.18);
}

.card-emoji {
    font-size: 2.2rem;
    margin-bottom: 0.3rem;
}

.card-name {
    font-family: 'Fraunces', serif;
    font-size: 1.15rem;
    font-weight: 600;
    color: var(--ink);
    margin-bottom: 0.15rem;
}

.card-desc {
    color: #8a8072;
    font-size: 0.85rem;
    margin-bottom: 0.7rem;
    min-height: 2.2rem;
}

div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stButton"] button {
    width: 100%;
    background: var(--ink) !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.5rem 0.8rem !important;
    color: var(--parchment) !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    box-shadow: none !important;
}

div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stButton"] button:hover {
    background: var(--brass-dark) !important;
    transform: none;
    box-shadow: none !important;
}

/* ---- Toolbar buttons (sidebar switch/clear) ---- */
section[data-testid="stSidebar"] div[data-testid="stButton"] button {
    width: 100%;
    background: #ffffff !important;
    border: 1.5px solid #ddd0b5 !important;
    border-radius: 10px !important;
    color: var(--ink) !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
}

section[data-testid="stSidebar"] div[data-testid="stButton"] button:hover {
    border-color: var(--brass) !important;
    color: var(--brass-dark) !important;
}

/* ---- Empty state ---- */
.empty-state {
    text-align: center;
    color: #a89d8a;
    font-size: 0.95rem;
    padding: 3rem 1rem;
    border: 1px dashed #ddd0b5;
    border-radius: 18px;
    background: rgba(255,255,255,0.35);
    margin-bottom: 1.5rem;
}
.empty-state .icon {
    font-size: 1.8rem;
    margin-bottom: 0.5rem;
    display: block;
}

/* ---- Chat bubbles ---- */
div[data-testid="stChatMessage"] {
    background: transparent;
    padding: 0.3rem 0;
    animation: fadeUp 0.25s ease-out;
}

@keyframes fadeUp {
    from { opacity: 0; transform: translateY(6px); }
    to { opacity: 1; transform: translateY(0); }
}

div[data-testid="stChatMessageContent"] {
    border-radius: 18px;
    padding: 0.95rem 1.2rem;
    line-height: 1.55;
    font-size: 0.98rem;
    box-shadow: 0 2px 8px rgba(58, 50, 38, 0.05);
}

div[data-testid="stChatMessageContent"][aria-label="Chat message from assistant"] {
    background: #ffffff !important;
    border: 1px solid #e7ddc9;
    border-left: 3px solid var(--brass);
}

div[data-testid="stChatMessageContent"][aria-label="Chat message from assistant"],
div[data-testid="stChatMessageContent"][aria-label="Chat message from assistant"] p,
div[data-testid="stChatMessageContent"][aria-label="Chat message from assistant"] span,
div[data-testid="stChatMessageContent"][aria-label="Chat message from assistant"] div {
    color: #3a3226 !important;
}

div[data-testid="stChatMessageContent"][aria-label="Chat message from user"] {
    background: #3a3226 !important;
    border: 1px solid #3a3226;
}

div[data-testid="stChatMessageContent"][aria-label="Chat message from user"],
div[data-testid="stChatMessageContent"][aria-label="Chat message from user"] p,
div[data-testid="stChatMessageContent"][aria-label="Chat message from user"] span,
div[data-testid="stChatMessageContent"][aria-label="Chat message from user"] div {
    color: #f6f1e7 !important;
}

div[data-testid="stChatMessageAvatarUser"],
div[data-testid="stChatMessageAvatarAssistant"] {
    box-shadow: 0 1px 4px rgba(58, 50, 38, 0.12);
}

/* ---- Bottom bar ---- */
div[data-testid="stBottom"],
div[data-testid="stBottom"] > div,
div[data-testid="stBottomBlockContainer"] {
    background: transparent !important;
    background-color: transparent !important;
}

div[data-testid="stBottom"]::before {
    content: none !important;
}

/* ---- Chat input ---- */
div[data-testid="stChatInput"] {
    border-radius: 16px;
    border: 1.5px solid #ddd0b5 !important;
    background: #ffffff !important;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}

div[data-testid="stChatInput"] div {
    background: #ffffff !important;
    background-color: #ffffff !important;
}

div[data-testid="stChatInput"]:focus-within {
    border-color: var(--brass) !important;
    box-shadow: 0 0 0 3px rgba(184, 135, 79, 0.15);
}

div[data-testid="stChatInput"] textarea {
    font-family: 'Inter', sans-serif;
    color: var(--ink) !important;
    background: transparent !important;
    caret-color: var(--ink);
}

div[data-testid="stChatInput"] textarea::placeholder {
    color: #a89d8a !important;
}

div[data-testid="stChatInputSubmitButton"] button {
    background: var(--ink) !important;
    border: none !important;
}

div[data-testid="stChatInputSubmitButton"] svg {
    fill: var(--parchment) !important;
    color: var(--parchment) !important;
}

/* ---- Spinner ---- */
div[data-testid="stSpinner"] > div {
    border-top-color: var(--brass) !important;
}

/* ---- Accessibility: visible keyboard focus ---- */
div[data-testid="stButton"] button:focus-visible,
div[data-testid="stChatInput"] textarea:focus-visible {
    outline: 2px solid var(--brass) !important;
    outline-offset: 2px !important;
}

.confirm-box {
    background: #fff4e6;
    border: 1.5px solid var(--brass);
    border-radius: 12px;
    padding: 0.8rem 0.9rem;
    font-size: 0.85rem;
    margin-bottom: 0.6rem;
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown('<div class="sidebar-brand">🪶 Groq Chat</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-tagline">Llama 3.1 · via Groq</div>', unsafe_allow_html=True)

    if st.session_state.mode_id is not None:
        current_mode = MODE_BY_ID[st.session_state.mode_id]
        st.markdown('<div class="sidebar-section-label">Active Personality</div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="sidebar-mode-card">
            <span class="mode-emoji">{current_mode['emoji']}</span>
            <span class="mode-name">&nbsp;{current_mode['name']}</span>
        </div>
        """, unsafe_allow_html=True)

        if st.session_state.pending_action is not None:
            action_word = "switch modes" if st.session_state.pending_action == "switch" else "clear this conversation"
            st.markdown(f"""
            <div class="confirm-box">⚠️ This will {action_word} and your current conversation will be lost. Continue?</div>
            """, unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                st.button("Yes, continue", on_click=confirm_pending, use_container_width=True)
            with c2:
                st.button("Cancel", on_click=cancel_pending, use_container_width=True)
        else:
            st.button("↺  Switch mode", on_click=request_switch_mode, use_container_width=True)
            st.button("🗑  Clear conversation", on_click=request_clear_chat, use_container_width=True)

        msg_count = sum(1 for m in st.session_state.messages if isinstance(m, (HumanMessage, AIMessage)))
        st.markdown('<div class="sidebar-section-label">Session</div>', unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:0.85rem;'>{msg_count} messages exchanged</div>", unsafe_allow_html=True)
    else:
        st.markdown('<div class="sidebar-section-label">Status</div>', unsafe_allow_html=True)
        st.markdown("<div style='font-size:0.85rem;'>Pick a personality to begin.</div>", unsafe_allow_html=True)

# ============================================================
# SCREEN 1: MODE SELECTION
# ============================================================
if st.session_state.mode_id is None:
    st.markdown("""
    <div class="header-wrap">
        <div class="chat-title">Choose Your Assistant</div>
        <div class="chat-subtitle">pick a personality to shape how it responds</div>
        <span class="model-badge"><span class="dot"></span>llama-3.1-8b-instant · online</span>
    </div>
    """, unsafe_allow_html=True)

    row1 = st.columns(2)
    row2 = st.columns(2)
    row3 = st.columns(2)
    slots = [row1[0], row1[1], row2[0], row2[1], row3[0]]

    for slot, mode in zip(slots, MODES):
        with slot:
            with st.container(border=True):
                st.markdown(f"""
                <div class="card-emoji">{mode['emoji']}</div>
                <div class="card-name">{mode['name']}</div>
                <div class="card-desc">{mode['desc']}</div>
                """, unsafe_allow_html=True)
                if st.button("Select", key=f"mode_{mode['id']}", use_container_width=True):
                    st.session_state.mode_id = mode["id"]
                    st.session_state.messages = [SystemMessage(content=mode["prompt"])]
                    st.rerun()

# ============================================================
# SCREEN 2: CHAT
# ============================================================
else:
    current_mode = MODE_BY_ID[st.session_state.mode_id]

    st.markdown(f"""
    <div class="header-wrap">
        <div class="chat-title">{current_mode['emoji']} {current_mode['name']} Mode</div>
        <div class="chat-subtitle">{current_mode['desc']}</div>
        <span class="model-badge"><span class="dot"></span>llama-3.1-8b-instant · online</span>
    </div>
    """, unsafe_allow_html=True)

    has_conversation = any(isinstance(m, (HumanMessage, AIMessage)) for m in st.session_state.messages)

    if not has_conversation:
        st.markdown(f"""
        <div class="empty-state">
            <span class="icon">{current_mode['emoji']}</span>
            Say hello to your {current_mode['name'].lower()} assistant.
        </div>
        """, unsafe_allow_html=True)

    for msg in st.session_state.messages:
        if isinstance(msg, HumanMessage):
            with st.chat_message("user", avatar="🧑"):
                st.markdown(msg.content)
        elif isinstance(msg, AIMessage):
            with st.chat_message("assistant", avatar=current_mode["emoji"]):
                st.markdown(msg.content)

    prompt = st.chat_input("Say something...")

    if prompt and prompt.strip():
        st.session_state.messages.append(HumanMessage(content=prompt))
        with st.chat_message("user", avatar="🧑"):
            st.markdown(prompt)

        with st.chat_message("assistant", avatar=current_mode["emoji"]):
            try:
                with st.spinner(f"{current_mode['name']} assistant is typing..."):
                    response = model.invoke(st.session_state.messages)
                st.markdown(response.content)
                st.session_state.messages.append(AIMessage(content=response.content))
                st.session_state.last_error = False
            except Exception as e:
                st.session_state.last_error = True
                st.error(f"Something went wrong reaching the model: {e}")
    elif prompt is not None and not prompt.strip():
        st.toast("Message can't be empty.", icon="⚠️")

    if st.session_state.last_error:
        if st.button("🔄 Retry last message"):
            try:
                with st.spinner(f"{current_mode['name']} assistant is typing..."):
                    response = model.invoke(st.session_state.messages)
                st.session_state.messages.append(AIMessage(content=response.content))
                st.session_state.last_error = False
            except Exception as e:
                st.error(f"Still couldn't reach the model: {e}")
            st.rerun()
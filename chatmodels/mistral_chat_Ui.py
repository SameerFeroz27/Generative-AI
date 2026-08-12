import os
import time
import concurrent.futures
import streamlit as st
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

load_dotenv()  # reads MISTRAL_API_KEY from your .env file

APP_NAME = "Batanomious Ai ChatBot"
APP_EMOJI = "🤖"  # was 🌙, now the model's own logo

# ──────────────────────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=APP_NAME,
    page_icon=APP_EMOJI,
    layout="centered",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────
# CUSTOM CSS
# ──────────────────────────────────────────────────────────────
st.markdown("""
<style>

.stApp {
    background: radial-gradient(circle at top, #1b1f2e 0%, #12141c 60%, #0c0d13 100%);
    color: #e8e6f0;
    font-family: 'Segoe UI', 'Inter', sans-serif;
}

#MainMenu, footer, header {visibility: hidden;}

/* ---------- Title ---------- */
.app-title {
    text-align: center;
    padding: 1.2rem 0 0.3rem 0;
}
.app-title h1 {
    font-size: 2rem;
    font-weight: 700;
    background: linear-gradient(90deg, #b98cff, #7dc4ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.15rem;
}
.app-title p {
    color: #9a9ab0;
    font-size: 0.9rem;
    margin-top: 0;
}

/* ---------- Buttons (uniform styling app-wide) ---------- */
div[data-testid="stButton"] > button {
    width: 100%;
    background: #1f2333;
    border: 1px solid #32384f;
    color: #e8e6f0;
    border-radius: 14px;
    padding: 0.9rem 1rem;
    font-size: 1.0rem;
    font-weight: 600;
    transition: all 0.15s ease-in-out;
}
div[data-testid="stButton"] > button:hover {
    background: linear-gradient(135deg, #7b5cff 0%, #5b3fd6 100%);
    border-color: #7b5cff;
    color: #ffffff;
}

/* ---------- Disabled "thinking" status field (stand-in for chat input) ---------- */
[data-testid="stTextInput"] input:disabled {
    background: #1a1d2b;
    border: 1px solid #32384f;
    border-radius: 14px;
    color: #b8b6c8 !important;
    -webkit-text-fill-color: #b8b6c8;
    opacity: 1;
}

/* ---------- Chat row (controls left/right alignment) ---------- */
.chat-row {
    display: flex;
    width: 100%;
    margin: 0.45rem 0;
    animation: fadeIn 0.25s ease-in-out;
}
.chat-row.user { justify-content: flex-end; }
.chat-row.assistant { justify-content: flex-start; }

@keyframes fadeIn {
    from { opacity: 0; transform: translateY(4px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* ---------- Bubble ---------- */
.bubble {
    display: flex;
    align-items: flex-start;
    gap: 0.55rem;
    max-width: 78%;
    padding: 0.75rem 1.05rem;
    border-radius: 18px;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.25);
    line-height: 1.5;
    font-size: 0.96rem;
    word-wrap: break-word;
}
.bubble .avatar {
    font-size: 1.15rem;
    line-height: 1.4;
    flex-shrink: 0;
}
.bubble.user {
    background: linear-gradient(135deg, #7b5cff 0%, #5b3fd6 100%);
    color: #ffffff;
    border-bottom-right-radius: 6px;
}
.bubble.assistant {
    background: #1f2333;
    border: 1px solid #2e3348;
    color: #e8e6f0;
    border-bottom-left-radius: 6px;
}

/* ---------- Chat input box ---------- */
[data-testid="stChatInput"] {
    background: #1a1d2b;
    border: 1px solid #32384f;
    border-radius: 14px;
}
[data-testid="stChatInput"] textarea {
    color: #e8e6f0 !important;
}

/* ---------- Scrollbar ---------- */
::-webkit-scrollbar { width: 8px; }
::-webkit-scrollbar-thumb { background: #33384f; border-radius: 8px; }

</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────
# MODES — exact system prompts from the backend script
# ──────────────────────────────────────────────────────────────
MODES = {
    "😂 Humorous mode": "You are a humorous AI model.",
    "😢 Sad mode": "You are a sad AI model",
    "💼 Professional mode": "You are a professional AI model",
    "😠 Angry mode": "You are a angry and sarcastic AI model",
    "🤝 Helpful mode": "You are a helpful and practical AI model",
}

# ──────────────────────────────────────────────────────────────
# TIMEOUT TUNING
# Complex/open-ended asks ("help me learn X", "explain in depth", long
# prompts) get a longer budget before we give up, since those genuinely
# take the model longer to think through.
# ──────────────────────────────────────────────────────────────
NORMAL_TIMEOUT_SECONDS = 30
COMPLEX_TIMEOUT_SECONDS = 90
COMPLEX_SIGNALS = [
    "help me learn", "teach me", "explain in detail", "explain in depth",
    "step by step", "step-by-step", "comprehensive", "deep dive",
    "walk me through", "in-depth",
]


def pick_timeout(prompt_text: str) -> int:
    text = prompt_text.lower()
    if any(signal in text for signal in COMPLEX_SIGNALS):
        return COMPLEX_TIMEOUT_SECONDS
    if len(prompt_text.split()) > 40:
        return COMPLEX_TIMEOUT_SECONDS
    return NORMAL_TIMEOUT_SECONDS


# ──────────────────────────────────────────────────────────────
# MODEL SETUP
# ──────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_model():
    api_key = os.environ.get("MISTRAL_API_KEY")
    if not api_key:
        return None
    # NOTE: langchain-mistralai defaults to a 120s timeout with 5 retries,
    # which is why a bad key / blocked network can look like an infinite
    # hang. We set our own client timeout as a ceiling, and separately
    # enforce our own poll-based wait below (which is what actually lets
    # the Stop button work, since a single blocking call can't be
    # interrupted by a button click).
    return ChatMistralAI(
        model="mistral-large-latest",
        api_key=api_key,
        temperature=0.9,
        timeout=COMPLEX_TIMEOUT_SECONDS + 10,
        max_retries=1,
    )


model = get_model()


def render_bubble(role: str, content: str) -> None:
    avatar = "🧑" if role == "user" else APP_EMOJI
    st.markdown(
        f"""
        <div class="chat-row {role}">
            <div class="bubble {role}">
                <span class="avatar">{avatar}</span>
                <span>{content}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ──────────────────────────────────────────────────────────────
# SESSION STATE
# ──────────────────────────────────────────────────────────────
if "page" not in st.session_state:
    st.session_state.page = "mode_select"       # "mode_select" or "chat"
if "mode_label" not in st.session_state:
    st.session_state.mode_label = None
if "system_prompt" not in st.session_state:
    st.session_state.system_prompt = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_ended" not in st.session_state:
    st.session_state.chat_ended = False

# Async "thinking" state — lets us poll a background call and offer a
# real Stop button, instead of blocking the whole script on one call.
if "pending" not in st.session_state:
    st.session_state.pending = False
if "pending_executor" not in st.session_state:
    st.session_state.pending_executor = None
if "pending_future" not in st.session_state:
    st.session_state.pending_future = None
if "pending_deadline" not in st.session_state:
    st.session_state.pending_deadline = None
if "pending_started" not in st.session_state:
    st.session_state.pending_started = None


def start_chat(label: str, prompt: str) -> None:
    st.session_state.mode_label = label
    st.session_state.system_prompt = prompt
    st.session_state.messages = [
        {"role": "assistant", "content": f"Connecting to {APP_NAME}... Welcome! How can I help you today?"}
    ]
    st.session_state.chat_ended = False
    st.session_state.page = "chat"
    st.rerun()


def back_to_mode_select() -> None:
    st.session_state.page = "mode_select"
    st.rerun()


def reset_chat() -> None:
    st.session_state.messages = [
        {"role": "assistant", "content": f"Connecting to {APP_NAME}... Welcome! How can I help you today?"}
    ]
    st.session_state.chat_ended = False
    st.session_state.pending = False
    st.session_state.pending_executor = None
    st.session_state.pending_future = None


def build_history():
    history = [SystemMessage(content=st.session_state.system_prompt)]
    for m in st.session_state.messages:
        if m["role"] == "user":
            history.append(HumanMessage(content=m["content"]))
        else:
            history.append(AIMessage(content=m["content"]))
    return history


# ══════════════════════════════════════════════════════════════
# PAGE 1 — MODE SELECTION
# ══════════════════════════════════════════════════════════════
if st.session_state.page == "mode_select":
    st.markdown(f"""
    <div class="app-title">
        <h1>{APP_EMOJI} {APP_NAME}</h1>
        <p>Choose your AI mode to begin</p>
    </div>
    """, unsafe_allow_html=True)

    if model is None:
        st.error("No MISTRAL_API_KEY found in .env — add it before starting a chat.")

    for label, prompt in MODES.items():
        if st.button(label, key=f"mode_{label}"):
            start_chat(label, prompt)

# ══════════════════════════════════════════════════════════════
# PAGE 2 — CHAT
# ══════════════════════════════════════════════════════════════
else:
    st.markdown(f"""
    <div class="app-title">
        <h1>{APP_EMOJI} {APP_NAME}</h1>
        <p>{st.session_state.mode_label}</p>
    </div>
    """, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("### Status")
        if model is None:
            st.error("No MISTRAL_API_KEY found in .env")
        else:
            st.success("Mistral API key loaded")

        st.markdown("### Mode")
        st.write(st.session_state.mode_label)

        st.markdown("---")

        if st.button("🔁 Change mode"):
            back_to_mode_select()

        if st.button("🗑️ Clear chat"):
            reset_chat()
            st.rerun()

    for msg in st.session_state.messages:
        render_bubble(msg["role"], msg["content"])

    # ────────────────────────────────────────────────────────
    # PENDING RESPONSE — poll the background call, show Stop
    # ────────────────────────────────────────────────────────
    if st.session_state.pending:
        future = st.session_state.pending_future
        elapsed = time.time() - st.session_state.pending_started
        remaining = max(0, int(st.session_state.pending_deadline - time.time()))

        # Stop control lives where the input bar normally is — not in
        # the message thread — using plain st.columns rather than CSS
        # tricks to nest it inside st.chat_input's own DOM.
        input_col, stop_col = st.columns([5, 1])
        with input_col:
            st.text_input(
                "status",
                value=f"{APP_EMOJI} Thinking... ({elapsed:.0f}s, timeout in {remaining}s)",
                disabled=True,
                label_visibility="collapsed",
            )
        with stop_col:
            stop_clicked = st.button("⏹️ Stop")

        if stop_clicked:
            # We can't force-kill the background thread, but we stop
            # waiting on it and drop its result when it eventually lands.
            reply = "⏹️ Stopped by user."
            st.session_state.messages.append({"role": "assistant", "content": reply})
            st.session_state.pending = False
            st.session_state.pending_future = None
            st.session_state.pending_executor = None
            st.rerun()

        elif future.done():
            try:
                response = future.result()
                reply = response.content
            except Exception as e:
                reply = f"⚠️ Error calling Mistral: {e}"
            st.session_state.messages.append({"role": "assistant", "content": reply})
            st.session_state.pending = False
            st.session_state.pending_future = None
            st.session_state.pending_executor = None
            st.rerun()

        elif time.time() > st.session_state.pending_deadline:
            reply = (
                f"⚠️ Request timed out after {st.session_state.pending_deadline - st.session_state.pending_started:.0f}s. "
                "Check your MISTRAL_API_KEY and network connection, or try a shorter question."
            )
            st.session_state.messages.append({"role": "assistant", "content": reply})
            st.session_state.pending = False
            st.session_state.pending_future = None
            st.session_state.pending_executor = None
            st.rerun()

        else:
            time.sleep(0.6)
            st.rerun()

    elif st.session_state.chat_ended:
        st.info("Chat ended. Use **🔁 Change mode** or **🗑️ Clear chat** in the sidebar to start again.")

    else:
        prompt = st.chat_input("Type your message... (type 'quit' to end)")

        if prompt:
            st.session_state.messages.append({"role": "user", "content": prompt})
            render_bubble("user", prompt)

            if prompt.strip().lower() == "quit":
                farewell = f"Thanks for using {APP_NAME}. Goodbye! 👋"
                st.session_state.messages.append({"role": "assistant", "content": farewell})
                render_bubble("assistant", farewell)
                st.session_state.chat_ended = True
                st.rerun()

            elif model is None:
                reply = (
                    "⚠️ No MISTRAL_API_KEY found. Add it to your .env file as "
                    "`MISTRAL_API_KEY=your_key_here`, then restart the app."
                )
                st.session_state.messages.append({"role": "assistant", "content": reply})
                render_bubble("assistant", reply)

            else:
                timeout_seconds = pick_timeout(prompt)
                executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                future = executor.submit(model.invoke, build_history())

                st.session_state.pending = True
                st.session_state.pending_executor = executor
                st.session_state.pending_future = future
                st.session_state.pending_started = time.time()
                st.session_state.pending_deadline = time.time() + timeout_seconds
                st.rerun()
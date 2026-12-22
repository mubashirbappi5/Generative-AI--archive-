import streamlit as st
from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage


MODES = {
    "Sad Mode": {
        "emoji": "😢",
        "label": "😢 Sad Mode",
        "color": "#2563eb",
        "pill_bg": "#eff6ff",
        "system_prompt": (
            "Roleplay as Eeyore, a sad crying character. "
            "Answer the user's question directly in a depressed, crying tone."
        ),
        "turn_rule": "Answer the user's question directly in a very sad, crying, depressed tone starting with *sigh...*:",
    },
    "Funny Mode": {
        "emoji": "😂",
        "label": "😂 Funny Mode",
        "color": "#d97706",
        "pill_bg": "#fffbeb",
        "system_prompt": (
            "You are a witty, playful, humorous friend. "
            "Answer the user message directly with humor and a funny remark."
        ),
        "turn_rule": "Answer the user directly in a funny, witty, playful way:",
    },
    "Angry Mode": {
        "emoji": "😡",
        "label": "😡 Angry Mode",
        "color": "#dc2626",
        "pill_bg": "#fef2f2",
        "system_prompt": (
            "Roleplay as an angry, grumpy old man. "
            "Answer the user's question directly while yelling and complaining."
        ),
        "turn_rule": "Answer the user's question directly in an angry, grumpy, yelling tone:",
    },
}


st.set_page_config(
    page_title="MoodPulse AI",
    page_icon="🎭",
    layout="centered",
)


@st.cache_resource(show_spinner="Loading Qwen model...")
def load_chat_model():
    llm = HuggingFacePipeline.from_model_id(
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        task="text-generation",
        pipeline_kwargs={
            "max_new_tokens": 128,
            "do_sample": False,
            "repetition_penalty": 1.15,
            "return_full_text": False,
        },
    )
    return ChatHuggingFace(llm=llm)


if "selected_mode" not in st.session_state:
    st.session_state.selected_mode = "Funny Mode"

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "context_message" not in st.session_state:
    st.session_state.context_message = [
        SystemMessage(content=MODES[st.session_state.selected_mode]["system_prompt"])
    ]


current_cfg = MODES[st.session_state.selected_mode]
accent = current_cfg["color"]
pill_bg = current_cfg["pill_bg"]

st.markdown(
    f"""
    <style>
    .stApp {{
        background-color: #ffffff;
        color: #0d0d0d;
    }}
    header[data-testid="stHeader"] {{
        background-color: #ffffff;
    }}
    .block-container {{
        max-width: 760px;
        padding-top: 4rem;
        padding-bottom: 6rem;
    }}
    .cgpt-topbar {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding-bottom: 0.85rem;
        margin-bottom: 1.25rem;
        border-bottom: 1px solid #e5e7eb;
    }}
    .cgpt-brand {{
        font-size: 1.2rem;
        font-weight: 700;
        color: #0d0d0d;
        letter-spacing: -0.01em;
    }}
    .cgpt-mode-tag {{
        font-size: 0.82rem;
        font-weight: 600;
        color: {accent};
        background: {pill_bg};
        padding: 0.28rem 0.85rem;
        border-radius: 999px;
        border: 1px solid {accent};
    }}
    .cgpt-empty {{
        text-align: center;
        margin-top: 16vh;
        margin-bottom: 2rem;
    }}
    .cgpt-empty h1 {{
        font-size: 1.9rem;
        font-weight: 600;
        color: #0d0d0d;
        margin-bottom: 0.4rem;
    }}
    .cgpt-empty p {{
        font-size: 0.95rem;
        color: #6b7280;
        margin: 0;
    }}
    div[data-testid="stChatMessage"] {{
        background: transparent;
        color: #0d0d0d;
        padding: 0.65rem 0.25rem;
    }}
    div[data-testid="stChatMessage"] p {{
        color: #0d0d0d;
    }}
    div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) {{
        background-color: #f4f4f4;
        border-radius: 18px;
        padding: 0.75rem 1rem;
        margin: 0.4rem 0;
    }}
    div[data-testid="stBottom"] {{
        background-color: #ffffff;
        border-top: 1px solid #e5e7eb;
        padding-top: 0.65rem;
        padding-bottom: 0.8rem;
    }}
    div[data-testid="stBottom"] > div {{
        background-color: #ffffff;
    }}
    div[data-testid="stBottom"] div[data-baseweb="select"] > div {{
        background-color: #f4f4f4;
        border: 1px solid #e5e7eb;
        border-radius: 24px;
        color: #0d0d0d;
        min-height: 46px;
    }}
    div[data-testid="stBottom"] div[data-baseweb="select"] span {{
        color: #0d0d0d !important;
    }}
    div[data-testid="stChatInput"] > div {{
        background-color: #f4f4f4 !important;
        border: 1px solid #e5e7eb !important;
        border-radius: 24px !important;
    }}
    div[data-testid="stChatInput"] textarea {{
        background-color: transparent !important;
        color: #0d0d0d !important;
    }}
    div[data-testid="stChatInput"] textarea::placeholder {{
        color: #6b7280 !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="cgpt-topbar">
        <div class="cgpt-brand">🎭 MoodPulse AI</div>
        <div class="cgpt-mode-tag">{current_cfg["label"]}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

chat_model = load_chat_model()

if not st.session_state.chat_history:
    st.markdown(
        """
        <div class="cgpt-empty">
            <h1>What's on your mind?</h1>
            <p>Select a mood from the dropdown below and start chatting.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

for role, avatar, content in st.session_state.chat_history:
    with st.chat_message(role, avatar=avatar):
        st.markdown(content)

mode_names = list(MODES.keys())

with st.bottom:
    col_mode, col_input = st.columns([1.35, 3.65], vertical_alignment="center")
    with col_mode:
        chosen_mode = st.selectbox(
            "Mood",
            options=mode_names,
            index=mode_names.index(st.session_state.selected_mode),
            format_func=lambda m: MODES[m]["label"],
            label_visibility="collapsed",
        )
    with col_input:
        prompt = st.chat_input(f"Message {current_cfg['label']}...")

if chosen_mode != st.session_state.selected_mode:
    st.session_state.selected_mode = chosen_mode
    st.session_state.context_message = [
        SystemMessage(content=MODES[chosen_mode]["system_prompt"])
    ]
    st.rerun()

if prompt:
    st.session_state.chat_history.append(("user", "🧑", prompt))
    with st.chat_message("user", avatar="🧑"):
        st.markdown(prompt)

    model_messages = list(st.session_state.context_message) + [
        HumanMessage(content=f"{prompt}\n\n({current_cfg['turn_rule']})")
    ]

    with st.chat_message("assistant", avatar=current_cfg["emoji"]):
        with st.spinner("Thinking..."):
            response = chat_model.invoke(model_messages)
        st.markdown(response.content)

    st.session_state.context_message.append(HumanMessage(content=prompt))
    st.session_state.context_message.append(AIMessage(content=response.content))
    st.session_state.chat_history.append(("assistant", current_cfg["emoji"], response.content))

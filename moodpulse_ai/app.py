import streamlit as st
from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage


MODES = {
    "Sad Mode": {
        "emoji": "😢",
        "label": "😢 Sad Mode",
        "color": "#3b82f6",
        "soft_bg": "rgba(59, 130, 246, 0.10)",
        "system_prompt": (
            "Roleplay as Eeyore, a sad crying character. "
            "Answer the user's question directly in a depressed, crying tone."
        ),
        "turn_rule": "Answer the user's question directly in a very sad, crying, depressed tone starting with *sigh...*:",
    },
    "Funny Mode": {
        "emoji": "😂",
        "label": "😂 Funny Mode",
        "color": "#f59e0b",
        "soft_bg": "rgba(245, 158, 11, 0.12)",
        "system_prompt": (
            "You are a witty, playful, humorous friend. "
            "Answer the user message directly with humor and a funny remark."
        ),
        "turn_rule": "Answer the user directly in a funny, witty, playful way:",
    },
    "Angry Mode": {
        "emoji": "😡",
        "label": "😡 Angry Mode",
        "color": "#ef4444",
        "soft_bg": "rgba(239, 68, 68, 0.10)",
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
soft_bg = current_cfg["soft_bg"]

st.markdown(
    f"""
    <style>
    .block-container {{
        max-width: 720px;
        padding-top: 2.2rem;
        padding-bottom: 2rem;
    }}
    .app-header {{
        text-align: center;
        margin-bottom: 1.1rem;
    }}
    .app-title {{
        font-size: 2.1rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        margin: 0;
    }}
    .app-subtitle {{
        font-size: 0.95rem;
        opacity: 0.72;
        margin-top: 0.25rem;
        margin-bottom: 0.75rem;
    }}
    .active-pill {{
        display: inline-block;
        padding: 0.28rem 0.85rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        color: {accent};
        background: {soft_bg};
        border: 1px solid {accent};
    }}
    div[data-testid="stSegmentedControl"] {{
        display: flex;
        justify-content: center;
        margin-bottom: 1rem;
    }}
    div[data-testid="stChatMessage"] {{
        border-radius: 14px;
        padding: 0.75rem 1rem;
        border-left: 3px solid {accent};
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="app-header">
        <div class="app-title">🎭 MoodPulse AI</div>
        <div class="app-subtitle">One chatbot, three moods — switch anytime.</div>
        <span class="active-pill">Active: {current_cfg["label"]}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

mode_names = list(MODES.keys())
chosen_mode = st.segmented_control(
    "Mode",
    options=mode_names,
    default=st.session_state.selected_mode,
    selection_mode="single",
    required=True,
    format_func=lambda m: MODES[m]["label"],
    label_visibility="collapsed",
)

if chosen_mode and chosen_mode != st.session_state.selected_mode:
    st.session_state.selected_mode = chosen_mode
    st.session_state.context_message = [
        SystemMessage(content=MODES[chosen_mode]["system_prompt"])
    ]
    st.rerun()

chat_model = load_chat_model()

for role, avatar, content in st.session_state.chat_history:
    with st.chat_message(role, avatar=avatar):
        st.markdown(content)

if prompt := st.chat_input(f"Message {current_cfg['label']}..."):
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

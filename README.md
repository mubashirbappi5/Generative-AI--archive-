# 🤖 Generative AI & LangChain Learning Repository

A hands-on repository documenting the journey from **Generative AI basics** and **LangChain model integration** (cloud APIs, local HuggingFace models, embeddings, and conversation memory) to building an interactive Streamlit web project: **🎭 MoodPulse AI**.

---

## 📁 Project Structure

```text
Generative AI/
├── chatmodels/
│   ├── test_gemini.py      # Direct Google GenAI SDK usage (gemini-3.5-flash-lite)
│   ├── chat.py             # LangChain + Google Gemini chat integration
│   ├── huggingface.py      # LangChain + HuggingFace Inference Endpoint (DeepSeek-R1)
│   ├── localmodel.py       # Running Qwen2.5-0.5B-Instruct locally via HuggingFacePipeline
│   └── chatbot.py          # Interactive CLI chatbot with conversation history
├── embeddingmodels/
│   └── embeddings.py       # Text embeddings using sentence-transformers/all-MiniLM-L6-v2
├── moodpulse_ai/
│   └── app.py              # 🎭 MoodPulse AI — ChatGPT-style Streamlit chatbot with 3 moods
├── src/
│   └── generative_ai/
│       └── __init__.py     # Package entry point
├── pyproject.toml          # Project metadata & dependencies (uv)
├── requirements.txt        # Additional LangChain & utility packages
└── README.md               # Project documentation
```

---

## 🧠 What We Learned

### 1. Direct LLM API Integration (`chatmodels/test_gemini.py`)
- Loading API keys securely from `.env` using `python-dotenv` (`GOOGLE_API_KEY`).
- Calling `google.genai.Client` directly to generate text with `gemini-3.5-flash-lite`.

### 2. LangChain Cloud Chat Models (`chatmodels/chat.py`, `chatmodels/huggingface.py`)
- **`ChatGoogleGenerativeAI`** (`langchain-google-genai`): Configuring `model`, `temperature`, and `max_tokens`, and invoking prompts with `.invoke()`.
- **`HuggingFaceEndpoint` + `ChatHuggingFace`** (`langchain-huggingface`): Connecting to hosted open-source models like `deepseek-ai/DeepSeek-R1-0528` through a unified LangChain chat interface.

### 3. Local Model Integration (`chatmodels/localmodel.py`)
- Running **`Qwen/Qwen2.5-0.5B-Instruct`** locally without external API calls using `HuggingFacePipeline.from_model_id` wrapped in `ChatHuggingFace`.
- Controlling generation behavior via `pipeline_kwargs` (`max_new_tokens`, `do_sample`, `repetition_penalty`, `return_full_text`).

### 4. Text Embeddings (`embeddingmodels/embeddings.py`)
- Converting text into normalized vector representations using `HuggingFaceEmbeddings` and `sentence-transformers/all-MiniLM-L6-v2` (`encode_kwargs={"normalize_embeddings": True}`).

### 5. Stateful CLI Chatbot (`chatmodels/chatbot.py`)
- Managing multi-turn conversation memory using `langchain_core.messages`:
  - `SystemMessage` — defines the AI's persona/behavior.
  - `HumanMessage` — stores user inputs.
  - `AIMessage` — stores model replies so the bot remembers previous turns.

---

## 🎭 Mini Project: MoodPulse AI (`moodpulse_ai/app.py`)

**MoodPulse AI** turns the local `Qwen/Qwen2.5-0.5B-Instruct` chatbot from `chatmodels/chatbot.py` into a clean, **ChatGPT-inspired Streamlit web app** with selectable moods.

### Key Features
- **3 Selectable Moods** via a dropdown (`st.selectbox`) right beside the bottom chat input:
  - `😢 Sad Mode` — Responds in a gloomy, melancholic, sighing tone.
  - `😂 Funny Mode` — Responds directly with humor and playful wit.
  - `😡 Angry Mode` — Responds in a grumpy, irritated, yelling tone.
- **ChatGPT-Style White UI**: Clean `#ffffff` light theme, `#f4f4f4` user message pills, top status bar with active mood badge, and a pinned `st.bottom` input bar.
- **Cached Local Model**: Uses `@st.cache_resource` so `Qwen/Qwen2.5-0.5B-Instruct` loads once and stays fast across interactions.
- **Instant Mode Switching**: Switching modes updates the `SystemMessage` and turn-level instruction immediately without losing the visible chat history.

---

## ⚙️ Setup & Running

### 1. Environment Setup
Create a `.env` file in the project root with your API key(s) if running cloud models:
```env
GOOGLE_API_KEY=your_google_api_key_here
```

Activate or use the virtual environment managed by `uv`:
```powershell
uv sync
```

### 2. Run Learning Scripts
```powershell
.venv\Scripts\python.exe chatmodels\test_gemini.py
.venv\Scripts\python.exe chatmodels\chat.py
.venv\Scripts\python.exe chatmodels\localmodel.py
.venv\Scripts\python.exe chatmodels\chatbot.py
.venv\Scripts\python.exe embeddingmodels\embeddings.py
```

### 3. Run MoodPulse AI (Streamlit App)
```powershell
.venv\Scripts\streamlit.exe run moodpulse_ai\app.py
```

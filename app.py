import os
import requests
import gradio as gr

# ── API Setup ─────────────────────────────────────────────────────────────────
HF_TOKEN = os.environ.get("HF_TOKEN", "")
HEADERS  = {
    "Authorization": f"Bearer {HF_TOKEN}",
    "Content-Type": "application/json",
}

# Using Mistral-7B — best free chat model on HF
API_URL = "https://router.huggingface.co/hf-inference/models/mistralai/Mistral-7B-Instruct-v0.3/v1/chat/completions"

SYSTEM_PROMPT = """You are a helpful, smart, and friendly AI assistant. 
Answer questions clearly and concisely. 
If you don't know something, say so honestly.
Be conversational and engaging."""

def chat(message, history):
    if not message.strip():
        return "", history

    # Build messages array with full history
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for user_msg, assistant_msg in history:
        messages.append({"role": "user",      "content": user_msg})
        messages.append({"role": "assistant", "content": assistant_msg})
    messages.append({"role": "user", "content": message})

    try:
        resp = requests.post(
            API_URL,
            headers=HEADERS,
            json={
                "model"      : "mistralai/Mistral-7B-Instruct-v0.3",
                "messages"   : messages,
                "max_tokens" : 1024,
                "temperature": 0.7,
            },
            timeout=60,
        )

        if resp.status_code == 503:
            reply = "⏳ Model is loading, please wait a moment and try again."
        elif resp.status_code == 401:
            reply = "❌ Invalid HF Token. Please check your Space secret HF_TOKEN."
        elif not resp.ok:
            reply = f"❌ API Error {resp.status_code}: {resp.text}"
        else:
            data  = resp.json()
            reply = data["choices"][0]["message"]["content"].strip()

    except requests.exceptions.Timeout:
        reply = "⏱️ Request timed out. Please try again."
    except Exception as e:
        reply = f"❌ Error: {str(e)}"

    history.append((message, reply))
    return "", history


def clear_chat():
    return [], []


# ── CSS ───────────────────────────────────────────────────────────────────────
css = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Syne:wght@700;800&display=swap');

* { box-sizing: border-box; margin: 0; padding: 0; }

body, .gradio-container {
    background: #0d0d0d !important;
    font-family: 'Inter', sans-serif !important;
    color: #e8e8e8 !important;
}

.gradio-container {
    max-width: 820px !important;
    margin: 0 auto !important;
    padding: 0 !important;
    min-height: 100vh !important;
}

/* ── Header ── */
.chat-header {
    padding: 28px 32px 20px;
    border-bottom: 1px solid #1f1f1f;
    display: flex;
    align-items: center;
    gap: 14px;
    background: #0d0d0d;
    position: sticky;
    top: 0;
    z-index: 10;
}

.chat-logo {
    width: 40px; height: 40px;
    background: linear-gradient(135deg, #10a37f, #1a7f64);
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 20px;
}

.chat-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.3rem;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: -0.3px;
}

.chat-subtitle {
    font-size: 0.75rem;
    color: #555;
    margin-top: 2px;
}

/* ── Chatbot bubbles ── */
.chatbot {
    background: transparent !important;
    border: none !important;
    padding: 16px 32px !important;
    min-height: 480px !important;
    max-height: 560px !important;
    overflow-y: auto !important;
}

/* User bubble */
.chatbot .message.user {
    background: #1a1a2e !important;
    border: 1px solid #2a2a4a !important;
    border-radius: 18px 18px 4px 18px !important;
    color: #e8e8ff !important;
    padding: 12px 18px !important;
    max-width: 75% !important;
    margin-left: auto !important;
    margin-bottom: 12px !important;
    font-size: 0.92rem !important;
    line-height: 1.6 !important;
}

/* Bot bubble */
.chatbot .message.bot {
    background: #141414 !important;
    border: 1px solid #222 !important;
    border-radius: 18px 18px 18px 4px !important;
    color: #e8e8e8 !important;
    padding: 12px 18px !important;
    max-width: 85% !important;
    margin-right: auto !important;
    margin-bottom: 12px !important;
    font-size: 0.92rem !important;
    line-height: 1.6 !important;
}

/* Avatar icons */
.chatbot .message.user::before  { display: none !important; }
.chatbot .message.bot::before   { display: none !important; }

/* ── Input area ── */
.input-area {
    padding: 16px 32px 24px;
    background: #0d0d0d;
    border-top: 1px solid #1a1a1a;
    position: sticky;
    bottom: 0;
}

.input-row {
    display: flex;
    gap: 10px;
    align-items: flex-end;
    background: #161616;
    border: 1px solid #2a2a2a;
    border-radius: 16px;
    padding: 8px 8px 8px 16px;
    transition: border-color 0.2s;
}

.input-row:focus-within {
    border-color: #10a37f !important;
    box-shadow: 0 0 0 3px rgba(16,163,127,0.1) !important;
}

textarea, .gr-textbox textarea {
    background: transparent !important;
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
    color: #e8e8e8 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.92rem !important;
    resize: none !important;
    padding: 6px 0 !important;
    line-height: 1.5 !important;
    flex: 1 !important;
    width: 100% !important;
}

textarea::placeholder { color: #444 !important; }

/* ── Buttons ── */
button.primary, #send-btn {
    background: #10a37f !important;
    border: none !important;
    border-radius: 10px !important;
    color: #fff !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    padding: 10px 20px !important;
    cursor: pointer !important;
    white-space: nowrap !important;
    transition: background 0.2s ease !important;
    min-width: 80px !important;
}

button.primary:hover { background: #0d8f6f !important; }

button.secondary, #clear-btn {
    background: transparent !important;
    border: 1px solid #2a2a2a !important;
    border-radius: 10px !important;
    color: #666 !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 500 !important;
    font-size: 0.85rem !important;
    padding: 8px 16px !important;
    cursor: pointer !important;
    transition: all 0.2s ease !important;
}

button.secondary:hover {
    border-color: #444 !important;
    color: #aaa !important;
}

/* ── Footer hint ── */
.chat-footer {
    text-align: center;
    padding: 10px 0 4px;
    color: #333;
    font-size: 0.75rem;
    letter-spacing: 0.2px;
}

/* ── Welcome message area ── */
.welcome-box {
    text-align: center;
    padding: 48px 32px 32px;
    color: #444;
}

.welcome-box h2 {
    font-family: 'Syne', sans-serif;
    font-size: 1.8rem;
    font-weight: 800;
    color: #fff;
    margin-bottom: 10px;
}

.welcome-box p {
    font-size: 0.9rem;
    color: #555;
    max-width: 400px;
    margin: 0 auto 28px;
    line-height: 1.6;
}

.suggestion-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    justify-content: center;
    margin-top: 16px;
}

.chip {
    background: #161616;
    border: 1px solid #2a2a2a;
    border-radius: 20px;
    padding: 8px 16px;
    font-size: 0.82rem;
    color: #888;
    cursor: pointer;
    transition: all 0.2s;
}

.chip:hover {
    border-color: #10a37f;
    color: #10a37f;
    background: rgba(16,163,127,0.05);
}

/* scrollbar */
.chatbot::-webkit-scrollbar { width: 4px; }
.chatbot::-webkit-scrollbar-track { background: transparent; }
.chatbot::-webkit-scrollbar-thumb { background: #2a2a2a; border-radius: 4px; }

/* hide gradio label on chatbot */
.chatbot > .label { display: none !important; }
"""

# ── UI ────────────────────────────────────────────────────────────────────────
with gr.Blocks(css=css, title="AI Chat Assistant") as demo:

    gr.HTML("""
    <div class="chat-header">
        <div class="chat-logo">🤖</div>
        <div>
            <div class="chat-title">AI Chat Assistant</div>
            <div class="chat-subtitle">Powered by Mistral-7B · HF Inference API</div>
        </div>
    </div>
    """)

    # Welcome screen shown before first message
    welcome = gr.HTML("""
    <div class="welcome-box">
        <h2>How can I help you?</h2>
        <p>Ask me anything — I can explain concepts, write code, summarize topics, answer questions, and much more.</p>
        <div class="suggestion-chips">
            <div class="chip">💡 Explain machine learning</div>
            <div class="chip">🐍 Write a Python function</div>
            <div class="chip">📝 Summarize a topic</div>
            <div class="chip">🔍 Answer a question</div>
        </div>
    </div>
    """, visible=True)

    chatbot = gr.Chatbot(
        value=[],
        elem_classes=["chatbot"],
        show_label=False,
        bubble_full_width=False,
        height=520,
    )

    with gr.Column(elem_classes=["input-area"]):
        with gr.Row(elem_classes=["input-row"]):
            msg = gr.Textbox(
                placeholder="Message AI Assistant…",
                show_label=False,
                lines=1,
                max_lines=6,
                scale=9,
                container=False,
            )
            send_btn = gr.Button("Send ↑", variant="primary", scale=1, elem_id="send-btn")

        with gr.Row():
            clear_btn = gr.Button("🗑️ Clear chat", variant="secondary", elem_id="clear-btn")

        gr.HTML('<div class="chat-footer">AI can make mistakes. Verify important information.</div>')

    # ── State & Events ─────────────────────────────────────────────────────────
    state = gr.State([])

    def on_submit(message, history):
        if not message.strip():
            return "", history, gr.update(visible=True)
        empty, new_history = chat(message, history)
        show_welcome = len(new_history) == 0
        return empty, new_history, gr.update(visible=show_welcome)

    def on_clear():
        return [], [], gr.update(visible=True)

    send_btn.click(
        on_submit,
        inputs=[msg, state],
        outputs=[msg, chatbot, welcome],
    )

    msg.submit(
        on_submit,
        inputs=[msg, state],
        outputs=[msg, chatbot, welcome],
    )

    clear_btn.click(
        on_clear,
        outputs=[state, chatbot, welcome],
    )

demo.launch()
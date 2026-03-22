import os
import requests
import gradio as gr

# ── API Setup ─────────────────────────────────────────────────────────────────
HF_TOKEN = os.environ.get("HF_TOKEN", "")
HEADERS  = {
    "Authorization": f"Bearer {HF_TOKEN}",
    "Content-Type": "application/json",
}

API_URL = "https://router.huggingface.co/hf-inference/models/mistralai/Mistral-7B-Instruct-v0.3/v1/chat/completions"

SYSTEM_PROMPT = """You are a helpful, smart, and friendly AI assistant.
Answer questions clearly and concisely.
If you don't know something, say so honestly.
Be conversational and engaging."""

def chat(message, history):
    if not message.strip():
        return "", history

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
            reply = "⏳ Model is loading, please wait 20 seconds and try again."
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


# ── CSS ───────────────────────────────────────────────────────────────────────
css = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Syne:wght@700;800&display=swap');

* { box-sizing: border-box; }

body, .gradio-container {
    background: #0d0d0d !important;
    font-family: 'Inter', sans-serif !important;
    color: #e8e8e8 !important;
}

.gradio-container {
    max-width: 820px !important;
    margin: 0 auto !important;
    padding: 0 !important;
}

.chat-header {
    padding: 24px 32px 18px;
    border-bottom: 1px solid #1f1f1f;
    display: flex;
    align-items: center;
    gap: 14px;
    background: #0d0d0d;
}

.chat-logo {
    width: 42px; height: 42px;
    background: linear-gradient(135deg, #10a37f, #0d8f6f);
    border-radius: 12px;
    display: flex; align-items: center; justify-content: center;
    font-size: 22px;
}

.chat-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.25rem;
    font-weight: 800;
    color: #ffffff;
}

.chat-subtitle {
    font-size: 0.73rem;
    color: #444;
    margin-top: 2px;
}

.welcome-box {
    text-align: center;
    padding: 40px 32px 24px;
}

.welcome-box h2 {
    font-family: 'Syne', sans-serif;
    font-size: 1.7rem;
    font-weight: 800;
    color: #fff;
    margin-bottom: 10px;
}

.welcome-box p {
    font-size: 0.88rem;
    color: #555;
    max-width: 400px;
    margin: 0 auto;
    line-height: 1.6;
}

/* Chatbot window */
.chatbot {
    background: transparent !important;
    border: none !important;
    padding: 8px 24px !important;
}

/* Messages */
.chatbot .message {
    font-size: 0.91rem !important;
    line-height: 1.65 !important;
    padding: 12px 16px !important;
    border-radius: 14px !important;
    margin-bottom: 10px !important;
    max-width: 82% !important;
}

.chatbot .message.user {
    background: #1a1a2e !important;
    border: 1px solid #2a2a4a !important;
    color: #e0e0ff !important;
    margin-left: auto !important;
    border-radius: 16px 16px 4px 16px !important;
}

.chatbot .message.bot {
    background: #141414 !important;
    border: 1px solid #222 !important;
    color: #e8e8e8 !important;
    margin-right: auto !important;
    border-radius: 16px 16px 16px 4px !important;
}

/* Input */
textarea, .gr-textbox textarea {
    background: #161616 !important;
    border: 1px solid #2a2a2a !important;
    border-radius: 12px !important;
    color: #e8e8e8 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.91rem !important;
    padding: 12px 16px !important;
}

textarea:focus {
    border-color: #10a37f !important;
    outline: none !important;
    box-shadow: 0 0 0 3px rgba(16,163,127,0.12) !important;
}

textarea::placeholder { color: #444 !important; }

label span {
    color: #555 !important;
    font-size: 0.78rem !important;
    letter-spacing: 0.4px !important;
    text-transform: uppercase !important;
}

/* Buttons */
button.primary {
    background: #10a37f !important;
    border: none !important;
    border-radius: 10px !important;
    color: #fff !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    padding: 11px 24px !important;
    cursor: pointer !important;
    transition: background 0.2s !important;
}

button.primary:hover { background: #0d8f6f !important; }

button.secondary {
    background: transparent !important;
    border: 1px solid #252525 !important;
    border-radius: 10px !important;
    color: #555 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.85rem !important;
    padding: 10px 20px !important;
    cursor: pointer !important;
    transition: all 0.2s !important;
}

button.secondary:hover {
    border-color: #404040 !important;
    color: #888 !important;
}

.chat-footer {
    text-align: center;
    padding: 8px 0 2px;
    color: #2a2a2a;
    font-size: 0.73rem;
}

/* scrollbar */
.chatbot::-webkit-scrollbar { width: 4px; }
.chatbot::-webkit-scrollbar-track { background: transparent; }
.chatbot::-webkit-scrollbar-thumb { background: #222; border-radius: 4px; }
"""

# ── UI ────────────────────────────────────────────────────────────────────────
with gr.Blocks(title="AI Chat Assistant") as demo:

    gr.HTML("""
    <div class="chat-header">
        <div class="chat-logo">🤖</div>
        <div>
            <div class="chat-title">AI Chat Assistant</div>
            <div class="chat-subtitle">Powered by Mistral-7B · HF Inference API</div>
        </div>
    </div>
    <div class="welcome-box">
        <h2>How can I help you?</h2>
        <p>Ask me anything — explain concepts, write code, answer questions, summarize topics and much more.</p>
    </div>
    """)

    # ✅ Gradio 6.0 compatible — removed bubble_full_width
    chatbot = gr.Chatbot(
        value=[],
        elem_classes=["chatbot"],
        show_label=False,
        height=480,
    )

    state = gr.State([])

    with gr.Row():
        msg = gr.Textbox(
            placeholder="Message AI Assistant…  (press Enter to send)",
            show_label=False,
            lines=2,
            scale=5,
        )

    with gr.Row():
        send_btn  = gr.Button("Send ↑",       variant="primary",   scale=2)
        clear_btn = gr.Button("🗑️ Clear chat", variant="secondary", scale=1)

    gr.HTML('<div class="chat-footer">AI can make mistakes. Verify important information.</div>')

    # ── Events ────────────────────────────────────────────────────────────────
    def on_submit(message, history):
        return chat(message, history)

    def on_clear():
        return [], []

    send_btn.click(on_submit,  inputs=[msg, state], outputs=[msg, chatbot])
    msg.submit(on_submit,      inputs=[msg, state], outputs=[msg, chatbot])
    clear_btn.click(on_clear,  outputs=[state, chatbot])

# ✅ Gradio 6.0 — css passed to launch() not Blocks()
demo.launch(css=css)
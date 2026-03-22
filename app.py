import gradio as gr
from transformers import pipeline

# ── Load all models ──────────────────────────────────────────────────────────
sentiment_model   = pipeline("sentiment-analysis")
summarizer_model  = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
qa_model          = pipeline("question-answering", model="deepset/roberta-base-squad2")
translator_model  = pipeline("translation_en_to_fr", model="Helsinki-NLP/opus-mt-en-fr")
emotion_model     = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base", top_k=None)

# ── Feature functions ─────────────────────────────────────────────────────────

def analyze_sentiment(text):
    if not text.strip():
        return "⚠️ Please enter some text."
    result = sentiment_model(text)[0]
    label = result['label']
    score = round(result['score'] * 100, 1)
    emoji = "🟢" if label == "POSITIVE" else "🔴"
    return f"{emoji} **{label}**\nConfidence: {score}%"

def summarize_text(text):
    if not text.strip():
        return "⚠️ Please enter some text."
    word_count = len(text.split())
    if word_count < 30:
        return "⚠️ Please enter at least 30 words for summarization."
    max_len = min(120, word_count // 2)
    min_len = min(30, max_len - 10)
    result = summarizer_model(text, max_length=max_len, min_length=min_len, do_sample=False)
    return f"📝 **Summary:**\n\n{result[0]['summary_text']}"

def answer_question(context, question):
    if not context.strip() or not question.strip():
        return "⚠️ Please provide both a context paragraph and a question."
    result = qa_model(question=question, context=context)
    score = round(result['score'] * 100, 1)
    return f"💡 **Answer:** {result['answer']}\n\nConfidence: {score}%"

def translate_text(text):
    if not text.strip():
        return "⚠️ Please enter some text."
    result = translator_model(text, max_length=512)
    return f"🇫🇷 **French Translation:**\n\n{result[0]['translation_text']}"

def detect_emotion(text):
    if not text.strip():
        return "⚠️ Please enter some text."
    results = emotion_model(text)[0]
    sorted_emotions = sorted(results, key=lambda x: x['score'], reverse=True)
    emoji_map = {
        "joy": "😄", "sadness": "😢", "anger": "😠",
        "fear": "😨", "surprise": "😲", "disgust": "🤢", "neutral": "😐"
    }
    top = sorted_emotions[0]
    top_emoji = emoji_map.get(top['label'].lower(), "🎭")
    output = f"{top_emoji} **Dominant Emotion: {top['label'].upper()}**\n\n**All Emotions:**\n"
    for e in sorted_emotions:
        bar_len = int(e['score'] * 20)
        bar = "█" * bar_len + "░" * (20 - bar_len)
        emo_emoji = emoji_map.get(e['label'].lower(), "🎭")
        output += f"\n{emo_emoji} {e['label'].capitalize():<10} [{bar}] {round(e['score']*100,1)}%"
    return output

# ── Custom CSS ────────────────────────────────────────────────────────────────
css = """
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

* { box-sizing: border-box; }

body, .gradio-container {
    background: #0a0a0f !important;
    font-family: 'Space Grotesk', sans-serif !important;
}

.gradio-container {
    max-width: 900px !important;
    margin: 0 auto !important;
    padding: 24px !important;
}

/* Header */
.app-header {
    text-align: center;
    padding: 40px 20px 32px;
    border-bottom: 1px solid #1e1e2e;
    margin-bottom: 32px;
}

.app-title {
    font-size: 2.4rem;
    font-weight: 700;
    background: linear-gradient(135deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -0.5px;
    margin-bottom: 8px;
}

.app-subtitle {
    color: #6b7280;
    font-size: 0.95rem;
    letter-spacing: 0.3px;
}

/* Tabs */
.tab-nav {
    background: #111118 !important;
    border: 1px solid #1e1e2e !important;
    border-radius: 12px !important;
    padding: 4px !important;
    gap: 4px !important;
}

.tab-nav button {
    border-radius: 8px !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 500 !important;
    font-size: 0.85rem !important;
    color: #6b7280 !important;
    padding: 8px 14px !important;
    transition: all 0.2s ease !important;
    border: none !important;
    background: transparent !important;
}

.tab-nav button.selected {
    background: linear-gradient(135deg, #7c3aed, #2563eb) !important;
    color: #ffffff !important;
}

/* Input & Output boxes */
.gr-textbox, textarea, input[type="text"] {
    background: #111118 !important;
    border: 1px solid #1e1e2e !important;
    border-radius: 10px !important;
    color: #e2e8f0 !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 0.9rem !important;
    padding: 12px 14px !important;
    transition: border-color 0.2s ease !important;
}

textarea:focus, input[type="text"]:focus {
    border-color: #7c3aed !important;
    outline: none !important;
    box-shadow: 0 0 0 3px rgba(124, 58, 237, 0.15) !important;
}

/* Labels */
label span, .gr-block label {
    color: #9ca3af !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.5px !important;
    text-transform: uppercase !important;
}

/* Buttons */
button.primary, .gr-button-primary {
    background: linear-gradient(135deg, #7c3aed, #2563eb) !important;
    border: none !important;
    border-radius: 10px !important;
    color: #fff !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    padding: 12px 24px !important;
    cursor: pointer !important;
    transition: opacity 0.2s ease, transform 0.1s ease !important;
}

button.primary:hover {
    opacity: 0.9 !important;
    transform: translateY(-1px) !important;
}

button.secondary, .gr-button-secondary {
    background: #1e1e2e !important;
    border: 1px solid #2d2d3d !important;
    border-radius: 10px !important;
    color: #9ca3af !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 500 !important;
    font-size: 0.9rem !important;
}

/* Output markdown */
.gr-markdown, .prose {
    background: #111118 !important;
    border: 1px solid #1e1e2e !important;
    border-radius: 10px !important;
    padding: 16px !important;
    color: #e2e8f0 !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 0.92rem !important;
    line-height: 1.7 !important;
    min-height: 80px;
}

/* Feature cards */
.feature-card {
    background: #111118;
    border: 1px solid #1e1e2e;
    border-radius: 14px;
    padding: 24px;
}
"""

# ── Build UI ──────────────────────────────────────────────────────────────────
with gr.Blocks(css=css, title="🎓 AI LMS Assistant") as demo:

    gr.HTML("""
    <div class="app-header">
        <div class="app-title">🎓 AI LMS Assistant</div>
        <div class="app-subtitle">5 powerful AI tools — sentiment · summarization · Q&A · translation · emotion</div>
    </div>
    """)

    with gr.Tabs():

        # ── Tab 1: Sentiment ──────────────────────────────────────────────────
        with gr.Tab("😊 Sentiment"):
            gr.HTML("<div class='feature-card'>")
            gr.Markdown("### Sentiment Analysis\nDetect whether your text is **positive** or **negative**.")
            s_input  = gr.Textbox(lines=4, placeholder="Type any sentence, review, or feedback here…", label="Your Text")
            s_output = gr.Markdown(label="Result")
            with gr.Row():
                s_clear  = gr.Button("Clear", variant="secondary")
                s_submit = gr.Button("Analyze →", variant="primary")
            gr.HTML("</div>")
            s_submit.click(analyze_sentiment, inputs=s_input, outputs=s_output)
            s_clear.click(lambda: ("", ""), outputs=[s_input, s_output])

        # ── Tab 2: Summarization ──────────────────────────────────────────────
        with gr.Tab("📝 Summarize"):
            gr.HTML("<div class='feature-card'>")
            gr.Markdown("### Text Summarization\nPaste a long paragraph or article and get a **concise summary**.")
            sum_input  = gr.Textbox(lines=7, placeholder="Paste a long paragraph or article (30+ words)…", label="Long Text")
            sum_output = gr.Markdown(label="Summary")
            with gr.Row():
                sum_clear  = gr.Button("Clear", variant="secondary")
                sum_submit = gr.Button("Summarize →", variant="primary")
            gr.HTML("</div>")
            sum_submit.click(summarize_text, inputs=sum_input, outputs=sum_output)
            sum_clear.click(lambda: ("", ""), outputs=[sum_input, sum_output])

        # ── Tab 3: Question Answering ─────────────────────────────────────────
        with gr.Tab("💡 Q&A"):
            gr.HTML("<div class='feature-card'>")
            gr.Markdown("### Question Answering\nProvide a **context paragraph** and ask a question — the AI finds the answer.")
            qa_context   = gr.Textbox(lines=5, placeholder="Paste a paragraph that contains the answer…", label="Context Paragraph")
            qa_question  = gr.Textbox(lines=2, placeholder="What do you want to know from the paragraph?", label="Your Question")
            qa_output    = gr.Markdown(label="Answer")
            with gr.Row():
                qa_clear  = gr.Button("Clear", variant="secondary")
                qa_submit = gr.Button("Find Answer →", variant="primary")
            gr.HTML("</div>")
            qa_submit.click(answer_question, inputs=[qa_context, qa_question], outputs=qa_output)
            qa_clear.click(lambda: ("", "", ""), outputs=[qa_context, qa_question, qa_output])

        # ── Tab 4: Translation ────────────────────────────────────────────────
        with gr.Tab("🌐 Translate"):
            gr.HTML("<div class='feature-card'>")
            gr.Markdown("### English → French Translation\nTranslate any English text to **French** instantly.")
            t_input  = gr.Textbox(lines=4, placeholder="Type your English text here…", label="English Text")
            t_output = gr.Markdown(label="French Translation")
            with gr.Row():
                t_clear  = gr.Button("Clear", variant="secondary")
                t_submit = gr.Button("Translate →", variant="primary")
            gr.HTML("</div>")
            t_submit.click(translate_text, inputs=t_input, outputs=t_output)
            t_clear.click(lambda: ("", ""), outputs=[t_input, t_output])

        # ── Tab 5: Emotion Detection ──────────────────────────────────────────
        with gr.Tab("🎭 Emotions"):
            gr.HTML("<div class='feature-card'>")
            gr.Markdown("### Emotion Detection\nDetect **7 emotions** — joy, sadness, anger, fear, surprise, disgust, neutral.")
            e_input  = gr.Textbox(lines=4, placeholder="Describe how you feel or write any expressive text…", label="Your Text")
            e_output = gr.Markdown(label="Emotion Breakdown")
            with gr.Row():
                e_clear  = gr.Button("Clear", variant="secondary")
                e_submit = gr.Button("Detect Emotion →", variant="primary")
            gr.HTML("</div>")
            e_submit.click(detect_emotion, inputs=e_input, outputs=e_output)
            e_clear.click(lambda: ("", ""), outputs=[e_input, e_output])

    gr.HTML("""
    <div style="text-align:center; padding: 24px 0 8px; color: #374151; font-size: 0.8rem;">
        Built with 🤗 Transformers · Gradio · by Deekshav543
    </div>
    """)

demo.launch()
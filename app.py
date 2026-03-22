import gradio as gr
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForQuestionAnswering,
    BartForConditionalGeneration,
    BartTokenizer,
    MarianMTModel,
    MarianTokenizer,
    pipeline,
)
import torch

# ─────────────────────────────────────────────────────────────────────────────
# Load ALL models directly — no pipeline task name strings (they are broken
# in this version of transformers). Only "sentiment-analysis" and
# "text-classification" are used as pipeline shortcuts because they work.
# ─────────────────────────────────────────────────────────────────────────────

# 1. Sentiment  ── pipeline("sentiment-analysis") IS supported ✅
sentiment_pipe = pipeline("sentiment-analysis")

# 2. Summarization  ── load BART directly
print("Loading summarizer…")
bart_tok   = BartTokenizer.from_pretrained("facebook/bart-large-cnn")
bart_model = BartForConditionalGeneration.from_pretrained("facebook/bart-large-cnn")

# 3. Q&A  ── load RoBERTa directly (pipeline("question-answering") is broken)
print("Loading Q&A model…")
qa_tok   = AutoTokenizer.from_pretrained("deepset/roberta-base-squad2")
qa_model = AutoModelForQuestionAnswering.from_pretrained("deepset/roberta-base-squad2")

# 4. Translation  ── load MarianMT directly
print("Loading translator…")
mt_tok   = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-fr")
mt_model = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-en-fr")

# 5. Emotion  ── pipeline("text-classification") IS supported ✅
print("Loading emotion model…")
emotion_pipe = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    top_k=None,
)

print("✅ All models loaded!")

# ─────────────────────────────────────────────────────────────────────────────
# Feature functions
# ─────────────────────────────────────────────────────────────────────────────

def analyze_sentiment(text):
    if not text.strip():
        return "⚠️ Please enter some text."
    result = sentiment_pipe(text[:512])[0]
    label  = result["label"]
    score  = round(result["score"] * 100, 1)
    emoji  = "🟢" if label == "POSITIVE" else "🔴"
    return f"{emoji} **{label}**\n\nConfidence: {score}%"


def summarize_text(text):
    if not text.strip():
        return "⚠️ Please enter some text."
    if len(text.split()) < 30:
        return "⚠️ Please enter at least 30 words for summarization."
    inputs  = bart_tok(text, return_tensors="pt", max_length=1024, truncation=True)
    ids     = bart_model.generate(
        inputs["input_ids"],
        max_length=120, min_length=30,
        length_penalty=2.0, num_beams=4, early_stopping=True,
    )
    summary = bart_tok.decode(ids[0], skip_special_tokens=True)
    return f"📝 **Summary:**\n\n{summary}"


def answer_question(context, question):
    if not context.strip() or not question.strip():
        return "⚠️ Please provide both a context paragraph and a question."
    inputs = qa_tok(
        question, context,
        return_tensors="pt", truncation=True, max_length=512,
    )
    with torch.no_grad():
        outputs = qa_model(**inputs)
    start = torch.argmax(outputs.start_logits)
    end   = torch.argmax(outputs.end_logits) + 1
    tokens = inputs["input_ids"][0][start:end]
    answer = qa_tok.decode(tokens, skip_special_tokens=True)
    if not answer.strip():
        return "❓ Couldn't find a clear answer. Try rephrasing your question."
    return f"💡 **Answer:** {answer}"


def translate_text(text):
    if not text.strip():
        return "⚠️ Please enter some text."
    inputs     = mt_tok(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
    translated = mt_model.generate(**inputs)
    result     = mt_tok.decode(translated[0], skip_special_tokens=True)
    return f"🇫🇷 **French Translation:**\n\n{result}"


def detect_emotion(text):
    if not text.strip():
        return "⚠️ Please enter some text."
    results = emotion_pipe(text[:512])[0]
    sorted_e = sorted(results, key=lambda x: x["score"], reverse=True)
    emoji_map = {
        "joy": "😄", "sadness": "😢", "anger": "😠",
        "fear": "😨", "surprise": "😲", "disgust": "🤢", "neutral": "😐",
    }
    top    = sorted_e[0]
    t_emo  = emoji_map.get(top["label"].lower(), "🎭")
    output = f"{t_emo} **Dominant Emotion: {top['label'].upper()}**\n\n**All Emotions:**\n"
    for e in sorted_e:
        bar = "█" * int(e["score"] * 20) + "░" * (20 - int(e["score"] * 20))
        em  = emoji_map.get(e["label"].lower(), "🎭")
        output += f"\n{em} {e['label'].capitalize():<10} [{bar}] {round(e['score']*100,1)}%"
    return output


# ─────────────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────────────
css = """
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&display=swap');
* { box-sizing: border-box; }
body, .gradio-container {
    background: #0a0a0f !important;
    font-family: 'Space Grotesk', sans-serif !important;
}
.gradio-container { max-width: 900px !important; margin: 0 auto !important; padding: 24px !important; }
.app-header { text-align: center; padding: 40px 20px 32px; border-bottom: 1px solid #1e1e2e; margin-bottom: 32px; }
.app-title {
    font-size: 2.4rem; font-weight: 700;
    background: linear-gradient(135deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text; letter-spacing: -0.5px; margin-bottom: 8px;
}
.app-subtitle { color: #6b7280; font-size: 0.95rem; }
.tab-nav { background: #111118 !important; border: 1px solid #1e1e2e !important; border-radius: 12px !important; padding: 4px !important; }
.tab-nav button { border-radius: 8px !important; font-family: 'Space Grotesk', sans-serif !important; font-weight: 500 !important; font-size: 0.85rem !important; color: #6b7280 !important; padding: 8px 14px !important; border: none !important; background: transparent !important; transition: all 0.2s ease !important; }
.tab-nav button.selected { background: linear-gradient(135deg, #7c3aed, #2563eb) !important; color: #fff !important; }
.gr-textbox, textarea, input[type="text"] { background: #111118 !important; border: 1px solid #1e1e2e !important; border-radius: 10px !important; color: #e2e8f0 !important; font-family: 'Space Grotesk', sans-serif !important; font-size: 0.9rem !important; padding: 12px 14px !important; }
textarea:focus, input[type="text"]:focus { border-color: #7c3aed !important; outline: none !important; box-shadow: 0 0 0 3px rgba(124,58,237,0.15) !important; }
label span { color: #9ca3af !important; font-size: 0.8rem !important; font-weight: 500 !important; letter-spacing: 0.5px !important; text-transform: uppercase !important; }
button.primary { background: linear-gradient(135deg, #7c3aed, #2563eb) !important; border: none !important; border-radius: 10px !important; color: #fff !important; font-family: 'Space Grotesk', sans-serif !important; font-weight: 600 !important; font-size: 0.9rem !important; padding: 12px 24px !important; cursor: pointer !important; }
button.secondary { background: #1e1e2e !important; border: 1px solid #2d2d3d !important; border-radius: 10px !important; color: #9ca3af !important; font-family: 'Space Grotesk', sans-serif !important; font-weight: 500 !important; font-size: 0.9rem !important; }
.gr-markdown, .prose { background: #111118 !important; border: 1px solid #1e1e2e !important; border-radius: 10px !important; padding: 16px !important; color: #e2e8f0 !important; font-family: 'Space Grotesk', sans-serif !important; font-size: 0.92rem !important; line-height: 1.7 !important; min-height: 80px; }
"""

# ─────────────────────────────────────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────────────────────────────────────
with gr.Blocks(css=css, title="🎓 AI LMS Assistant") as demo:

    gr.HTML("""
    <div class="app-header">
        <div class="app-title">🎓 AI LMS Assistant</div>
        <div class="app-subtitle">5 powerful AI tools — sentiment · summarization · Q&A · translation · emotion</div>
    </div>
    """)

    with gr.Tabs():

        with gr.Tab("😊 Sentiment"):
            gr.Markdown("### Sentiment Analysis\nDetect whether text is **positive** or **negative**.")
            s_in  = gr.Textbox(lines=4, placeholder="Type any sentence, review, or feedback…", label="Your Text")
            s_out = gr.Markdown(label="Result")
            with gr.Row():
                gr.Button("Clear", variant="secondary").click(lambda: ("", ""), outputs=[s_in, s_out])
                gr.Button("Analyze →", variant="primary").click(analyze_sentiment, s_in, s_out)

        with gr.Tab("📝 Summarize"):
            gr.Markdown("### Text Summarization\nPaste a long paragraph and get a **concise summary**.")
            sm_in  = gr.Textbox(lines=7, placeholder="Paste a long paragraph (30+ words)…", label="Long Text")
            sm_out = gr.Markdown(label="Summary")
            with gr.Row():
                gr.Button("Clear", variant="secondary").click(lambda: ("", ""), outputs=[sm_in, sm_out])
                gr.Button("Summarize →", variant="primary").click(summarize_text, sm_in, sm_out)

        with gr.Tab("💡 Q&A"):
            gr.Markdown("### Question Answering\nPaste a paragraph and ask a question from it.")
            qa_ctx = gr.Textbox(lines=5, placeholder="Paste a paragraph that contains the answer…", label="Context Paragraph")
            qa_q   = gr.Textbox(lines=2, placeholder="What do you want to know?", label="Your Question")
            qa_out = gr.Markdown(label="Answer")
            with gr.Row():
                gr.Button("Clear", variant="secondary").click(lambda: ("", "", ""), outputs=[qa_ctx, qa_q, qa_out])
                gr.Button("Find Answer →", variant="primary").click(answer_question, [qa_ctx, qa_q], qa_out)

        with gr.Tab("🌐 Translate"):
            gr.Markdown("### English → French Translation")
            t_in  = gr.Textbox(lines=4, placeholder="Type your English text here…", label="English Text")
            t_out = gr.Markdown(label="French Translation")
            with gr.Row():
                gr.Button("Clear", variant="secondary").click(lambda: ("", ""), outputs=[t_in, t_out])
                gr.Button("Translate →", variant="primary").click(translate_text, t_in, t_out)

        with gr.Tab("🎭 Emotions"):
            gr.Markdown("### Emotion Detection\nDetect **7 emotions** — joy, sadness, anger, fear, surprise, disgust, neutral.")
            e_in  = gr.Textbox(lines=4, placeholder="Describe how you feel or write any expressive text…", label="Your Text")
            e_out = gr.Markdown(label="Emotion Breakdown")
            with gr.Row():
                gr.Button("Clear", variant="secondary").click(lambda: ("", ""), outputs=[e_in, e_out])
                gr.Button("Detect Emotion →", variant="primary").click(detect_emotion, e_in, e_out)

    gr.HTML("""
    <div style="text-align:center;padding:24px 0 8px;color:#374151;font-size:0.8rem;">
        Built with 🤗 Transformers · Gradio · by Deekshav543
    </div>
    """)

demo.launch()
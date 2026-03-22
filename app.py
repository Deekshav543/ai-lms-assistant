import gradio as gr
from transformers import pipeline

sentiment = pipeline("sentiment-analysis")

def ai_assistant(text):
    result = sentiment(text)[0]
    return f"Sentiment: {result['label']} (Confidence: {round(result['score'],2)})"

interface = gr.Interface(
    fn=ai_assistant,
    inputs=gr.Textbox(lines=3, placeholder="Enter your text..."),
    outputs="text",
    title="🎓 AI LMS Assistant",
    description="Simple AI tool for sentiment analysis"
)

interface.launch()
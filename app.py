
import streamlit as st
import re
from collections import defaultdict, Counter
from datetime import datetime

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="WordWise AI",
    page_icon="✨",
    layout="wide"
)

# ---------------- MODEL CONFIGURATION ----------------

CONTEXT_WINDOW = 20

# Small starter training corpus.
# Later, we can replace this with a much larger dataset.

TRAINING_TEXT = [
    "artificial intelligence is changing the world",
    "artificial intelligence helps people solve problems",
    "artificial intelligence is transforming education",
    "artificial intelligence can improve healthcare",
    "machine learning is a branch of artificial intelligence",
    "machine learning helps computers learn from data",
    "machine learning models recognize patterns",
    "deep learning uses neural networks",
    "deep learning helps computers understand complex data",
    "natural language processing helps computers understand human language",
    "natural language processing is used in chatbots",
    "natural language processing analyzes text data",
    "neural networks learn from training data",
    "neural networks are inspired by the human brain",
    "data science helps organizations make decisions",
    "data analysis helps us understand information",
    "technology is changing the future",
    "technology makes communication easier",
    "the future of technology is exciting",
    "the future of artificial intelligence is promising",
    "students learn programming to build applications",
    "students use technology for learning",
    "programming helps us create software",
    "python is a popular programming language",
    "python is widely used in machine learning",
    "i am learning artificial intelligence",
    "i love learning new technologies",
    "hello world welcome to wordwise ai",
    "computers process information using algorithms",
    "language models predict the next word",
    "language models learn patterns from text",
    "context helps language models predict words",
    "the model uses previous words to predict the next word",
    "word prediction is useful for text generation",
    "education can benefit from artificial intelligence"
]

# ---------------- TOKENIZATION ----------------

def tokenize(text):
    return re.findall(r"[a-zA-Z']+", text.lower())


# ---------------- TRAIN N-GRAM MODEL ----------------

def train_model(sentences):
    model = defaultdict(Counter)
    vocabulary = set()

    for sentence in sentences:
        tokens = tokenize(sentence)
        vocabulary.update(tokens)

        for size in range(1, min(CONTEXT_WINDOW, len(tokens)) + 1):

            for i in range(len(tokens) - size):

                context = tuple(tokens[i:i + size])
                next_word = tokens[i + size]

                model[context][next_word] += 1

    return model, vocabulary


ngram_model, vocabulary = train_model(TRAINING_TEXT)


# ---------------- PREDICTION ENGINE ----------------

def predict_next(text):

    tokens = tokenize(text)

    if not tokens:
        return [], [], 0

    # Use only the last 20 words as context
    context = tokens[-CONTEXT_WINDOW:]

    # Find the longest available matching context
    for size in range(len(context), 0, -1):

        current_context = tuple(context[-size:])

        if current_context in ngram_model:

            predictions = ngram_model[current_context]

            suggestions = [
                word for word, count
                in predictions.most_common(3)
            ]

            return suggestions, list(current_context), len(context)

    # Fallback: most common words following any context
    fallback = Counter()

    for counts in ngram_model.values():
        fallback.update(counts)

    suggestions = [
        word for word, count in fallback.most_common(3)
    ]

    return suggestions, [], len(context)


# ---------------- SESSION STATE ----------------

defaults = {
    "input_text": "",
    "predictions": [],
    "matched_context": [],
    "context_length": 0,
    "has_prediction": False,
    "prediction_error": "",
    "history": []
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ---------------- CALLBACKS ----------------

def set_example(example):
    st.session_state.input_text = example
    st.session_state.has_prediction = False
    st.session_state.prediction_error = ""


def clear_text():
    st.session_state.input_text = ""
    st.session_state.predictions = []
    st.session_state.matched_context = []
    st.session_state.context_length = 0
    st.session_state.has_prediction = False
    st.session_state.prediction_error = ""


def run_prediction():
    text = st.session_state.input_text.strip()

    if not text:
        st.session_state.has_prediction = False
        st.session_state.prediction_error = (
            "Please enter a sentence first."
        )
        return

    suggestions, matched, context_length = predict_next(text)

    st.session_state.predictions = suggestions
    st.session_state.matched_context = matched
    st.session_state.context_length = context_length
    st.session_state.has_prediction = True
    st.session_state.prediction_error = ""

    st.session_state.history.insert(0, {
        "text": text,
        "suggestions": suggestions,
        "time": datetime.now().strftime("%H:%M:%S")
    })


def select_prediction(word):
    current = st.session_state.input_text.rstrip()

    st.session_state.input_text = current + " " + word
    st.session_state.has_prediction = False
    st.session_state.prediction_error = ""


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background: #101323;
    color: white;
}

h1 {
    color: #c4b5fd;
    text-align: center;
}

.subtitle {
    text-align: center;
    color: #aaa;
    font-size: 16px;
}

.stTextArea textarea {
    background: #20243a;
    color: white;
    border: 1px solid #777;
    border-radius: 12px;
}

.stButton button {
    background: #8b5cf6;
    color: white;
    border-radius: 10px;
    border: 0;
    width: 100%;
    font-weight: 600;
}

.stButton button:hover {
    background: #a78bfa;
    color: white;
}

.prediction-card {
    background: #252943;
    border: 1px solid #49416d;
    padding: 22px;
    border-radius: 14px;
    text-align: center;
    color: #c4b5fd;
    font-size: 21px;
    font-weight: bold;
}

.info-card {
    background: #20243a;
    padding: 18px;
    border-radius: 12px;
    text-align: center;
}

.info-label {
    color: #aaa;
    font-size: 13px;
}

.info-value {
    color: #c4b5fd;
    font-size: 20px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)


# ---------------- HEADER ----------------

st.title("✨ WordWise AI")

st.markdown(
    '<p class="subtitle">Context-Aware Next-Word Prediction Assistant</p>',
    unsafe_allow_html=True
)

st.divider()


# ---------------- MODEL INFORMATION ----------------

st.subheader("🤖 Model Information")

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
    <div class="info-card">
        <div class="info-label">Model</div>
        <div class="info-value">N-gram NLP</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="info-card">
        <div class="info-label">Context Window</div>
        <div class="info-value">20 Words</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="info-card">
        <div class="info-label">Vocabulary</div>
        <div class="info-value">{len(vocabulary)} Words</div>
    </div>
    """, unsafe_allow_html=True)

st.caption(
    "Statistical N-gram language model trained on a starter text corpus."
)

st.divider()


# ---------------- TEXT INPUT ----------------

st.subheader("✍️ Write Something")

st.text_area(
    "Enter your sentence",
    key="input_text",
    placeholder="Start typing your sentence here...",
    height=150
)

col1, col2 = st.columns(2)

with col1:
    st.button(
        "✨ Predict Next Word",
        on_click=run_prediction,
        use_container_width=True
    )

with col2:
    st.button(
        "🗑️ Clear Text",
        on_click=clear_text,
        use_container_width=True
    )


# ---------------- ERROR MESSAGE ----------------

if st.session_state.prediction_error:
    st.warning(st.session_state.prediction_error)


# ---------------- PREDICTIONS ----------------

if st.session_state.has_prediction:

    st.success("Predictions generated successfully!")

    st.subheader("🔮 Suggested Next Words")

    if st.session_state.matched_context:
        st.write(
            "Matched context:",
            " → ".join(st.session_state.matched_context)
        )
    else:
        st.info("No exact context match found. Using fallback predictions.")

    st.caption(
        f"Context available: {st.session_state.context_length} / "
        f"{CONTEXT_WINDOW} words"
    )

    suggestions = st.session_state.predictions
    cols = st.columns(3)

    for index, word in enumerate(suggestions):

        with cols[index]:
            st.markdown(
                f'<div class="prediction-card">{word}</div>',
                unsafe_allow_html=True
            )

            st.button(
                f"Use '{word}'",
                key=f"prediction_{index}",
                on_click=select_prediction,
                args=(word,),
                use_container_width=True
            )


# ---------------- EXAMPLES ----------------

st.divider()

st.subheader("💡 Try an Example")

examples = [
    "artificial intelligence",
    "machine learning",
    "natural language processing",
    "deep learning",
    "the future of technology"
]

cols = st.columns(5)

for col, example in zip(cols, examples):

    with col:
        st.button(
            example,
            key=f"example_{example}",
            on_click=set_example,
            args=(example,),
            use_container_width=True
        )


# ---------------- HISTORY ----------------

st.divider()

st.subheader("📚 Prediction History")

if st.session_state.history:

    for item in st.session_state.history[:5]:

        with st.expander(
            f"📝 {item['text']} — {item['time']}"
        ):
            st.write("Suggested words:")
            st.write(", ".join(item["suggestions"]))

else:
    st.info("Your prediction history will appear here.")


# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    """
    <p style="text-align:center;color:#888;">
        ✨ WordWise AI | Context-Aware NLP Prediction
    </p>
    """,
    unsafe_allow_html=True
)

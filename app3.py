import streamlit as st
import pandas as pd
import re
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Sentiment Analyzer", layout="wide")

# ---------------- SESSION STATE ----------------
if "history" not in st.session_state:
    st.session_state.history = []
if "review_text" not in st.session_state:
    st.session_state.review_text = ""
if "example_select" not in st.session_state:
    st.session_state.example_select = "Select an example"

# ---------------- RULE BASED FIX ----------------
def rule_based_fix(text):
    text = text.lower()

    # 🔥 NEGATION HANDLING (IMPORTANT)
    if re.search(r'not\s+(?:\w+\s+){0,2}?good', text):
        return "negative", 85

    if re.search(r'not\s+(?:\w+\s+){0,2}?bad', text):
        return "neutral", 65   # more realistic than positive

    # Negative patterns
    negative_patterns = [
        "not worth", "not nice", "not recommend",
        "never", "no good", "worst", "waste",
        "terrible", "awful", "boring", "bad"
    ]
    for pattern in negative_patterns:
        if pattern in text:
            return "negative", 85

    # Neutral patterns
    neutral_patterns = ["somewhat", "average", "okay", "fine", "decent"]
    for pattern in neutral_patterns:
        if pattern in text:
            return "neutral", 60

    # Positive patterns
    positive_patterns = [
        "good", "great", "amazing", "excellent",
        "best", "love", "fantastic", "awesome"
    ]
    for pattern in positive_patterns:
        if pattern in text:
            return "positive", 80

    return None, None

# ---------------- CSS ----------------
st.markdown("""
<style>
.result-box {padding:20px;border-radius:12px;font-size:18px;font-weight:bold;text-align:center;}
.positive {background:#28a745;color:white;}
.negative {background:#dc3545;color:white;}
.neutral {background:#ffc107;color:black;}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown("<h1 style='text-align:center'>🎬 Sentiment Analyzer</h1>", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    try:
        df = pd.read_csv("IMDB Dataset.csv").head(5000)

        df['review'] = df['review'].apply(lambda x: re.sub(r'[^a-zA-Z ]', ' ', x).lower())
        df['length'] = df['review'].apply(len)

        vectorizer = TfidfVectorizer(max_features=5000)
        X = vectorizer.fit_transform(df['review'])
        y = df['sentiment']

        X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

        model = LogisticRegression(max_iter=500)
        model.fit(X_train, y_train)

        acc = accuracy_score(y_test, model.predict(X_test))

        return df, vectorizer, model, acc

    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        st.stop()

df, vectorizer, model, acc = load_model()

# ---------------- SIDEBAR ----------------
st.sidebar.title("📌 Menu")

with st.sidebar.expander("⚙️ Settings", expanded=True):
    show_keywords = st.checkbox("Show Keywords", True)
    show_confidence = st.checkbox("Show Confidence", True)

with st.sidebar.expander("📊 Dataset Info"):
    st.write(f"Total Reviews: {len(df)}")
    st.write(f"Positive: {len(df[df['sentiment']=='positive'])}")
    st.write(f"Negative: {len(df[df['sentiment']=='negative'])}")

with st.sidebar.expander("📖 User Guide"):
    st.write("1. Select example or type review")
    st.write("2. Click Analyze")
    st.write("3. View sentiment result")

with st.sidebar.expander("ℹ️ About App"):
    st.info("Sentiment Analyzer using Machine Learning + Rule-based logic")

# ---------------- TABS ----------------
tab1, tab2, tab3 = st.tabs(["🔍 Analyze", "📊 Charts", "📜 History"])

# ---------------- ANALYZE ----------------
with tab1:
    st.subheader("✍️ Enter Review")

    examples = [
        "Select an example",
        "This movie was fantastic and inspiring",
        "Worst movie ever, waste of time",
        "Amazing acting, but story was weak",
        "I would not recommend this film",
        "Bad movie",
        "It's not a good movie",
        "Absolutely terrible experience",
        "The movie is somewhat good",
        "The movie is not completely good",
        "The movie is not completely bad"
    ]

    def update_textarea():
        if st.session_state.example_select != "Select an example":
            st.session_state.review_text = st.session_state.example_select
        else:
            st.session_state.review_text = ""

    st.selectbox("📌 Try Example Reviews", examples, key="example_select", on_change=update_textarea)

    st.info("💡 Tip: Try selecting an example above")

    review = st.text_area("Enter your review:", key="review_text")

    if st.button("🚀 Analyze"):
        if review.strip() == "":
            st.warning("Please enter a review")
        else:
            cleaned = re.sub(r'[^a-zA-Z ]', ' ', review).lower()
            vec = vectorizer.transform([cleaned])

            rule, conf = rule_based_fix(review)

            if rule:
                prediction = rule
                confidence = conf
            else:
                prediction = model.predict(vec)[0]
                proba = model.predict_proba(vec)[0]
                confidence = round(max(proba) * 100, 2)

                if confidence < 60:
                    prediction = "neutral"

            st.session_state.history.append({
                "review": review,
                "prediction": prediction,
                "confidence": confidence
            })

            # Display result
            if prediction == "positive":
                st.markdown(f'<div class="result-box positive">Positive ({confidence}%) 😊</div>', unsafe_allow_html=True)
            elif prediction == "negative":
                st.markdown(f'<div class="result-box negative">Negative ({confidence}%) 😠</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="result-box neutral">Neutral ({confidence}%) 😐</div>', unsafe_allow_html=True)

            if show_confidence:
                st.progress(int(confidence))

            if show_keywords:
                feature_names = vectorizer.get_feature_names_out()
                top_indices = vec.toarray()[0].argsort()[-5:][::-1]
                st.write("🔑 Keywords:")
                for i in top_indices:
                    st.write(feature_names[i])

# ---------------- CHARTS ----------------
with tab2:
    if st.checkbox("Show Charts"):
        fig, ax = plt.subplots()
        df.boxplot(column='length', by='sentiment', ax=ax)
        st.pyplot(fig)

# ---------------- HISTORY ----------------
with tab3:
    if st.session_state.history:
        for item in reversed(st.session_state.history):
            st.write(f"📝 {item['review']}")
            st.write(f"➡ {item['prediction']} ({item['confidence']}%)")
            st.markdown("---")
    else:
        st.write("No history yet")
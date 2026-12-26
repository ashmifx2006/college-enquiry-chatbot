
"""AI-Powered College Enquiry Chatbot
Built using Streamlit, TF-IDF and Cosine Similarity.
"""

import json
import re
from pathlib import Path

import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------
# CONFIGURATION
# --------------------------------

DATA_FILE = Path(__file__).with_name("faq_data.json")

THRESHOLD = 0.35

FALLBACK = (
    "Sorry, I don't have an answer for that yet. "
    "Try asking about departments, courses, admissions, "
    "fees, facilities or contacts."
)

SYNONYMS = {
    "fees": "fee",
    "courses": "course",
    "departments": "department",
    "admissions": "admission",
    "facilities": "facility",
    "dept": "department",
    "programs": "course",
    "programmes": "course"
}

WELCOME = (
    "👋 Welcome to Arunachala College of Engineering for Women! "
    "I am your enquiry assistant. Ask a question or pick a topic "
    "from the sidebar."
)


# --------------------------------
# TEXT PREPROCESSING
# --------------------------------

def clean(text):
    """Convert text into lowercase and normalize words."""

    words = re.findall(r"[a-z0-9.]+", text.lower())
    words = [word.strip(".") for word in words]

    return " ".join(
        SYNONYMS.get(word, word) for word in words
    )


# --------------------------------
# LOAD FAQ DATA AND NLP MODEL
# --------------------------------

@st.cache_resource
def load_model():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "faq_data.json was not found. "
            "Please keep it in the same folder as app.py."
        )

    data = json.loads(
        DATA_FILE.read_text(encoding="utf-8")
    )

    faqs = data["faqs"]

    if not faqs:
        raise ValueError("The FAQ file contains no questions.")

    questions = []
    owners = []

    for index, faq in enumerate(faqs):

        for question in faq["questions"]:

            questions.append(clean(question))
            owners.append(index)

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english"
    )

    matrix = vectorizer.fit_transform(questions)

    return faqs, owners, vectorizer, matrix


# --------------------------------
# CHATBOT ANSWER GENERATION
# --------------------------------

def get_answer(user_text):

    faqs, owners, vectorizer, matrix = load_model()

    cleaned_text = clean(user_text)

    if not cleaned_text:
        return "Please enter a valid question.", 0.0

    user_vector = vectorizer.transform([cleaned_text])

    scores = cosine_similarity(
        user_vector, matrix
    )[0]

    best = scores.argmax()

    best_score = float(scores[best])

    if best_score < THRESHOLD:
        return FALLBACK, best_score

    answer = faqs[owners[best]]["answer"]

    return answer, best_score


# --------------------------------
# CHAT HISTORY
# --------------------------------

def ask(question):

    answer, score = get_answer(question)

    st.session_state.history.append(
        ("user", question)
    )

    st.session_state.history.append(
        ("assistant", answer)
    )


# --------------------------------
# MAIN APPLICATION
# --------------------------------

def main():

    st.set_page_config(
        page_title="College Enquiry Chatbot",
        page_icon="🎓",
        layout="wide"
    )

    # Homepage heading

    st.markdown(
        """
        <div style="
            background:linear-gradient(90deg,#1e3a8a,#2563eb);
            padding:1.5rem;
            border-radius:12px;
            color:white;
            text-align:center;
        ">
            <h2 style="color:white;margin:0">
                🎓 AI College Enquiry Chatbot
            </h2>
            <p style="margin-top:10px">
                Arunachala College of Engineering for Women
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.caption(
        "College information assistant for student enquiries. "
        "Please verify admission, fee and contact details "
        "with the college office."
    )

    # Initialize chat history

    if "history" not in st.session_state:
        st.session_state.history = []

    # Sidebar topics

    topics = {
        "🏛️ Departments": "What departments are there?",
        "📚 Courses": "What courses are offered?",
        "📝 Admissions": "What is the admission process?",
        "💰 Fees": "What is the fee structure?",
        "🏫 Facilities": "What facilities are available?",
        "📞 Contact": "Contact details",
        "📍 Location": "Where is the college located?",
        "💼 Placements": "What are the placement details?"
    }

    st.sidebar.header("Quick enquiry")

    for label, question in topics.items():

        if st.sidebar.button(
            label,
            use_container_width=True
        ):
            ask(question)

    # Clear chat button

    if st.sidebar.button(
        "🗑️ Clear chat",
        use_container_width=True
    ):
        st.session_state.history = []

    # Chat input

    typed = st.chat_input(
        "Type your question here..."
    )

    if typed and typed.strip():
        ask(typed)

    # Display welcome message

    st.chat_message("assistant").write(WELCOME)

    # Display conversation history

    for role, message in st.session_state.history:

        with st.chat_message(role):
            st.write(message)


# --------------------------------
# RUN APPLICATION
# --------------------------------

if __name__ == "__main__":
    main()

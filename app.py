import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix
import numpy as np

# Indra Juliawan
# C2C023106
# Kelas C

# =========================
# JUDUL APLIKASI
# =========================
st.title("Klasifikasi Berita BBC")
st.caption("Klasifikasi Berita Politik dan Teknologi Menggunakan Logistic Regression")

# =========================
# LOAD & FILTER DATASET
# =========================
@st.cache_data
def load_data():
    df = pd.read_csv("bbc_news_text_complexity_summarization.csv")

    # FILTER hanya POLITICS & TECHNOLOGY
    df = df[df["labels"].isin(["politics", "tech"])]

    return df

data = load_data()

# VALIDASI DATA
if data.empty:
    st.error("Dataset kosong setelah filtering.")
    st.stop()

# =========================
# INFO DATASET
# =========================
st.subheader("Contoh Data")
st.dataframe(data[["text", "labels"]].head())

# =========================
# SPLIT DATA
# =========================
X = data["text"]
y = data["labels"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# MODEL PIPELINE
# =========================
model = Pipeline([
    ("vectorizer", CountVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=8000
    )),
    ("classifier", LogisticRegression(
        max_iter=3000,
        class_weight="balanced"
    ))
])

# =========================
# TRAIN MODEL
# =========================
model.fit(X_train, y_train)

# =========================
# EVALUASI MODEL
# =========================
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

st.subheader("Evaluasi Model")
st.write(f"**Akurasi Model:** {accuracy:.2f}")

cm = confusion_matrix(y_test, y_pred, labels=["politics", "tech"])
st.write("Confusion Matrix:")
st.dataframe(
    pd.DataFrame(
        cm,
        index=["Actual Politics", "Actual Tech"],
        columns=["Pred Politics", "Pred Tech"]
    )
)


st.subheader("Contoh Teks Berita (Klik untuk Uji)")

examples = {
    "Business": "The stock market reacted positively after the central bank announced changes to interest rates and economic policy.",
    "Entertainment": "The latest blockbuster film topped the box office during its opening weekend, receiving positive reviews from critics and audiences alike.",
    "Sport": "The national football team secured a dramatic victory in the final minutes of the match, advancing to the next stage of the tournament.",
    "Politics": "The government announced a new national policy following debates in parliament regarding foreign affairs and public spending.",
    "Technology": "The technology company launched an artificial intelligence system designed to improve cloud computing and data security."
}

selected_example = st.selectbox(
    "Pilih contoh teks berita:",
    list(examples.keys())
)

# Simpan teks ke session_state
if "user_text" not in st.session_state:
    st.session_state.user_text = examples[selected_example]

# Update text jika pilihan berubah
st.session_state.user_text = examples[selected_example]
user_input = st.text_area(
    "Masukkan teks berita:",
    key="user_text",
    height=200
)



# =========================
# INPUT USER
# =========================
st.subheader("Uji Klasifikasi Berita")

user_input = st.text_area(
    "Masukkan teks berita (Bahasa Inggris):",
    height=200,
    placeholder="The government announced a new national policy after debates in parliament..."
)

if st.button("Klasifikasikan"):
    if user_input.strip() == "":
        st.warning("Teks berita tidak boleh kosong.")
    else:
        prediction = model.predict([user_input])[0]
        st.success(f"**Kategori Berita:** {prediction.upper()}")

import streamlit as st
import re

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import stopwords
import nltk

nltk.download("stopwords", quiet=True)

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide"
)

st.title("AI Resume Analyzer")
st.write("Analyze your resume against a job description.")

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    words = text.split()
    stop_words = set(stopwords.words("english"))

    words = [word for word in words if word not in stop_words]

    return " ".join(words)


def extract_text(pdf_file):
    reader = PdfReader(pdf_file)

    text = ""

    for page in reader.pages:
        text += page.extract_text() or ""

    return text


def analyze_resume(resume_text, job_description):

    cleaned_resume = clean_text(resume_text)
    cleaned_job = clean_text(job_description)

    vectorizer = TfidfVectorizer()

    matrix = vectorizer.fit_transform(
        [cleaned_resume, cleaned_job]
    )

    similarity = cosine_similarity(
        matrix[0:1],
        matrix[1:2]
    )

    match_score = round(similarity[0][0] * 100, 2)

    skills = [
        "python", "java", "sql",
        "machine learning", "data analysis",
        "pandas", "numpy", "deep learning",
        "html", "css", "javascript", "aws"
    ]

    def find_skills(text):
        found = []

        for skill in skills:
            pattern = r'(?<!\w)' + re.escape(skill) + r'(?!\w)'

            if re.search(pattern, text):
                found.append(skill)

        return found

    resume_skills = find_skills(cleaned_resume)
    job_skills = find_skills(cleaned_job)

    missing_skills = [
        skill for skill in job_skills
        if skill not in resume_skills
    ]

    return match_score, resume_skills, job_skills, missing_skills


uploaded_file = st.file_uploader(
    "Upload your resume (PDF)",
    type=["pdf"]
)

job_description = st.text_area(
    "Paste the Job Description",
    height=200
)

if st.button("Analyze Resume"):

    if uploaded_file is None:
        st.warning("Please upload your resume.")

    elif not job_description.strip():
        st.warning("Please enter a job description.")

    else:
        resume_text = extract_text(uploaded_file)

        if not resume_text.strip():
            st.error("No text found. Please upload a text-based PDF.")
        else:
            score, resume_skills, job_skills, missing_skills = (
                analyze_resume(resume_text, job_description)
            )

            st.subheader("Analysis Results")

            st.metric("Resume Match Score", f"{score}%")

            st.subheader("Skills Found in Resume")
            st.write(resume_skills)

            st.subheader("Skills Required by Job")
            st.write(job_skills)

            st.subheader("Missing Skills")
            st.write(missing_skills)

            st.subheader("Recommendations")

            if missing_skills:
                for skill in missing_skills:
                    st.write(
                        f"Consider improving your knowledge of {skill} "
                        "through practical projects."
                    )
            else:
                st.success("No missing skills detected from our skill list.")

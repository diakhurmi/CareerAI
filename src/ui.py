import streamlit as st

from io import BytesIO
from pypdf import PdfReader

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

from resume_reviewer import resume_reviewer
from career_agent import career_advisor


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="CareerAI",
    page_icon="🤖",
    layout="wide"
)


# ==========================================
# HEADER
# ==========================================

st.title("🤖 CareerAI")
st.subheader("AI Resume & Career Advisor")

st.write(
    "Upload your resume and a job description to get "
    "AI-powered resume analysis, skill-gap identification, "
    "and career guidance."
)


# ==========================================
# FILE UPLOADERS
# ==========================================

st.markdown("### 📄 Upload Your Resume")

resume_file = st.file_uploader(
    "Upload your resume",
    type=["pdf"],
    key="resume"
)


st.markdown("### 💼 Upload Job Description")

job_file = st.file_uploader(
    "Upload a job description",
    type=["pdf", "txt"],
    key="job"
)


# ==========================================
# ANALYZE BUTTON
# ==========================================

if st.button("🚀 Analyze Resume", use_container_width=True):

    if resume_file is None:
        st.warning("Please upload your resume first.")

    elif job_file is None:
        st.warning("Please upload a job description.")

    else:

        # ==========================================
        # STEP 1 — EXTRACT RESUME TEXT
        # ==========================================

        with st.spinner("📄 Reading your resume..."):

            resume_reader = PdfReader(
                BytesIO(resume_file.getvalue())
            )

            resume_text = ""

            for page in resume_reader.pages:
                text = page.extract_text()

                if text:
                    resume_text += text + "\n"


        # ==========================================
        # STEP 2 — READ JOB DESCRIPTION
        # ==========================================

        with st.spinner("💼 Reading job description..."):

            if job_file.name.lower().endswith(".pdf"):

                job_reader = PdfReader(
                    BytesIO(job_file.getvalue())
                )

                job_description = ""

                for page in job_reader.pages:
                    text = page.extract_text()

                    if text:
                        job_description += text + "\n"

            else:

                job_description = job_file.getvalue().decode(
                    "utf-8"
                )


        # ==========================================
        # STEP 3 — SPLIT JOB DESCRIPTION
        # ==========================================

        with st.spinner("✂️ Preparing job requirements..."):

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=50
            )

            chunks = text_splitter.split_text(
                job_description
            )


        # ==========================================
        # STEP 4 — CREATE GEMINI EMBEDDINGS
        # ==========================================

        with st.spinner("🧠 Creating semantic embeddings..."):

            embeddings = GoogleGenerativeAIEmbeddings(
                model="gemini-embedding-001"
            )


        # ==========================================
        # STEP 5 — CREATE FAISS VECTOR DATABASE
        # ==========================================

        with st.spinner("🔎 Building RAG knowledge base..."):

            vector_store = FAISS.from_texts(
                chunks,
                embedding=embeddings
            )


        # ==========================================
        # STEP 6 — RETRIEVE RELEVANT REQUIREMENTS
        # ==========================================

        with st.spinner("🔍 Retrieving relevant job requirements..."):

            query = (
                "What technical skills, soft skills, "
                "qualifications and responsibilities are "
                "most important for this candidate?"
            )

            results = vector_store.similarity_search(
                query,
                k=min(3, len(chunks))
            )

            job_requirements = "\n\n".join(
                result.page_content
                for result in results
            )


        # ==========================================
        # STEP 7 — RESUME REVIEWER AGENT
        # ==========================================

        with st.spinner("📝 Resume Reviewer Agent is analyzing your resume..."):

            review_result = resume_reviewer(
                resume_text
            )


        # ==========================================
        # STEP 8 — CAREER ADVISOR AGENT
        # ==========================================

        with st.spinner("🎯 Career Advisor Agent is creating your roadmap..."):

            career_result = career_advisor(
                resume_text,
                job_requirements
            )


        # ==========================================
        # STEP 9 — DISPLAY RESULTS
        # ==========================================

        st.success("🎉 Analysis completed successfully!")

        st.markdown("---")

        st.header("📝 Resume Review")

        st.markdown(review_result)

        st.markdown("---")

        st.header("🎯 Career Advisor")

        st.markdown(career_result)

        st.markdown("---")

        st.header("🔎 RAG — Retrieved Job Requirements")

        with st.expander("View the information retrieved from the job description"):

            st.write(job_requirements)

        st.success(
            "CareerAI used Gemini + RAG + FAISS + two AI agents "
            "to generate this analysis."
        )
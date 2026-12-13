
import os
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

st.set_page_config(
    page_title="CareerAI - Resume Analyzer",
    page_icon="📄",
    layout="wide"
)

st.title("CareerAI")
st.subheader("AI-Powered Resume Analyzer")
st.write(
    "Upload your resume and get an AI-powered analysis "
    "with suggestions to improve your career profile."
)


def extract_resume_text(pdf_file):
    reader = PdfReader(pdf_file)
    resume_text = ""

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            resume_text += page_text + "\n"

    return resume_text


def analyze_resume(resume_text):
    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        try:
            api_key = st.secrets["GOOGLE_API_KEY"]
        except Exception:
            api_key = None

    if not api_key:
        st.error("Google API key is not configured.")
        return None

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.6-flash",
        temperature=0.2,
        google_api_key=api_key
    )

    prompt = f"""
You are CareerAI, an expert AI Resume and Career Advisor.

Analyze the following resume professionally.

RESUME:
{resume_text}

Provide the following sections:

1. RESUME SCORE
Give an overall score from 0 to 100.

2. CANDIDATE PROFILE
Write a concise 3-4 sentence summary.

3. KEY SKILLS
List technical and soft skills found in the resume.

4. STRENGTHS
Identify 5 specific strengths.

5. WEAKNESSES
Identify 5 areas that need improvement.

6. MISSING SKILLS
Identify important skills that are missing or not demonstrated.

7. RESUME IMPROVEMENT SUGGESTIONS
Give 5 actionable suggestions.

8. INTERVIEW PREPARATION
Suggest technical and behavioral topics to prepare for.

IMPORTANT RULES:
- Base your analysis only on the resume.
- Do not invent qualifications or experience.
- Clearly distinguish present and missing skills.
- Be specific and practical.
- Use clear headings and bullet points.
"""

    response = llm.invoke(prompt)
    result = response.content

    if isinstance(result, list):
        result = "\n".join(
            item.get("text", str(item))
            if isinstance(item, dict)
            else str(item)
            for item in result
        )

    return result


uploaded_file = st.file_uploader(
    "Upload your resume (PDF)",
    type=["pdf"]
)

if uploaded_file is not None:
    st.success("Resume uploaded successfully!")

    if st.button("Analyze Resume"):
        try:
            with st.spinner("Analyzing your resume..."):
                resume_text = extract_resume_text(uploaded_file)

                if not resume_text.strip():
                    st.error("Could not extract text from this PDF.")
                else:
                    result = analyze_resume(resume_text)

                    if result:
                        st.success("Analysis completed!")
                        st.markdown(result)

                        st.download_button(
                            label="Download Analysis",
                            data=result,
                            file_name="CareerAI_Analysis.txt",
                            mime="text/plain"
                        )

        except Exception as e:
            st.error(f"An error occurred: {e}")

st.divider()
st.caption("CareerAI - AI-Powered Resume Analysis")

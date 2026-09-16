from dotenv import load_dotenv
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()


# ==========================================
# 1. LOAD RESUME
# ==========================================

resume_path = "data/documents/resume.pdf"

from pypdf import PdfReader

reader = PdfReader(resume_path)

resume_text = ""

for page in reader.pages:
    text = page.extract_text()
    if text:
        resume_text += text + "\n"


# ==========================================
# 2. LOAD JOB DESCRIPTION
# ==========================================

job_path = "data/documents/job_description.txt"

with open(job_path, "r", encoding="utf-8") as file:
    job_description = file.read()


# ==========================================
# 3. SPLIT JOB DESCRIPTION INTO CHUNKS
# ==========================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_text(job_description)


# ==========================================
# 4. CREATE EMBEDDINGS + FAISS DATABASE
# ==========================================

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

vector_store = FAISS.from_texts(
    chunks,
    embedding=embeddings
)


# ==========================================
# 5. RETRIEVE RELEVANT JOB REQUIREMENTS
# ==========================================

query = "What skills and qualifications are required for this candidate?"

results = vector_store.similarity_search(
    query,
    k=3
)

retrieved_requirements = "\n\n".join(
    result.page_content
    for result in results
)


# ==========================================
# 6. SEND RESUME + RETRIEVED DATA TO GEMINI
# ==========================================

llm = ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
    temperature=0.2
)

prompt = f"""
You are CareerAI, an expert AI Resume and Career Advisor.

Analyze the candidate's resume against the job requirements retrieved
from the company's job description.

CANDIDATE RESUME:
{resume_text}

RETRIEVED JOB REQUIREMENTS:
{retrieved_requirements}

Provide the following:

1. RESUME SCORE
Give an overall score from 0 to 100 based on how well the resume
matches the retrieved job requirements.

2. MATCHING SKILLS
List skills that appear in both the resume and job requirements.

3. MISSING SKILLS
List important job requirements that are missing from the resume.

4. SKILL GAP ANALYSIS
Explain the most important gaps between the candidate's resume
and the job requirements.

5. ACTION PLAN
Give practical steps the candidate can take to improve their
profile for this role.

IMPORTANT RULES:
- Use only information present in the resume and retrieved job requirements.
- Do not invent qualifications or experience.
- Clearly distinguish matching skills from missing skills.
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


# ==========================================
# 7. DISPLAY RESULT
# ==========================================

print("\n==========================================")
print("       CAREER AI - RAG ANALYSIS")
print("==========================================\n")

print(result)

print("\n==========================================")
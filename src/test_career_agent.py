from pypdf import PdfReader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

from career_agent import career_advisor


# ==========================================
# 1. LOAD RESUME
# ==========================================

resume_path = "data/documents/resume.pdf"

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
# 3. SPLIT JOB DESCRIPTION
# ==========================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_text(job_description)


# ==========================================
# 4. CREATE VECTOR DATABASE
# ==========================================

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

vector_store = FAISS.from_texts(
    chunks,
    embedding=embeddings
)


# ==========================================
# 5. RETRIEVE JOB REQUIREMENTS
# ==========================================

query = "What skills and qualifications are most important for this candidate?"

results = vector_store.similarity_search(
    query,
    k=3
)

job_requirements = "\n\n".join(
    result.page_content
    for result in results
)


# ==========================================
# 6. RUN CAREER ADVISOR AGENT
# ==========================================

result = career_advisor(
    resume_text,
    job_requirements
)


# ==========================================
# 7. DISPLAY RESULT
# ==========================================

print("\n==========================================")
print("       CAREER ADVISOR AGENT")
print("==========================================\n")

print(result)

print("\n==========================================")
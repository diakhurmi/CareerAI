from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# --------------------------------
# 1. Read the job description
# --------------------------------

file_path = "data/documents/job_description.txt"

with open(file_path, "r", encoding="utf-8") as file:
    job_description = file.read()

print("Job description loaded successfully!")


# --------------------------------
# 2. Split the job description
# --------------------------------

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_text(job_description)

print("Number of chunks created:", len(chunks))


# --------------------------------
# 3. Create Gemini embeddings
# --------------------------------

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)


# --------------------------------
# 4. Store embeddings in FAISS
# --------------------------------

vector_store = FAISS.from_texts(
    chunks,
    embedding=embeddings
)

print("FAISS vector database created successfully!")


# --------------------------------
# 5. Test retrieval
# --------------------------------

query = "What technical skills are required for this job?"

results = vector_store.similarity_search(
    query,
    k=3
)

print("\n==============================")
print("       RETRIEVED INFORMATION")
print("==============================\n")

for i, result in enumerate(results, start=1):
    print(f"--- Result {i} ---")
    print(result.page_content)
    print()
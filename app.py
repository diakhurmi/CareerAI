import os
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_google_genai import ChatGoogleGenerativeAI


# -----------------------------------
# 1. Load API key
# -----------------------------------

load_dotenv()


# -----------------------------------
# 2. Connect to Gemini
# -----------------------------------

llm = ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
    temperature=0.2
)


# -----------------------------------
# 3. Read Resume PDF
# -----------------------------------

pdf_path = "data/documents/resume.pdf"

reader = PdfReader(pdf_path)

resume_text = ""

for page in reader.pages:
    text = page.extract_text()

    if text:
        resume_text += text + "\n"


# -----------------------------------
# 4. Create Resume Analysis Prompt
# -----------------------------------

prompt = f"""
You are CareerAI, an expert AI Resume and Career Advisor.

Your task is to analyze the candidate's resume professionally.

RESUME:
{resume_text}

Analyze the resume and provide the following sections:

1. RESUME SCORE
Give an overall score from 0 to 100.

2. CANDIDATE PROFILE
Write a concise 3-4 sentence summary of the candidate based only on the resume.

3. KEY SKILLS
List the technical and soft skills explicitly found in the resume.

4. STRENGTHS
Identify 5 specific strengths of the resume.

5. WEAKNESSES
Identify 5 specific weaknesses or areas that need improvement.

6. MISSING SKILLS
Identify important skills that are not present or are not sufficiently demonstrated in the resume.

7. RESUME IMPROVEMENT SUGGESTIONS
Give 5 actionable suggestions to improve the resume.

8. INTERVIEW PREPARATION
Suggest important technical and behavioral topics the candidate should prepare for.

IMPORTANT RULES:
- Base your analysis only on the resume.
- Do not invent qualifications, experience, projects, or skills.
- Clearly distinguish between skills that are present and skills that are missing.
- Be specific and practical.
- Format the response using clear headings and bullet points.
"""


# -----------------------------------
# 5. Send Resume to Gemini
# -----------------------------------

response = llm.invoke(prompt)


# -----------------------------------
# 6. Get AI Response
# -----------------------------------

result = response.content


# -----------------------------------
# 7. Handle Different Response Formats
# -----------------------------------

if isinstance(result, list):
    result = "\n".join(
        item.get("text", str(item))
        if isinstance(item, dict)
        else str(item)
        for item in result
    )


# -----------------------------------
# 8. Display Result
# -----------------------------------

print("\n==============================")
print("       CAREER AI ANALYSIS")
print("==============================\n")

print(result)

print("\n==============================")
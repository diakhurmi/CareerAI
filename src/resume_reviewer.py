from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# Create the Resume Reviewer Agent
llm = ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
    temperature=0.2
)


def resume_reviewer(resume_text):
    """
    Resume Reviewer Agent:
    Reviews a candidate's resume and identifies
    strengths, weaknesses, and improvement areas.
    """

    prompt = f"""
You are Resume Reviewer Agent, an expert AI resume reviewer.

Your task is to review the candidate's resume professionally.

CANDIDATE RESUME:
{resume_text}

Provide the following sections:

1. RESUME SCORE
Give an overall score from 0 to 100.

2. CANDIDATE PROFILE
Write a concise 3-4 sentence summary based only on the resume.

3. KEY SKILLS
List the technical and soft skills explicitly present in the resume.

4. STRENGTHS
Identify 5 specific strengths of the resume.

5. WEAKNESSES
Identify 5 specific weaknesses or areas that could be improved.

6. RESUME IMPROVEMENTS
Give 5 practical suggestions to improve the resume.

IMPORTANT RULES:
- Use only information present in the resume.
- Do not invent qualifications, experience, projects, or skills.
- Clearly distinguish facts from suggestions.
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
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# Create the Career Advisor Agent
llm = ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
    temperature=0.2
)


def career_advisor(resume_text, job_requirements):
    """
    Career Advisor Agent:
    Uses the resume and retrieved job requirements
    to create a career roadmap and interview plan.
    """

    prompt = f"""
You are Career Advisor Agent, an expert AI career advisor.

Your job is to help a candidate prepare for a specific
Software Engineering role.

CANDIDATE RESUME:
{resume_text}

RETRIEVED JOB REQUIREMENTS:
{job_requirements}

Based only on the information above, provide:

1. CAREER GAP SUMMARY
Briefly explain the main gaps between the candidate's
current profile and the job requirements.

2. PRIORITY SKILLS TO LEARN
List the most important missing skills in priority order.
For each skill, explain why it matters for this role.

3. INTERVIEW PREPARATION ROADMAP
Suggest technical and behavioral topics the candidate
should prepare for.

4. PROJECT RECOMMENDATIONS
Suggest 2-3 practical project ideas that would help
demonstrate the missing or weak skills.

5. 3-MONTH LEARNING PLAN
Create a month-by-month learning plan:
- Month 1
- Month 2
- Month 3

6. CAREER ACTION PLAN
Give 5 concrete actions the candidate can take next.

IMPORTANT RULES:
- Use only the resume and retrieved job requirements.
- Do not invent experience or qualifications.
- Do not claim that the candidate already knows a skill
  unless it appears in the provided information.
- Clearly distinguish existing skills from recommended skills.
- Make recommendations practical and specific.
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
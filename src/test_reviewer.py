from pypdf import PdfReader
from resume_reviewer import resume_reviewer


# Load resume
resume_path = "data/documents/resume.pdf"

reader = PdfReader(resume_path)

resume_text = ""

for page in reader.pages:
    text = page.extract_text()
    if text:
        resume_text += text + "\n"


# Run Resume Reviewer Agent
result = resume_reviewer(resume_text)


# Display result
print("\n==========================================")
print("       RESUME REVIEWER AGENT")
print("==========================================\n")

print(result)

print("\n==========================================")
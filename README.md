# CareerAI – AI-Powered Resume Analyzer

**CareerAI** is an AI-powered resume analysis application that helps users evaluate and improve their resumes using Google's Gemini AI. Users can upload their resumes in PDF format and receive personalized feedback, skill analysis, and actionable career improvement suggestions.

## 🚀 Live Demo

Try CareerAI Here: (https://careerai-kgpn8e2qlcnz9gq3yar8xv.streamlit.app/)

## ✨ Features

- **Resume Score:** Generates an overall resume score out of 100.
- **Candidate Profile:** Provides a concise summary of the candidate's profile.
- **Key Skills Analysis:** Identifies technical and soft skills mentioned in the resume.
- **Strengths Identification:** Highlights the major strengths of the resume.
- **Weakness Analysis:** Identifies weaknesses and areas that need improvement.
- **Missing Skills Detection:** Suggests important skills that are missing or insufficiently demonstrated.
- **Resume Improvement Suggestions:** Provides actionable recommendations to improve resume quality.
- **Interview Preparation:** Recommends technical and behavioral topics for interview preparation.
- **PDF Upload:** Allows users to upload resumes in PDF format.
- **Download Analysis:** Allows users to download their generated resume analysis.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application interface |
| Google Gemini AI | AI-powered resume analysis |
| LangChain | Integration with Gemini AI |
| PyPDF | PDF text extraction |
| Python Dotenv | Environment variable management |

## ⚙️ Installation and Setup

Follow these steps to run CareerAI locally.

### 1. Clone the Repository

```bash
git clone https://github.com/diakhurmi/CareerAI.git
```

### 2. Navigate to the Project Directory

```bash
cd CareerAI
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure the Gemini API Key

Create a `.env` file in the project directory and add your Google Gemini API key:

```env
GOOGLE_API_KEY=your_gemini_api_key
```

Get an API key from [Google AI Studio](https://aistudio.google.com/).

**Important:** Never upload your `.env` file or API key to GitHub.

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser at:

```text
http://localhost:8501
```

## 📌 How It Works

1. Open the CareerAI application.
2. Upload your resume in PDF format.
3. Click on the **Analyze Resume** button.
4. The application extracts text from the uploaded PDF.
5. The extracted resume content is processed using Google's Gemini AI.
6. CareerAI generates a detailed analysis with scores, strengths, weaknesses, missing skills, and improvement suggestions.
7. Download the generated analysis for future reference.

## 🔐 Security

- API keys are managed through environment variables.
- The `.env` file should remain private and must not be committed to GitHub.
- When deploying on Streamlit Community Cloud, configure the API key through the app's Secrets settings.

## 🔮 Future Enhancements

- Job description and resume matching.
- ATS (Applicant Tracking System) compatibility analysis.
- Personalized career path recommendations.
- Skill gap analysis based on specific job roles.
- Resume improvement and optimization suggestions.

## 👩‍💻 Author

**Dia Khurmi**

GitHub: [@diakhurmi](https://github.com/diakhurmi)

---

⭐ If you find CareerAI useful, consider giving this repository a star!

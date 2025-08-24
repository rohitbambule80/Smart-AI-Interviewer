from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
import streamlit as st
import warnings

# supress langchain verbose warning
warnings.filterwarnings("ignore", category=UserWarning, module='langchain')

# initialize the local LLM (e.g., phi, llama3)
llm = ChatOllama(model="mistral")

# App title
st.title("Smart AI Interviewer")

#
response = llm.invoke([
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="Say Hello to me")
])
st.write(getattr(response, "content", str(response)))

st.write("### Upload your resume and job description to begin:")
resume_file = st.file_uploader("Upload your Resume (.txt)", type="txt")
jd_file = st.file_uploader("Upload Job Description (.txt)", type="txt")


if resume_file and jd_file:
    resume_text = resume_file.read().decode("utf-8")
    jd_text = jd_file.read().decode("utf-8")

    # Agent 1 - Resume and JD Parser
    st.subheader("Resume & JD Parsing")
    st.markdown("""
    **Purpose:**
    This agent extracts important details from your resume and job description. It will:
    - Identify 5–7 key skills from your resume
    - Highlight 3 major job experiences
    - Extract 5 required competencies from the job description
    - Present everything in clear bullet points
    """)

    parser_prompt = [
        SystemMessage(content="You are a Resume & JD Parsing Agent. Extract structured information."),
        HumanMessage(content=f"""
    Resume:{resume_text}
    
    Job Description:{jd_text}
    
    Your Task:
    1. Extract 5–7 core skills from the resume.
    2. Mention 3 key job experiences.
    3. From the JD, extract 5 required competencies or qualifications.
    4. Output everything in bullet points.""")]

    with st.spinner("Parsing resume and job description..."): parse_response = llm.invoke(parser_prompt)
    st.text_area("Parsed Summary", parse_response.content, height=300)

    #Agent 2 - Interview Question Generator

    st.subheader("Interview Question Generator")
    st.markdown("""
    **Purpose:**
    This agent creates custom interview questions based on your resume and job description. It will:
    - Generate 10 questions (technical, behavioral, situational)
    - Clearly tag each type of question
    - Make all questions job-relevant
    """)

    question_prompt = [
        SystemMessage(content="You are an Interview Question Generator Agent."),
        HumanMessage(content=f"""
    Based on the resume and job description below, generate 10 interview questions.
    - Include a mix of technical, behavioral, and situational questions.
    - Tag each question like this: [Technical], [Behavioral], [Situational].
    - Make the questions relevant to the candidate’s profile and job role.
    Resume:{resume_text}
    Job Description:{jd_text}""")
    ]
    with st.spinner("Generating interview questions..."):
        question_response = llm.invoke(question_prompt)
    st.text_area("Interview Questions", question_response.content, height=300)

    # Agent 3: Mock Interview Feedback Agent

    st.subheader("Mock Interview Feedback")
    st.markdown("""
    **Purpose:**
    Paste your answer to any one question above. This agent will:
    - Score your answer out of 10
    - Highlight strengths and weaknesses
    - Rewrite your answer using the STAR format (Situation, Task, Action, Result)
    - Help you improve for real interviews
    """)

    user_answer = st.text_area("Type your answer to any one question from above:")
    if st.button("Get Feedback") and user_answer.strip():
        feedback_prompt = [
            SystemMessage(content="You are an Interview Feedback Agent."),
            HumanMessage(content=f"""
    Candidate's Answer:{user_answer}
    
    Your Task:
    1. Score the answer out of 10.
    2. Explain what was good and what can be improved.
    3. Rewrite the answer using the STAR method (Situation, Task, Action, Result).
    4. Make your feedback clear and easy to follow.""")
        ]
        with st.spinner("Analyzing your answer..."):
            feedback_response = llm.invoke(feedback_prompt)
    st.text_area("AI Feedback", feedback_response.content, height=300)

    # Agent 4: Job Suitability Score Agent

    st.subheader(" Job Suitability Score")
    st.markdown("""
    **Purpose:**
    This agent checks how well your resume fits the job. It will:
    - Give a job match score out of 100%
    - Highlight 2–3 strong alignment areas
    - Identify 2–3 skill or experience gaps
    - Provide a short recommendation (e.g., Good Match, Moderate Fit, Needs
    Improvement)""")

    if st.button("Check My Job Match Score"):
        match_prompt = [
            SystemMessage(content="You are a Job Match Evaluation Agent."),
            HumanMessage(content=f"""
        Your task is to evaluate how suitable the candidate is for the given job.
            
    Resume:{resume_text}
    
    Job Description:{jd_text}
    
    Instructions:
    1. Give a job match score out of 100%.
    2. Mention 2–3 strong match points.
    3. Mention 2–3 gaps or mismatches.
    4. End with a short overall recommendation (e.g. Good match, Moderate fit,Needs improvement). 
    Format everything clearly.""")
        ]
        with (st.spinner("Evaluating your job fit...")):
            match_response = llm.invoke(match_prompt)
        st.text_area(" Job Fit Report", match_response.content, height=300)

st.warning("Please upload both Resume and Job Description to continue.")

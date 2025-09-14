import os
from fastapi import FastAPI, Depends
from fastapi.responses import FileResponse
from dotenv import load_dotenv
from schemas import CounselRequest
from schemas import CounselResponse
from ai.gemini import Gemini
from auth.dependencies import get_user_identifier
from auth.throttling import apply_rate_limit

load_dotenv()
print("DEBUG: GEMINI_API_KEY =", os.getenv("GEMINI_API_KEY"))

app = FastAPI()

def load_system_prompt():
    try:
        with open("prompts/system_prompt.md", "r") as f:
            return f.read()
    except FileNotFoundError:
        return None


system_prompt = load_system_prompt()
gemini_api_key = os.getenv("GEMINI_API_KEY")

if not gemini_api_key:
    raise ValueError("GEMINI_API_KEY environment variable not set.")

ai_platform = Gemini(api_key=gemini_api_key, system_prompt=system_prompt)

@app.get('/favicon.ico', include_in_schema=False)
async def favicon():
    return FileResponse("favicon.ico")

@app.post("/counseling", response_model=CounselResponse)
async def clg_rec(request: CounselRequest, user_id: str = Depends(get_user_identifier)):
    apply_rate_limit(user_id)

    prompt_text=(
        f"Student Profile: \n\n"
        f"Interests: {', '.join(request.interests)}\n\n"
        f"Boards: {request.board_marks}\n\n"
        f"Entrance Exam: {request.entrance_exam_marks}\n\n"
        f"Provide a list of recommended colleges based on this info"
        f"for each recommended college, justify why it is a good fit "
    )
    dataset_file_path = "data/clg.json"
    response_text = ai_platform.chat(prompt_text, dataset_path=dataset_file_path)

    return CounselResponse(recommendation=response_text)

@app.get("/")
async def root():
    return {"message": "API is running"}


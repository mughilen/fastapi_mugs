import os
from fastapi import FastAPI, Depends
from fastapi.responses import FileResponse
import pandas as pd
from schemas import CounselRequest
from schemas import CounselResponse
from ai.ollama import Ollama
from auth.dependencies import get_user_identifier
from auth.throttling import apply_rate_limit


app = FastAPI()

def load_system_prompt():
    try:
        with open("prompts/system_prompt.md", "r") as f:
            return f.read()
    except FileNotFoundError:
        return None


system_prompt = load_system_prompt()

ai_platform = Ollama(model= "mistral")

@app.get('/favicon.ico', include_in_schema=False)
async def favicon():
    return FileResponse("favicon.ico")

@app.post("/counseling", response_model=CounselResponse)
async def clg_rec(request: CounselRequest, user_id: str = Depends(get_user_identifier)):
    apply_rate_limit(user_id)
    dataset_str= ""
    try:
        data_path = "data/College_data.csv"
        df = pd.read_csv(data_path)
        dataset_str = df.to_dict(orient="records")
        print(f"dataset loaded {data_path}")
    except Exception as e:
        print(e)

    prompt_text=(
        f"College Dataset: \n\n{dataset_str}\n\n"
        f"Student Profile: \n\n"
        f"Interests: {', '.join(request.interests)}\n\n"
        f"Boards: {request.board_marks}\n\n"
        f"Entrance Exam: {request.entrance_exam_marks}\n\n"
        f"Provide a list of recommended colleges based on this info"
        f"for each recommended college, justify why it is a good fit "
    )
    full_prompt = f"{system_prompt}\n\n{prompt_text}"
    response= ai_platform.chat(full_prompt)

    return CounselResponse(recommendation=response)

@app.get("/")
async def root():
    return {"message": "API is running"}


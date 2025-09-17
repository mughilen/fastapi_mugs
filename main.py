import os
from fastapi import FastAPI, Depends
from fastapi.responses import FileResponse
import pandas as pd
from schemas import CounselRequest
from schemas import CounselResponse
from ai.ollamas import Ollama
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

'''@app.get('/favicon.ico', include_in_schema=False)
async def favicon():
    return FileResponse("favicon.ico")'''

@app.post("/counseling", response_model=CounselResponse)
async def clg_rec(request: CounselRequest, user_id: str = Depends(get_user_identifier)):
    apply_rate_limit(user_id)
    dataset_str= ""
    try:
        data_path = "data/Pharma.csv"
        df = pd.read_csv(data_path)
        print(f"dataset loaded {data_path}")

        relevant_clgs = df[df['Stream'].str.lower().isin([interest.lower() for interest in request.interests])]
        if len(relevant_clgs)>20:
            relevant_clgs = relevant_clgs.head(20)
            dataset_str = relevant_clgs.to_string()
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
    recommend= ai_platform.chat(prompt_text)

    return CounselResponse(recommendation=recommend)

@app.get("/")
async def root():
    return {"message": "API is running"}


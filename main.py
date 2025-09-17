import json
from fastapi import FastAPI, Depends
from schemas import CounselRequest, CounselResponse
from ai.ollamas import Ollama
from ai.retrieve import Retriever
from auth.dependencies import get_user_identifier
from auth.throttling import apply_rate_limit

app = FastAPI()


def load_system_prompt():
    try:
        with open("prompt/system_prompt.md", "r") as f:
            return f.read()
    except FileNotFoundError:
        print("Warning: system_prompt.md not found.")
        return ""


# --- Setup AI components ---
SYSTEM_PROMPT = load_system_prompt()
ai_platform = Ollama(model="mistral")

retriever = None
retriever_error = None
try:
    retriever = Retriever()
except Exception as e:
    retriever_error = str(e)
    print(f"Retriever failed to initialize: {retriever_error}")


# --- End of Setup ---

@app.post("/counseling", response_model=CounselResponse)
async def cl_rec(request: CounselRequest, user_id: str = Depends(get_user_identifier)):
    apply_rate_limit(user_id)

    if not retriever:
        # Show retriever error in response instead of generic message
        error_message = f"Error: The recommendation engine is not available. Details: {retriever_error}"
        return CounselResponse(recommendation=error_message)

    interests_query = ", ".join(request.interests)
    similar_colleges = retriever.find_similar_colleges(interests_query, top_k=10)
    context_str = json.dumps(similar_colleges, indent=2)

    prompt_text = (
        f"Student Profile:\n"
        f"Interests: {interests_query}\n"
        f"Boards Marks: {request.board_marks}%\n"
        f"Entrance Exam Marks: {request.entrance_exam_marks}\n\n"
        f"Here is a list of potentially relevant colleges based on their interests:\n{context_str}\n\n"
        f"Based on the student's complete profile and ONLY using the colleges from the list provided above, "
        f"recommend the top 3 best-fit colleges and justify your choices."
    )

    full_prompt = f"{SYSTEM_PROMPT}\n\n{prompt_text}"
    response_text = ai_platform.chat(full_prompt)

    return CounselResponse(recommendation=response_text)


@app.get("/")
async def root():
    return {"message": "College Counseling API with RAG is running."}

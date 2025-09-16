
from pydantic import BaseModel, Field
from typing import List

class CounselRequest(BaseModel):
    interests: List[str] = Field(..., description= "A list of academic or extra-curricular interests")
    board_marks: float = Field(..., ge= 0, le = 100, description= "A list of academic board marks")
    entrance_exam_marks: float = Field(..., ge= 0, description= "A list of academic entrance exam marks")

class CounselResponse(BaseModel):
    recommendation: str = Field(..., description= "A list of academic recommendations")
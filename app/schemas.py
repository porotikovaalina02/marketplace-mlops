import json
from pathlib import Path
from typing import Annotated
from uuid import UUID
from pydantic import BaseModel, Field, StringConstraints

RULES = Path(__file__).resolve().parents[1] / "eval" / "rules.json"
MAX_CHARS = json.loads(RULES.read_text(encoding="utf-8-sig"))["max_chars"]

class Product(BaseModel):
    text: Annotated[str, StringConstraints(strict = True, strip_whitespace = True, min_length = 1, max_length = MAX_CHARS)]

class Prediction(BaseModel):
    category: str
    confidence: float = Field(ge = 0, le = 1)
    requires_review: bool
    model_version: str
    request_id: UUID

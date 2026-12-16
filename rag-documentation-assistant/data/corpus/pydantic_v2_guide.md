# Pydantic v2 Validation & Structured Outputs Guide

Pydantic v2 is the core data validation and settings management library used by FastAPI and LangChain/LangGraph for type-safe schemas and structured LLM outputs.

## BaseModel and Field Validation

Define schemas by subclassing `pydantic.BaseModel`. Pydantic v2 validates inputs at instantiation time using a Rust-backed validation core (`pydantic-core`).

```python
from pydantic import BaseModel, Field, field_validator

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000, description="User question")
    top_k: int = Field(default=4, ge=1, le=20)
    session_id: str | None = Field(default=None)

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question cannot be blank")
        return cleaned
```

### Key Migration Changes from Pydantic v1 to v2
- Replace `.dict()` with `.model_dump()`.
- Replace `.json()` with `.model_dump_json()`.
- Replace `parse_obj(...)` with `model_validate(...)`.
- Replace `@validator` with `@field_validator` (note: `@field_validator` methods require `@classmethod`).
- Replace inner `class Config:` with `model_config = ConfigDict(...)`.

## Structured Outputs for LLMs

In RAG pipelines, `with_structured_output()` binds a Pydantic schema to a chat model (such as `ChatGoogleGenerativeAI` or `ChatOpenAI`) so the LLM returns a validated Python object rather than brittle free-form JSON text.

```python
from typing import Literal
from pydantic import BaseModel, Field

class GradeResult(BaseModel):
    binary_score: Literal["relevant", "irrelevant"] = Field(
        description="Whether the document chunk helps answer the user question."
    )
    reason: str = Field(
        description="Brief 1-sentence justification for the relevance grade."
    )
```

Using `Literal` enums constrains the model output to exact allowed labels (`"relevant"` or `"irrelevant"`), eliminating fragile string matching like `"yes" in response.lower()`.

## Settings Management with `pydantic-settings`

`BaseSettings` loads configuration from environment variables and `.env` files automatically with type casting and validation.

```python
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    google_api_key: str
    gemini_model: str = "gemini-2.5-flash"
    chunk_size: int = 800
    chunk_overlap: int = 120

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
```

## Troubleshooting Pydantic Validation Errors

### `ValidationError` on Optional Fields
In Python 3.10+, typing `field: str | None = None` makes the field optional with a default of `None`. Writing `field: str | None` without `= None` still requires the key to be present in the input payload (even if its value is `None`).

### Extra Unexpected Fields
By default, Pydantic v2 ignores extra fields (`extra="ignore"`). Set `model_config = ConfigDict(extra="forbid")` on strict API schemas if unknown fields should trigger a `422` validation error.

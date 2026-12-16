# FastAPI Technical Reference & Developer Guide

FastAPI is a modern, high-performance web framework for building APIs with Python 3.8+ based on standard Python type hints.

## Core Architecture and Key Features

FastAPI is built on top of two core libraries:
- **Starlette** for web routing, middleware, WebSockets, and ASGI handling.
- **Pydantic** for request/response data validation, serialization, and automatic OpenAPI schema generation.

Key benefits include automatic interactive API documentation at `/docs` (Swagger UI) and `/redoc`, native `async`/`await` support, and dependency injection.

## Path Operations and Routing

Path operations map HTTP methods (`GET`, `POST`, `PUT`, `DELETE`, `PATCH`) and URL paths to Python handler functions.

```python
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel

app = FastAPI(title="Service API", version="1.0.0")

class ItemCreate(BaseModel):
    name: str
    price: float
    in_stock: bool = True

@app.post("/items", status_code=status.HTTP_201_CREATED)
async def create_item(item: ItemCreate):
    if item.price <= 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Price must be strictly positive."
        )
    return {"id": 1, **item.model_dump()}
```

### Query Parameters vs Path Parameters
- **Path parameters** are declared inside the route string, e.g., `@app.get("/items/{item_id}")`.
- **Query parameters** are function arguments not present in the path template, e.g., `skip: int = 0, limit: int = 10`.
- Use `fastapi.Query`, `fastapi.Path`, and `fastapi.Body` to attach constraints such as `min_length`, `ge`, `le`, or descriptions.

## Dependency Injection (`Depends`)

FastAPI includes a hierarchical dependency injection system via `Depends()`. Common uses include:
- Sharing database sessions or vector store clients across endpoints.
- Verifying authentication tokens or API keys.
- Enforcing rate limits or pagination parameters.

```python
from fastapi import Depends, Header, HTTPException

async def verify_api_key(x_api_key: str = Header(...)):
    if x_api_key != "secret-token":
        raise HTTPException(status_code=403, detail="Invalid API key")
    return x_api_key

@app.get("/protected")
async def protected_route(api_key: str = Depends(verify_api_key)):
    return {"status": "authorized"}
```

For resource cleanup (such as closing database connections), use `yield` dependencies. Code before `yield` executes before the request handler, and code after `yield` executes after the response is sent.

## Lifespan Events and Startup Initialization

Modern FastAPI applications use the `lifespan` async context manager instead of deprecated `@app.on_event("startup")` hooks to initialize models, database pools, or vector indexes once at startup and clean them up at shutdown.

```python
from contextlib import asynccontextmanager
from fastapi import FastAPI

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize resources before serving requests
    app.state.ready = True
    yield
    # Cleanup on shutdown
    app.state.ready = False

app = FastAPI(lifespan=lifespan)
```

## File Uploads and Form Data

To accept file uploads (`multipart/form-data`), install `python-multipart` and use `UploadFile` and `File`. `UploadFile` uses a spooled temporary file so large uploads do not exhaust memory and exposes async `.read()`, `.filename`, and `.content_type`.

```python
from fastapi import File, UploadFile

@app.post("/upload")
async def upload_files(files: list[UploadFile] = File(...)):
    results = []
    for file in files:
        content = await file.read()
        results.append({"filename": file.filename, "bytes": len(content)})
    return results
```

## Error Handling and Troubleshooting

### Common HTTP 422 Unprocessable Entity Errors
A `422 Unprocessable Entity` response occurs when request validation fails. Typical causes:
1. Sending JSON to an endpoint expecting `multipart/form-data` (`Form` / `UploadFile`), or vice versa.
2. Missing required fields in a Pydantic request body.
3. Passing a string where an `int` or `float` is expected and cannot be coerced.

### Blocking the Event Loop in `async def` Routes
Never call synchronous blocking I/O (e.g., `time.sleep`, blocking `requests.get`, or heavy CPU-bound embedding inference) directly inside an `async def` route without offloading. Either:
- Declare the route with regular `def` so FastAPI runs it in an external AnyIO threadpool, or
- Use `await asyncio.to_thread(blocking_fn, ...)` inside an `async def` handler.

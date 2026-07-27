import os
import secrets
import shutil
import uuid

from dotenv import load_dotenv
load_dotenv()  # no-op if .env doesn't exist; lets local dev use one without exporting vars manually

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

import rag_engine

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
os.makedirs(UPLOAD_DIR, exist_ok=True)

SUPPORTED_EXTS = {".pdf", ".docx", ".pptx", ".xlsx", ".xls", ".csv", ".txt", ".md"}

# Optional password gate. Unset (default) = fully open, no login required.
# Set APP_PASSWORD in your environment/.env to require HTTP Basic auth on the
# ENTIRE site (frontend + API) — browsers show their native login prompt once
# and then remember it for the whole origin, no app-side login page needed.
APP_PASSWORD = os.environ.get("APP_PASSWORD", "").strip()


app = FastAPI(title="Context Heatmap")

# CORS origins default to "*" for local/dev use. For a public deploy, set
# ALLOWED_ORIGINS to a comma-separated list (e.g. your deployed domain).
_origins = os.environ.get("ALLOWED_ORIGINS", "*")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in _origins.split(",")] if _origins != "*" else ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def basic_auth_gate(request: Request, call_next):
    if not APP_PASSWORD:
        return await call_next(request)  # auth disabled entirely

    header = request.headers.get("authorization", "")
    if header.startswith("Basic "):
        import base64
        try:
            decoded = base64.b64decode(header[6:]).decode("utf-8")
            _, _, password = decoded.partition(":")
            if secrets.compare_digest(password, APP_PASSWORD):
                return await call_next(request)
        except Exception:
            pass

    return Response(
        status_code=401,
        content="Unauthorized",
        headers={"WWW-Authenticate": 'Basic realm="Context Heatmap"'},
    )


@app.post("/api/upload")
async def upload_files(
    files: list[UploadFile] = File(...),
    workspace_id: str | None = Form(default=None),
):
    """Accepts one or more files at once, adds each to the (shared) workspace."""
    added = []
    errors = []

    for file in files:
        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in SUPPORTED_EXTS:
            errors.append({"filename": file.filename, "error": f"Unsupported type '{ext}'"})
            continue

        saved_name = f"{uuid.uuid4()}{ext}"
        saved_path = os.path.join(UPLOAD_DIR, saved_name)
        with open(saved_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        try:
            result = rag_engine.add_file(workspace_id, saved_path, file.filename)
            workspace_id = result["workspace_id"]  # lock subsequent files to the same workspace
            added.append(result)
        except Exception as e:
            errors.append({"filename": file.filename, "error": str(e)})

    if not added and errors:
        raise HTTPException(400, f"All uploads failed: {errors}")

    return {
        "workspace_id": workspace_id,
        "added": added,
        "errors": errors,
        "files": rag_engine.list_files(workspace_id) if workspace_id else [],
    }


@app.get("/api/workspace/{workspace_id}/files")
async def get_workspace_files(workspace_id: str):
    try:
        return {"files": rag_engine.list_files(workspace_id)}
    except KeyError:
        raise HTTPException(404, "Unknown workspace")


@app.get("/api/file/{workspace_id}/{file_id}")
async def get_file(workspace_id: str, file_id: str):
    try:
        path, filename = rag_engine.get_file_path(file_id, workspace_id)
    except KeyError:
        raise HTTPException(404, "Unknown file")
    return FileResponse(path, filename=filename)


@app.post("/api/ask")
async def ask_question(workspace_id: str = Form(...), question: str = Form(...)):
    try:
        return rag_engine.ask(workspace_id, question)
    except KeyError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"Failed to answer: {e}")


# Serve the frontend last so /api/* routes above take priority
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")

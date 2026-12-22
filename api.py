import os
import secrets
import time
from pathlib import Path
from threading import Lock
from typing import Literal

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, RedirectResponse
from src.demo_page import render_demo, render_documents, render_benchmarks
from src.document_api import router as documents_router, drop_expired, LOCK, SESSIONS
from src.web_api import router as web_router
from src.public_api import router as public_router
from contextlib import asynccontextmanager
import asyncio
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from prometheus_client import Counter, Histogram, make_asgi_app
from pydantic import BaseModel, Field

from pipeline import build_index
from src.chunking import parse_document
from src.demo_data import demo_index, demo_questions
from src.gemini_client import GeminiClient
from src.search import run_search
from src.storage import load_index

load_dotenv(".env")

@asynccontextmanager
async def lifespan(app):
    async def prune():
        while True:
            await asyncio.sleep(15)
            with LOCK:
                drop_expired()
    pruning = asyncio.create_task(prune())
    try:
        yield
    finally:
        pruning.cancel()
        with LOCK:
            SESSIONS.clear()

app = FastAPI(lifespan=lifespan,
    title="GraphRAG Evidence Engine",
    version="2.0.0-local"
)

app.include_router(documents_router)
app.include_router(web_router)
app.include_router(public_router)

bearer_scheme = HTTPBearer(auto_error=False)


def require_token(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme)
):
    expected = os.getenv("GRAPHRAG_API_TOKEN", "")

    if not expected:
        raise HTTPException(503, "API access token is not configured")

    if not credentials or not secrets.compare_digest(
        credentials.credentials.encode("utf-8"),
        expected.encode("utf-8")
    ):
        raise HTTPException(
            401,
            "Invalid or missing access token",
            headers={"WWW-Authenticate": "Bearer"}
        )


index = demo_index()


class SearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    mode: Literal[
        "TF-IDF baseline",
        "Graph + text",
        "Community + text"
    ] = "TF-IDF baseline"
    top_k: int = Field(default=5, ge=1, le=20)
    generate: bool = False


@app.get("/", include_in_schema=False)
def homepage():
    return RedirectResponse("/explore")

def demo_packet(case, q=None):
    if q is not None:
        q = q.strip()
        if not 1 <= len(q) <= 240:
            raise HTTPException(422, "Enter a question of up to 240 characters")
        matched = next((item for item in demo_questions() if item["question"].casefold() == q.casefold()), None)
        question = matched or {"id":"custom","question":q,"required_sources":[]}
    else:
        question = next((item for item in demo_questions() if item["id"] == case), None)
        if question is None:
            raise HTTPException(404, "Unknown demo question")
    fixture = demo_index()
    data = {"question":question["question"], "required_sources":question["required_sources"],
            "results":[run_search(question["question"],fixture,mode,top_k=3)
                       for mode in ("TF-IDF baseline","Graph + text")]}
    return data, question["id"]

@app.get("/explore", response_class=HTMLResponse, include_in_schema=False)
def explorer():
    data, case = demo_packet("multi-1")
    return HTMLResponse(render_demo(data,case,sample=False))

@app.get("/samples", response_class=HTMLResponse, include_in_schema=False)
def samples(case: str = "multi-1", q: str | None = None):
    data, selected = demo_packet(case,q)
    return HTMLResponse(render_demo(data,selected))

@app.get("/demo")
def demo(request: Request, response: Response, case: str = "multi-1",
         format: Literal["auto","json"] = "auto", q: str | None = None):
    data, selected = demo_packet(case,q)
    if format == "auto" and "text/html" in request.headers.get("accept",""):
        return HTMLResponse(render_demo(data,selected),headers={"Vary":"Accept"})
    response.headers["Vary"]="Accept"
    return data

@app.get("/documents", response_class=HTMLResponse, include_in_schema=False)
def document_page():
    return HTMLResponse(render_documents())

@app.get("/benchmarks", response_class=HTMLResponse, include_in_schema=False)
def benchmarks_page():
    return HTMLResponse(render_benchmarks())

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY"))
    }


@app.get("/index/stats", dependencies=[Depends(require_token)])
def index_stats():
    return index["stats"]


@app.post("/search", dependencies=[Depends(require_token)])
def search(request: SearchRequest, response: Response):
    client = None

    if not request.question.strip():
        raise HTTPException(422, "Question cannot be blank")

    if request.generate:
        key = os.getenv("GEMINI_API_KEY")

        if not key:
            raise HTTPException(503, "Gemini is not configured")

        client = GeminiClient(key)

    result = run_search(
        request.question,
        index,
        mode=request.mode,
        top_k=request.top_k,
        client=client
    )

    if result["status"] == "error":
        response.status_code = 502
    return result




index_workspace = Path("output/api_index")
index_lock = Lock()

if (index_workspace / "index.json").exists():
    index = load_index(index_workspace / "index.json")


class DocumentInput(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    text: str = Field(min_length=1, max_length=50000)


class IndexRequest(BaseModel):
    documents: list[DocumentInput] = Field(
        min_length=1, max_length=20
    )


@app.post("/index", dependencies=[Depends(require_token)])
def create_index(request: IndexRequest, response: Response):
    global index

    key = os.getenv("GEMINI_API_KEY")

    if not key:
        raise HTTPException(503, "Gemini is not configured")

    try:
        documents = [
            parse_document(doc.name, doc.text.encode("utf-8"))
            for doc in request.documents
        ]

        names = [doc["source"] for doc in documents]

        if len(set(names)) != len(names):
            raise ValueError("Document names must be unique")

        with index_lock:
            candidate = build_index(
                documents,
                index_workspace,
                GeminiClient(key)
            )

            if candidate["status"] == "complete":
                index = candidate

        if candidate["status"] != "complete":
            response.status_code = 502
        return {
            "status": candidate["status"],
            "index_id": candidate["index_id"],
            "stats": candidate["stats"],
            "failures": candidate["failures"]
        }

    except ValueError as exc:
        raise HTTPException(422, str(exc))



REQUEST_COUNT = Counter(
    "graphrag_http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"]
)

REQUEST_LATENCY = Histogram(
    "graphrag_http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25,
             0.5, 1, 2.5, 5, 10, 30, 60, 180)
)


@app.middleware("http")
async def monitor_requests(request, call_next):
    started = time.perf_counter()
    status = 500

    try:
        response = await call_next(request)
        if request.url.path.startswith(("/documents", "/public", "/search", "/index")):
            response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        status = response.status_code
        return response

    finally:
        route = request.scope.get("route")
        endpoint = getattr(route, "path", "unknown")

        REQUEST_COUNT.labels(
            request.method, endpoint, str(status)
        ).inc()

        REQUEST_LATENCY.labels(
            request.method, endpoint
        ).observe(time.perf_counter() - started)


app.mount("/metrics", make_asgi_app())

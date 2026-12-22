"""Bounded public BYOK research; do not persist or echo provider credentials."""
import json
from threading import BoundedSemaphore

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from .web_research import research, validate_payload

router = APIRouter()
SLOTS = BoundedSemaphore(1)
HEADERS = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}


def reply(data, status=200):
    return JSONResponse(data, status_code=status, headers=HEADERS)


def run(*args):
    if not SLOTS.acquire(blocking=False):
        return reply({"detail": "Web research is busy. Retry shortly."}, 429)
    try:
        return reply(research(*args))
    except Exception:
        return reply({"detail": "Web research failed. No answer was generated."}, 503)
    finally:
        SLOTS.release()


@router.post("/public/web")
async def public_web(request: Request):
    """Search public web evidence using credentials provided for this request."""
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        return reply({"detail": "Expected JSON."}, 415)
    try:
        raw = bytearray()
        async for chunk in request.stream():
            if len(raw) + len(chunk) > 4096:
                return reply({"detail": "Research request too large."}, 413)
            raw.extend(chunk)
        args = validate_payload(json.loads(raw))
    except (ValueError, TypeError):
        return reply({"detail": "Invalid research request. Check question and provider keys."}, 422)
    return await run_in_threadpool(run, *args)

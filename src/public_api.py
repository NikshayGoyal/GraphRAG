"""Recovered explorer API contracts. Unrecovered integrations fail explicitly."""
import json
import math
from threading import BoundedSemaphore
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from . import semantic

router = APIRouter(prefix='/public')
SLOTS = BoundedSemaphore(1)

def match(q, candidates):
    if not SLOTS.acquire(False):
        return JSONResponse({'detail':'Semantic matching is busy'},status_code=429)
    try:
        if not semantic.LOCK.acquire(False):
            return JSONResponse({'detail':'Semantic matching is busy'},status_code=429)
        try:
            scores = [float(v) for v in semantic.similarities(semantic.public_encoder(),q,candidates)]
        finally:
            semantic.LOCK.release()
        if len(scores)!=len(candidates) or not all(math.isfinite(v) for v in scores):
            raise ValueError
        return JSONResponse({'scores':scores})
    except Exception:
        return JSONResponse({'detail':'Local semantic model unavailable. No score invented.'},status_code=503)
    finally:
        SLOTS.release()

@router.post('/match')
async def matches(request: Request):
    if request.headers.get('content-type','').split(';')[0].strip().lower()!='application/json':
        return JSONResponse({'detail':'Expected JSON'},status_code=415)
    raw=bytearray()
    async for chunk in request.stream():
        if len(raw)+len(chunk)>100_000:
            return JSONResponse({'detail':'Request too large'},status_code=413)
        raw.extend(chunk)
    try:
        body=json.loads(raw)
        q,candidates=body['question'],body['candidates']
        if (set(body)!={'question','candidates'} or not isinstance(q,str) or not 1<=len(q.strip())<=1000
            or not isinstance(candidates,list) or not 1<=len(candidates)<=80
            or not all(isinstance(c,str) and 1<=len(c)<=512 and c.strip() for c in candidates)):
            raise ValueError
    except (ValueError,TypeError,KeyError):
        return JSONResponse({'detail':'Invalid semantic request'},status_code=422)
    return await run_in_threadpool(match,q,candidates)

@router.post('/news')
def news_unavailable():
    return JSONResponse({'detail':'Standalone news index not recovered. Use optional Live web research with a Tavily key for dated evidence.'},status_code=503)

@router.get('/sources/{route}')
def source_unavailable(route: str):
    return JSONResponse({'detail':'Specialized source adapter not recovered. Use optional Live web research with an appropriate source.'},status_code=503)

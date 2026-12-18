#!/usr/bin/env python3
"""
Единый локальный OpenAI-compatible шлюз для LangFlow (LLM + Эмбеддинги).
Слушает порт 8081 (http://127.0.0.1:8081/v1):
- GET  /v1/models           -> отдает 'local-model' (LLM) и 'all-MiniLM-L6-v2' (Embeddings)
- POST /v1/embeddings       -> вычисляет 384-мерные векторы локально через SentenceTransformer
- POST /v1/chat/completions -> проксирует запросы на локальный llama-server (порт 8080)

Запуск:
    .venv/bin/python3 local_openai_gateway.py
"""

import argparse
import os
import time
from typing import Any, Dict, List, Optional, Union

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

LLAMA_UPSTREAM_URL = os.getenv("LLAMA_UPSTREAM_URL", "http://127.0.0.1:8080/v1")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")

app = FastAPI(title="Local OpenAI-Compatible Gateway (LLM + Embeddings)")
_embedder = None


def _get_embedder():
    """Ленивая загрузка SentenceTransformer при первом обращении."""
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer

        _embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedder


class EmbeddingRequest(BaseModel):
    input: Union[str, List[str], List[int], List[List[int]]]
    model: str = EMBEDDING_MODEL_NAME
    encoding_format: Optional[str] = "float"


def _normalize_embedding_inputs(raw_input: Union[str, List[str], List[int], List[List[int]]]) -> List[str]:
    """Приводит любой допустимый OpenAI input (str, list[str], token ids) к списку строк."""
    if isinstance(raw_input, str):
        return [raw_input]
    if not isinstance(raw_input, list):
        return [str(raw_input)]
    if not raw_input:
        return []
    if all(isinstance(x, str) for x in raw_input):
        return [str(x) for x in raw_input]

    # Обработка токенов (langchain OpenAIEmbeddings иногда шлет list[list[int]] при tiktoken)
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
    except Exception:
        enc = None

    if all(isinstance(x, int) for x in raw_input):
        token_lists = [raw_input]
    else:
        token_lists = [x if isinstance(x, list) else [x] for x in raw_input]

    texts: List[str] = []
    for tokens in token_lists:
        if enc is not None and all(isinstance(t, int) for t in tokens):
            texts.append(enc.decode(tokens))
        else:
            texts.append(" ".join(str(t) for t in tokens))
    return texts


@app.get("/v1/models")
async def list_models() -> Dict[str, Any]:
    now = int(time.time())
    return {
        "object": "list",
        "data": [
            {
                "id": "local-model",
                "object": "model",
                "created": now,
                "owned_by": "llama-server",
            },
            {
                "id": EMBEDDING_MODEL_NAME,
                "object": "model",
                "created": now,
                "owned_by": "sentence-transformers",
            },
        ],
    }


@app.post("/v1/embeddings")
async def create_embeddings(req: EmbeddingRequest) -> Dict[str, Any]:
    texts = _normalize_embedding_inputs(req.input)
    if not texts:
        return {"object": "list", "data": [], "model": req.model, "usage": {"prompt_tokens": 0, "total_tokens": 0}}

    embedder = _get_embedder()
    vectors = embedder.encode(texts, normalize_embeddings=True).tolist()
    approx_tokens = sum(max(1, len(t.split())) for t in texts)

    data = [
        {"object": "embedding", "embedding": vec, "index": idx}
        for idx, vec in enumerate(vectors)
    ]
    return {
        "object": "list",
        "data": data,
        "model": req.model,
        "usage": {
            "prompt_tokens": approx_tokens,
            "total_tokens": approx_tokens,
        },
    }


@app.post("/v1/chat/completions")
async def proxy_chat_completions(request: Request):
    body = await request.json()
    target_url = f"{LLAMA_UPSTREAM_URL.rstrip('/')}/chat/completions"
    stream = bool(body.get("stream", False))

    if stream:
        async def _stream_gen():
            async with httpx.AsyncClient(timeout=180.0) as client:
                try:
                    async with client.stream("POST", target_url, json=body) as resp:
                        async for chunk in resp.aiter_bytes():
                            yield chunk
                except httpx.RequestError as exc:
                    err = f'{{"error": "Upstream llama-server error: {exc}"}}'
                    yield f"data: {err}\n\n".encode("utf-8")

        return StreamingResponse(_stream_gen(), media_type="text/event-stream")

    async with httpx.AsyncClient(timeout=180.0) as client:
        try:
            resp = await client.post(target_url, json=body)
        except httpx.RequestError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Не удалось подключиться к llama-server ({target_url}): {exc}",
            ) from exc

    return JSONResponse(status_code=resp.status_code, content=resp.json())


def main() -> None:
    parser = argparse.ArgumentParser(description="Local OpenAI-compatible gateway (LLM + Embeddings)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8081)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

"""
main.py —— FastAPI 入口：POST /ask 问答，GET /health 健康检查。

启动：uvicorn app.main:app --port 8000
索引在启动时一次性建好（语料只有几十条，毫秒级）；语料大了才需要离线建索引、持久化。
"""
from fastapi import FastAPI

from .generator import llm_configured
from .pipeline import RagPipeline
from .schemas import AskRequest, AskResponse

app = FastAPI(title="法律条文 RAG 问答（假释/减刑）", version="0.1.0")
pipeline = RagPipeline()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "chunks": len(pipeline.chunks),
        "vector_backend": pipeline.retriever.vector_backend,
        "llm": "configured" if llm_configured() else "not configured (extractive mode)",
    }


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    return pipeline.ask(req.question, req.top_k)

"""
pipeline.py —— 把各步串起来：检索 → 门槛判断 → 生成 → 引用校验 → 结构化输出。

    question
      │ retriever.search        （混合检索 + RRF，取 top_k 条）
      ▼
    相关性门槛 ── 两路都几乎没命中 ──► 拒答（问的不是本库范围，例如离婚财产）
      │
      ▼ generator               （有 key 走 LLM，没 key / 失败走抽取式）
      ▼ validator               （引用必须在检索结果里、引文必须逐字存在）
      ▼
    AskResponse(answer, citations, confidence, ...)
"""
import math
from collections import Counter

from .generator import generate_extractive, generate_llm, llm_configured
from .loader import load_corpus
from .retriever import HybridRetriever, tokenize
from .schemas import AskResponse, Citation, RetrievedItem
from .validator import validate

# 两路都低于门槛 = 问题和库里任何一条都不沾边，直接拒答。
# 数值来自观察：20 道库内题 BM25 最高分的最小值 3.14；5 道库外题 BM25 最高 0.82、向量最高 0.096。
# 样本很小，换语料或换向量模型后必须重新标定。
MIN_BM25 = 2.0
MIN_VEC = 0.15
REFUSE_TEXT = "依据现有条文无法可靠回答这个问题。本库只收录了假释、减刑相关的部分条文。"


class RagPipeline:
    def __init__(self):
        self.chunks = load_corpus()
        self.retriever = HybridRetriever(self.chunks)
        # 抽取式挑句子时用的词 idf（越少见的词权重越高）
        df = Counter(t for c in self.chunks for t in set(tokenize(c.text)))
        n = len(self.chunks)
        self.idf = {g: math.log((n + 1) / (f + 1)) + 1 for g, f in df.items()}

    def ask(self, question: str, top_k: int = 5) -> AskResponse:
        hits = self.retriever.search(question, top_k)
        retrieved = [RetrievedItem(id=h["chunk"].id, law=h["chunk"].law,
                                   article_label=h["chunk"].article_label, score=h["score"])
                     for h in hits]

        best_bm25 = max(h["bm25"] for h in hits)
        best_vec = max(h["vec"] for h in hits)
        if best_bm25 < MIN_BM25 and best_vec < MIN_VEC:
            return AskResponse(answer=REFUSE_TEXT, citations=[], confidence=0.0,
                               mode="none", refused=True, retrieved=retrieved,
                               validation_notes=[f"检索相关性过低 bm25={best_bm25:.2f} vec={best_vec:.2f}"])

        mode, notes = "extractive", []
        if llm_configured():
            try:
                result, mode = generate_llm(question, hits), "llm"
            except Exception as e:  # 超时 / 格式错 / 网络问题：降级，不让接口 500
                notes.append(f"LLM 调用失败，降级为抽取式：{type(e).__name__}")
                result = generate_extractive(question, hits, self.idf)
        else:
            result = generate_extractive(question, hits, self.idf)

        valid, problems = validate(result, hits)
        notes += problems
        mention_problem = any("回答正文提到" in p for p in problems)

        if not valid or mention_problem:
            return AskResponse(answer=REFUSE_TEXT, citations=[], confidence=0.0, mode=mode,
                               refused=True, validation_notes=notes, retrieved=retrieved)

        confidence = self._confidence(result, hits, valid)
        return AskResponse(answer=result["answer"], citations=[Citation(**c) for c in valid],
                           confidence=confidence, mode=mode, validation_notes=notes,
                           retrieved=retrieved)

    @staticmethod
    def _confidence(result: dict, hits: list[dict], valid: list[dict]) -> float:
        """LLM 模式：用模型自报值 × 引用合格率；抽取式：看两路检索是否都把第一名排第一。"""
        n_cited = len(result.get("citations") or []) or 1
        ratio = len(valid) / n_cited
        if result.get("confidence") is not None:
            try:
                return round(max(0.0, min(1.0, float(result["confidence"]))) * ratio, 2)
            except (TypeError, ValueError):
                pass
        top = hits[0]
        agree_bm25 = top["bm25"] >= max(h["bm25"] for h in hits)
        agree_vec = top["vec"] >= max(h["vec"] for h in hits)
        base = 0.8 if (agree_bm25 and agree_vec) else 0.6 if (agree_bm25 or agree_vec) else 0.4
        return round(base * ratio, 2)

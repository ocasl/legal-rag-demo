"""
retriever.py —— 混合检索：BM25（关键词）+ 向量（语义）→ RRF 融合排序。

数据流第 2 步：question → 两路各自打分排序 → RRF 合成一个排名 → top_k 条法条

为什么要两路：
- BM25 擅长精确词：「累犯」「财产性判项」「二百七十三条」这种法律术语，一个字都不能差。
- 向量擅长换说法：用户问「出狱后要遵守什么」，原文写的是「被宣告假释的犯罪分子，应当遵守」。
两路互补，单用任何一路都会漏。

向量这一路默认用「字符二元组 TF-IDF + 余弦」——纯 numpy，离线、零模型下载，
能抓住部分换说法（共享字片段）。设置环境变量 EMBED_MODEL（如 BAAI/bge-small-zh-v1.5）
且装了 sentence-transformers 时，自动换成真正的语义向量。

为什么用 RRF 融合而不是把分数相加：BM25 分数没有上限（几到几十），余弦在 0~1，
直接相加量纲不同；RRF 只看名次：score = Σ 1/(k + rank)，简单、稳、不用调权重。
"""
import math
import os
import re
from collections import Counter

import jieba
import numpy as np
from rank_bm25 import BM25Okapi

from .schemas import Chunk

jieba.setLogLevel(60)  # 关掉 jieba 启动日志
# 法律术语加进词典，避免被切碎（"考验期限" 不该切成 "考验/期限" 之外的怪组合）
for w in ["假释", "减刑", "累犯", "考验期限", "社区矫正", "财产性判项", "立功表现",
          "重大立功表现", "悔改表现", "再犯罪的危险", "死刑缓期执行", "无期徒刑",
          "有期徒刑", "执行机关", "撤销假释", "建议书", "合议庭", "收监", "数罪并罚"]:
    jieba.add_word(w)

STOPWORDS = set("能不能 不能 可不可以 会不会 能否 是否 需要 应该 一般 的 了 吗 呢 么 是 在 和 与 或 及 等 有 被 对 从 把 就 也 都 要 会 能 可以 什么 怎么 如何 哪些 多少 多久 一个 这个 那个 请问 ， 。 ？ ？ 、 ； ： “ ” （ ） ( ) ? , .".split())
RRF_K = 60


def tokenize(text: str) -> list[str]:
    return [t for t in jieba.lcut(text) if t.strip() and t not in STOPWORDS]


def char_ngrams(text: str, n: int = 2) -> list[str]:
    s = re.sub(r"[\s，。；：、“”（）()]", "", text)
    return [s[i:i + n] for i in range(len(s) - n + 1)]


def index_text(c: Chunk) -> str:
    # 把法名、条号也放进被检索的文本：用户问「刑法第81条」「监狱法」时能直接命中
    return f"{c.law} {c.law_full} {c.article_label} 第{c.article}条 {c.text}"


class TfidfVectors:
    """默认的离线"向量"：字符 bigram 的 TF-IDF，L2 归一化后点积 = 余弦相似度。"""

    def __init__(self, docs: list[str]):
        grams = [Counter(char_ngrams(d)) for d in docs]
        df = Counter(g for doc in grams for g in doc)
        self.vocab = {g: i for i, g in enumerate(df)}
        n = len(docs)
        self.idf = np.array([math.log((n + 1) / (df[g] + 1)) + 1 for g in self.vocab])
        self.matrix = np.vstack([self._vec(doc) for doc in grams])

    def _vec(self, counts: Counter) -> np.ndarray:
        v = np.zeros(len(self.vocab))
        for g, c in counts.items():
            if g in self.vocab:
                v[self.vocab[g]] = c
        v *= self.idf
        norm = np.linalg.norm(v)
        return v / norm if norm else v

    def query(self, q: str) -> np.ndarray:
        return self.matrix @ self._vec(Counter(char_ngrams(q)))


class EmbeddingVectors:
    """可选：真正的语义向量（需要 sentence-transformers 和模型文件）。"""

    def __init__(self, docs: list[str], model_name: str):
        from sentence_transformers import SentenceTransformer  # 只在启用时才导入
        self.model = SentenceTransformer(model_name)
        self.matrix = self.model.encode(docs, normalize_embeddings=True)

    def query(self, q: str) -> np.ndarray:
        return self.matrix @ self.model.encode([q], normalize_embeddings=True)[0]


def build_vectors(docs: list[str]):
    name = os.getenv("EMBED_MODEL")
    if name:
        try:
            return EmbeddingVectors(docs, name), "embedding:" + name
        except Exception as e:  # 没装库 / 没模型：降级，不让服务起不来
            print(f"[retriever] 向量模型加载失败，降级为 TF-IDF：{e}")
    return TfidfVectors(docs), "char-bigram-tfidf"


class HybridRetriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        docs = [index_text(c) for c in chunks]
        self.bm25 = BM25Okapi([tokenize(d) for d in docs])
        self.vectors, self.vector_backend = build_vectors(docs)

    def search(self, question: str, top_k: int = 5) -> list[dict]:
        bm25_scores = self.bm25.get_scores(tokenize(question))
        vec_scores = self.vectors.query(question)

        bm25_rank = np.argsort(-bm25_scores)
        vec_rank = np.argsort(-vec_scores)

        fused: dict[int, float] = {}
        for ranking in (bm25_rank, vec_rank):
            for r, idx in enumerate(ranking):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (RRF_K + r + 1)

        order = sorted(fused, key=fused.get, reverse=True)[:top_k]
        return [{
            "chunk": self.chunks[i],
            "score": round(fused[i], 5),
            "bm25": float(bm25_scores[i]),
            "vec": float(vec_scores[i]),
        } for i in order]

"""
generator.py —— 根据检索到的法条生成回答。两种模式：

1) llm：配置了 LLM_BASE_URL / LLM_API_KEY / LLM_MODEL 时，调用任意 OpenAI 兼容接口
   （DeepSeek、通义、本地 vLLM/Ollama 都行），要求模型只输出 JSON。
2) extractive：没配 key 或调用失败时降级——不"生成"新句子，直接从最相关的那条里
   挑出和问题最贴近的一句原文作为回答。永远不会编造，但也不会帮你概括推理。

降级的意义：演示/面试现场没网、没 key 也能完整跑通；线上 LLM 超时也能给出兜底答案。
"""
import json
import os
import re

import httpx

from .retriever import tokenize

SYSTEM_PROMPT = """你是法律条文问答助手。只能依据用户给出的【参考条文】回答，不得使用条文以外的知识。
必须只输出一个 JSON 对象，格式：
{"answer": "中文回答", "citations": [{"law": "法名简称", "article": 条号数字, "quote": "从该条原文逐字摘抄的片段"}], "confidence": 0到1之间的小数}
规则：
- quote 必须是参考条文里逐字存在的连续片段，不要改写。
- 参考条文不足以回答时，answer 写"依据现有条文无法回答"，citations 为空，confidence 低于 0.3。"""


def llm_configured() -> bool:
    return all(os.getenv(k) for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"))


def build_context(hits: list[dict]) -> str:
    parts = []
    for h in hits:
        c = h["chunk"]
        parts.append(f"[{c.law} 第{c.article}条（{c.article_label}）]\n{c.text}")
    return "\n\n".join(parts)


def _extract_json(text: str) -> dict:
    """模型有时会包一层 ```json ... ```，这里把第一个 {...} 抠出来。"""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("模型输出里没有 JSON")
    return json.loads(m.group(0))


def generate_llm(question: str, hits: list[dict], timeout: float = 30.0) -> dict:
    url = os.environ["LLM_BASE_URL"].rstrip("/") + "/chat/completions"
    payload = {
        "model": os.environ["LLM_MODEL"],
        "temperature": 0,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"【参考条文】\n{build_context(hits)}\n\n【问题】{question}"},
        ],
    }
    headers = {"Authorization": f"Bearer {os.environ['LLM_API_KEY']}"}
    resp = httpx.post(url, json=payload, headers=headers, timeout=timeout)
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    return _extract_json(content)


def _best_sentence(question: str, text: str, idf: dict[str, float] | None = None) -> str:
    """在一条法条里按 "。；\\n" 切句，返回和问题重合最多的一句。

    重合按 jieba 分词（去掉"可以""吗"这类停用词）算，并用 idf 加权：
    「累犯」这种少见的词比「假释」更有区分度。早期版本按字符二元组数重合，
    问"累犯可以假释吗"会挑中第81条第一款"……可以假释"那句——恰好答反。
    """
    sentences = [s.strip() for s in re.split(r"(?<=[。；])|\n", text) if s.strip()]
    q = set(tokenize(question))
    w = idf or {}
    best = max(range(len(sentences)),
               key=lambda i: sum(w.get(t, 1.0) for t in q & set(tokenize(sentences[i]))))
    picked = [sentences[best]]
    # "应当遵守下列规定：" 这种引出列表的句子，单独返回没有信息量，把后面的（一）（二）……带上
    if picked[0].endswith("："):
        for s in sentences[best + 1:]:
            if not s.startswith("（"):
                break
            picked.append(s)
    return "\n".join(picked)


def generate_extractive(question: str, hits: list[dict], idf: dict[str, float] | None = None) -> dict:
    top = hits[0]["chunk"]
    sentence = _best_sentence(question, top.text, idf)
    return {
        "answer": f"根据《{top.law_full}》{top.article_label}：{sentence}",
        "citations": [{"law": top.law, "article": top.article, "quote": sentence}],
        "confidence": None,  # 由 pipeline 按检索一致性来估
    }

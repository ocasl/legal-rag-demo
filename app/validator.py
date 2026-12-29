"""
validator.py —— 引用校验：防止"看起来有出处、其实是编的"。

数据流第 4 步：生成结果 → 逐条检查引用 → 去掉不合格的 → 一条都不剩就拒答

检查两件事：
1. citations 里的每一条（法名 + 条号）必须在本次检索结果里——模型不能引用它没看到的条文；
   quote 必须能在那条原文里逐字找到——不能改写后冒充原文。
2. answer 正文里提到的 "第xx条"，必须是检索到的条号，或者出现在检索到的条文原文里
   （例如第82条原文里写着"依照本法第七十九条"，回答里转述它是允许的）。

法律场景里，一个编出来的条号比答不上来危害大得多：它会被直接抄进文书。
所以这里宁可拒答，也不放过一个对不上的引用。
"""
import re

from .loader import cn2int

MENTION_RE = re.compile(r"第([零〇一二两三四五六七八九十百千]+|\d+)条")


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s)


def _to_int(num: str) -> int:
    return int(num) if num.isdigit() else cn2int(num)


def validate(result: dict, hits: list[dict]) -> tuple[list[dict], list[str]]:
    """返回 (合格的引用列表, 问题说明列表)。"""
    by_key = {(h["chunk"].law, h["chunk"].article): h["chunk"] for h in hits}
    notes: list[str] = []
    valid: list[dict] = []

    for cit in result.get("citations") or []:
        try:
            key = (str(cit["law"]), int(cit["article"]))
        except (KeyError, TypeError, ValueError):
            notes.append(f"引用格式不对，已丢弃：{cit}")
            continue
        chunk = by_key.get(key)
        if chunk is None:
            notes.append(f"引用了检索结果之外的条文 {key[0]}第{key[1]}条，已丢弃")
            continue
        quote = str(cit.get("quote", ""))
        if not quote or _norm(quote) not in _norm(chunk.text):
            notes.append(f"{chunk.law}{chunk.article_label} 的引文在原文中找不到，已丢弃")
            continue
        valid.append({"law": chunk.law, "article": chunk.article,
                      "article_label": chunk.article_label, "quote": quote})

    # 正文里提到的条号也要对得上
    retrieved_nums = {h["chunk"].article for h in hits}
    retrieved_text = _norm("".join(h["chunk"].text for h in hits))
    for m in MENTION_RE.finditer(result.get("answer", "")):
        n = _to_int(m.group(1))
        if n not in retrieved_nums and _norm(m.group(0)) not in retrieved_text:
            notes.append(f"回答正文提到 {m.group(0)}，但检索结果里没有这一条")

    return valid, notes

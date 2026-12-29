"""
loader.py —— 文档解析 + 按"条"切分。

数据流第 1 步：data/laws/*.txt  →  list[Chunk]
- 每个 txt 第一行是法律全称，后面每条以 "第xx条 " 开头，一条可以跨多行（多款、多项）。
- 切分粒度 = 一条。法律问答里"条"是天然的语义单元，也是引用的最小单位：
  按固定字数切会把一条切成两半（例如把"不得假释"的例外条件切到另一块），
  检索命中半条、引用也说不清是哪条。
"""
import json
import re
from pathlib import Path

from .schemas import Chunk

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# 行首的 "第八十一条"、"第二百七十三条"；正文中间的 "依照本法第七十九条" 不会被当成新条
ARTICLE_RE = re.compile(r"^第([零〇一二两三四五六七八九十百千]+)条\s*")

_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
           "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_UNITS = {"十": 10, "百": 100, "千": 1000}


def cn2int(s: str) -> int:
    """中文数字转整数：八十一 -> 81，二百七十三 -> 273，十 -> 10。"""
    total, num = 0, 0
    for ch in s:
        if ch in _DIGITS:
            num = _DIGITS[ch]
        elif ch in _UNITS:
            total += (num or 1) * _UNITS[ch]   # "十" 开头时 num=0，按 1 算
            num = 0
        else:
            raise ValueError(f"不认识的中文数字: {ch}")
    return total + num


def parse_law_file(path: Path, short_name: str, source: str = "") -> list[Chunk]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()]
    lines = [ln for ln in lines if ln]
    law_full, body = lines[0], lines[1:]

    chunks: list[Chunk] = []
    cur_label, cur_num, cur_lines = None, None, []

    def flush():
        if cur_label:
            chunks.append(Chunk(
                id=f"{short_name}-{cur_num}", law=short_name, law_full=law_full,
                article=cur_num, article_label=cur_label,
                text="\n".join(cur_lines), source=source,
            ))

    for ln in body:
        m = ARTICLE_RE.match(ln)
        if m:
            flush()
            cur_label = f"第{m.group(1)}条"
            cur_num = cn2int(m.group(1))
            cur_lines = [ln[m.end():]]
        elif cur_label:
            cur_lines.append(ln)        # 同一条的下一款 / 下一项
    flush()
    return chunks


def load_corpus(data_dir: Path = DATA_DIR) -> list[Chunk]:
    sources = json.loads((data_dir / "sources.json").read_text(encoding="utf-8"))
    chunks: list[Chunk] = []
    for path in sorted((data_dir / "laws").glob("*.txt")):
        short = path.stem
        chunks.extend(parse_law_file(path, short, sources.get(short, {}).get("source", "")))
    return chunks

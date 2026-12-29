"""
schemas.py —— 接口的数据结构（Pydantic）。

为什么单独放一个文件：请求/响应长什么样是"合同"，前端、测试、评估脚本都依赖它。
把它和业务逻辑分开，改逻辑时不会不小心改坏接口格式。
"""
from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """切分后的一个检索单元 = 一条法条。"""
    id: str                      # 例如 "刑法-81"
    law: str                     # 简称：刑法 / 刑事诉讼法 / 监狱法 / 减刑假释规定
    law_full: str                # 全称
    article: int                 # 条号（阿拉伯数字，方便比较）
    article_label: str           # 原文写法，例如 "第八十一条"
    text: str                    # 该条全文（不含条号）
    source: str = ""             # 原文来源 URL


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=500, examples=["累犯可以假释吗？"])
    top_k: int = Field(5, ge=1, le=10)


class Citation(BaseModel):
    law: str                     # 法名（简称）
    article: int                 # 条号
    article_label: str           # "第八十一条"
    quote: str                   # 引用的原文片段，必须能在该条原文里找到


class RetrievedItem(BaseModel):
    id: str
    law: str
    article_label: str
    score: float                 # RRF 融合分


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    confidence: float = Field(..., ge=0, le=1)
    mode: str                    # "llm" 或 "extractive"（没配 key 时的抽取式降级）
    refused: bool = False        # 检索不到可靠依据 / 引用校验不通过时拒答
    validation_notes: list[str] = []   # 引用校验发现的问题，方便排查
    retrieved: list[RetrievedItem] = []

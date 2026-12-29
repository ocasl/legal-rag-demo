# 法律条文 RAG 问答（假释 / 减刑）

一个小而完整的 RAG 服务：用户用大白话问假释、减刑相关的问题，服务从**公开法律条文**里检索依据，返回带**条号出处和原文引用**的 JSON 回答；引用对不上原文就拒答。

- Python + FastAPI + Pydantic
- 混合检索：BM25（jieba 分词）+ 向量，RRF 融合
- 生成：任意 OpenAI 兼容接口；**没配 key 自动降级为抽取式回答**，离线也能完整演示
- 引用校验：引用的条文必须在检索结果里，引文必须在原文里逐字存在
- 评估：20 道标注题，输出 Hit@3 / MRR / 引用准确率，附消融对比

> 只是技术演示，不构成法律意见。语料只收录了 27 条，问题超出范围会拒答。

## 架构

```mermaid
flowchart LR
    A[data/laws/*.txt<br/>法律原文] -->|loader：按"条"切分<br/>保留法名/条号/来源| B[(27 个 Chunk)]
    B --> C1[BM25 索引<br/>jieba 分词]
    B --> C2[向量索引<br/>默认 字符bigram TF-IDF<br/>可选 bge 等嵌入模型]
    Q[POST /ask 问题] --> C1 & C2
    C1 -->|排名| D[RRF 融合 top_k]
    C2 -->|排名| D
    D --> G{相关性门槛}
    G -->|两路都没命中| R[拒答]
    G -->|通过| E{配了 LLM?}
    E -->|是| F1[LLM 生成 JSON]
    E -->|否 / 调用失败| F2[抽取式：挑原文最相关的句子]
    F1 & F2 --> V[引用校验<br/>条号在检索结果内？引文逐字存在？]
    V -->|不通过| R
    V -->|通过| O[answer + citations + confidence]
```

## 目录

```
app/
  loader.py     解析 txt、按条切分、中文条号转数字
  retriever.py  BM25 + 向量 + RRF 混合检索
  generator.py  LLM 生成 / 抽取式降级
  validator.py  引用校验
  pipeline.py   串起整条管线、拒答门槛、置信度
  schemas.py    请求/响应结构
  main.py       FastAPI 接口
data/laws/      4 部法律/司法解释的相关条文
data/sources.json  每部法律的原文来源 URL 和交叉核对来源
eval/           golden.jsonl（20 题）+ run_eval.py
tests/          pytest（14 个）
```

## 怎么跑

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest -q                          # 单元测试
python -m eval.run_eval            # 评估
python -m eval.run_eval --ablation # 只用 BM25 / 只用向量 / 混合 对比
uvicorn app.main:app --port 8000   # 启动服务
```

接 LLM（可选，任意 OpenAI 兼容接口）：

```bash
export LLM_BASE_URL=https://api.deepseek.com/v1   # 或本地 vLLM / Ollama 的 /v1
export LLM_API_KEY=sk-...
export LLM_MODEL=deepseek-chat
```

换成真正的语义向量（可选）：`pip install sentence-transformers`，然后 `export EMBED_MODEL=BAAI/bge-small-zh-v1.5`。加载失败会自动退回 TF-IDF。

Docker：`docker build -t legal-rag . && docker run -p 8000:8000 legal-rag`

## 真实运行结果

以下是本机实际输出（Python 3.12.3，没配 LLM key，即抽取式模式，向量后端为字符 bigram TF-IDF）。

**pytest**

```
14 passed in 1.57s
```

**评估** `python -m eval.run_eval`

```
语料 27 条，向量后端 char-bigram-tfidf，题目 20 道

Hit@3        = 0.90
MRR@5        = 0.850
引用准确率   = 16/20 = 0.80   （生成模式：extractive）
库内拒答率   = 0/20
库外问题拒答 = 5/5

Top3 未命中的题：
  #1 判了有期徒刑的人，至少要服刑多久才能申请假释？  检索到=['刑法-65', '减刑假释规定-25', '刑法-83']  标准=['刑法-81']
  #19 刚减过刑，隔多久才能再假释？  检索到=['减刑假释规定-30', '减刑假释规定-31', '监狱法-33']  标准=['减刑假释规定-28']
```

**消融** `python -m eval.run_eval --ablation`

```
只用BM25    Hit@3=0.90  MRR@5=0.792
只用向量    Hit@3=0.90  MRR@5=0.854
混合RRF     Hit@3=0.90  MRR@5=0.850
```

实话说：在这 20 道题上，混合检索**没有**明显好过只用向量。原因是这里的"向量"只是字符 TF-IDF，和 BM25 看的都是字面重合，两路差别不大，融合的收益就小。混合检索真正起作用，要等向量换成语义模型、两路开始互补的时候。保留 `--ablation` 就是为了换模型后能马上验证。

**启动服务后 curl**

```bash
$ curl -s localhost:8765/health
{"status":"ok","chunks":27,"vector_backend":"char-bigram-tfidf","llm":"not configured (extractive mode)"}

$ curl -s -X POST localhost:8765/ask -H 'Content-Type: application/json' \
       -d '{"question":"累犯可以假释吗？","top_k":3}'
{
    "answer": "根据《中华人民共和国刑法》第八十一条：对累犯以及因故意杀人、强奸、抢劫、绑架、放火、爆炸、投放危险物质或者有组织的暴力性犯罪被判处十年以上有期徒刑、无期徒刑的犯罪分子，不得假释。",
    "citations": [
        {
            "law": "刑法",
            "article": 81,
            "article_label": "第八十一条",
            "quote": "对累犯以及因故意杀人、强奸、抢劫、绑架、放火、爆炸、投放危险物质或者有组织的暴力性犯罪被判处十年以上有期徒刑、无期徒刑的犯罪分子，不得假释。"
        }
    ],
    "confidence": 0.6,
    "mode": "extractive",
    "refused": false,
    "validation_notes": [],
    "retrieved": [
        {"id": "刑法-81", "law": "刑法", "article_label": "第八十一条", "score": 0.03227},
        {"id": "减刑假释规定-25", "law": "减刑假释规定", "article_label": "第二十五条", "score": 0.032},
        {"id": "刑法-65", "law": "刑法", "article_label": "第六十五条", "score": 0.03178}
    ]
}
```

库外问题（如"离婚后孩子抚养权归谁？"）返回 `refused: true`，`validation_notes` 里写明 `检索相关性过低 bm25=0.77 vec=0.00`。

## 设计取舍

| 选择 | 为什么 | 代价 |
|---|---|---|
| 按"条"切分，不按固定字数 | 条是法律的语义单元，也是引用单位；按字数切会把"可以假释"和"不得假释"切到两块 | 条文长短差异大（第78条很长），长条在 BM25 里有优势 |
| 法名、条号写进被检索文本 | 实测问"刑法第81条""监狱法第三十四条"时排第一 | 问"刑法第八十一条是什么内容"会被司法解释里"刑法第八十一条规定的……"那几条抢走第一（第22、24条），需要条号直达路由（见面试讲解练习 1） |
| BM25 + 向量，RRF 融合 | 法律术语要精确匹配，大白话提问要语义匹配；RRF 只看名次，不用对齐两种分数的量纲 | 现在的 TF-IDF 向量和 BM25 太像，收益小（见消融） |
| 没 key 时降级为抽取式 | 演示和面试现场没网也能跑；线上 LLM 超时也有兜底 | 抽取式只能摘一句原文，不会综合多条推理 |
| 引用校验 + 宁可拒答 | 法律文书里一个编出来的条号，比答不上来危害大得多 | 会把一些"内容对、引文略有改写"的 LLM 回答也拒掉 |
| 语料只收逐条核对过的原文 | 来源见 `data/sources.json`，每部都用第二个来源交叉核对；拿不准的不收 | 覆盖面小，只有 27 条 |

## 已知局限

- **语料小**：只有 4 部法律/司法解释的 27 条，问别的会拒答，或者答偏（拒答门槛只在 25 道题上标定过）。
- **检索失误**：第 1 题（"服刑多久能申请假释"）被"有期徒刑"这个高频词带偏到第65条；第 19 题（"减刑后隔多久再假释"）被"再假释"带到第30条。语义向量或查询改写应该能改善，还没验证。
- **口语词不认**："坐牢多久可以出狱假释"检索不到第81条，因为原文写的是"执行原判刑期"，字面上不重合（见面试讲解练习 2）。
- **置信度不准**：抽取式的 confidence 只看两路检索是否一致，检索错了也可能给 0.8。
- **抽取式只看一条**：问题需要合并两条法条才能答时（比如第81条 + 规定第23条），抽取式只摘第一条。
- **没测过的部分**：真实 LLM 接口只用 mock 测过 HTTP 解析（`test_llm_http_path_parses_openai_response`），没连过真模型；`EMBED_MODEL` 语义向量这条路径没跑过；本机没有 Docker，Dockerfile 没构建过。测试用的是 Python 3.12，Dockerfile 写的是 3.11。
- 法律条文会修订。入库前要对照国家法律法规数据库（flk.npc.gov.cn）复核时效。

## 数据来源

见 [`data/sources.json`](data/sources.json)。条文来自市场监管总局、国家信访局、司法部行政复议网、广东省公安厅等政府网站公开的法律文本，并用最高人民法院公报、上海市发改委、中山法院、山东法院等页面交叉核对。法律、法规、司法解释不受著作权法保护（《著作权法》第五条）。

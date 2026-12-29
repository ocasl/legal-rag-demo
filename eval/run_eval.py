"""
run_eval.py —— 用 golden.jsonl 评估检索和引用质量。

指标：
- Hit@3：前 3 条检索结果里至少有 1 条标准答案条文的题目占比（召回够不够）
- MRR@5：第一条标准答案条文排在第几名，取倒数再平均（排得够不够靠前）
- 引用准确率：最终回答给出的所有引用里，属于标准答案条文的比例
- 拒答率：被拒答的题目占比（库内问题理论上不该拒答）
另外跑几道库外问题，看拒答是否生效。

用法：python -m eval.run_eval      （在项目根目录）
对比消融：python -m eval.run_eval --ablation   （分别只用 BM25、只用向量、混合）
"""
import argparse
import json
from pathlib import Path

import numpy as np

from app.pipeline import RagPipeline

GOLDEN = Path(__file__).with_name("golden.jsonl")
OUT_OF_SCOPE = ["离婚后孩子抚养权归谁？", "公司拖欠工资怎么办？", "今天天气怎么样", "交通事故怎么赔偿", "故意伤害罪判几年？"]


def rank_metrics(ranked_ids: list[list[str]], golds: list[set[str]]) -> tuple[float, float]:
    hit3, rr = [], []
    for ids, gold in zip(ranked_ids, golds):
        hit3.append(any(i in gold for i in ids[:3]))
        rr.append(next((1 / (r + 1) for r, i in enumerate(ids[:5]) if i in gold), 0.0))
    return float(np.mean(hit3)), float(np.mean(rr))


def ablation(p: RagPipeline, items: list[dict]):
    """只用 BM25 / 只用向量 时的 Hit@3、MRR，和混合对比。"""
    golds = [set(it["gold"]) for it in items]
    ids = [c.id for c in p.chunks]
    from app.retriever import tokenize
    bm25_ranked, vec_ranked = [], []
    for it in items:
        s = p.retriever.bm25.get_scores(tokenize(it["question"]))
        bm25_ranked.append([ids[i] for i in np.argsort(-s)])
        v = p.retriever.vectors.query(it["question"])
        vec_ranked.append([ids[i] for i in np.argsort(-v)])
    hybrid = [[h["chunk"].id for h in p.retriever.search(it["question"], 5)] for it in items]
    for name, ranked in [("只用BM25", bm25_ranked), ("只用向量", vec_ranked), ("混合RRF", hybrid)]:
        h, m = rank_metrics(ranked, golds)
        print(f"{name:8s}  Hit@3={h:.2f}  MRR@5={m:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation", action="store_true")
    args = ap.parse_args()

    items = [json.loads(l) for l in GOLDEN.read_text(encoding="utf-8").splitlines() if l.strip()]
    p = RagPipeline()
    print(f"语料 {len(p.chunks)} 条，向量后端 {p.retriever.vector_backend}，题目 {len(items)} 道\n")

    if args.ablation:
        ablation(p, items)
        return

    ranked, golds, cited_ok, cited_all, refused, misses = [], [], 0, 0, 0, []
    mode = None
    for it in items:
        gold = set(it["gold"])
        r = p.ask(it["question"], top_k=5)
        mode = r.mode
        ids = [x.id for x in r.retrieved]
        ranked.append(ids)
        golds.append(gold)
        refused += r.refused
        for c in r.citations:
            cited_all += 1
            cited_ok += f"{c.law}-{c.article}" in gold
        if not any(i in gold for i in ids[:3]):
            misses.append((it["id"], it["question"], ids[:3], sorted(gold)))

    hit3, mrr = rank_metrics(ranked, golds)
    print(f"Hit@3        = {hit3:.2f}")
    print(f"MRR@5        = {mrr:.3f}")
    print(f"引用准确率   = {cited_ok}/{cited_all} = {cited_ok / max(cited_all, 1):.2f}   （生成模式：{mode}）")
    print(f"库内拒答率   = {refused}/{len(items)}")

    oos = [p.ask(q).refused for q in OUT_OF_SCOPE]
    print(f"库外问题拒答 = {sum(oos)}/{len(OUT_OF_SCOPE)}")

    if misses:
        print("\nTop3 未命中的题：")
        for m in misses:
            print(f"  #{m[0]} {m[1]}  检索到={m[2]}  标准={m[3]}")


if __name__ == "__main__":
    main()

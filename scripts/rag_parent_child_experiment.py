"""Lesson 37: replay saved reranker rankings and expand short DOCX parents.
No GPU/API calls, no index writes. Context coverage is not Recall@5 or answer accuracy.
"""
import argparse
import hashlib
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from evaluate_rag import CASES, evidence_hits, retrieval_metrics
from rag_bm25_experiment import corrected_case

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "07_evaluation/RAG"
META = BASE / "09_rag/index/faiss_metadata_multi.json"
REPORT = OUT / "reranker_comparison_20261207_194405_884381.json"
METHOD = "guarded_pool_reranker"


def fingerprint(item):
    return tuple(item[k] for k in ("id", "source", "location", "content"))


def group_documents(chunks):
    docs = defaultdict(list)
    for item in chunks:
        docs[item["source"]].append(item)
    for rows in docs.values():
        rows.sort(key=lambda x: x["id"])
    return docs


def expand(children, docs, parent_limit=1200, context_limit=5000):
    """Preserve all original children; only expand short DOCX with two distinct hits."""
    result = list(children)
    seen = {x["id"] for x in result}
    if len(seen) != len(result):
        raise ValueError("重复子片段ID")
    size = sum(len(x["content"]) for x in result)
    if size > context_limit:
        raise ValueError("原始候选已超出上下文字符限制")
    parents = []
    hits = defaultdict(set)
    for item in children:
        hits[item["source"]].add(item["location"])
    for source, locations in hits.items():
        if not source.lower().endswith(".docx") or len(locations) < 2:
            continue
        rows = docs[source]
        extra = [x for x in rows if x["id"] not in seen]
        if sum(len(x["content"]) for x in rows) > parent_limit:
            continue
        if size + sum(len(x["content"]) for x in extra) > context_limit:
            continue
        parents.append({"source": source, "child_locations": sorted(locations),
                        "parent_locations": [x["location"] for x in rows],
                        "added_ids": [x["id"] for x in extra]})
        for x in extra:
            result.append(x)
            seen.add(x["id"])
            size += len(x["content"])
    return result, parents


def context_coverage(items, case):
    hits = [evidence_hits(x, case) for x in items]
    found = [any(h[i] for h in hits) for i in range(len(case["groups"]))]
    return {"coverage": sum(found)/len(found), "groups_found": found}


def evaluate(report, chunks, parent_limit=1200, context_limit=5000):
    docs = group_documents(chunks)
    by_id = {x["id"]: x for x in chunks}
    if not chunks or len(by_id) != len(chunks):
        raise ValueError("知识库为空或ID重复")
    if report["top_k"] != 5:
        raise ValueError("只支持第36课Top5报告")
    if [x["question"] for x in report["results"]] != [x["question"] for x in CASES]:
        raise ValueError("测试题与第36课不一致")
    results = []
    for prev, c0 in zip(report["results"], CASES):
        if prev["expected_refusal"] != c0["refuse"]:
            raise ValueError("测试题分类不一致")
        c = corrected_case(c0)
        children = prev["candidates"][METHOD]
        if len(children) > 5:
            raise ValueError("原始Top5数量错误")
        for item in children:
            if item["id"] not in by_id or fingerprint(item) != fingerprint(by_id[item["id"]]):
                raise ValueError(f"候选资料与索引不一致：{item['id']}")
        expanded, parents = expand(children, docs, parent_limit, context_limit)
        row = dict(number=prev["number"], question=c["question"], reference=c["reference"],
                   expected_refusal=c["refuse"], guard_method=prev["guard_method"],
                   children=children, context=expanded, parents=parents,
                   child_count=len(children), context_count=len(expanded))
        if not c["refuse"]:
            before = retrieval_metrics(children, c)
            saved = prev["metrics"][METHOD]
            if before != saved:
                raise ValueError(f"原始评分复算不一致：{row['number']}")
            row["retrieval_metrics_unchanged"] = before
            row["before_context"] = context_coverage(children, c)
            row["after_context"] = context_coverage(expanded, c)
        results.append(row)
    return results


def self_test():
    def item(i, source, text):
        return dict(id=i, source=source, location=f"第{i}段", content=text)
    rows = [item(1,"a.docx","标题"),item(2,"a.docx","引导"),
            item(3,"a.docx","品牌"),item(4,"b.xlsx","产品"),
            item(5,"b.xlsx","另一个产品"),item(6,"c.docx","其他")]
    docs = group_documents(rows)
    x, parents = expand(rows[:2], docs)
    assert [i["id"] for i in x] == [1,2,3] and parents[0]["added_ids"] == [3]
    assert expand([rows[0]],docs)[0] == [rows[0]]
    assert expand([rows[3]],docs)[0] == [rows[3]]
    assert expand([],docs) == ([],[])
    assert expand(rows[:2],docs,parent_limit=3)[0] == rows[:2]
    assert expand(rows[:2],docs,context_limit=5)[0] == rows[:2]
    assert context_coverage(x, dict(question="示例",sku=None,groups=[["品牌"]]))["coverage"] == 1
    print("7项基础自检通过：同源扩展、单命中不扩展、Excel隔离、空结果、父文档限制、上下文限制、知识覆盖")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--metadata", type=Path, default=META)
    p.add_argument("--report", type=Path, default=REPORT)
    p.add_argument("--parent-limit", type=int, default=1200)
    p.add_argument("--context-limit", type=int, default=5000)
    p.add_argument("--case", type=int, help="只展示指定的历史题号，不执行新的实时检索")
    a = p.parse_args()
    if a.self_test:
        self_test()
        return
    if a.parent_limit < 1 or a.context_limit < 1:
        p.error("字符限制必须为正")
    raw = a.metadata.read_bytes()
    report = json.loads(a.report.read_text(encoding="utf-8-sig"))
    digest = hashlib.sha256(raw).hexdigest()
    if digest != report["metadata_sha256"]:
        raise ValueError("当前索引与第36课报告哈希不一致。请使用原索引或重跑第35、36课并指定新报告。")
    chunks = json.loads(raw.decode("utf-8-sig"))
    results = evaluate(report, chunks, a.parent_limit, a.context_limit)
    def show(r):
        print(f"\n[{r['number']}] {r['question']}")
        print("子片段数：",r["child_count"],"扩展后片段数：",r["context_count"])
        print("扩展来源：",json.dumps(r["parents"],ensure_ascii=False))
        if "after_context" in r:
            print("上下文知识覆盖：",r["before_context"]["coverage"],"->",r["after_context"]["coverage"])
        else:
            print("预期拒答题：只观察候选，不计算回答或拒答通过率。")
        for x in r["context"]:
            print(f"  [{x['id']}] {x['source']} | {x['location']} | {x['content']}")
    if a.case is not None:
        if not 1 <= a.case <= len(results):
            p.error("题号超出范围")
        show(results[a.case-1])
        return
    pos = [r for r in results if not r["expected_refusal"]]
    mean = lambda values: sum(values)/len(values)
    summary = {
        "answerable":len(pos),
        "before_context_coverage":mean([r["before_context"]["coverage"] for r in pos]),
        "after_context_coverage":mean([r["after_context"]["coverage"] for r in pos]),
        "before_full_context_count":sum(r["before_context"]["coverage"]==1 for r in pos),
        "after_full_context_count":sum(r["after_context"]["coverage"]==1 for r in pos),
        "top5_retrieval_unchanged":report["summary"][METHOD],
        "expanded_questions":sum(bool(r["parents"]) for r in results),
    }
    notes = ["第36课保存结果回放，不重新检索，不生成回答。",
             "原始Top5排名不变；扩展后上下文覆盖率单独统计，不叫Recall@5。",
             "同一短DOCX至少两个不同位置命中才追加同源已解析片段；长文档跳过。",
             "字符限制仅用于教学，不是Token预算。保留源文档和位置。",
             "未使用标准答案选择扩展资料；参数是教学设置，尚未独立验证。",
             "无关问题仍可能返回候选；本程序不能用于直接生成客户答案。"]
    payload = dict(notes=notes, metadata_sha256=digest, parent_limit=a.parent_limit,
                   context_limit=a.context_limit, summary=summary, results=results)
    OUT.mkdir(parents=True,exist_ok=True)
    prefix=OUT/("parent_child_comparison_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    prefix.with_suffix(".json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
    lines=notes+[json.dumps(summary,ensure_ascii=False,indent=2)]
    for r in results:
        lines += ["",f"{r['number']}. {r['question']}",r["reference"],
                  f"片段数：{r['child_count']} -> {r['context_count']}",
                  json.dumps(r.get("before_context",{}),ensure_ascii=False),
                  json.dumps(r.get("after_context",{}),ensure_ascii=False),
                  json.dumps(r["parents"],ensure_ascii=False)]
        lines += [f"  [{x['id']}] {x['source']} | {x['location']} | {x['content']}" for x in r["context"]]
    prefix.with_suffix(".txt").write_text("\n".join(lines),encoding="utf-8-sig")
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    print("报告：",prefix,"(.txt / .json)")

if __name__ == "__main__":
    main()

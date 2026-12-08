"""Lesson 34: BM25 retrieval experiment. No GPU or API needed."""
import argparse
import json
import math
import re
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path
from evaluate_rag import CASES, retrieval_metrics

BASE = Path(__file__).resolve().parent.parent
META = BASE / "09_rag" / "index" / "faiss_metadata_multi.json"
OUT = BASE / "07_evaluation" / "RAG"
BASELINE = OUT / "rag_evaluation_20261207_190242_074715.json"
K = 5

def tokenize(text):
    """Chinese character unigrams and bigrams; English/numeric words and SKUs."""
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    result = []
    for part in re.findall(r"[\u3400-\u9fff]+|[a-z0-9]+(?:[.-][a-z0-9]+)*", text):
        if "\u3400" <= part[0] <= "\u9fff":
            result.extend(part)
            result.extend(part[i:i+2] for i in range(len(part)-1))
        else:
            result.append(part)
    return result

class BM25:
    def __init__(self, chunks, k1=1.5, b=0.75):
        if not chunks:
            raise ValueError("知识库为空")
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(x["content"])) for x in chunks]
        self.lengths = [sum(c.values()) for c in self.tf]
        self.avgdl = sum(self.lengths) / len(chunks)
        if not self.avgdl:
            raise ValueError("没有可检索文本")
        df = Counter(t for c in self.tf for t in c)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n-f+0.5)/(f+0.5)) for t,f in df.items()}

    def search(self, question, k=K):
        terms = set(tokenize(question))
        scores = []
        for i, counts in enumerate(self.tf):
            norm = self.k1 * (1-self.b+self.b*self.lengths[i]/self.avgdl)
            score = sum(self.idf.get(t,0) * counts[t]*(self.k1+1)/(counts[t]+norm)
                        for t in terms if counts[t])
            if score > 0:
                scores.append((score,i))
        scores.sort(key=lambda x: (-x[0],x[1]))
        return [dict(self.chunks[i], score=round(score,6)) for score,i in scores[:k]]

def check_baseline(old, chunks):
    # Match question order and existing candidates to avoid obvious corpus drift.
    if [x["question"] for x in old["results"]] != [x["question"] for x in CASES]:
        raise ValueError("原始报告与当前测试题不一致")
    if old.get("top_k") != K or old["summary"]["errors"] != 0:
        raise ValueError("原始报告K值或错误状态不符合本次对照条件")
    expected = re.search(r"知识片段\s*(\d+)\s*条",old.get("build_status",""))
    if not expected or int(expected.group(1)) != len(chunks):
        raise ValueError("知识片段数量发生变化，不能直接对比")
    def key(x):
        return (x.get("id"),x.get("source"),x.get("location"),x.get("content"))
    current = {key(x) for x in chunks}
    for row in old["results"]:
        if any(key(x) not in current for x in row.get("candidates",[])):
            raise ValueError("基准候选资料与当前索引不一致，不能直接对比")

def corrected_case(c):
    # Same correction applied to both methods. Original baseline stays unchanged.
    if c["question"].startswith("无菌"):
        return dict(c, groups=[c["groups"][0]+["不得继续使用"]])
    return c

def average(rows, key):
    return sum(r[key] for r in rows)/len(rows)

def compare(old, bm25):
    rows=[]
    for i,(c,previous) in enumerate(zip(CASES,old["results"]),1):
        items=bm25.search(c["question"])
        row=dict(number=i,question=c["question"],reference=c["reference"],
                 expected_refusal=c["refuse"],bm25_candidates=items)
        if not c["refuse"]:
            fixed=corrected_case(c)
            row.update(
                baseline_original=retrieval_metrics(previous["candidates"],c),
                bm25_original=retrieval_metrics(items,c),
                baseline_corrected=retrieval_metrics(previous["candidates"],fixed),
                bm25_corrected=retrieval_metrics(items,fixed))
        rows.append(row)
    positives=[r for r in rows if not r["expected_refusal"]]
    summary={}
    for version in ("baseline_original","bm25_original","baseline_corrected","bm25_corrected"):
        ms=[r[version] for r in positives]
        summary[version]={
            "hit_at_5":average(ms,"hit_at_5"),
            "evidence_recall_at_5":average(ms,"evidence_recall_at_5"),
            "mrr_at_5":average(ms,"rr_at_5")}
    return rows,summary

def self_test():
    chunks=[{"id":1,"content":"Python是一种编程语言"},
            {"id":2,"content":"中国历史文化"},
            {"id":3,"content":"产品型号：TEST-1203RL；针径0.35mm"}]
    bm=BM25(chunks)
    assert bm.search("Python")[0]["id"]==1
    assert bm.search("中国")[0]["id"]==2
    assert bm.search("TEST-1203RL")[0]["id"]==3
    assert not bm.search("火星")
    assert "中国" in tokenize("中国历史")
    assert "test-1203rl" in tokenize("TEST-1203RL")
    assert retrieval_metrics([{"content":"包装破损的无菌纹身针不得继续使用。"}],corrected_case(CASES[7]))["rr_at_5"]==1
    print("自检通过：中文分词、英文词、型号、无匹配、评分修正。")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--query",help="单独测试检索，不调用大模型")
    parser.add_argument("--metadata",type=Path,default=META)
    parser.add_argument("--baseline",type=Path,default=BASELINE)
    args=parser.parse_args()
    if args.self_test:
        self_test();return
    chunks=json.loads(args.metadata.read_text(encoding="utf-8-sig"))
    bm=BM25(chunks)
    print(f"BM25索引加载成功：{len(chunks)}条知识；k1=1.5，b=0.75")
    if args.query is not None:
        print("问题：",args.query)
        for j,x in enumerate(bm.search(args.query),1):
            print(f"{j}. BM25={x['score']:.4f} | {x.get('source','')} | {x.get('location','')}\n{x['content']}")
        return
    old=json.loads(args.baseline.read_text(encoding="utf-8-sig"))
    check_baseline(old,chunks)
    rows,summary=compare(old,bm)
    print("========== BM25检索对比（不调用大模型） ==========")
    lines=["第34课 BM25检索对比（教学回归测试）",
           "同一评分口径比较；修正版仅增加第8题同义表达。",
           "核对了片段总数和基准候选内容，不能证明全量语料完全未变化。",
           "4道预期拒答题仅展示候选，不计算BM25拒答率。",
           "BM25分数不是概率，不与向量相似度直接比较。"]
    for r in rows:
        line=f"[{r['number']}/15] {r['question']}"
        if not r["expected_refusal"]:
            a,b=r["baseline_original"],r["bm25_original"]
            line+=f" | 旧版覆盖={a['evidence_recall_at_5']:.2f} BM25覆盖={b['evidence_recall_at_5']:.2f}"
        else:
            line+=" | 仅观察候选（不评拒答）"
        print(line)
        lines.append(line)
        for j,x in enumerate(r["bm25_candidates"],1):
            lines.append(f"  {j}. {x.get('source','')} | {x.get('location','')} | BM25={x['score']}\n  {x['content']}")
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    lines.append(json.dumps(summary,ensure_ascii=False,indent=2))
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/("bm25_comparison_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    path.with_suffix(".txt").write_text("\n".join(lines),encoding="utf-8-sig")
    path.with_suffix(".json").write_text(json.dumps({"summary":summary,"results":rows,"baseline":str(args.baseline),"metadata":str(args.metadata)},ensure_ascii=False,indent=2),encoding="utf-8")
    print("报告：",path,"(.txt / .json)")

if __name__=="__main__":
    main()

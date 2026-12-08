"""Lesson 35: compare BM25, dense retrieval, RRF and rule-aware RRF.
Read existing metadata, rebuild vectors in memory only; no API or model training.
"""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from collections import defaultdict
from evaluate_rag import CASES, retrieval_metrics
from rag_bm25_experiment import BM25, check_baseline, corrected_case

BASE = Path(__file__).resolve().parent.parent
META = BASE / '09_rag/index/faiss_metadata_multi.json'
OUT = BASE / '07_evaluation/RAG'
BASELINE = OUT / 'rag_evaluation_20261207_190242_074715.json'
K = 5
POOL = 20
RRF_K = 60


def fuse(rankings, k=RRF_K, limit=K):
    """rankings: [(name, ordered candidate dictionaries, weight), ...]."""
    scores, items, ranks = defaultdict(float), {}, defaultdict(dict)
    for name, candidates, weight in rankings:
        seen = set()
        for rank, item in enumerate(candidates, 1):
            key = item['id']
            if key in seen:
                continue
            seen.add(key)
            items.setdefault(key, item)
            scores[key] += weight / (k + rank)
            ranks[key][name] = rank
    order = sorted(scores, key=lambda key: (-scores[key], min(ranks[key].values()), str(key)))
    return [dict(items[key], rrf_score=scores[key], ranks=ranks[key]) for key in order[:limit]]


def guarded(question, lexical, dense, old_items, old_method, k=RRF_K):
    """Preserve old live/SKU gates and domain precedence; not a production refusal gate."""
    from rag_knowledge_web import SKU, live_request, keyword_hits
    if live_request(question) or SKU.search(question):
        return old_items[:K], old_method
    domain = [x for x in old_items if keyword_hits(question, x['content'])]
    if domain:
        # Keep domain candidates first, but use RRF to order them.
        pool = fuse([('bm25', lexical, 1), ('dense', dense, 1), ('domain', domain, 2)], k, limit=len(lexical)+len(dense)+len(domain))
        allowed = {x['id'] for x in domain}
        return [x for x in pool if x['id'] in allowed][:K], '行业优先RRF'
    # General search: candidate generation only. No new refusal threshold is claimed.
    return fuse([('bm25', lexical, 1), ('dense', dense, 1)], k), '通用RRF（仅候选，未校准拒答）'


def self_test():
    a,b,c = [{'id':i,'content':str(i)} for i in (1,2,3)]
    r = fuse([('bm25',[a,b],1),('dense',[b,c],1)])
    assert [x['id'] for x in r] == [2,1,3]
    assert abs(r[0]['rrf_score'] - (1/62+1/61)) < 1e-12
    assert fuse([])==[]
    assert len(fuse([('a',[a,a],1)]))==1
    assert fuse([('a',[a],1)],limit=0)==[]
    assert abs(fuse([('a',[a],1)])[0]['rrf_score']-1/61)<1e-12
    print('自检通过：排名融合、分数计算、重复ID、空结果、缺失排名。')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--query')
    p.add_argument('--metadata',type=Path,default=META)
    p.add_argument('--baseline',type=Path,default=BASELINE)
    p.add_argument('--rrf-k',type=int,default=RRF_K)
    args=p.parse_args()
    if args.rrf_k<1: p.error('--rrf-k must be positive')
    if args.self_test: self_test(); return
    import numpy as np
    import faiss
    from rag_embedding import EmbeddingModel
    from rag_knowledge_web import rank_candidates, live_request
    raw=args.metadata.read_bytes()
    chunks=json.loads(raw.decode('utf-8-sig'))
    if not chunks or len({x['id'] for x in chunks})!=len(chunks):
        raise ValueError('知识库为空或ID重复')
    old=None
    if args.query is None:
        old=json.loads(args.baseline.read_text(encoding='utf-8-sig'))
        check_baseline(old,chunks)
    bm=BM25(chunks)
    embedding=EmbeddingModel()
    print(f'正在内存中构建向量索引：{len(chunks)}条；不覆盖旧索引',flush=True)
    matrix=np.ascontiguousarray(np.concatenate([embedding.encode([x['content'] for x in chunks[i:i+32]]) for i in range(0,len(chunks),32)],axis=0),dtype=np.float32)
    if not np.isfinite(matrix).all(): raise ValueError('存在无效向量')
    index=faiss.IndexFlatIP(matrix.shape[1]);index.add(matrix)
    def retrieve(q):
        v=np.ascontiguousarray(embedding.encode([q],is_query=True),dtype=np.float32)
        if v.shape!=(1,index.d) or not np.isfinite(v).all(): raise ValueError('查询向量无效')
        scores,ids=index.search(v,index.ntotal)
        dense_all=[dict(chunks[int(i)],score=float(s)) for s,i in zip(scores[0],ids[0]) if i>=0]
        dense=dense_all[:POOL]
        lexical=bm.search(q,k=POOL)
        if live_request(q):
            legacy,method=[], '尚未接入实时价格、库存或交期数据库'
        else:
            legacy,method=rank_candidates(q,dense_all,[x['score'] for x in dense_all])
        rrf=fuse([('bm25',lexical,1),('dense',dense,1)],args.rrf_k)
        safe,guard_method=guarded(q,lexical,dense,legacy,method,args.rrf_k)
        # rank_candidates returns sets; serialize only grounded display fields.
        def clean(items):
            return [{k:v for k,v in x.items() if k in ('id','source','location','content','score','rrf_score','ranks')} for x in items[:K]]
        return {name:clean(items) for name,items in [('legacy_live',legacy),('bm25',lexical),('dense',dense),('rrf',rrf),('guarded_rrf',safe)]},guard_method
    def show(q, results):
        print('\n问题：'+q)
        for name,items in results.items():
            print(name+':')
            for i,x in enumerate(items,1):
                print(f"  {i}. {x.get('source')} | {x.get('location')} | {x.get('ranks','')}\n     {x['content']}")
    if args.query is not None:
        results,method=retrieve(args.query); show(args.query,results);print('规则版方式：',method);return
    rows=[]
    names=['baseline_saved','legacy_live','bm25','dense','rrf','guarded_rrf']
    for n,(case,prev) in enumerate(zip(CASES,old['results']),1):
        q=case['question'];results,method=retrieve(q)
        results['baseline_saved']=prev['candidates'][:K]
        row=dict(number=n,question=q,reference=case['reference'],expected_refusal=case['refuse'],candidates=results,guard_method=method)
        if not case['refuse']:
            row['metrics']={name:retrieval_metrics(results[name],corrected_case(case)) for name in names}
        print(f'[{n}/{len(CASES)}] {q}',flush=True)
        if 'metrics' in row:
            print('  知识覆盖：'+' | '.join(f'{name}={m["evidence_recall_at_5"]:.2f}' for name,m in row['metrics'].items()),flush=True)
        rows.append(row)
    positive=[r for r in rows if not r['expected_refusal']]
    summary={name:{label:sum(r['metrics'][name][field] for r in positive)/len(positive) for label,field in [('hit_at_5','hit_at_5'),('evidence_recall_at_5','evidence_recall_at_5'),('mrr_at_5','rr_at_5')]} for name in names}
    notes=['教学回归测试，11题计算检索指标，4题仅观察候选，不计算拒答或回答准确率。','统一使用第34课修正版评分；分数不是正确概率。','原始报告候选与片段数量已核对，无法证明历史全量语料未变化。','原版实时重跑与历史报告分别显示；新建向量索引仅保存在内存。','规则版保留行业优先和已知型号/实时请求拦截；通用RRF未校准拒答，不可直接上线。','RRF参数与候选数为教学初始设置，尚未独立验证。']
    payload=dict(notes=notes,metadata_sha256=hashlib.sha256(raw).hexdigest(),chunks=len(chunks),pool=POOL,top_k=K,rrf_k=args.rrf_k,summary=summary,results=rows)
    OUT.mkdir(parents=True,exist_ok=True)
    prefix=OUT/('rrf_comparison_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    prefix.with_suffix('.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=notes+[json.dumps(summary,ensure_ascii=False,indent=2)]
    for r in rows:
        lines.extend(['\n'+'='*60,f"{r['number']}. {r['question']}",r['reference'],r['guard_method'],json.dumps(r.get('metrics',{}),ensure_ascii=False)])
        for name,items in r['candidates'].items():
            lines.append(name)
            lines.extend(f"  {i}. {x.get('source')} | {x.get('location')} | {x.get('ranks','')}\n  {x['content']}" for i,x in enumerate(items,1))
    prefix.with_suffix('.txt').write_text('\n'.join(lines),encoding='utf-8-sig')
    print(json.dumps(summary,ensure_ascii=False,indent=2));print('报告：',prefix,'(.txt / .json)')

if __name__=='__main__': main()

"""Lesson 36: local BGE cross-encoder reranking; independent retrieval experiment."""
import argparse
import hashlib
import json
import math
import time
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / '07_evaluation/RAG'
META = BASE / '09_rag/index/faiss_metadata_multi.json'
MODEL = BASE / '04_models/bge-reranker-base'
REPORT = OUT / 'rrf_comparison_20261207_192852_332566.json'
MODEL_ID = 'BAAI/bge-reranker-base'
TOP = 5
POOL = 20


def unique(*lists):
    result, seen = [], set()
    for items in lists:
        for item in items:
            if item['id'] not in seen:
                seen.add(item['id'])
                result.append(item)
    return result


def reorder(items, scores):
    if len(items) != len(scores) or not all(math.isfinite(float(s)) for s in scores):
        raise ValueError('重排序分数数量不匹配或存在无效值')
    rows = [dict(x, reranker_score=float(s)) for x, s in zip(items, scores)]
    return sorted(rows, key=lambda x: -x['reranker_score'])


def clean(items):
    keys = ('id', 'source', 'location', 'content', 'score', 'rrf_score', 'ranks', 'reranker_score')
    return [{k: x[k] for k in keys if k in x} for x in items]


class Reranker:
    def __init__(self, path, device, batch):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.torch = torch
        if device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA不可用；请检查环境或使用 --device cpu')
        self.device = device
        self.batch = batch
        self.tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False).to(device).eval()
        if device == 'cuda':
            self.model.half()
        print('Reranker加载成功，设备：', device, flush=True)

    def rank(self, question, items):
        scores = []
        with self.torch.inference_mode():
            for i in range(0, len(items), self.batch):
                group = items[i:i+self.batch]
                inputs = self.tokenizer([question]*len(group), [x['content'] for x in group],
                    padding=True, truncation=True, max_length=512, return_tensors='pt').to(self.device)
                logits = self.model(**inputs, return_dict=True).logits
                if logits.numel() != len(group):
                    raise ValueError('模型输出不是每对文本一个相关性分数')
                scores.extend(logits.reshape(-1).float().cpu().tolist())
        return reorder(items, scores)


def self_test():
    from evaluate_rag import CASES, retrieval_metrics, evidence_hits
    from rag_bm25_experiment import corrected_case
    a,b,c = [dict(id=i,content=t) for i,t in [(1,'采购针径'),(2,'RL是Round Liner'),(3,'无关')]]
    assert [x['id'] for x in unique([a,b],[b,c])] == [1,2,3]
    assert [x['id'] for x in reorder([a,b,c],[0,3,-2])] == [2,1,3]
    assert reorder([],[]) == []
    assert [x['id'] for x in reorder([a,b],[1,1])] == [1,2]
    try: reorder([a],[float('nan')])
    except ValueError: pass
    else: raise AssertionError('NaN not rejected')
    assert retrieval_metrics(reorder([a,b],[0,3]),corrected_case(CASES[0]))['first_rank']==1
    print('6项基础自检通过（不加载模型，不代表GPU联调通过）')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--download', action='store_true')
    p.add_argument('--smoke-test', action='store_true')
    p.add_argument('--query')
    p.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--model', type=Path, default=MODEL)
    p.add_argument('--metadata', type=Path, default=META)
    p.add_argument('--report', type=Path, default=REPORT)
    a=p.parse_args()
    if a.batch_size<1: p.error('batch-size must be positive')
    if a.self_test: self_test(); return
    if a.download:
        from modelscope import snapshot_download
        a.model.mkdir(parents=True,exist_ok=True)
        print('下载模型：', MODEL_ID, flush=True)
        path=snapshot_download(MODEL_ID, local_dir=str(a.model), ignore_patterns=['onnx/*','*.onnx','*.h5','*.msgpack','*.ot','*.tflite'])
        print('下载完成：',path); return
    if not (a.model/'config.json').is_file():
        raise FileNotFoundError(f'未找到本地模型：{a.model}，请先运行 --download')
    rerank=Reranker(a.model,a.device,a.batch_size)
    if a.smoke_test:
        q='哪种纹身针适合勾线？'
        for x in rerank.rank(q,[dict(id=1,content='RL主要用于线条勾勒。'),dict(id=2,content='Python是一种编程语言。'),dict(id=3,content='采购时需要确认针径。')]):
            print(f"{x['reranker_score']:.6f} | {x['content']}")
        return
    import numpy as np
    import faiss
    from rag_embedding import EmbeddingModel
    from rag_knowledge_web import rank_candidates, live_request, SKU
    from rag_rrf_experiment import fuse, guarded
    from rag_bm25_experiment import BM25, corrected_case
    from evaluate_rag import CASES, retrieval_metrics, evidence_hits
    raw=a.metadata.read_bytes(); chunks=json.loads(raw.decode('utf-8-sig'))
    digest=hashlib.sha256(raw).hexdigest()
    if not chunks or len({x['id'] for x in chunks})!=len(chunks): raise ValueError('知识库为空或ID重复')
    old=json.loads(a.report.read_text(encoding='utf-8-sig')) if a.query is None else None
    if old is not None:
        if old['metadata_sha256']!=digest: raise ValueError('当前知识库与第35课报告哈希不同；请先用当前知识库重跑第35课，再用 --report 指定新报告。')
        if [x['question'] for x in old['results']] != [x['question'] for x in CASES]: raise ValueError('测试题不一致')
    k=old['rrf_k'] if old else 60
    pool=old['pool'] if old else POOL
    if old and old['top_k']!=TOP: raise ValueError('TopK不一致')
    bm=BM25(chunks); embedding=EmbeddingModel()
    print('内存向量索引：',len(chunks),'条',flush=True)
    matrix=np.ascontiguousarray(np.concatenate([embedding.encode([x['content'] for x in chunks[i:i+32]]) for i in range(0,len(chunks),32)],axis=0),dtype=np.float32)
    if not np.isfinite(matrix).all(): raise ValueError('存在无效向量')
    index=faiss.IndexFlatIP(matrix.shape[1]); index.add(matrix)
    def retrieve(q):
        v=np.ascontiguousarray(embedding.encode([q],is_query=True),dtype=np.float32)
        if v.shape!=(1,index.d) or not np.isfinite(v).all(): raise ValueError('查询向量无效')
        s,ids=index.search(v,index.ntotal)
        all_dense=[dict(chunks[int(i)],score=float(z)) for z,i in zip(s[0],ids[0]) if i>=0]
        dense=all_dense[:pool]; lexical=bm.search(q,k=pool)
        if live_request(q): legacy,method=[], '未接入实时业务数据库'
        else: legacy,method=rank_candidates(q,all_dense,[x['score'] for x in all_dense])
        fusion=fuse([('bm25',lexical,1),('dense',dense,1)],k,limit=pool)
        safe,guard_method=guarded(q,lexical,dense,legacy,method,k)
        union=unique(fusion,legacy)
        # Pure experiment: no guard, not suitable for generation or production.
        start=time.perf_counter(); ranked=rerank.rank(q,fusion); elapsed=time.perf_counter()-start
        # Same model, wider pool with domain candidates; explicit SKU/live gates remain.
        start=time.perf_counter()
        if live_request(q) or SKU.search(q): final=legacy[:TOP]
        else: final=rerank.rank(q,union)[:TOP]
        elapsed2=time.perf_counter()-start
        result={name:clean(items[:TOP]) for name,items in [('legacy_live',legacy),('rrf_live',fusion),('guarded_rrf_live',safe),('rrf_reranker',ranked),('guarded_pool_reranker',final)]}
        return result,guard_method,clean(fusion),clean(union),elapsed,elapsed2
    def show(q,results):
        print('\n问题：',q)
        for name,items in results.items():
            print(name)
            for i,x in enumerate(items,1): print(f"  {i}. {x.get('source')} | {x.get('location')} | reranker={x.get('reranker_score','-')}\n     {x['content']}")
    if a.query is not None:
        result,method,*_=retrieve(a.query); show(a.query,result);print('规则：',method);return
    rows=[]
    names=['guarded_rrf_saved','legacy_live','rrf_live','guarded_rrf_live','rrf_reranker','guarded_pool_reranker']
    def pool_coverage(items,case):
        hits=[evidence_hits(x,case) for x in items]
        return sum(any(h[i] for h in hits) for i in range(len(case['groups'])))/len(case['groups'])
    for n,(case,prev) in enumerate(zip(CASES,old['results']),1):
        q=case['question'];result,method,fusion,union,t1,t2=retrieve(q)
        result['guarded_rrf_saved']=prev['candidates']['guarded_rrf']
        row=dict(number=n,question=q,reference=case['reference'],expected_refusal=case['refuse'],guard_method=method,candidates=result,rrf_pool=fusion,augmented_pool=union,rerank_seconds=t1,guarded_seconds=t2)
        if not case['refuse']:
            c=corrected_case(case)
            row['metrics']={name:retrieval_metrics(result[name],c) for name in names}
            row['pool_coverage']={'rrf':pool_coverage(fusion,c),'augmented':pool_coverage(union,c)}
        rows.append(row)
        print(f'[{n}/{len(CASES)}] {q}',flush=True)
        if 'metrics' in row: print('  '+ ' | '.join(f'{name}={m["evidence_recall_at_5"]:.2f}' for name,m in row['metrics'].items()),flush=True)
    pos=[r for r in rows if not r['expected_refusal']]
    summary={name:{label:sum(r['metrics'][name][field] for r in pos)/len(pos) for label,field in [('hit_at_5','hit_at_5'),('evidence_recall_at_5','evidence_recall_at_5'),('mrr_at_5','rr_at_5')]} for name in names}
    notes=['教学回归实验：11道可回答题计算指标，4道拒答题仅观察，不生成答案。','同一语料哈希、修正评分规则、Top5。MRR与Recall为知识点匹配代理指标。','普通RRF取前20候选；增强候选池加入原版检索资料；重排序只改变排名，不修改文档。','增强候选池保留精确型号和实时业务拦截，但无关问题拒答尚未校准。','Reranker相关性原始logit不是正确概率，耗时仅为各重排序路径测量。']
    payload=dict(notes=notes,model=MODEL_ID,model_path=str(a.model),device=a.device,metadata_sha256=digest,top_k=TOP,rrf_pool=pool,rrf_k=k,summary=summary,results=rows)
    OUT.mkdir(parents=True,exist_ok=True); prefix=OUT/('reranker_comparison_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    prefix.with_suffix('.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=notes+[json.dumps(summary,ensure_ascii=False,indent=2)]
    for row in rows:
        lines.extend(['\n'+'='*60,f"{row['number']}. {row['question']}",row['reference'],row['guard_method'],json.dumps(row.get('metrics',{}),ensure_ascii=False),f"候选池覆盖：{row.get('pool_coverage','仅观察')} | 重排序耗时：{row['rerank_seconds']:.4f}s / {row['guarded_seconds']:.4f}s"])
        for name,items in row['candidates'].items():
            lines.append(name)
            lines.extend(f"  {i}. {x.get('source')} | {x.get('location')} | {x.get('reranker_score','-')}\n     {x['content']}" for i,x in enumerate(items,1))
    prefix.with_suffix('.txt').write_text('\n'.join(lines),encoding='utf-8-sig')
    print(json.dumps(summary,ensure_ascii=False,indent=2));print('报告：',prefix,'(.txt / .json)')

if __name__=='__main__': main()

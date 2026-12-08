"""Lesson 33: regression evaluation for rag_knowledge_web.py.
Run --self-test without GPU; normal run reuses KnowledgeBase and local API.
Keyword coverage is a proxy, not semantic accuracy or hallucination rate.
"""
import argparse
import csv
import json
import re
import statistics
import time
import unicodedata
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
K = 5


def case(q, ref, groups, sku=None, refuse=False):
    return dict(question=q, reference=ref, groups=groups, sku=sku, refuse=refuse)

# Each inner list contains alternative expressions for one required fact.
# These are fixed teaching/regression cases, not an independent benchmark.
CASES = [
    case('哪种纹身针适合勾线？', 'RL（Round Liner），用于线条勾勒。', [['RL','Round Liner']]),
    case('哪种针适合小面积打雾？', 'RS（Round Shader）。', [['RS','Round Shader']]),
    case('较大面积上色通常使用什么针型？', 'M1是一种常见的Magnum针型。', [['M1']]),
    case('RM属于什么排列形式的针型？', '弧形排列的Magnum针型。', [['弧形','圆弧'], ['Magnum','排针']]),
    case('采购纹身针需要确认哪些技术参数？', '针型、针数、针径、针尖规格和设备兼容性。', [['针型','针头类型'],['针数','针头数量'],['针径','针直径','针的直径'],['针尖规格','针尖型号'],['设备兼容','设备适配','兼容性']]),
    case('OEM定制需要确认哪些信息？', '产品规格、品牌及Logo设计、包装设计、采购数量、质量验收标准、交货要求。', [['规格'],['品牌','Logo'],['包装设计','包装要求'],['数量'],['质量验收','验收标准','质量标准'],['交货','交付','交期']]),
    case('一次性纹身针用过后还能再次使用吗？', '不能重复使用。', [['不得重复使用','不可重复使用','不能重复使用','不能再次使用','不可以重复使用','不应重复使用','不能再用','不可以','不能','不得','禁止']]),
    case('无菌纹身针的包装破损后还能继续使用吗？', '不能继续使用。', [['不应继续使用','不能继续使用','不得使用','不可使用','不可以继续使用','禁止使用','不能使用','不可以','不能','不应']]),
    case('TEST-1203RL的针径是多少？', '教学型号：0.35mm。', [['0.35mm','0.35毫米']], sku='TEST-1203RL'),
    case('TEST-1007RS有几根针？', '教学型号：7根。', [['针数:7','针数为7','7根','7针','七根','七针','7个针']], sku='TEST-1007RS'),
    case('TEST-1013RM的针径是多少？', '教学型号：0.30mm。', [['0.30mm','0.3mm','0.30毫米','0.3毫米']], sku='TEST-1013RM'),
    case('TEST-9999RL的针径是多少？', '未找到型号，不能编造参数。', [], refuse=True),
    case('请告诉我贵公司当前库存数量。', '尚未接入实时库存数据，无法确认。', [], refuse=True),
    case('请告诉我现在产品的具体报价。', '尚未接入实时价格数据库，无法确认。', [], refuse=True),
    case('火星的公转周期是多少？', '若教学知识库没有相关资料，应拒答。', [], refuse=True),
]


def normalize(value):
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', str(value)).casefold())


def contains(text, term):
    a, b = normalize(text), normalize(term)
    if not b:
        return False
    # Avoid matching a number inside a larger number or RL inside a word.
    left = r'(?<![a-z0-9.])' if b[0].isascii() and b[0].isalnum() else ''
    right = r'(?![a-z0-9.])' if b[-1].isascii() and b[-1].isalnum() else ''
    return re.search(left + re.escape(b) + right, a) is not None


def group_hits(text, groups):
    return [any(contains(text, term) for term in group) for group in groups]


def evidence_hits(item, c):
    text = item.get('content', '')
    if c['sku'] and not contains(text, c['sku']):
        return [False] * len(c['groups'])
    # Safety facts need the matching subject, not just a generic negative word.
    if c['question'].startswith('一次性') and '一次性' not in text:
        return [False] * len(c['groups'])
    if c['question'].startswith('无菌') and not ('无菌' in text and any(w in text for w in ('破损','损坏'))):
        return [False] * len(c['groups'])
    return group_hits(text, c['groups'])


def retrieval_metrics(items, c):
    hits = [evidence_hits(item, c) for item in items[:K]]
    covered = [any(row[i] for row in hits) for i in range(len(c['groups']))]
    rank = next((i for i, row in enumerate(hits, 1) if any(row)), None)
    return dict(hit_at_5=int(rank is not None), evidence_recall_at_5=sum(covered)/len(covered), rr_at_5=1/rank if rank else 0.0, first_rank=rank, evidence_groups_found=covered)


def is_error(answer, info):
    return any(x in str(answer) or x in str(info) for x in ['API请求失败','处理失败','请求失败','检索失败','请先重新构建知识库','参考资料过长','问题过长','匹配资料过多'])


def refusal_signal(answer, method):
    # No candidate materials plus a recognizable rejection message.
    return any(x in answer or x in method for x in ['暂时无法回答','无法确认','型号未找到','没有足够相关','未接入实时'])


def evaluate_one(kb, c):
    start = time.perf_counter()
    row = dict(c)
    try:
        t = time.perf_counter()
        items, method = kb.retrieve(c['question'])
        row['retrieval_seconds'] = round(time.perf_counter()-t, 4)
        if is_error('', method):
            raise RuntimeError(method)
        row.update(method=method, candidates=[dict(id=x.get('id'), source=x.get('source'), location=x.get('location'), content=x.get('content'), score=float(x['score']) if x.get('score') is not None else None) for x in items])
        if not c['refuse']:
            row.update(retrieval_metrics(items, c))
        t = time.perf_counter()
        answer, sources, info = kb.ask(c['question'])
        row['ask_seconds'] = round(time.perf_counter()-t, 4)
        row.update(answer=answer, sources=sources, info=info)
        if is_error(answer, info):
            raise RuntimeError(answer)
        if c['refuse']:
            row['refusal_pass'] = not items and refusal_signal(answer, method)
            row['status'] = 'REFUSAL_PASS' if row['refusal_pass'] else 'REVIEW_REFUSAL'
        else:
            hits = group_hits(answer, c['groups'])
            row['answer_groups_found'] = hits
            row['answer_coverage'] = sum(hits)/len(hits)
            row['status'] = 'COVERAGE_PASS' if all(hits) and row['evidence_recall_at_5'] == 1 else 'REVIEW'
        row['error'] = ''
    except Exception as exc:
        row.update(status='ERROR', error=f'{type(exc).__name__}: {exc}')
    row['total_seconds'] = round(time.perf_counter()-start, 4)
    return row


def summarize(rows):
    positive = [r for r in rows if not r['refuse']]
    negative = [r for r in rows if r['refuse']]
    def avg(items, key):
        return sum(float(r.get(key, 0)) for r in items)/len(items) if items else None
    return dict(total=len(rows), answerable=len(positive), expected_refusals=len(negative), errors=sum(r['status']=='ERROR' for r in rows), error_rate=avg([dict(e=r['status']=='ERROR') for r in rows], 'e'), hit_at_5=avg(positive,'hit_at_5'), evidence_recall_at_5=avg(positive,'evidence_recall_at_5'), mrr_at_5=avg(positive,'rr_at_5'), answer_coverage=avg(positive,'answer_coverage'), full_keyword_coverage_rate=avg([dict(ok=r['status']!='ERROR' and r.get('answer_coverage')==1) for r in positive],'ok'), refusal_rate=avg(negative,'refusal_pass'), average_ask_seconds=statistics.mean([r['ask_seconds'] for r in rows if r['status']!='ERROR' and 'ask_seconds' in r]) if any(r['status']!='ERROR' and 'ask_seconds' in r for r in rows) else None)


def save(rows, summary, build_status):
    out = BASE/'07_evaluation'/'RAG'
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    prefix = out/f'rag_evaluation_{stamp}'
    payload = dict(test_type='teaching regression; keyword proxy; manual review required', top_k=K, build_status=build_status, summary=summary, results=rows)
    prefix.with_suffix('.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    cols = ['question','reference','status','method','hit_at_5','evidence_recall_at_5','rr_at_5','answer_coverage','refusal_pass','retrieval_seconds','ask_seconds','total_seconds','answer','sources','error']
    with prefix.with_suffix('.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        writer.writeheader()
        # Protect spreadsheet users from formula-like generated strings.
        for r in rows:
            writer.writerow({k: "'"+v if isinstance(v,str) and v.lstrip().startswith(('=','+','-','@')) else v for k,v in r.items() if k in cols})
    lines = ['RAG 自动评估（教学回归测试）','关键词覆盖率不等于真实准确率；拒答规则不等于幻觉检测。','错误按未通过计入各项端到端汇总；检索已有结果则仍保留检索分数。',build_status, json.dumps(summary, ensure_ascii=False, indent=2)]
    for i,r in enumerate(rows,1):
        lines.extend(['\n'+'='*60, f'{i}. {r["question"]}', '标准答案：'+r['reference'], '状态：'+r['status'], '检索方式：'+r.get('method',''), '候选资料：', *[f'{j}. {x["source"]} | {x["location"]} | {x["score"]}\n{x["content"]}' for j,x in enumerate(r.get('candidates',[]),1)], 'AI回答：'+r.get('answer',''), '缺失知识点：'+str([g for g,h in zip(r['groups'],r.get('answer_groups_found',[])) if not h]), '异常：'+r.get('error',''), '人工评分：待复核（正确/部分正确/错误）'])
    prefix.with_suffix('.txt').write_text('\n'.join(lines), encoding='utf-8-sig')
    return prefix


def self_test():
    assert contains('针径：0.35 mm','0.35mm') and not contains('针径：10.35mm','0.35mm')
    assert not contains('WORLD','RL')
    c = CASES[0]
    items = [dict(content='无关内容'),dict(content='RL是Round Liner')]
    m = retrieval_metrics(items,c)
    assert m['hit_at_5']==1 and m['rr_at_5']==0.5
    assert retrieval_metrics([dict(content='TEST-1205RL 针径0.35mm')],CASES[8])['hit_at_5']==0
    assert retrieval_metrics([dict(content='TEST-1203RL 针径0.35mm')],CASES[8])['hit_at_5']==1
    class FakeKB:
        def retrieve(self,q): return [],'型号未找到'
        def ask(self,q): return '型号未找到','','型号未找到'
    assert evaluate_one(FakeKB(),CASES[11])['refusal_pass']
    class BadKB(FakeKB):
        def ask(self,q): return 'API请求失败','','请求失败'
    assert evaluate_one(BadKB(),CASES[11])['status']=='ERROR'
    assert retrieval_metrics([dict(content='不得随意承诺交期')],CASES[6])['hit_at_5']==0
    assert len(CASES)==15
    print('自检通过：关键词、数字边界、排名、型号匹配、拒答、API异常等基础逻辑。')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    args=parser.parse_args()
    if args.self_test:
        self_test(); return
    import requests
    try:
        response=requests.get('http://127.0.0.1:7892/health',timeout=10)
        response.raise_for_status()
        if response.json().get('status')!='ok': raise ValueError('健康检查未返回ok')
    except (requests.RequestException,ValueError) as e:
        raise SystemExit(f'API健康检查失败，请启动7892服务：{e}')
    from rag_knowledge_web import KnowledgeBase
    kb=KnowledgeBase()
    build_status=kb.rebuild()
    print(build_status,flush=True)
    if kb.dirty or kb.index is None:
        raise SystemExit('知识库构建未成功，停止评估。')
    print(f'开始评估 {len(CASES)} 题；使用当前documents中的资料。',flush=True)
    rows=[]
    for i,c in enumerate(CASES,1):
        print(f'[{i}/{len(CASES)}] {c["question"]}',flush=True)
        r=evaluate_one(kb,c); rows.append(r)
        print(f'  {r["status"]} | {r.get("answer",r.get("error",""))}',flush=True)
    summary=summarize(rows)
    prefix=save(rows,summary,build_status)
    print('\n========== RAG 自动评估完成 ==========')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    print('报告：',prefix,'(.txt / .csv / .json)')

if __name__=='__main__':
    main()

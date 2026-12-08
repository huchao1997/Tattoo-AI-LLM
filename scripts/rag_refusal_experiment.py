"""第38课：拒答门控离线实验。仅回放第37课，不调用LLM、不修改索引。"""
import argparse
import json
import math
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / '07_evaluation/RAG'
REPORT = OUT / 'parent_child_comparison_20261207_201425_701545.json'
THRESHOLDS = [-8, -5, -3, -1, 0, 0.5, 1, 3, 5, 8]


def decide(row, threshold):
    """只用检索结果和业务规则决策，不读取标准答案或测试标签。"""
    method = row['guard_method']
    children, context = row['children'], row['context']
    if method.startswith('型号未找到') or method == '未接入实时业务数据库':
        if children or context:
            raise ValueError('业务拦截状态与候选资料冲突')
        return {'allow': False, 'reason': method, 'score': None}
    if method == '精确型号检索':
        if not children or context != children:
            raise ValueError('精确型号缺少资料或发生上下文扩展')
        return {'allow': True, 'reason': '精确型号匹配，绕过语义阈值', 'score': None}
    if not children:
        return {'allow': False, 'reason': '无候选资料', 'score': None}
    scores = [x.get('reranker_score') for x in children]
    if any(not isinstance(s, (int, float)) or isinstance(s, bool) or not math.isfinite(s) for s in scores):
        raise ValueError('缺失或无效的Reranker分数；不能用BM25分数代替')
    score = max(scores)
    allow = score >= threshold
    return {'allow': allow, 'reason': '达到相关性阈值' if allow else '相关性不足', 'score': score}


def evaluate(rows, threshold):
    details = []
    for row in rows:
        result = decide(row, threshold)
        # 标签仅用于评估，不能参与上面的决策。
        expected = row['expected_refusal']
        details.append(dict(number=row['number'], question=row['question'],
                            expected_refusal=expected, **result,
                            correct=result['allow'] != expected,
                            context_count=len(row['context']) if result['allow'] else 0))
    pos = [x for x in details if not x['expected_refusal']]
    neg = [x for x in details if x['expected_refusal']]
    if not pos or not neg:
        raise ValueError('评估需要同时包含可回答及不可回答问题')
    accepted = sum(x['allow'] for x in pos)
    refused = sum(not x['allow'] for x in neg)
    return dict(threshold=threshold, answerable=len(pos), unanswerable=len(neg),
                accepted_answerable=accepted, false_refusal=len(pos)-accepted,
                refused_unanswerable=refused, false_accept=len(neg)-refused,
                gate_accuracy=(accepted+refused)/len(details),
                answerable_accept_rate=accepted/len(pos), refusal_rate=refused/len(neg)), details


def self_test():
    def row(method='通用RRF', score=0.5, empty=False):
        items = [] if empty else [{'id': 1, 'reranker_score': score}]
        return dict(guard_method=method, children=items, context=list(items),
                    question='测试', number=1, expected_refusal=False)
    assert decide(row(score=0.5), 0)['allow']
    assert not decide(row(score=-1), 0)['allow']
    assert decide(row(score=0), 0)['allow']
    assert not decide(row('型号未找到：TEST-9999RL', empty=True), -10)['allow']
    assert not decide(row('未接入实时业务数据库', empty=True), -10)['allow']
    assert decide(row('精确型号检索', score=None), 10)['allow']
    assert not decide(row(empty=True), 0)['allow']
    for bad in (None, float('nan'), float('inf')):
        try: decide(row(score=bad), 0)
        except ValueError: pass
        else: raise AssertionError('无效分数未拦截')
    a, b = row(score=1), row(score=-1)
    b['expected_refusal'] = True
    summary, _ = evaluate([a,b],0)
    assert summary['gate_accuracy'] == 1 and summary['false_accept'] == 0
    print('9组基础自检通过：分数边界、业务拦截、型号保护、空候选、无效分数、统计。')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--report', type=Path, default=REPORT)
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--threshold', type=float, default=0.0)
    a = p.parse_args()
    if not math.isfinite(a.threshold): p.error('threshold必须是有限数字')
    if a.self_test: self_test(); return
    raw = json.loads(a.report.read_text(encoding='utf-8-sig'))
    rows = raw['results']
    if len(rows) != 15 or len({x['number'] for x in rows}) != 15 or sum(not x['expected_refusal'] for x in rows) != 11:
        raise ValueError('不是本课的15题（11可回答+4拒答）回归报告')
    summary, details = evaluate(rows, a.threshold)
    sweep = [evaluate(rows,t)[0] for t in THRESHOLDS]
    notes = ['第37课离线回放，不重新检索或生成回答；只评估是否允许进入生成阶段。',
             '阈值0是查看本批数据后的教学试验设置，阈值扫描也使用同一批问题，不能视作独立验证。',
             'Reranker原始logit不是概率；精确型号使用独立业务规则。',
             '没有校准全部通用问题、没有验证答案事实性或生产安全性。']
    payload = dict(notes=notes, source_report=a.report.name, metadata_sha256=raw['metadata_sha256'],
                   summary=summary, thresholds=sweep, results=details)
    lines = notes + ['\n========== 门控实验 ==========', json.dumps(summary,ensure_ascii=False,indent=2), '\n逐题结果：']
    for x in details:
        lines.append(f"{x['number']:02d}. {x['question']} | {'放行' if x['allow'] else '拦截'} | score={x['score']} | {x['reason']} | {'通过' if x['correct'] else '待复核'}")
    lines.append('\n阈值扫描：阈值 | 可回答误拒 | 不可回答误放 | 门控通过率')
    for s in sweep:
        lines.append(f"{s['threshold']:>5} | {s['false_refusal']} | {s['false_accept']} | {s['gate_accuracy']:.2%}")
    a.out.mkdir(parents=True,exist_ok=True)
    prefix = a.out / ('refusal_comparison_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    prefix.with_suffix('.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    prefix.with_suffix('.txt').write_text('\n'.join(lines),encoding='utf-8-sig')
    print('\n'.join(lines)); print('\n报告：',prefix,'(.txt / .json)')

if __name__ == '__main__':
    main()

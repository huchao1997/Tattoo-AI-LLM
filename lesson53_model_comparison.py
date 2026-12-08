# -*- coding: utf-8 -*-
"""Lesson 53: controlled learning-rate and checkpoint comparison, validation ONLY.
Does not train, execute tools, change API, or read the held-out test set.
"""
import argparse
import collections
import contextlib
import datetime
import hashlib
import json
import math
import re
import sys
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / '04_models' / 'Qwen2.5-3B-Instruct'
OUT = ROOT / '06_output'
DATA = ROOT / '03_dataset' / 'V3' / 'lesson51' / 'approved'
ORIGINAL = OUT / 'tattoo_lora_v3'
ALTERNATE = OUT / 'tattoo_lora_v3_lr5e5'
STEPS = (114, 228, 342)
HASHES = {
    'tattoo_v3_train.json': 'e2a14e26e50566b89a38e0a82376a007cf6ae5c2f46fd77f9e8163edb5a6711f',
    'tattoo_v3_val.json': '4468f9c3c0cfe2208f362430fdb6138ed8eda53241ea65636865c0708de950eb',
    'dataset_info.json': '90573b6a7ad28b24b242dcadc30b4f10af96610e9c58557814a2ec75ddc29755',
}
SKU_RE = re.compile(r'(?:TEST-)?[0-9]{4}(?:RL|RS|RM|M1)')
ORDER_RE = re.compile(r'DEMO-[0-9]{4}')
FIELDS = {'get_stock': {'sku'}, 'get_price': {'sku'}, 'get_quote': {'sku', 'quantity'},
          'get_order': {'order_id'}, 'clarify': set(), 'unsupported': set()}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unique_object(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError('重复JSON键')
        d[k] = v
    return d


def parse_tool(text):
    def reject_constant(x):
        raise ValueError('非法JSON常量')
    obj = json.loads(text, object_pairs_hook=unique_object, parse_constant=reject_constant)
    if not isinstance(obj, dict) or set(obj) != {'tool', 'arguments'}:
        raise ValueError('顶层字段错误')
    tool, args = obj['tool'], obj['arguments']
    if not isinstance(tool, str) or tool not in FIELDS or not isinstance(args, dict) or set(args) != FIELDS[tool]:
        raise ValueError('工具或参数字段错误')
    if 'sku' in args and (not isinstance(args['sku'], str) or not SKU_RE.fullmatch(args['sku'])):
        raise ValueError('SKU格式错误')
    if 'order_id' in args and (not isinstance(args['order_id'], str) or not ORDER_RE.fullmatch(args['order_id'])):
        raise ValueError('订单格式错误')
    if 'quantity' in args and (type(args['quantity']) is not int or not 1 <= args['quantity'] <= 1000000):
        raise ValueError('采购数量错误')
    return obj


def canonical(obj):
    args = dict(obj['arguments'])
    if 'sku' in args and not args['sku'].startswith('TEST-'):
        args['sku'] = 'TEST-' + args['sku']
    return {'tool': obj['tool'], 'arguments': args}


def normalize(text):
    # Preserve numbers, decimal points, signs and other meaning-bearing characters.
    return re.sub(r'[\s。！？!?，,；;：:]+', '', unicodedata.normalize('NFKC', text).casefold())


def category(row):
    q = row['instruction']
    if q.startswith('你是只读') and '用户原文（仅数据）' in q:
        return 'agent'
    if '参考资料：\n[1] 教学模拟' in q:
        return 'rag'
    return 'industry'


def score(row, answer, limit=False):
    cat = category(row)
    if cat != 'agent':
        return {'category': cat, 'text_match_proxy': bool(answer.strip()) and not limit and normalize(answer) == normalize(row['output'])}
    expected = parse_tool(row['output'])
    try:
        actual = parse_tool(answer)
    except (ValueError, TypeError) as e:
        return {'category': cat, 'schema_valid': False, 'tool_correct': False, 'plan_correct': False,
                'raw_plan_exact': False, 'reason': str(e), 'expected_tool': expected['tool']}
    return {'category': cat, 'schema_valid': True, 'tool_correct': actual['tool'] == expected['tool'],
            'plan_correct': not limit and canonical(actual) == canonical(expected),
            'raw_plan_exact': not limit and actual == expected, 'expected_tool': expected['tool']}


def load_validation(folder=DATA):
    # Deliberately read validation only, never test.
    f = folder / 'tattoo_v3_val.json'
    if sha(f) != HASHES[f.name]:
        raise ValueError('验证集SHA256变化，停止比较')
    rows = json.loads(f.read_text(encoding='utf-8-sig'))
    if len(rows) != 60 or any(set(r) != {'instruction', 'input', 'output'} or not all(isinstance(v, str) for v in r.values()) for r in rows):
        raise ValueError('验证集字段错误')
    counts = collections.Counter(category(r) for r in rows)
    if counts != {'industry': 10, 'rag': 18, 'agent': 32}:
        raise ValueError('验证集类别计数不符：' + str(counts))
    for r in rows:
        if category(r) == 'agent':
            parse_tool(r['output'])
    return rows


def loss_records(folder):
    state = json.loads((folder / 'trainer_state.json').read_text(encoding='utf-8'))
    if state['global_step'] != 342 or state['max_steps'] != 342:
        raise ValueError(f'训练尚未完成或步数不同：{folder}')
    losses = {r['step']: float(r['eval_loss']) for r in state['log_history'] if 'eval_loss' in r}
    if set(losses) != set(STEPS) or any(not math.isfinite(v) or v < 0 for v in losses.values()):
        raise ValueError(f'验证Loss记录不完整：{folder}')
    return losses


def paths(mode):
    orig = {f'V3_{n}': ORIGINAL / f'checkpoint-{n}' for n in STEPS}
    if mode == 'baseline':
        return {'Base': None, 'V2_200': OUT / 'tattoo_lora_v2' / 'checkpoint-200',
                'V2_300': OUT / 'tattoo_lora_v2', **orig}
    best = min(loss_records(ORIGINAL), key=loss_records(ORIGINAL).get)
    return {f'V3_{best}': orig[f'V3_{best}'], **{f'V3_LR5e5_{n}': ALTERNATE / f'checkpoint-{n}' for n in STEPS}}


def check_adapters(adapters):
    for name, p in adapters.items():
        if p is None:
            continue
        for f in ('adapter_config.json', 'adapter_model.safetensors'):
            if not (p / f).is_file():
                raise ValueError(f'{name} 缺少 {p / f}；不要重新训练或用最终权重冒充检查点。')
        cfg = json.loads((p / 'adapter_config.json').read_text(encoding='utf-8'))
        if cfg.get('peft_type') != 'LORA' or Path(cfg.get('base_model_name_or_path', '')).name != BASE.name:
            raise ValueError(f'{name} 适配器基础模型不匹配')


def check_lr():
    import yaml
    from llamafactory.hparams import get_train_args
    import torch
    for name, expected in HASHES.items():
        if sha(DATA / name) != expected:
            raise ValueError('数据文件SHA256不匹配：' + name)
    old = yaml.safe_load((ROOT / '05_training' / 'lesson52_v3_qlora.yaml').read_text(encoding='utf-8'))
    new = yaml.safe_load((ROOT / '05_training' / 'lesson53_v3_lr5e5.yaml').read_text(encoding='utf-8'))
    expected = dict(old, learning_rate=5e-5, output_dir=str(ALTERNATE))
    if old['learning_rate'] != 1e-4 or old['output_dir'] != str(ORIGINAL) or new != expected or new.get('overwrite_output_dir') is not False:
        raise ValueError('对照配置不一致；只允许改变学习率和输出目录')
    if ALTERNATE.exists() and (not ALTERNATE.is_dir() or any(ALTERNATE.iterdir())):
        raise ValueError('新输出目录非空，停止防止覆盖')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError('CUDA/BF16不可用')
    free, total = torch.cuda.mem_get_info()
    print(f'GPU可用显存 {free/2**30:.2f}/{total/2**30:.2f} GiB')
    if free < 12 * 2**30:
        raise ValueError('可用显存低于12 GiB，关闭其他GPU程序')
    get_train_args(new)
    print('PASS 学习率对照配置、数据哈希、输出目录及CUDA预检；尚未训练。')


def summarize(records, names):
    result = {}
    for name in names:
        answers = [x['answers'][name] for x in records]
        ag = [x for x in answers if x['category'] == 'agent']
        result[name] = {'agent_total': len(ag),
                        'schema_valid': sum(x['schema_valid'] for x in ag),
                        'tool_correct': sum(x['tool_correct'] for x in ag),
                        'plan_correct': sum(x['plan_correct'] for x in ag),
                        'raw_plan_exact': sum(x['raw_plan_exact'] for x in ag),
                        'industry_text_match_proxy': sum(x['text_match_proxy'] for x in answers if x['category'] == 'industry'),
                        'rag_text_match_proxy': sum(x['text_match_proxy'] for x in answers if x['category'] == 'rag'),
                        'length_limit': sum(x['length_limit'] for x in answers),
                        'mean_seconds': sum(x['seconds'] for x in answers) / len(answers),
                        'by_tool': {t: {'total': sum(x['expected_tool'] == t for x in ag),
                                        'correct': sum(x['expected_tool'] == t and x['plan_correct'] for x in ag)} for t in FIELDS}}
    return result


def compare(mode):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    from peft import PeftModel
    rows = load_validation()
    adapters = paths(mode)
    check_adapters(adapters)
    losses = {'lr1e-4': loss_records(ORIGINAL)}
    if mode == 'lr':
        losses['lr5e-5'] = loss_records(ALTERNATE)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError('CUDA/BF16不可用')
    free, total = torch.cuda.mem_get_info()
    print(f'GPU: {torch.cuda.get_device_name(0)}, free {free/2**30:.2f} GiB', flush=True)
    if free < 10 * 2**30:
        raise ValueError('可用显存低于10 GiB，请关闭API/RAG服务再比较')
    tokenizer = AutoTokenizer.from_pretrained(str(BASE), local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(str(BASE), dtype=torch.bfloat16, device_map='cuda:0', local_files_only=True)
    items = [(n, p) for n, p in adapters.items() if p is not None]
    name, p = items[0]
    model = PeftModel.from_pretrained(base, str(p), adapter_name=name, is_trainable=False, local_files_only=True)
    for n, p in items[1:]:
        model.load_adapter(str(p), adapter_name=n, is_trainable=False, local_files_only=True)
    gen = GenerationConfig(max_new_tokens=256, do_sample=False, eos_token_id=base.generation_config.eos_token_id,
                           pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    model.eval()
    output = ROOT / '07_evaluation' / 'V3'
    output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    report = output / f'lesson53_{mode}_{stamp}.txt'
    records = []
    with report.open('x', encoding='utf-8') as log:
        def emit(s):
            print(s, flush=True)
            log.write(s + '\n')
            log.flush()
        emit('第53课验证集对比，不读取测试集。行业/RAG文字匹配是代理指标，不是语义准确率。Agent仅评估JSON，不执行工具。')
        emit('验证Loss: ' + json.dumps(losses, ensure_ascii=False))
        for i, row in enumerate(rows, 1):
            q = row['instruction'] + ('\n' + row['input'] if row['input'] else '')
            inputs = tokenizer.apply_chat_template([{'role': 'user', 'content': q}], tokenize=True,
                       add_generation_prompt=True, return_dict=True, return_tensors='pt').to('cuda:0')
            rec = {'index': i, 'category': category(row), 'question': q, 'reference': row['output'], 'answers': {}}
            emit(f'\n[{i}/60] {rec["category"]}\n{q}\n参考答案：{row["output"]}')
            for name in adapters:
                if name != 'Base':
                    model.set_adapter(name)
                model.eval()
                ctx = model.disable_adapter() if name == 'Base' else contextlib.nullcontext()
                torch.cuda.synchronize()
                start = time.perf_counter()
                with ctx, torch.inference_mode():
                    ids = model.generate(**inputs, generation_config=gen)[0, inputs['input_ids'].shape[1]:]
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                answer = tokenizer.decode(ids, skip_special_tokens=True).strip()
                limit = len(ids) >= gen.max_new_tokens
                metrics = score(row, answer, limit)
                rec['answers'][name] = dict(metrics, answer=answer, seconds=elapsed, length_limit=limit, generated_tokens=len(ids))
                emit(f'{name}: {answer}\n指标：{json.dumps(metrics, ensure_ascii=False)}')
            records.append(rec)
        stats = summarize(records, adapters)
        emit('\n汇总：' + json.dumps(stats, ensure_ascii=False, indent=2))
        best = min((v, lr, step) for lr, points in losses.items() for step, v in points.items())
        emit(f'仅按训练期验证Loss选择的候选：{best[1]} step={best[2]} loss={best[0]:.8f}；业务质量需人工复核，未自动发布。')
    with report.with_suffix('.json').open('x', encoding='utf-8') as f:
        json.dump({'mode': mode, 'split': 'validation', 'data_sha256': HASHES['tattoo_v3_val.json'],
                   'generation': {'dtype': 'BF16', 'do_sample': False, 'max_new_tokens': 256},
                   'adapters': {n: str(p) if p else None for n,p in adapters.items()}, 'validation_loss': losses,
                   'loss_selected': {'lr': best[1], 'step': best[2], 'loss': best[0]},
                   'stats': stats, 'records': records}, f, ensure_ascii=False, indent=2)
    print('完成：', report, report.with_suffix('.json'))


def self_test(data_dir):
    rows = load_validation(data_dir)
    assert all(score(r, r['output']).get('plan_correct', score(r, r['output']).get('text_match_proxy')) for r in rows)
    r = next(r for r in rows if category(r) == 'agent' and 'get_quote' in r['output'])
    a = json.loads(r['output'])
    assert score(r, r['output'])['plan_correct']
    a['arguments']['sku'] = ('TEST-' + a['arguments']['sku']) if not a['arguments']['sku'].startswith('TEST-') else a['arguments']['sku'][5:]
    assert score(r, json.dumps(a))['plan_correct'] and not score(r, json.dumps(a))['raw_plan_exact']
    a['arguments']['quantity'] += 1
    assert not score(r, json.dumps(a))['plan_correct']
    for bad in ('true', '1.0', '0', '-1', '1000001'):
        assert not score(r, '{"tool":"get_quote","arguments":{"sku":"1203RL","quantity":'+bad+'}}')['schema_valid']
    for bad in ('{"tool":"get_stock","tool":"get_price","arguments":{"sku":"1203RL"}}',
                '```json\n{"tool":"clarify","arguments":{}}\n```',
                '{"tool":"get_stock","arguments":{"sku":"1203RL","price":1}}',
                '{"tool":"get_order","arguments":{"order_id":"DEMO-401"}}',
                '{"tool":"unsupported","arguments":[]}'):
        assert not score(r, bad)['schema_valid']
    assert not score(r, r['output'], True)['plan_correct']
    assert normalize('0.35mm') != normalize('035mm')
    records = [{'answers': {'mock': dict(score(r, r['output']), seconds=0.01, length_limit=False)}} for r in rows]
    st = summarize(records, ['mock'])['mock']
    assert (st['agent_total'], st['schema_valid'], st['plan_correct'], st['industry_text_match_proxy'], st['rag_text_match_proxy']) == (32,32,32,10,18)
    print('PASS 60条验证样本及评分器自检；正确/错误JSON、数量类型、前缀、重复键、截断、汇总均通过。未加载模型，未读取测试集。')


def main():
    p = argparse.ArgumentParser()
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument('--self-test', action='store_true')
    modes.add_argument('--compare', action='store_true')
    modes.add_argument('--check-lr', action='store_true')
    modes.add_argument('--compare-lr', action='store_true')
    p.add_argument('--data-dir', type=Path, default=DATA, help='仅自检可指定验证数据目录')
    args = p.parse_args()
    if args.self_test:
        self_test(args.data_dir)
    elif args.check_lr:
        check_lr()
    else:
        compare('lr' if args.compare_lr else 'baseline')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, RuntimeError) as e:
        print('停止：', e, file=sys.stderr)
        sys.exit(1)

# -*- coding: utf-8 -*-
"""第17课：对比原始模型、V1、V2第200步及V2最终模型。"""
import json
import re
import unicodedata
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / '04_models' / 'Qwen2.5-3B-Instruct'
DATA = ROOT / '03_dataset' / 'V2' / 'experiment_125'
OUT = ROOT / '06_output'
ADAPTERS = {
    'V1': OUT / 'tattoo_lora_v1_cli',
    'V2_200': OUT / 'tattoo_lora_v2' / 'checkpoint-200',
    'V2_300': OUT / 'tattoo_lora_v2',
}


def normalize(s):
    return re.sub(r'[\W_]+', '', unicodedata.normalize('NFKC', s).casefold())


def repeated(s):
    # 连续重复至少4次的长度为4～40的片段，仅作为人工复核提示。
    return bool(re.search(r'(.{4,40})\1{3,}', normalize(s)))


def main():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
    from peft import PeftModel

    test = json.loads((DATA / 'tattoo_test.json').read_text(encoding='utf-8-sig'))
    if len(test) != 13:
        raise SystemExit(f'测试集数量应为13，实际为{len(test)}。请检查文件。')
    for row in test:
        if not all(isinstance(row.get(k), str) for k in ('instruction', 'input', 'output')) or not row['instruction'].strip() or not row['output'].strip():
            raise SystemExit('测试集字段错误。')
    for name, path in ADAPTERS.items():
        for file in ('adapter_config.json', 'adapter_model.safetensors'):
            if not (path / file).is_file():
                raise SystemExit(f'{name} 缺少文件：{path / file}。请不要重新训练，先检查目录。')
    if not torch.cuda.is_available():
        raise SystemExit('CUDA不可用。')

    print('显卡：', torch.cuda.get_device_name(0), flush=True)
    print('正在加载本地模型（BF16）...', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(BASE), local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(str(BASE), dtype=torch.bfloat16, device_map='cuda:0', local_files_only=True)
    gen = GenerationConfig(max_new_tokens=256, do_sample=False,
                           eos_token_id=base.generation_config.eos_token_id,
                           pad_token_id=tokenizer.pad_token_id)
    model = PeftModel.from_pretrained(base, str(ADAPTERS['V1']), adapter_name='V1', is_trainable=False, local_files_only=True)
    for name in ('V2_200', 'V2_300'):
        model.load_adapter(str(ADAPTERS[name]), adapter_name=name, is_trainable=False, local_files_only=True)
    model.eval()
    names = ['Qwen_base', 'V1', 'V2_200', 'V2_300']

    def ask(question):
        inputs = tokenizer.apply_chat_template([{'role': 'user', 'content': question}], tokenize=True,
                                               add_generation_prompt=True, return_dict=True, return_tensors='pt').to('cuda:0')
        with torch.inference_mode():
            output = model.generate(**inputs, generation_config=gen)
        ids = output[0, inputs['input_ids'].shape[1]:]
        answer = tokenizer.decode(ids, skip_special_tokens=True).strip()
        return answer, len(ids) >= gen.max_new_tokens

    report_dir = ROOT / '07_evaluation' / 'V2'
    report_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    report = report_dir / f'four_model_comparison_{stamp}.txt'
    raw = report.with_suffix('.json')
    records = []
    stats = {name: {'exact': 0, 'repeat': 0, 'limit': 0, 'n': 0} for name in names}
    with report.open('x', encoding='utf-8') as f:
        def log(s):
            print(s, flush=True)
            f.write(s + '\n')
            f.flush()
        log('四模型对比：13道V2测试题。200步检查点由验证Loss预先选定；300步仅作诊断对照。')
        log('自动指标仅为文字完全匹配（忽略标点、空白、大小写）、连续重复提示、达到生成长度上限，均不等于真实正确率。')
        for i, row in enumerate(test, 1):
            q = row['instruction'] + ('\n' + row['input'] if row['input'] else '')
            ref = row['output']
            log('\n' + '=' * 60 + f'\n第{i}/13题：{q}\n参考答案：{ref}')
            rec = {'question': q, 'reference': ref, 'answers': {}}
            for name in names:
                if name == 'Qwen_base':
                    with model.disable_adapter():
                        answer, limit = ask(q)
                else:
                    model.set_adapter(name)
                    model.eval()
                    answer, limit = ask(q)
                exact = normalize(answer) == normalize(ref)
                repeat = repeated(answer)
                st = stats[name]
                st['n'] += 1
                st['exact'] += int(exact)
                st['repeat'] += int(repeat)
                st['limit'] += int(limit)
                rec['answers'][name] = {'answer': answer, 'exact': exact, 'repeat_hint': repeat, 'length_limit': limit}
                log(f'\n{name}：{answer}\n文字匹配：{exact} | 重复提示：{repeat} | 达到长度上限：{limit}')
            records.append(rec)
        log('\n========== 自动指标统计（非准确率） ==========')
        for name, st in stats.items():
            log(f"{name}: 文字匹配 {st['exact']}/{st['n']}，重复提示 {st['repeat']}题，达到长度上限 {st['limit']}题")
        log('人工评估：待审核。请逐题检查核心知识、错误和是否遵守客服规则。')
    raw.write_text(json.dumps({'selected_by_validation': 'V2_200', 'stats': stats, 'records': records}, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\n测试完成：13题 × 4模型 = 52次回答')
    print('TXT报告：', report)
    print('JSON报告：', raw)


if __name__ == '__main__':
    main()

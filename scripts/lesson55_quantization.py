# -*- coding: utf-8 -*-
"""Lesson 55: compare inference precision on validation; lock before final test.
No training, API replacement, business tool execution or model export.
"""
import argparse
import collections
import gc
import hashlib
import json
import math
import statistics
import time
from pathlib import Path
import lesson53_model_comparison as prev

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / '08_deploy' / 'Tattoo-AI-V3-SFT228'
DATA = ROOT / '03_dataset/V3/lesson51/approved'
OUT = ROOT / '07_evaluation/V3/lesson55'
MODES = ('bf16', 'int8', 'nf4')
TEST_HASH = '62390522fe4f5b4782afa84c3b1b79f0a12af823ccf193d67adcf07b427e6279'
GIB = 2**30


def read_json(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def write_json(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def load_rows(split):
    if split == 'validation':
        return prev.load_validation(DATA)
    if split != 'test':
        raise ValueError('未知数据集合')
    f = DATA / 'tattoo_v3_test.json'
    if prev.sha(f) != TEST_HASH:
        raise ValueError('留出测试集哈希不匹配，停止')
    rows = read_json(f)
    if len(rows) != 60 or any(set(r) != {'instruction','input','output'} or not all(isinstance(v,str) for v in r.values()) for r in rows):
        raise ValueError('测试集格式错误')
    if collections.Counter(prev.category(r) for r in rows) != {'industry':10,'rag':18,'agent':32}:
        raise ValueError('测试集类别错误')
    for r in rows:
        if prev.category(r) == 'agent': prev.parse_tool(r['output'])
    return rows


def model_signature():
    # Hash weights/config/tokenizer locally, before selection and test. No network.
    files = sorted(p for p in MODEL.iterdir() if p.is_file() and (p.suffix in ('.json','.safetensors','.bin','.model','.txt','.jinja')))
    if not (MODEL/'config.json').is_file() or not any(p.suffix == '.safetensors' for p in files):
        raise ValueError('合并SFT模型文件缺失')
    result = {}
    for p in files:
        h=hashlib.sha256()
        with p.open('rb') as f:
            for block in iter(lambda:f.read(8*1024*1024), b''): h.update(block)
        result[p.name]=h.hexdigest()
    return result


def environment():
    import torch, transformers, accelerate, bitsandbytes
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError('CUDA/BF16不可用')
    free,total=torch.cuda.mem_get_info(0)
    result={'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__, 'transformers':transformers.__version__, 'accelerate':accelerate.__version__, 'bitsandbytes':bitsandbytes.__version__, 'total_gib':total/GIB,'free_gib':free/GIB}
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    if free < 10*GIB:
        raise ValueError('请先关闭GPU模型API、RAG和训练程序，预检要求10GiB空闲')
    return result


def summarize(records, mode):
    s=prev.summarize(records,[mode])[mode]
    a=[r['answers'][mode] for r in records]
    s['median_seconds']=statistics.median(x['seconds'] for x in a)
    s['total_generated_tokens']=sum(x['generated_tokens'] for x in a)
    s['aggregate_tokens_per_second']=s['total_generated_tokens']/sum(x['seconds'] for x in a)
    return s


def run_mode(mode, rows):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, GenerationConfig
    gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize(0)
    before=torch.cuda.memory_allocated(0)
    free0,_=torch.cuda.mem_get_info(0)
    tokenizer=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
    kw={'dtype':torch.bfloat16,'device_map':{'':0},'local_files_only':True}
    if mode=='int8': kw['quantization_config']=BitsAndBytesConfig(load_in_8bit=True)
    elif mode=='nf4': kw['quantization_config']=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    elif mode!='bf16': raise ValueError('未知精度')
    model=AutoModelForCausalLM.from_pretrained(str(MODEL),**kw)
    model.eval()
    if mode=='int8' and not getattr(model,'is_loaded_in_8bit',False): raise ValueError('8bit未实际加载')
    if mode=='nf4' and not getattr(model,'is_loaded_in_4bit',False): raise ValueError('4bit未实际加载')
    if any(p.device.type!='cuda' for p in model.parameters()): raise ValueError('发现CPU或其他设备权重，停止比较')
    torch.cuda.synchronize(0)
    after=torch.cuda.memory_allocated(0)
    free1,_=torch.cuda.mem_get_info(0)
    generation=GenerationConfig(max_new_tokens=256,do_sample=False,eos_token_id=model.generation_config.eos_token_id,pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    def generate(q):
        inputs=tokenizer.apply_chat_template([{'role':'user','content':q}],tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt').to('cuda:0')
        if inputs['input_ids'].shape[-1]+256>getattr(model.config,'max_position_embeddings',32768): raise ValueError('输入超长')
        torch.cuda.synchronize(0); t=time.perf_counter()
        with torch.inference_mode(): ids=model.generate(**inputs,generation_config=generation)
        torch.cuda.synchronize(0); elapsed=time.perf_counter()-t
        new=ids[0,inputs['input_ids'].shape[-1]:]
        n=int(new.numel()); answer=tokenizer.decode(new,skip_special_tokens=True).strip()
        return answer,n,elapsed
    for _ in range(2): generate('RL针型的英文全称是什么？')
    torch.cuda.synchronize(0);torch.cuda.reset_peak_memory_stats(0)
    records=[]
    for i,r in enumerate(rows,1):
        q=r['instruction']+ ('\n'+r['input'] if r['input'] else '')
        a,n,sec=generate(q)
        s=prev.score(r,a,n>=256);s.update(answer=a,generated_tokens=n,seconds=sec,length_limit=n>=256)
        records.append({'index':i,'category':prev.category(r),'question':q,'reference':r['output'],'answers':{mode:s}})
        print(f'[{mode} {i}/{len(rows)}] {prev.category(r)} {sec:.3f}s {n} tokens | {a[:150]}',flush=True)
    peak=torch.cuda.max_memory_allocated(0); reserved=torch.cuda.max_memory_reserved(0)
    stats=summarize(records,mode)
    stats.update({'model_allocated_gib':max(0,after-before)/GIB,'load_device_free_delta_gib':(free0-free1)/GIB,'peak_allocated_gib':peak/GIB,'peak_reserved_gib':reserved/GIB,'model_footprint_gib':model.get_memory_footprint()/GIB})
    del model,tokenizer,generation,generate
    gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize(0)
    return {'stats':stats,'records':records}


def text_report(path, report):
    with path.open('x',encoding='utf-8') as f:
        f.write('第55课 '+report['split']+'；行业/RAG为文字匹配代理；不执行工具。\n')
        for mode,result in report['results'].items():
            f.write('\n'+mode+'\n'+json.dumps(result['stats'],ensure_ascii=False,indent=2)+'\n')
            for r in result['records']:
                a=r['answers'][mode]
                f.write(f'\n[{r["index"]}] {r["category"]}\n{r["question"]}\n参考：{r["reference"]}\n输出：{a["answer"]}\n'+json.dumps({k:v for k,v in a.items() if k!='answer'},ensure_ascii=False)+'\n')


def benchmark():
    if (OUT/'selection.json').exists() or (OUT/'final_test.json').exists(): raise ValueError('已锁定方案，不再进行选型')
    if (OUT/'validation.json').exists() or (OUT/'validation.txt').exists(): raise ValueError('验证报告已经存在，不覆盖')
    env=environment();rows=load_rows('validation');sig=model_signature()
    report={'split':'validation','model':str(MODEL),'model_sha256':sig,'data_sha256':prev.HASHES['tattoo_v3_val.json'],'environment':env,'generation':{'max_new_tokens':256,'do_sample':False,'warmups_per_mode':2},'results':{}}
    for mode in MODES:
        report['results'][mode]=run_mode(mode,rows)
    write_json(OUT/'validation.json',report);text_report(OUT/'validation.txt',report)
    print(json.dumps({m:r['stats'] for m,r in report['results'].items()},ensure_ascii=False,indent=2));print(OUT)


def select(mode):
    r=read_json(OUT/'validation.json')
    if r.get('split')!='validation' or set(r['results'])!=set(MODES) or r['data_sha256']!=prev.HASHES['tattoo_v3_val.json'] or r['model_sha256']!=model_signature(): raise ValueError('验证报告或模型不匹配')
    s=r['results'][mode]['stats']
    b=r['results']['bf16']['stats']
    # Conservative eligibility gate; still requires human review of industry answers.
    if any(s[k]<b[k] for k in ('plan_correct','schema_valid','rag_text_match_proxy')) or s['length_limit']>b['length_limit']:
        raise ValueError('该精度在验证集上出现自动指标退化，不允许锁定；请检查报告')
    write_json(OUT/'selection.json',{'mode':mode,'model':str(MODEL),'model_sha256':r['model_sha256'],'validation_report_sha256':prev.sha(OUT/'validation.json'),'note':'依据验证集人工选定，未读取测试集；自动指标不等于行业语义准确率'})
    print('已锁定',mode,'；测试结果不得用于重新挑选精度。')


def final_test():
    if (OUT/'final_test.json').exists() or (OUT/'final_test.txt').exists(): raise ValueError('最终报告已存在，不覆盖、不重新选型')
    chosen=read_json(OUT/'selection.json');mode=chosen['mode']
    if mode not in MODES or chosen['model']!=str(MODEL) or chosen['model_sha256']!=model_signature() or chosen['validation_report_sha256']!=prev.sha(OUT/'validation.json'):
        raise ValueError('锁定模型或验证报告已变化')
    env=environment();rows=load_rows('test')
    report={'split':'test','model':str(MODEL),'selection':chosen,'data_sha256':TEST_HASH,'environment':env,'generation':{'max_new_tokens':256,'do_sample':False,'warmups_per_mode':2},'results':{mode:run_mode(mode,rows)}}
    write_json(OUT/'final_test.json',report);text_report(OUT/'final_test.txt',report)
    print(json.dumps(report['results'][mode]['stats'],ensure_ascii=False,indent=2));print(OUT)


def self_test():
    rows=load_rows('validation'); records=[]
    for i,r in enumerate(rows,1):
        s=prev.score(r,r['output'],False);s.update(answer=r['output'],seconds=1.0,generated_tokens=10,length_limit=False)
        records.append({'index':i,'answers':{'bf16':s}})
    s=summarize(records,'bf16')
    assert s['plan_correct']==32 and s['schema_valid']==32 and s['rag_text_match_proxy']==18 and s['industry_text_match_proxy']==10
    assert s['aggregate_tokens_per_second']==10 and s['median_seconds']==1
    q=next(r for r in rows if prev.category(r)=='agent')
    assert not prev.score(q,'{"tool":"get_quote","arguments":{"sku":"1203RL","quantity":true}}')['schema_valid']
    assert not prev.score(q,q['output'],True)['plan_correct']
    print('PASS 60条验证题评分器、统计、非法参数和长度上限测试；未加载GPU或读取测试集')


def main():
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--self-test',action='store_true');g.add_argument('--check',action='store_true');g.add_argument('--benchmark',action='store_true');g.add_argument('--select',choices=MODES);g.add_argument('--final-test',action='store_true');a=p.parse_args()
    if a.self_test: self_test()
    elif a.check: environment();load_rows('validation');print('模型文件哈希数量',len(model_signature()));print('PASS 环境与模型文件预检；未加载模型')
    elif a.benchmark: benchmark()
    elif a.select: select(a.select)
    else: final_test()

if __name__=='__main__':
    try: main()
    except Exception as e:
        print(f'停止：{type(e).__name__}: {e}',flush=True)
        raise SystemExit(1)

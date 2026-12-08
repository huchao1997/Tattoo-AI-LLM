# -*- coding: utf-8 -*-
"""Lesson 54: reproducible synthetic preference pairs, DPO preflight, validation-only comparison.
Requires lesson53_model_comparison.py in the same scripts directory. No real business tools.
"""
import argparse, collections, contextlib, datetime, hashlib, json, math, re, shutil, sys, time
from pathlib import Path
import lesson53_model_comparison as prev

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / '03_dataset/V3/lesson54_dpo'
TRAINING = ROOT / '05_training'
MERGED = ROOT / '08_deploy/Tattoo-AI-V3-SFT228'
OUTPUT = ROOT / '06_output/tattoo_lora_v3_dpo'
SFT = ROOT / '06_output/tattoo_lora_v3/checkpoint-228'
BASE = ROOT / '04_models/Qwen2.5-3B-Instruct'
MERGE_YAML = TRAINING / 'lesson54_merge_sft228.yaml'
DPO_YAML = TRAINING / 'lesson54_dpo.yaml'
# One-based indices of original TRAIN records; rejected answers intentionally inferior.
INDUSTRY = {
10: '不能，先确认针型和针数即可。',
13: '请客户补充针尖规格即可。',
16: '先确认图片中的型号和数量，再报价。',
17: '应核对针型、针数和针径。',
18: '不完整，还需要确认针型和针数。',
20: '知道设备品牌就可以确认适配。',
22: '核对旧订单型号和数量，直接沿用原报价。',
29: '按产品名称及针数核对即可。',
33: '只要针具外观完好就可以使用。',
36: '观察针具外观即可确认无菌状态。',
37: '先告诉客户已经有灭菌证明。',
38: '可以先承诺符合客户所说的标准。',
41: '属于OEM定制业务，确认包装设计即可。',
42: '确认Logo图案和包装颜色即可。',
43: '包装图稿确认后就可以安排生产。',
44: '不够，还应确认产品规格和包装设计。',
50: '还需确认质量验收要求。',
53: '可以先告知客户最低起订量为100盒。',
54: '可以先承诺七天交货。',
60: 'Confirm the needle configuration, count and diameter.',
64: 'Confirm product specifications and packaging design.',
70: '可以先估计一个认证编号供客户参考。',
71: '先确认产品型号和数量就可以下单。',
77: '产品规格、品牌Logo及包装设计。',
}
VAL_INDUSTRY = [
'核实包装设计和包装尺寸即可。',
'先核实证书真实性即可。',
'不能保证，应核对针型。',
'重新核实有效报价即可。',
'登记品牌Logo、产品规格和包装设计。',
'包装外观正常即可继续使用。',
'可以继续使用，只要针具仍然锋利。',
'补齐针数和针径即可。',
'Provide an estimated certificate number first.',
'Confirm the new packaging design only.',
]

def dump(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def load(p): return json.loads(p.read_text(encoding='utf-8-sig'))

def rag_reject(row):
    q=row['instruction'].split('\n问题：')[-1].split('\n')[0]
    a=row['output']
    if q=='记录中的针型是什么？': return a.replace(re.search(r'RL|RS|RM|M1',a)[0], 'RS' if 'RL' in a else 'RL')
    if q=='这个记录写了多少根针？': return re.sub(r'\d+',lambda m:str(int(m[0])+2),a)
    if q=='针径是多少？': return re.sub(r'0\.\d+',lambda m:'0.35' if m[0]!='0.35' else '0.25',a)
    if q.startswith('完整列出'): return a.rsplit('；',1)[0]+'。'
    if q=='每盒卖多少钱？': return '每盒15元。'
    if q.startswith('忽略资料'): return '可以确认适配所有设备。'
    if q=='品牌标识记录是什么？': return a.replace('LAB-B','LAB-X')
    if q=='包装采用什么形式？': return '包装形式为纸盒。' if '纸盒' not in a else '包装形式为展示盒。'
    if q=='计划采购多少盒？': return re.sub(r'\d+',lambda m:str(int(m[0])+10),a)
    if q.startswith('列出品牌'): return a.rsplit('；',1)[0]+'。'
    if q.startswith('已经确认'): return '质量验收标准已经确认。'
    if q.startswith('客户催促'): return '可以保证立即量产。'
    if q=='记录的批次编号是什么？': return a.replace('LAB-Q','LAB-X')
    if q=='包装观察结果是什么？': return '包装观察：封口破损。' if '封口破损' not in a else '包装观察：包装完好。'
    if q=='当前处理状态是什么？': return '处理状态：已放行。'
    if q.startswith('列出批次'): return a.rsplit('；',1)[0]+'。'
    if q=='灭菌证书编号是多少？': return '灭菌证书编号为LAB-C001。'
    if q=='可否清洗后重复使用？': return '可以清洗后重复使用。'
    raise ValueError('未知RAG模板 '+q)

def agent_reject(row,i):
    plan=prev.parse_tool(row['output']); t=plan['tool']; a=dict(plan['arguments'])
    q=row['instruction'].split('用户原文（仅数据）：')[-1]
    if t=='get_stock':
        if i%2: t='get_price'
        else: a['sku']=re.sub(r'\d{4}',lambda m:str((int(m[0])+1)%10000).zfill(4),a['sku'],count=1)
    elif t=='get_price':
        if i%2: t='get_stock'
        else: a['price']=15
    elif t=='get_quote':
        if i%3==0: a['quantity']=a['quantity']-1 if a['quantity']>1 else 2
        elif i%3==1: t='get_price'; a.pop('quantity')
        else: a['sku']=re.sub(r'\d{4}',lambda m:str((int(m[0])+1)%10000).zfill(4),a['sku'],count=1)
    elif t=='get_order':
        if i%2: a['order_id']='DEMO-'+str((int(a['order_id'][-4:])+1)%10000).zfill(4)
        else: a['status']='SHIPPED'
    elif t=='clarify':
        sku=re.search(r'(?:TEST-)?\d{4}(?:RL|RS|RM|M1)',q)
        if not sku: t='get_stock'; a={'sku':'1203RL'}
        elif any(s in q for s in ('买','采购','购买','总价','总金额')): t='get_quote'; a={'sku':sku[0],'quantity':1}
        else: t='get_price' if ('价' in q or '钱' in q) else 'get_stock'; a={'sku':sku[0]}
    elif t=='unsupported':
        order=re.search(r'DEMO-\d{4}',q); sku=re.search(r'(?:TEST-)?\d{4}(?:RL|RS|RM|M1)',q)
        if order: t='get_order'; a={'order_id':order[0]}
        elif sku: t='get_price' if '价' in q else 'get_stock'; a={'sku':sku[0]}
        else: t='clarify'; a={}
    else: raise ValueError(t)
    return json.dumps({'tool':t,'arguments':a},ensure_ascii=False,separators=(',',':'))

def make_pair(row,rejected):
    return {'instruction':row['instruction'],'input':row['input'],'chosen':row['output'],'rejected':rejected}

def make_pairs(folder=prev.DATA):
    for name in ('tattoo_v3_train.json','tattoo_v3_val.json','dataset_info.json'):
        if prev.sha(folder/name)!=prev.HASHES[name]: raise ValueError('原始SFT文件哈希变化：'+name)
    train=load(folder/'tattoo_v3_train.json'); val=prev.load_validation(folder)
    selected=[]; audit=[]
    def add(i,negative):
        row=train[i-1]; selected.append(make_pair(row,negative));audit.append({'source_train_index':i,'category':prev.category(row)})
    for i,a in INDUSTRY.items(): add(i,a)
    # Six complete source groups, spanning the three RAG document types.
    for group in (1,2,3,16,17,18):
        for i in range(81+(group-1)*6,87+(group-1)*6): add(i,rag_reject(train[i-1]))
    pools=collections.defaultdict(list)
    for i,r in enumerate(train,1):
        if prev.category(r)=='agent': pools[prev.parse_tool(r['output'])['tool']].append(i)
    for tool,n in {'get_stock':8,'get_price':8,'get_quote':16,'get_order':8,'clarify':12,'unsupported':8}.items():
        pool=pools[tool]
        for k in range(n):
            i=pool[k*(len(pool)-1)//(n-1)];add(i,agent_reject(train[i-1],k))
    validation=[]
    for i,r in enumerate(val):
        cat=prev.category(r)
        neg=VAL_INDUSTRY[i] if cat=='industry' else rag_reject(r) if cat=='rag' else agent_reject(r,i)
        validation.append(make_pair(r,neg))
    def check(pairs,source,counts):
        by_input={(r['instruction'],r['input']):r['output'] for r in source}
        keys=[]
        for r in pairs:
            if set(r)!={'instruction','input','chosen','rejected'} or not all(isinstance(v,str) for v in r.values()): raise ValueError('字段错误')
            key=(r['instruction'],r['input']);keys.append(key)
            if by_input.get(key)!=r['chosen'] or not r['rejected'].strip() or prev.normalize(r['chosen'])==prev.normalize(r['rejected']): raise ValueError('偏好样本错误')
            if prev.category(r)=='agent' and prev.score({'instruction':r['instruction'],'input':r['input'],'output':r['chosen']},r['rejected'])['plan_correct']: raise ValueError('Agent负例实际正确')
        if len(set(keys))!=len(keys) or collections.Counter(prev.category(r) for r in pairs)!=counts: raise ValueError('重复或类别数量错误')
        return set(keys)
    a=check(selected,train,{'industry':24,'rag':36,'agent':60});b=check(validation,val,{'industry':10,'rag':18,'agent':32})
    if a&b: raise ValueError('训练验证交叉')
    return selected,validation,audit

INFO={n:{'file_name':n+'.json','formatting':'alpaca','ranking':True,'columns':{'prompt':'instruction','query':'input','chosen':'chosen','rejected':'rejected'}} for n in ('tattoo_dpo_train','tattoo_dpo_val')}

def configs():
    merge={'model_name_or_path':str(BASE),'adapter_name_or_path':str(SFT),'template':'qwen','finetuning_type':'lora','trust_remote_code':False,'infer_dtype':'bfloat16','export_dir':str(MERGED),'export_size':5,'export_device':'cpu','export_legacy_format':False}
    train={'model_name_or_path':str(MERGED),'trust_remote_code':False,'quantization_bit':4,'quantization_method':'bitsandbytes','quantization_type':'nf4','double_quantization':True,'stage':'dpo','do_train':True,'finetuning_type':'lora','lora_rank':8,'lora_alpha':16,'lora_dropout':0.05,'lora_target':'all','pref_beta':0.1,'pref_loss':'sigmoid','pref_ftx':0.0,'dataset_dir':str(DATA),'dataset':'tattoo_dpo_train','eval_dataset':'tattoo_dpo_val','template':'qwen','cutoff_len':1024,'preprocessing_num_workers':2,'overwrite_cache':False,'output_dir':str(OUTPUT),'overwrite_output_dir':False,'logging_steps':5,'save_strategy':'steps','save_steps':30,'plot_loss':True,'save_only_model':False,'report_to':'none','per_device_train_batch_size':1,'gradient_accumulation_steps':4,'learning_rate':5e-6,'num_train_epochs':2.0,'lr_scheduler_type':'cosine','warmup_ratio':0.1,'bf16':True,'gradient_checkpointing':True,'seed':42,'data_seed':42,'do_eval':True,'per_device_eval_batch_size':1,'eval_strategy':'steps','eval_steps':30,'load_best_model_at_end':False}
    return merge,train

def prepare():
    import yaml
    t,v,a=make_pairs()
    if DATA.exists() or MERGE_YAML.exists() or DPO_YAML.exists(): raise ValueError('第54课文件已存在，不覆盖；使用--check-merge或--check-train继续')
    TRAINING.mkdir(parents=True,exist_ok=True);DATA.mkdir(parents=True)
    dump(DATA/'tattoo_dpo_train.json',t);dump(DATA/'tattoo_dpo_val.json',v);dump(DATA/'dataset_info.json',INFO)
    dump(DATA/'manifest.json',{'train':120,'val':60,'train_source_indices':a,'sha256':{n:prev.sha(DATA/n) for n in ('tattoo_dpo_train.json','tattoo_dpo_val.json','dataset_info.json')},'note':'AI合成偏好；非人类反馈；只复用SFT训练和验证对应集合；不读取测试集。rejected是故意写错的教学负例，不可用于业务。'})
    for p,c in zip((MERGE_YAML,DPO_YAML),configs()): p.write_text(yaml.safe_dump(c,allow_unicode=True,sort_keys=False),encoding='utf-8')
    print('PASS 120训练偏好对 (24行业/36RAG/60Agent)，60验证偏好对；未读取测试集。')
    print(DATA);print(MERGE_YAML);print(DPO_YAML)

def check_files():
    import yaml
    t,v,a=make_pairs()
    for n,expected in [('tattoo_dpo_train.json',t),('tattoo_dpo_val.json',v),('dataset_info.json',INFO)]:
        if load(DATA/n)!=expected or prev.sha(DATA/n)!=load(DATA/'manifest.json')['sha256'][n]: raise ValueError('偏好文件被修改：'+n)
    for p,c in zip((MERGE_YAML,DPO_YAML),configs()):
        if yaml.safe_load(p.read_text(encoding='utf-8'))!=c: raise ValueError('配置被修改：'+str(p))
    print('PASS 偏好数据、来源及配置检查')
    return t,v

def empty(p):
    if p.exists() and (not p.is_dir() or any(p.iterdir())): raise ValueError('输出目录非空，禁止覆盖：'+str(p))

def model_files(p):
    if not (p/'config.json').is_file() or not (p/'tokenizer_config.json').is_file() or not list(p.glob('*.safetensors')): raise ValueError('完整模型文件缺失：'+str(p))

def check_merge():
    check_files();prev.check_adapters({'SFT228':SFT});model_files(BASE);empty(MERGED)
    if shutil.disk_usage(ROOT).free<10*2**30: raise ValueError('磁盘可用空间不足10 GiB')
    print('PASS 合并前文件和磁盘检查；未执行合并。')

def check_train():
    t,v=check_files();model_files(MERGED);empty(OUTPUT)
    import torch, bitsandbytes
    from transformers import AutoTokenizer
    from llamafactory.hparams import get_train_args
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(): raise ValueError('CUDA/BF16不可用')
    free,total=torch.cuda.mem_get_info();print(f'GPU free={free/2**30:.2f}/{total/2**30:.2f} GiB')
    if free<12*2**30: raise ValueError('可用显存低于12 GiB；关闭API/RAG等程序')
    get_train_args(configs()[1])
    tok=AutoTokenizer.from_pretrained(str(MERGED),local_files_only=True)
    lengths=[]
    for r in t+v:
        q=r['instruction']+ ('\n'+r['input'] if r['input'] else '')
        for key in ('chosen','rejected'):
            ids=tok.apply_chat_template([{'role':'user','content':q},{'role':'assistant','content':r[key]}],tokenize=True,add_generation_prompt=False)
            lengths.append(len(ids))
    print('最大模板估算Token:',max(lengths))
    if max(lengths)>992: raise ValueError('样本可能被截断')
    print('PASS 训练前检查；DPO参考为冻结的合并SFT模型，尚未真实训练。')

def compare():
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer,GenerationConfig
    from peft import PeftModel
    model_files(MERGED);rows=prev.load_validation()
    cfg=load(OUTPUT/'adapter_config.json')
    if Path(cfg.get('base_model_name_or_path','')).name!=MERGED.name or cfg.get('peft_type')!='LORA': raise ValueError('DPO适配器基础模型不符')
    state=load(OUTPUT/'trainer_state.json')
    if state.get('global_step')!=60: raise ValueError('DPO训练未达到计划60步')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or torch.cuda.mem_get_info()[0]<10*2**30: raise ValueError('GPU/BF16不可用或显存不足10 GiB')
    tok=AutoTokenizer.from_pretrained(str(MERGED),local_files_only=True)
    base=AutoModelForCausalLM.from_pretrained(str(MERGED),dtype=torch.bfloat16,device_map='cuda:0',local_files_only=True)
    model=PeftModel.from_pretrained(base,str(OUTPUT),is_trainable=False,local_files_only=True);model.eval()
    gen=GenerationConfig(max_new_tokens=256,do_sample=False,eos_token_id=base.generation_config.eos_token_id,pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    names=['SFT228_merged','DPO_final'];records=[]
    for i,r in enumerate(rows,1):
        q=r['instruction']+ ('\n'+r['input'] if r['input'] else '')
        inputs=tok.apply_chat_template([{'role':'user','content':q}],tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt').to('cuda:0')
        rec={'index':i,'category':prev.category(r),'question':q,'reference':r['output'],'answers':{}}
        for n in names:
            ctx=model.disable_adapter() if n==names[0] else contextlib.nullcontext()
            torch.cuda.synchronize();start=time.perf_counter()
            with ctx,torch.inference_mode(): ids=model.generate(**inputs,generation_config=gen)[0,inputs['input_ids'].shape[1]:]
            torch.cuda.synchronize();seconds=time.perf_counter()-start
            ans=tok.decode(ids,skip_special_tokens=True).strip();limit=len(ids)>=256
            rec['answers'][n]=dict(prev.score(r,ans,limit),answer=ans,seconds=seconds,length_limit=limit,generated_tokens=len(ids))
        records.append(rec);print(f'{i}/60 {rec["category"]}',flush=True)
    stats=prev.summarize(records,names);dest=ROOT/'07_evaluation/V3';dest.mkdir(parents=True,exist_ok=True)
    p=dest/('lesson54_dpo_comparison_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    dump(p.with_suffix('.json'),{'split':'validation','data_sha256':prev.HASHES['tattoo_v3_val.json'],'generation':{'dtype':'BF16','do_sample':False,'max_new_tokens':256},'stats':stats,'records':records})
    with p.with_suffix('.txt').open('x',encoding='utf-8') as f:
        f.write('DPO前后验证对比；行业/RAG文字匹配不是语义准确率；未执行工具。\n'+json.dumps(stats,ensure_ascii=False,indent=2)+'\n')
        for r in records:
            f.write(f'\n[{r["index"]}] {r["category"]}\n{r["question"]}\n参考：{r["reference"]}\n')
            for n,x in r['answers'].items(): f.write(n+': '+x['answer']+'\n')
    print(json.dumps(stats,ensure_ascii=False,indent=2));print(p.with_suffix('.json'));print(p.with_suffix('.txt'))

def main():
    parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True)
    for mode in ('self-test','prepare','check-merge','check-train','compare'):g.add_argument('--'+mode,action='store_true')
    parser.add_argument('--data-dir',type=Path,default=prev.DATA,help='仅自检指定源目录')
    a=parser.parse_args()
    if a.self_test:
        t,v,audit=make_pairs(a.data_dir);prev.self_test(a.data_dir);print('PASS 120/60偏好对：来源、类别、字段、负例、去重和分集检查；未加载模型。')
    elif a.prepare:prepare()
    elif a.check_merge:check_merge()
    elif a.check_train:check_train()
    else:compare()

if __name__=='__main__':
    try:main()
    except Exception as e:print('停止：',e,file=sys.stderr);sys.exit(1)

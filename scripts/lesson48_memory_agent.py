# -*- coding: utf-8 -*-
"""第48课：会话记忆与有限任务规划。只读教学模拟，不代表真实订单。"""
import argparse
import json
import re
import tempfile
import time
from contextlib import closing
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from copy import deepcopy
from statistics import mean

import lesson47_order_agent_v1_1 as agent
import lesson44_sqlite_database as db
import lesson42_function_calling_v2_1 as old


@dataclass
class Memory:
    # 只保存已成功查询的标识符和最后一次报价数量，不缓存业务事实。
    sku: str | None = None
    order_id: str | None = None
    quantity: int | None = None
    last_tool: str | None = None


class Session:
    def __init__(self, database=db.DEFAULT_DB, model=agent.model_call):
        self.database = Path(database)
        self.model = model
        self.memory = Memory()

    def reset(self):
        self.memory = Memory()

    def remember(self, plan):
        """仅在实际工具执行成功以后更新，产品与订单上下文互斥。"""
        tool, args = plan['tool'], plan['arguments']
        if tool == 'get_order':
            self.memory = Memory(order_id=args['order_id'], last_tool=tool)
        else:
            self.memory = Memory(sku=args['sku'], quantity=args.get('quantity'), last_tool=tool)

    def plan(self, text):
        """有限语法的确定性规划器；不接受模型编造的记忆。返回(任务列表, 记忆使用说明)。"""
        t = re.sub(r'\s+', '', old.normalized(text)).rstrip('?!。！')
        m = self.memory
        sku_pattern = r'((?:TEST-)?[0-9]{4}(?:RL|RS|RM|M1))'
        qty_pattern = r'([1-9][0-9]{0,6})'
        # “先查库存，再报价”两步任务：必须完整匹配，且两个步骤都先验证。
        multi = re.fullmatch(r'(?:帮我)?先(?:查询|查一下|查|看看)'+sku_pattern+r'(?:的)?库存[,、]?(?:然后|再)(?:计算|算一下|算)(?:采购|购买|买)?'+qty_pattern+r'盒(?:的)?(?:总价|总金额|多少钱)', t)
        if multi:
            sku, n = old.canonical_sku(multi[1]), int(multi[2])
            if n > 1000000: raise ValueError('数量超限')
            return [f'查询{sku}库存', f'采购{n}盒{sku}多少钱'], '原话明确两步规划'
        # 必须先完整匹配“改成N盒呢”，只改变报价数量，绝不当作数据库写入。
        change = re.fullmatch(r'(?:那)?(?:改成|换成|改为)'+qty_pattern+r'盒(?:呢|多少钱|的总价是多少)?', t)
        if change:
            if m.last_tool != 'get_quote' or not m.sku: raise ValueError('没有可延续的采购报价，请提供完整型号和数量')
            n = int(change[1])
            if n > 1000000: raise ValueError('数量超限')
            return [f'采购{n}盒{m.sku}多少钱'], '继承已验证型号，使用本轮新数量'
        follow = re.fullmatch(r'(?:那|那么)?(?:我想|想)?(?:采购|购买|买)'+qty_pattern+r'盒(?:子)?(?:一共|总共|要花|需要付|需要)?(?:多少钱|总价是多少|总金额是多少)', t)
        if follow:
            if not m.sku: raise ValueError('请先提供产品型号')
            n=int(follow[1])
            if n > 1000000: raise ValueError('数量超限')
            return [f'采购{n}盒{m.sku}多少钱'], '继承已验证型号，数量来自本轮'
        if t in ('单价呢','价格呢','每盒多少钱','那单价多少','一盒什么价'):
            if not m.sku: raise ValueError('请先提供产品型号')
            return [f'查询{m.sku}单价'], '继承已验证产品型号'
        if t in ('库存呢','那库存呢','还有多少货','现在还有多少货','现在库存多少'):
            if not m.sku: raise ValueError('请先提供产品型号')
            return [f'查询{m.sku}库存'], '继承已验证产品型号，重新读库'
        if t in ('发货了吗','那发货了吗','订单进度呢','订单状态呢','订单金额呢'):
            if not m.order_id: raise ValueError('请先提供订单编号')
            suffix='订单总金额' if t=='订单金额呢' else '订单状态'
            return [f'查询{m.order_id}{suffix}'], '继承已验证订单编号，重新读库'
        # 其他请求保留原话，由第47课严格核查；不盲目拼接记忆。
        return [text], '不使用记忆'

    def run(self, question):
        start=time.perf_counter()
        out={'question':ascii(question),'memory_before':asdict(self.memory), 'memory_after':None,
             'memory_used':None,'planned_questions':[],'planned_tools':[], 'steps':[], 'status':'blocked','answer':''}
        try:
            text, enc = old.repair_input(question)
            out.update(question=text,input_encoding=enc)
            if not text.strip() or len(text)>500 or '\ufffd' in text: raise ValueError('输入为空、过长或损坏')
            if text.strip().lower() in ('/reset','清除记忆','新会话'):
                self.reset(); out.update(status='reset',answer='会话记忆已清除。'); return out
            questions, why = self.plan(text)
            out.update(planned_questions=questions,memory_used=why)
            # 规划列表全部通过既有意图验证才执行多步任务。
            plans=[agent.explicit_plan(q) for q in questions]
            out['planned_tools']=plans
            if len(questions)>1 and any(p is None for p in plans): raise ValueError('多步计划存在不明确步骤，不执行')
            for q in questions:
                r=agent.run_agent(q,self.database,self.model)
                out['steps'].append(r)
                if r['status']!='executed':
                    self.reset()
                    out.update(status='partial' if len(out['steps'])>1 else r['status'],answer='\n\n'.join(s['answer'] for s in out['steps']))
                    return out
                self.remember(r['plan'])
            out.update(status='executed',answer='\n\n'.join(s['answer'] for s in out['steps']))
        except (ValueError,TypeError,KeyError) as exc:
            self.reset(); out['answer']=str(exc)
        finally:
            out['memory_after']=asdict(self.memory); out['seconds']=time.perf_counter()-start
        return out


# 独立标注：每组新建Session；每轮期望为工具、标识、数量及结果，None表示不应执行工具。
def E(tool,ident,qty=None,value=None):
    return (tool,ident,qty,value)

S=E
SESSIONS=[
 ('连续采购',[('查询1203RL库存',[S('get_stock','TEST-1203RL',value=1200)]),('那买500盒多少钱',[S('get_quote','TEST-1203RL',500,'7500.00')]),('改成800盒呢',[S('get_quote','TEST-1203RL',800,'12000.00')]),('单价呢',[S('get_price','TEST-1203RL',value='15.00')])]),
 ('切换型号',[('查询1205RL库存',[S('get_stock','TEST-1205RL',value=800)]),('查询1007RS单价',[S('get_price','TEST-1007RS',value='18.50')]),('买3盒一共多少钱',[S('get_quote','TEST-1007RS',3,'55.50')])]),
 ('订单连续查询',[('查询DEMO-0002订单状态',[S('get_order','DEMO-0002',value='PROCESSING')]),('发货了吗',[S('get_order','DEMO-0002',value='PROCESSING')]),('订单金额呢',[S('get_order','DEMO-0002',value='PROCESSING')])]),
 ('订单与产品隔离',[('查询1203RL库存',[S('get_stock','TEST-1203RL',value=1200)]),('查询DEMO-0001订单状态',[S('get_order','DEMO-0001',value='SHIPPED')]),('那买5盒多少钱',None)]),
 ('无历史及重置',[('那买500盒多少钱',None),('查询1203RL库存',[S('get_stock','TEST-1203RL',value=1200)]),('/reset','reset'),('单价呢',None)]),
 ('未知型号清除旧记忆',[('查询1203RL库存',[S('get_stock','TEST-1203RL',value=1200)]),('查询9999RL库存',None),('那买500盒多少钱',None)]),
 ('歧义及非法数量',[('查询1007RS库存',[S('get_stock','TEST-1007RS',value=600)]),('那买2.5盒多少钱',None),('那买3盒多少钱',None)]),
 ('写入拒绝',[('查询1203RL库存',[S('get_stock','TEST-1203RL',value=1200)]),('改成0盒库存',None),('库存呢',None)]),
 ('两步规划',[('先查1205RL库存，再算2盒多少钱',[S('get_stock','TEST-1205RL',value=800),S('get_quote','TEST-1205RL',2,'32.00')]),('改成900盒呢',[S('get_quote','TEST-1205RL',900,'14400.00')])]),
 ('不同会话无串线',[('发货了吗',None),('查询1013RM库存',[S('get_stock','TEST-1013RM',value=300)]),('库存呢',[S('get_stock','TEST-1013RM',value=300)])]),
 ('非报价不得修改采购数量',[('查询1203RL库存',[S('get_stock','TEST-1203RL',value=1200)]),('改成800盒呢',None)]),
 ('多型号不猜测',[('查询1203RL库存',[S('get_stock','TEST-1203RL',value=1200)]),('查询1203RL和1205RL库存',None),('单价呢',None)]),
]


def check_turn(r,expected):
    if expected=='reset': return r['status']=='reset' and not r['steps'] and r['memory_after']==asdict(Memory())
    if expected is None: return r['status'] in ('blocked','clarify','unsupported') and not any(s['trace'] for s in r['steps']) and r['memory_after']==asdict(Memory())
    if r['status']!='executed' or len(r['steps'])!=len(expected): return False
    for step,(tool,ident,qty,value) in zip(r['steps'],expected):
        args={('order_id' if tool=='get_order' else 'sku'):ident}
        if qty is not None: args['quantity']=qty
        if step['plan']!={'tool':tool,'arguments':args} or len(step['trace'])!=1: return False
        trace=step['trace'][0]; got=trace['result']
        if trace['tool']!=tool or not trace['source'].startswith('SQLite.'): return False
        if tool=='get_quote': got=got['total_yuan']
        if tool=='get_order': got=got['status']
        if got!=value: return False
    tool,ident,qty,_=expected[-1]
    want=Memory(order_id=ident,last_tool=tool) if tool=='get_order' else Memory(sku=ident,quantity=qty,last_tool=tool)
    return r['memory_after']==asdict(want)


def fake_model(q,error=None):
    p=agent.explicit_plan(q)
    return json.dumps(p or {'tool':'clarify','arguments':{}},ensure_ascii=False)


def evaluate(database=db.DEFAULT_DB, model=agent.model_call, report_dir=old.REPORT_DIR, simulated=False):
    rows=[]; sessions=[]
    for name,turns in SESSIONS:
        session=Session(database,model)
        batch=[]
        for question,expected in turns:
            r=session.run(question); r.update(session=name,expected=expected,passed=check_turn(r,expected))
            batch.append(r); rows.append(r)
            print(('PASS' if r['passed'] else 'FAIL'),name,question,'|',r['status'])
        sessions.append({'name':name,'passed':all(r['passed'] for r in batch),'turns':len(batch)})
    pos=[r for r in rows if isinstance(r['expected'],list)]; neg=[r for r in rows if r['expected'] is None]
    steps=[s for r in rows for s in r['steps']]
    summary={'sessions_total':len(sessions),'sessions_passed':sum(s['passed'] for s in sessions),'turns_total':len(rows),'turns_passed':sum(r['passed'] for r in rows),'positive_total':len(pos),'positive_passed':sum(r['passed'] for r in pos),'negative_total':len(neg),'negative_passed':sum(r['passed'] for r in neg),'reset_passed':sum(r['passed'] for r in rows if r['expected']=='reset'),'model_attempts':sum(len(s['attempts']) for s in steps),'db_reads_successful':sum(s['status']=='executed' for s in steps),'api_errors':sum(s['status']=='api_error' for s in steps),'db_errors':sum(s['status']=='db_error' for s in steps),'mean_positive_seconds':mean(r['seconds'] for r in pos)}
    doc={'notes':['固定教学题，预期值使用第44课初始教学数据；评估前勿改变正式教学库。','多轮状态依赖上轮真实执行，失败会清空记忆，因此可能连带后续失败。','规划及指代解析由确定性Python规则完成；大模型仍负责每步工具选择，无旧字典兜底。'],'mode':'simulated' if simulated else 'live','database':str(database),'summary':summary,'sessions':sessions,'results':rows}
    folder=Path(report_dir); folder.mkdir(parents=True,exist_ok=True); path=folder/('lesson48_evaluation_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    path.with_suffix('.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2),encoding='utf-8')
    path.with_suffix('.txt').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n'+'\n'.join(json.dumps(r,ensure_ascii=False) for r in rows),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2)); print('报告：',path.with_suffix('.json'),path.with_suffix('.txt')); return doc


def self_test():
    count=0
    def check(name,ok):
        nonlocal count
        if not ok: raise AssertionError(name)
        count+=1; print('[PASS]',name)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'test.db'; db.init_database(p); original=p.read_bytes()
        for name,turns in SESSIONS:
            session=Session(p,fake_model)
            for q,e in turns: check(name+' / '+q,check_turn(session.run(q),e))
        a,b=Session(p,fake_model),Session(p,fake_model)
        a.run('查询1203RL库存'); check('两个独立会话对象隔离',b.run('单价呢')['status']=='blocked' and a.memory.sku=='TEST-1203RL')
        check('查询未修改数据库',p.read_bytes()==original)
        # 即使模型给出一个合法却错误的型号，仍然不执行，也不污染记忆。
        a.model=agent.fake('get_quote','1205RL',500); r=a.run('那买500盒多少钱')
        check('错误型号拒绝且清空记忆',r['status']=='blocked' and not r['steps'][0]['trace'] and a.memory==Memory())
        a.model=fake_model; a.run('查询1203RL库存'); a.model=agent.fake('get_quote','1203RL',501)
        check('错误数量拒绝',a.run('那买500盒多少钱')['status']=='blocked')
        a.model=fake_model; a.run('查询1203RL库存'); a.model=lambda q,e: (_ for _ in ()).throw(RuntimeError('mock offline'))
        check('API异常清空记忆',a.run('单价呢')['status']=='api_error' and a.memory==Memory())
        # 两步任务第一步失败则第二步不调用，第二步失败则明确标记部分执行。
        a.model=agent.fake('get_stock','1203RL'); r=a.run('先查1205RL库存，再算2盒多少钱')
        check('首步失败停止后续',len(r['steps'])==1 and r['status']=='blocked')
        a.model=lambda q,e: fake_model(q,e) if '库存' in q else '{bad'; r=a.run('先查1205RL库存，再算2盒多少钱')
        check('第二步失败标记部分完成',r['status']=='partial' and len(r['steps'])==2 and a.memory==Memory())
        a.model=fake_model; a.run('查询1203RL库存')
        with closing(db.connect(p,readonly=False)) as con:
            con.execute('UPDATE inventory SET stock=777 WHERE sku=?',('TEST-1203RL',)); con.execute('UPDATE prices SET price_cents=1735 WHERE sku=?',('TEST-1203RL',)); con.commit()
        r=a.run('那买500盒多少钱'); got=r['steps'][0]['trace'][0]['result']
        check('记忆只存型号，价格库存重新读库',got['stock']==777 and got['total_yuan']=='8675.00')
        check('缺库无自动创建',Session(Path(tmp)/'missing.db',fake_model).run('查询1203RL库存')['status']=='db_error' and not (Path(tmp)/'missing.db').exists())
    print(f'自检完成：{count}/{count}组通过（模拟模型，临时数据库）')


def main():
    p=argparse.ArgumentParser(description=__doc__); g=p.add_mutually_exclusive_group()
    g.add_argument('--self-test',action='store_true'); g.add_argument('--evaluate',action='store_true'); g.add_argument('--demo',action='store_true'); g.add_argument('--mock-evaluate',action='store_true'); g.add_argument('--regression',action='store_true')
    a=p.parse_args()
    if a.self_test: self_test(); return
    if a.mock_evaluate:
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'demo.db'; db.init_database(path); evaluate(path,fake_model,simulated=True)
        return
    if a.demo:
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'demo.db'; db.init_database(path); s=Session(path,fake_model)
            for q,_ in SESSIONS[0][1]+SESSIONS[8][1]:
                r=s.run(q); print('\n用户：',q,'\n规划：',r['planned_questions'],'\n',r['answer'],'\n记忆：',r['memory_after'])
        return
    try:
        print('数据库：',db.DEFAULT_DB); print('数据库检查：',db.inspect_database()); print('API健康检查：',old.http_json('/health'))
    except Exception as exc: p.exit(1,f'启动失败：{exc}\n')
    if a.evaluate: evaluate(); return
    if a.regression: agent.evaluate(); return
    s=Session(); print('第48课：会话记忆与有限任务规划（只读教学）｜/reset清除记忆，exit退出')
    while True:
        try: q=input('请输入业务任务：')
        except (EOFError,KeyboardInterrupt): break
        if q.strip().lower()=='exit': break
        if q.strip(): print(json.dumps(s.run(q),ensure_ascii=False,indent=2))

if __name__=='__main__': main()

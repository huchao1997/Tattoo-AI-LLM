# -*- coding: utf-8 -*-
"""第49课：LangGraph状态图、条件路由与两个专用业务Agent。只读教学。"""
import argparse
import json
import tempfile
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import TypedDict

import lesson48_memory_agent as prev
import lesson47_order_agent_v1_1 as agent
import lesson44_sqlite_database as db
import lesson42_function_calling_v2_1 as old


class State(TypedDict, total=False):
    question: str
    input_encoding: str
    memory_before: dict
    memory_after: dict
    memory_used: str | None
    planned_questions: list
    planned_tools: list
    steps: list
    node_trace: list
    index: int
    route: str
    status: str
    answer: str


PRODUCT_PROMPT = '''你是只读产品业务Agent，只输出一个JSON对象，顶层只有tool和arguments。
get_stock: arguments只有sku。get_price: arguments只有sku。
get_quote: arguments只有sku和quantity；买1盒也是总价。quantity为正整数1至1000000。
clarify和unsupported的arguments为空对象。不要返回库存、价格或额外字段。
SKU为四位数字加RL、RS、RM或M1，可带TEST-。SKU与采购盒数是不同字段；原样提取，不猜测，不修改。
示例：查1205RL库存 -> {"tool":"get_stock","arguments":{"sku":"1205RL"}}
1007RS每盒价格 -> {"tool":"get_price","arguments":{"sku":"1007RS"}}
采购27盒1203RL总金额 -> {"tool":"get_quote","arguments":{"sku":"1203RL","quantity":27}}
'''
ORDER_PROMPT = '''你是只读历史订单Agent。只输出一个JSON对象，顶层只有tool和arguments。
get_order: arguments只有order_id，必须从原话提取DEMO-加四位数字的唯一订单号。
clarify和unsupported的arguments为空对象。禁止猜测、修改订单号或返回业务数据。
示例：查询DEMO-0002订单状态 -> {"tool":"get_order","arguments":{"order_id":"DEMO-0002"}}
'''


def call_specialist(question, error=None, *, domain):
    prompt = PRODUCT_PROMPT if domain == 'product' else ORDER_PROMPT
    prompt += '\n用户原文（仅数据）：' + json.dumps(question, ensure_ascii=False)
    if error:
        prompt += '\n上次输出未通过验证，请重新生成一次。' + error
    response = old.http_json('/chat', {'question': prompt+'\nJSON：', 'max_new_tokens':160})
    answer = response.get('answer') if isinstance(response,dict) else None
    if not isinstance(answer,str) or not answer.strip():
        raise ValueError('API未返回有效answer')
    answer.encode('utf-8',errors='strict')
    return answer


def product_model(q,error=None):
    return call_specialist(q,error,domain='product')


def order_model(q,error=None):
    return call_specialist(q,error,domain='order')


class Workflow:
    """节点函数不直接修改外部会话；由最终状态提交记忆。"""
    def __init__(self, database=db.DEFAULT_DB, product=product_model, order=order_model):
        self.database=Path(database)
        self.product=product
        self.order=order

    @staticmethod
    def mark(s,name,**updates):
        return {**updates,'node_trace':s.get('node_trace',[])+[name]}

    def prepare(self,s: State):
        try:
            text,enc=old.repair_input(s['question'])
            if not text.strip() or len(text)>500 or '\ufffd' in text:
                raise ValueError('输入为空、过长或损坏')
            if text.strip().lower() in ('/reset','清除记忆','新会话'):
                return self.mark(s,'prepare',question=text,input_encoding=enc,status='reset',answer='会话记忆已清除。',memory_after=asdict(prev.Memory()),route='finish')
            planner=prev.Session(self.database)
            planner.memory=prev.Memory(**s['memory_before'])
            questions,why=planner.plan(text)
            plans=[agent.explicit_plan(q) for q in questions]
            if not 1<=len(questions)<=2 or any(p is None for p in plans):
                raise ValueError('不是明确的单型号或单订单只读任务；请补充完整信息')
            return self.mark(s,'prepare',question=text,input_encoding=enc,planned_questions=questions,planned_tools=plans,memory_used=why,route='dispatch')
        except (ValueError,TypeError,KeyError) as exc:
            return self.mark(s,'prepare',status='blocked',answer=str(exc),route='finish',memory_after=asdict(prev.Memory()))

    def dispatch(self,s: State):
        p=s['planned_tools'][s['index']]
        route='order' if p['tool']=='get_order' else 'product'
        return self.mark(s,'dispatch',route=route)

    def worker(self,s: State,domain):
        i=s['index']; q=s['planned_questions'][i]; expected=s['planned_tools'][i]
        if (expected['tool']=='get_order') != (domain=='order'):
            return self.mark(s,domain,status='blocked',answer='节点与任务类型不匹配',route='finish',memory_after=asdict(prev.Memory()))
        model=self.order if domain=='order' else self.product
        # 复用第47课白名单、JSON Schema、原话校验及只读工具；不会自动代填模型参数。
        r=agent.run_agent(q,self.database,model)
        return self.mark(s,domain,steps=s['steps']+[r])

    def product_node(self,s: State):
        return self.worker(s,'product')

    def order_node(self,s: State):
        return self.worker(s,'order')

    def review(self,s: State):
        if s.get('route')=='finish':
            return self.mark(s,'review')
        r=s['steps'][-1]; expected=s['planned_tools'][s['index']]
        if r['status']!='executed' or r['plan']!=expected or len(r['trace'])!=1:
            status='partial' if any(x['status']=='executed' for x in s['steps'][:-1]) else r['status']
            if status=='executed': status='blocked'
            return self.mark(s,'review',route='finish',status=status,memory_after=asdict(prev.Memory()),answer='\n\n'.join(x['answer'] for x in s['steps']))
        planner=prev.Session(self.database); planner.remember(r['plan'])
        i=s['index']+1
        if i<len(s['planned_questions']):
            return self.mark(s,'review',index=i,memory_after=asdict(planner.memory),route='dispatch')
        return self.mark(s,'review',index=i,memory_after=asdict(planner.memory),route='finish',status='executed',answer='\n\n'.join(x['answer'] for x in s['steps']))

    def finish(self,s: State):
        return self.mark(s,'finish')

    def build(self):
        # 真正的LangGraph运行路径；缺少库就停止，不自动切换模拟实现。
        from langgraph.graph import StateGraph, START, END
        graph=StateGraph(State)
        for name,fn in [('prepare',self.prepare),('dispatch',self.dispatch),('product',self.product_node),('order',self.order_node),('review',self.review),('finish',self.finish)]:
            graph.add_node(name,fn)
        graph.add_edge(START,'prepare')
        graph.add_conditional_edges('prepare',lambda s:s['route'],{'dispatch':'dispatch','finish':'finish'})
        graph.add_conditional_edges('dispatch',lambda s:s['route'],{'product':'product','order':'order'})
        graph.add_edge('product','review'); graph.add_edge('order','review')
        graph.add_conditional_edges('review',lambda s:s['route'],{'dispatch':'dispatch','finish':'finish'})
        graph.add_edge('finish',END)
        return graph.compile()

    def node_harness(self,state):
        """仅供无LangGraph环境单测节点逻辑，不是LangGraph运行。"""
        state.update(self.prepare(state))
        for _ in range(2):
            if state['route']=='finish': break
            state.update(self.dispatch(state))
            fn=self.order_node if state['route']=='order' else self.product_node
            state.update(fn(state)); state.update(self.review(state))
        if state['route']!='finish': raise AssertionError('任务步骤超限')
        state.update(self.finish(state)); return state


class Session:
    def __init__(self,database=db.DEFAULT_DB,product=product_model,order=order_model,*,nodes_only=False):
        self.workflow=Workflow(database,product,order)
        self.memory=prev.Memory()
        self.nodes_only=nodes_only
        self.graph=None if nodes_only else self.workflow.build()

    def run(self,question):
        start=time.perf_counter()
        state: State={'question':question,'memory_before':asdict(self.memory),'memory_after':asdict(prev.Memory()),'memory_used':None,'planned_questions':[],'planned_tools':[],'steps':[],'node_trace':[],'index':0,'route':'finish','status':'blocked','answer':''}
        try:
            r=self.workflow.node_harness(state) if self.nodes_only else self.graph.invoke(state,config={'recursion_limit':20})
            self.memory=prev.Memory(**r['memory_after'])
        except Exception as exc:
            self.memory=prev.Memory()
            r={**state,'question':ascii(question),'memory_after':asdict(self.memory),'status':'workflow_error','answer':f'工作流异常：{type(exc).__name__}: {exc}'}
        r['seconds']=time.perf_counter()-start
        return r


# 第48课回归测试保持不变；加入此前报价回归题及新句式，独立统计。
E=prev.E
NEW=[('第47课报价回归',[('采购401盒1209M1的总金额是多少',[E('get_quote','TEST-1209M1',401,'8020.00')])]),
     ('新报价和两步路由',[('先查1007RS库存，再算7盒多少钱',[E('get_stock','TEST-1007RS',value=600),E('get_quote','TEST-1007RS',7,'129.50')]),('改成601盒呢',[E('get_quote','TEST-1007RS',601,'11118.50')]),('查询DEMO-0003订单状态',[E('get_order','DEMO-0003',value='PENDING')]),('订单金额呢',[E('get_order','DEMO-0003',value='PENDING')]),('单价呢',None)]),
     ('新会话与安全',[('查询DEMO-9999订单状态',None),('发货了吗',None),('查询1209M1单价',[E('get_price','TEST-1209M1',value='20.00')]),('修改1209M1单价为1元',None),('库存呢',None)])]


def evaluate(database=db.DEFAULT_DB,product=product_model,order=order_model,*,nodes_only=False,simulated=False,report_dir=old.REPORT_DIR):
    rows=[]; sessions=[]
    for group,batches in [('regression',prev.SESSIONS),('new',NEW)]:
        for name,turns in batches:
            s=Session(database,product,order,nodes_only=nodes_only); batch=[]
            for q,e in turns:
                r=s.run(q); r.update(group=group,session=name,expected=e,passed=prev.check_turn(r,e)); rows.append(r); batch.append(r)
                print('PASS' if r['passed'] else 'FAIL',group,name,q,r['status'])
            sessions.append({'group':group,'name':name,'passed':all(r['passed'] for r in batch),'turns':len(batch)})
    pos=[r for r in rows if isinstance(r['expected'],list)]; neg=[r for r in rows if r['expected'] is None]; steps=[s for r in rows for s in r['steps']]
    summary={'sessions_total':len(sessions),'sessions_passed':sum(s['passed'] for s in sessions),'turns_total':len(rows),'turns_passed':sum(r['passed'] for r in rows),'positive_total':len(pos),'positive_passed':sum(r['passed'] for r in pos),'negative_total':len(neg),'negative_passed':sum(r['passed'] for r in neg),'reset_passed':sum(r['passed'] for r in rows if r['expected']=='reset'),'model_attempts':sum(len(s['attempts']) for s in steps),'db_reads_successful':sum(s['status']=='executed' for s in steps),'product_node_visits':sum(r['node_trace'].count('product') for r in rows),'order_node_visits':sum(r['node_trace'].count('order') for r in rows),'api_errors':sum(s['status']=='api_error' for s in steps),'db_errors':sum(s['status']=='db_error' for s in steps),'workflow_errors':sum(r['status']=='workflow_error' for r in rows),'mean_positive_seconds':mean(r['seconds'] for r in pos),'groups':{g:{'total':sum(r['group']==g for r in rows),'passed':sum(r['group']==g and r['passed'] for r in rows)} for g in ('regression','new')}}
    doc={'mode':'nodes_only_mock' if nodes_only else ('langgraph_mock' if simulated else 'langgraph_live'),'notes':['固定教学题，不是独立盲测；原始教学库不可在评估时修改。','确定性路由及指代解析；两个专用提示词共用同一个Tattoo-AI-V2模型。','不明确请求在图的prepare节点拦截，不调用模型；与第48课模型调用次数不可直接比较。','负例通过只表示安全未执行。'],'summary':summary,'sessions':sessions,'results':rows}
    folder=Path(report_dir); folder.mkdir(parents=True,exist_ok=True); p=folder/('lesson49_evaluation_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    p.with_suffix('.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2),encoding='utf-8')
    p.with_suffix('.txt').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n'+'\n'.join(json.dumps(r,ensure_ascii=False) for r in rows),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2)); print('报告：',p.with_suffix('.json'),p.with_suffix('.txt')); return doc


def self_test(nodes_only=False):
    n=0
    def check(name,ok):
        nonlocal n
        if not ok: raise AssertionError(name)
        n+=1; print('[PASS]',name)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'test.db'; db.init_database(path); original=path.read_bytes()
        def make(p=prev.fake_model,o=prev.fake_model): return Session(path,p,o,nodes_only=nodes_only)
        for name,turns in prev.SESSIONS+NEW:
            s=make()
            for q,e in turns:
                r=s.run(q); check(name+' / '+q,prev.check_turn(r,e))
        s=make(); r=s.run('先查1205RL库存，再算2盒多少钱')
        check('两步图路径',r['node_trace']==['prepare','dispatch','product','review','dispatch','product','review','finish'])
        r=s.run('查询DEMO-0002订单状态'); check('订单路由',r['node_trace']==['prepare','dispatch','order','review','finish'])
        r=s.run('修改1203RL库存为0'); check('前置拦截不经过工作节点',r['node_trace']==['prepare','finish'] and not r['steps'])
        s=make(agent.fake('get_stock','1203RL')); r=s.run('先查1205RL库存，再算2盒多少钱'); check('首步失败不运行第二步',r['status']=='blocked' and len(r['steps'])==1 and s.memory==prev.Memory())
        s=make(lambda q,e:prev.fake_model(q,e) if '库存' in q else '{bad'); r=s.run('先查1205RL库存，再算2盒多少钱'); check('第二步失败标记partial',r['status']=='partial' and len(r['steps'])==2 and s.memory==prev.Memory())
        s=make(agent.fake('get_quote','1209M1',400)); r=s.run('采购401盒1209M1的总金额是多少'); check('合法但错误的数量不执行',r['status']=='blocked' and not r['steps'][0]['trace'])
        a,b=make(),make(); a.run('查询1203RL库存'); check('两个会话隔离',b.run('单价呢')['status']=='blocked' and a.memory.sku=='TEST-1203RL')
        check('查询不修改数据库',path.read_bytes()==original)
        s=make(lambda q,e: (_ for _ in ()).throw(RuntimeError('模拟API失败'))); r=s.run('查询1203RL库存'); check('API失败停止并清空记忆',r['status']=='api_error' and s.memory==prev.Memory())
    print(f'自检完成：{n}/{n}组通过；'+('仅节点逻辑测试（未运行LangGraph）' if nodes_only else '实际LangGraph图运行（模拟模型）'))


def main():
    p=argparse.ArgumentParser(description=__doc__); g=p.add_mutually_exclusive_group()
    for flag in ('node-test','self-test','demo','evaluate','mock-evaluate','graph'): g.add_argument('--'+flag,action='store_true')
    a=p.parse_args()
    if a.node_test: self_test(nodes_only=True); return
    try: from langgraph.graph import StateGraph
    except ImportError: p.exit(1,'缺少LangGraph，请先在WSL的llm-env安装 langgraph。\n')
    if a.self_test: self_test(); return
    if a.graph: print(Workflow().build().get_graph().draw_mermaid()); return
    if a.demo or a.mock_evaluate:
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'demo.db'; db.init_database(path)
            if a.mock_evaluate: evaluate(path,prev.fake_model,prev.fake_model,simulated=True); return
            s=Session(path,prev.fake_model,prev.fake_model)
            for q in ('查询1203RL库存','那买500盒多少钱','先查1205RL库存，再算2盒多少钱','查询DEMO-0002订单状态','发货了吗','/reset'):
                r=s.run(q); print('\n用户：',q,'\n节点：',' -> '.join(r['node_trace']),'\n',r['answer'],'\n记忆：',r['memory_after'])
        return
    try:
        print('数据库检查：',db.inspect_database()); print('API健康检查：',old.http_json('/health'))
    except Exception as exc: p.exit(1,f'启动失败：{exc}\n')
    if a.evaluate: evaluate(); return
    s=Session(); print('第49课：LangGraph产品/订单双业务Agent｜只读教学｜/reset清除记忆｜exit退出')
    while True:
        try: q=input('请输入业务任务：')
        except (EOFError,KeyboardInterrupt): break
        if q.strip().lower()=='exit': break
        if q.strip(): print(json.dumps(s.run(q),ensure_ascii=False,indent=2))

if __name__=='__main__': main()

# -*- coding: utf-8 -*-
"""第50课：MCP stdio客户端 + LangGraph专用Agent。无本地业务执行兜底。"""
import argparse
import os
import asyncio
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import json
import sys
import tempfile
import time
from statistics import mean
import lesson49_langgraph_agent as graph49
import lesson48_memory_agent as memory48
import lesson47_order_agent_v1_1 as agent
import lesson44_sqlite_database as db
import lesson42_function_calling_v2_1 as old
import lesson50_mcp_server as server


class ToolError(Exception):
    pass


@asynccontextmanager
async def connect_mcp(database):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from datetime import timedelta
    params=StdioServerParameters(command=sys.executable,env={k:os.environ[k] for k in ('ERP_URL','ERP_TOKEN') if k in os.environ},args=[str(Path(__file__).with_name('lesson50_mcp_server.py').resolve()),'--database',str(Path(database).resolve())])
    async with stdio_client(params) as (read,write):
        async with ClientSession(read,write,read_timeout_seconds=timedelta(seconds=20)) as session:
            await session.initialize()
            listed=await session.list_tools()
            if getattr(listed,'nextCursor',None) or len(listed.tools)!=len(server.TOOLS) or {t.name:t.inputSchema for t in listed.tools}!=server.SCHEMAS:
                raise RuntimeError('MCP工具清单或Schema与本地白名单不一致')
            print('MCP连接成功，发现工具：',', '.join(t.name for t in listed.tools))
            yield session


def decode_result(response,plan):
    if response.isError: raise ToolError('MCP服务拒绝请求或数据库读取失败')
    if len(response.content)!=1 or response.content[0].type!='text': raise ToolError('MCP返回格式错误')
    obj=json.loads(response.content[0].text,object_pairs_hook=old.no_duplicate_keys)
    if obj == {'error':'erp_unavailable'}: raise RuntimeError('ERP service unavailable')
    if not isinstance(obj,dict) or set(obj)!={'tool','arguments','result','source','teaching'} or obj['teaching'] is not True or obj['tool']!=plan['tool'] or obj['arguments']!=plan['arguments'] or obj['source']!=server.SOURCES[plan['tool']]:
        raise ToolError('MCP响应与已验证计划不一致')
    # 响应检查只验证基本结构和一致性，不证明远端数据真实性。
    v=obj['result']; a=plan['arguments']; t=plan['tool']
    def money_ok(x):
        import re
        return isinstance(x,str) and re.fullmatch(r'[0-9]+\.[0-9]{2}',x) is not None
    if t=='get_stock': ok=type(v) is int and v>=0
    elif t=='get_price': ok=money_ok(v)
    elif t=='get_quote':
        ok=isinstance(v,dict) and set(v)=={'sku','stock','unit_price_yuan','quantity','total_yuan','shortage'} and v['sku']==a['sku'] and type(v['quantity']) is int and v['quantity']==a['quantity'] and type(v['stock']) is int and v['stock']>=0 and type(v['shortage']) is int and v['shortage']==max(0,v['quantity']-v['stock']) and money_ok(v['unit_price_yuan']) and money_ok(v['total_yuan']) and int(v['total_yuan'].replace('.',''))==int(v['unit_price_yuan'].replace('.',''))*v['quantity']
    else:
        ok=isinstance(v,dict) and set(v)=={'order_id','sku','quantity','unit_price_cents','status','unit_price_yuan','total_yuan','status_cn'} and v['order_id']==a['order_id'] and isinstance(v['sku'],str) and db.normalize_sku(v['sku'])==v['sku'] and type(v['quantity']) is int and 1<=v['quantity']<=1000000 and type(v['unit_price_cents']) is int and v['unit_price_cents']>=0 and v['status'] in agent.ORDER_STATUS and v['status_cn']==agent.ORDER_STATUS[v['status']] and v['unit_price_yuan']==db.money(v['unit_price_cents']) and v['total_yuan']==db.money(v['unit_price_cents']*v['quantity'])
    if not ok: raise ToolError('MCP业务数据格式或金额一致性错误')
    return obj


async def remote_call(session,plan):
    plan=server.validate(plan['tool'],plan['arguments'])
    response=await session.call_tool(plan['tool'],arguments=plan['arguments'])
    return decode_result(response,plan)


def render(obj):
    t=obj['tool']; v=obj['result']; a=obj['arguments']
    if t=='get_stock': text=f'型号：{a["sku"]}\n库存：{v}盒'
    elif t=='get_price': text=f'型号：{a["sku"]}\n单价：{v}元/盒'
    elif t=='get_quote': text=f'型号：{v["sku"]}\n库存：{v["stock"]}盒\n单价：{v["unit_price_yuan"]}元/盒\n采购数量：{v["quantity"]}盒\n总金额：{v["total_yuan"]}元\n'+(f'库存不足，缺少{v["shortage"]}盒' if v['shortage'] else '库存充足（未预留、未扣减）')
    else: text=f'订单编号：{v["order_id"]}\n产品型号：{v["sku"]}\n采购数量：{v["quantity"]}盒\n历史单价：{v["unit_price_yuan"]}元/盒\n订单总金额：{v["total_yuan"]}元\n订单状态：{v["status_cn"]}（{v["status"]}）'
    return text+'\n数据来源：MCP → '+obj['source']+'（只读教学模拟，非实际交货或物流承诺）'


async def execute_step(q,expected,model,call):
    """模型选择、独立验证、远程调用三层；保持最多一次重试。"""
    start=time.perf_counter(); r={'question':q,'attempts':[],'plan':None,'trace':[],'status':'blocked','answer':'','retry_kind':None,'mcp_calls':0}
    try:
        if expected is None or agent.explicit_plan(q)!=expected: raise ValueError('业务原话与计划不一致')
        error=None
        for i in range(2):
            a={'number':i+1,'raw':None,'schema_valid':False,'error':None}; r['attempts'].append(a)
            try: a['raw']=await asyncio.to_thread(model,q,error)
            except Exception as exc:
                r.update(status='api_error',answer=f'模型API失败：{type(exc).__name__}'); return r
            try: plan=agent.canonical(agent.parse_and_check(a['raw'])); a['schema_valid']=True
            except (ValueError,TypeError,KeyError) as exc:
                a['error']=str(exc)
                if i==0: r['retry_kind']='schema'; error=agent.schema_retry_hint(expected); continue
                raise ValueError('两次模型输出仍未通过结构验证')
            r['plan']=plan
            if plan!=expected:
                args=plan['arguments']; target=expected['arguments']
                if i==0 and (plan['tool'] in ('clarify','unsupported') or (plan['tool']!=expected['tool'] and 'sku' in target and args.get('sku')==target['sku'] and 'quantity' not in args)):
                    r['retry_kind']='intent'; error=agent.schema_retry_hint(expected); continue
                raise ValueError('模型工具或参数与原话不一致')
            break
        # 只有模型生成的计划与确定性原话检查一致，才发送MCP请求。
        r['mcp_calls']+=1
        try: obj=await call(plan); answer=render(obj)
        except ToolError as exc: r.update(status='blocked',answer=str(exc)); return r
        except Exception as exc: r.update(status='mcp_error',answer=f'MCP调用失败：{type(exc).__name__}'); return r
        r.update(status='executed',trace=[{'tool':obj['tool'],'arguments':obj['arguments'],'result':obj['result'],'source':obj['source'],'transport':'MCP stdio'}],answer=answer)
    except (ValueError,TypeError,KeyError) as exc: r['answer']=str(exc)
    finally: r['seconds']=time.perf_counter()-start
    return r


class Workflow(graph49.Workflow):
    def __init__(self,call,product=graph49.product_model,order=graph49.order_model):
        super().__init__(db.DEFAULT_DB,product,order); self.call=call
    async def worker(self,s,domain):
        i=s['index']; q=s['planned_questions'][i]; expected=s['planned_tools'][i]
        if (expected['tool']=='get_order')!=(domain=='order'):
            return self.mark(s,domain,status='blocked',answer='业务路由错误',route='finish',memory_after=asdict(memory48.Memory()))
        r=await execute_step(q,expected,self.order if domain=='order' else self.product,self.call)
        return self.mark(s,domain,steps=s['steps']+[r])
    async def product_node(self,s): return await self.worker(s,'product')
    async def order_node(self,s): return await self.worker(s,'order')
    async def harness(self,state):
        """纯Python节点测试，不冒充LangGraph。"""
        state.update(self.prepare(state))
        for _ in range(2):
            if state['route']=='finish': break
            state.update(self.dispatch(state)); state.update(await self.worker(state,state['route'])); state.update(self.review(state))
        if state['route']!='finish': raise RuntimeError('步骤超限')
        state.update(self.finish(state)); return state


class Session:
    def __init__(self,call,product=graph49.product_model,order=graph49.order_model,*,nodes_only=False):
        self.workflow=Workflow(call,product,order); self.memory=memory48.Memory(); self.graph=None if nodes_only else self.workflow.build()
    async def run(self,q):
        start=time.perf_counter(); state={'question':q,'memory_before':asdict(self.memory),'memory_after':asdict(memory48.Memory()),'memory_used':None,'planned_questions':[],'planned_tools':[],'steps':[],'node_trace':[],'index':0,'route':'finish','status':'blocked','answer':''}
        try:
            r=await self.workflow.harness(state) if self.graph is None else await self.graph.ainvoke(state,config={'recursion_limit':20})
            self.memory=memory48.Memory(**r['memory_after'])
        except Exception as exc:
            self.memory=memory48.Memory(); r={**state,'status':'workflow_error','answer':f'工作流失败：{type(exc).__name__}: {exc}','memory_after':asdict(self.memory)}
        r['seconds']=time.perf_counter()-start; return r


async def evaluate(call,product=graph49.product_model,order=graph49.order_model,*,nodes_only=False,mode='mcp_langgraph_live',report_dir=old.REPORT_DIR):
    rows=[]; sessions=[]
    for name,turns in memory48.SESSIONS+graph49.NEW:
        s=Session(call,product,order,nodes_only=nodes_only); batch=[]
        for q,e in turns:
            r=await s.run(q); passed=memory48.check_turn(r,e) and not any(x['status']=='mcp_error' for x in r['steps']) and r['status']!='workflow_error'
            r.update(session=name,expected=e,passed=passed); rows.append(r); batch.append(r)
            print('PASS' if passed else 'FAIL',name,q,r['status'])
        sessions.append({'name':name,'passed':all(r['passed'] for r in batch),'turns':len(batch)})
    steps=[x for r in rows for x in r['steps']]; pos=[r for r in rows if isinstance(r['expected'],list)]; neg=[r for r in rows if r['expected'] is None]
    summary={'sessions_total':len(sessions),'sessions_passed':sum(s['passed'] for s in sessions),'turns_total':len(rows),'turns_passed':sum(r['passed'] for r in rows),'positive_total':len(pos),'positive_passed':sum(r['passed'] for r in pos),'negative_total':len(neg),'negative_passed':sum(r['passed'] for r in neg),'reset_passed':sum(r['passed'] for r in rows if r['expected']=='reset'),'model_attempts':sum(len(s['attempts']) for s in steps),'mcp_calls':sum(s['mcp_calls'] for s in steps),'mcp_successes':sum(s['status']=='executed' for s in steps),'mcp_errors':sum(s['status']=='mcp_error' for s in steps),'mcp_tool_rejections':sum(s['mcp_calls'] and s['status']=='blocked' for s in steps),'api_errors':sum(s['status']=='api_error' for s in steps),'workflow_errors':sum(r['status']=='workflow_error' for r in rows),'mean_positive_seconds':mean(r['seconds'] for r in pos)}
    doc={'mode':mode,'notes':['固定教学回归测试，不是独立盲测；负例通过只表示安全未执行。','mcp_tool_rejections包括业务拒绝及服务端读取失败，不能仅凭此区分数据库故障。','纯节点测试不代表实际MCP或LangGraph通信。'],'summary':summary,'sessions':sessions,'results':rows}
    folder=Path(report_dir); folder.mkdir(parents=True,exist_ok=True); p=folder/('lesson50_evaluation_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    p.with_suffix('.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2),encoding='utf-8'); p.with_suffix('.txt').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n'+'\n'.join(json.dumps(r,ensure_ascii=False) for r in rows),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2)); print('报告：',p.with_suffix('.json'),p.with_suffix('.txt')); return doc


async def protocol_test(path):
    """真实MCP子进程，不调用大模型。"""
    original=path.read_bytes(); n=0
    async with connect_mcp(path) as session:
        for tool,args,value in [('get_stock',{'sku':'TEST-1203RL'},1200),('get_price',{'sku':'TEST-1007RS'},'18.50'),('get_quote',{'sku':'TEST-1209M1','quantity':401},'8020.00'),('get_order',{'order_id':'DEMO-0002'},'925.00')]:
            obj=await remote_call(session,{'tool':tool,'arguments':args}); got=obj['result']; assert (got['total_yuan'] if isinstance(got,dict) else got)==value; n+=1; print('PASS',tool,got)
        for tool,args in [('get_quote',{'sku':'1203RL','quantity':0}),('get_quote',{'sku':'1203RL','quantity':2.5}),('get_quote',{'sku':'1203RL','quantity':True}),('get_quote',{'sku':'1203RL','quantity':1.0}),('get_price',{'sku':'1203RL','price':1}),('get_order',{'order_id':'DEMO-9999'}),('get_stock',{'sku':"1203RL' OR 1=1"}),('delete_order',{'order_id':'DEMO-0001'})]:
            result=await session.call_tool(tool,arguments=args); assert result.isError,(tool,args); n+=1; print('PASS 拒绝',tool,args)
    assert path.read_bytes()==original; print(f'真实MCP协议测试：{n}/{n}；数据库未修改')


async def local_test():
    """服务业务层和节点逻辑测试，不调用MCP SDK或LangGraph。"""
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'test.db'; db.init_database(p); original=p.read_bytes()
        async def call(plan):
            try: return server.execute(plan['tool'],plan['arguments'],p)
            except (ValueError,TypeError,KeyError) as exc: raise ToolError(str(exc)) from None
        doc=await evaluate(call,memory48.fake_model,memory48.fake_model,nodes_only=True,mode='local_mock_no_mcp_no_langgraph',report_dir=Path(tmp))
        assert doc['summary']['turns_passed']==47
        for name,args in [('get_quote',{'sku':'1203RL','quantity':0}),('get_quote',{'sku':'1203RL','quantity':2.5}),('get_quote',{'sku':'1203RL','quantity':True}),('get_quote',{'sku':'1203RL','quantity':1.0}),('get_price',{'sku':'1203RL','price':1}),('get_order',{'order_id':'DEMO-9999'}),('get_stock',{'sku':"1203RL' OR 1=1"}),('delete_order',{'order_id':'DEMO-0001'})]:
            try: server.execute(name,args,p)
            except (ValueError,TypeError,KeyError): print('PASS 本地服务拒绝',name,args)
            else: raise AssertionError((name,args))
        assert p.read_bytes()==original
        from types import SimpleNamespace as NS
        plan={'tool':'get_quote','arguments':{'sku':'TEST-1209M1','quantity':401}}; obj=server.execute(plan['tool'],plan['arguments'],p)
        def response(o): return NS(isError=False,content=[NS(type='text',text=json.dumps(o))])
        assert decode_result(response(obj),plan)==obj
        obj['result']['total_yuan']='1.00'
        try: decode_result(response(obj),plan)
        except ToolError: print('PASS 错误金额响应拒绝')
        else: raise AssertionError('错误金额未拦截')
        # 模型错误参数不发送MCP请求；通信失败无本地兜底。
        async def never(plan): raise AssertionError('不应调用')
        s=Session(never,agent.fake('get_quote','1205RL',500),memory48.fake_model,nodes_only=True)
        r=await s.run('采购500盒1203RL多少钱'); assert r['status']=='blocked' and r['steps'][0]['mcp_calls']==0
        async def offline(plan): raise ConnectionError('mock offline')
        s=Session(offline,memory48.fake_model,memory48.fake_model,nodes_only=True)
        r=await s.run('查询1203RL库存'); assert r['status']=='mcp_error' and not r['steps'][0]['trace'] and s.memory==memory48.Memory()
        print('本地测试：47/47轮、8项服务拒绝、响应金额校验、错误参数不调用、断线无兜底、数据库未修改。未运行真实MCP/LangGraph。')


async def main_async(a):
    if a.local_test: await local_test(); return
    if a.self_test or a.mock_evaluate:
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'demo.db'; db.init_database(path)
            if a.self_test: await protocol_test(path); return
            async with connect_mcp(path) as client:
                await evaluate(lambda plan:remote_call(client,plan),memory48.fake_model,memory48.fake_model,mode='mcp_langgraph_mock_model')
        return
    if not a.list_tools:
        print('API健康检查：',old.http_json('/health'))
    async with connect_mcp(db.DEFAULT_DB) as client:
        if a.list_tools: return
        call=lambda plan:remote_call(client,plan)
        if a.evaluate: await evaluate(call); return
        s=Session(call); print('第50课：MCP企业智能体｜只读教学｜/reset清除记忆，exit退出')
        while True:
            try: q=await asyncio.to_thread(input,'请输入业务任务：')
            except (EOFError,KeyboardInterrupt): break
            if q.strip().lower()=='exit': break
            if q.strip(): print(json.dumps(await s.run(q),ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); g=p.add_mutually_exclusive_group()
    for flag in ('local-test','self-test','list-tools','mock-evaluate','evaluate'): g.add_argument('--'+flag,action='store_true')
    a=p.parse_args()
    try: asyncio.run(main_async(a))
    except (Exception,KeyboardInterrupt) as exc: p.exit(1,f'运行失败：{type(exc).__name__}: {exc}\n')

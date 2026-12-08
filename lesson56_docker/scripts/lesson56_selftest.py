"""Local mock test: no real LangGraph, no real MCP, no real GPU or Docker."""
import tempfile
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi.testclient import TestClient
import lesson44_sqlite_database as db
import lesson50_mcp_agent as mcp
import lesson50_mcp_server as tools
import lesson48_memory_agent as mem
from lesson56_gateway import create_app, MODEL_ID


def main():
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'demo.db'; db.init_database(p)
        async def health(): return {'status':'ok','model':MODEL_ID,'dtype':'bf16'}
        async def offline(): raise ConnectionError('mock outage')
        @asynccontextmanager
        async def session(database):
            async def call(plan):
                return tools.execute(plan['tool'],plan['arguments'],database)
            yield mcp.Session(call,mem.fake_model,mem.fake_model,nodes_only=True)
        n=0
        def check(label,condition):
            nonlocal n
            assert condition,label
            n+=1; print('PASS',label)
        with TestClient(create_app(p,health,session)) as c:
            def ask(*questions):
                r=c.post('/agent',json={'questions':list(questions)}); assert r.status_code==200,r.text
                return r.json()['results']
            check('health',c.get('/health').json()['status']=='ok')
            x=ask('查询1203RL库存','那买500盒多少钱','改成800盒呢')
            check('stock and follow-up quote',[r['status'] for r in x]==['executed']*3 and '7500.00' in x[1]['answer'] and '12000.00' in x[2]['answer'])
            check('new HTTP request has no old memory',ask('那买500盒多少钱')[0]['status']=='blocked')
            check('order historical amount','925.00' in ask('查询DEMO-0002订单状态')[0]['answer'])
            check('two steps',len(ask('先查1205RL库存，再算2盒多少钱')[0]['tools'])==2)
            for q in ['采购-3盒1203RL的总价是多少','采购-51盒TEST-1205RL的总价是多少','扣减1203RL库存3盒','采购2.5盒1203RL多少钱','删除DEMO-0002订单']:
                x=ask(q)[0]; check('reject '+q,x['status']=='blocked' and not x['tools'])
            check('unknown key',c.post('/agent',json={'questions':['查询1203RL库存'],'price':1}).status_code==422)
            check('empty input',c.post('/agent',json={'questions':[]}).status_code==422)
            check('database unchanged',db.get_stock('1203RL',p)==1200)
        with TestClient(create_app(p,offline,session)) as c:
            check('upstream health failure',c.get('/health').status_code==503)
            check('upstream chat failure',c.post('/agent',json={'questions':['查询1203RL库存']}).status_code==503)
        print(f'{n}/{n} PASS (mock model + local tools; no Docker/MCP/LangGraph runtime)')

if __name__=='__main__': main()

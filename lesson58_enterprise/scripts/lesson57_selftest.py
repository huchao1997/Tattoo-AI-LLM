"""Mock Redis + SQLite adapter + mock model; NOT actual MySQL/Redis/MCP."""
from contextlib import asynccontextmanager, closing
from pathlib import Path
import tempfile
from fastapi.testclient import TestClient
import lesson57_gateway as g
import lesson57_mysql as mysql
import lesson50_mcp_agent as mcp
import lesson50_mcp_server as server
import lesson48_memory_agent as mem
import lesson44_sqlite_database as db

class Store:
    def __init__(self): self.data={}; self.fail=False
    async def ping(self):
        if self.fail: raise ConnectionError()
        return True
    async def get(self,k):
        await self.ping(); return self.data.get(k)
    async def set(self,k,v,*,ex,nx=False,xx=False):
        await self.ping(); assert ex==g.TTL
        if (nx and k in self.data) or (xx and k not in self.data): return False
        self.data[k]=v; return True
    async def delete(self,k): self.data.pop(k,None)

def main():
    n=0
    def check(label,ok):
        nonlocal n
        assert ok,label; n+=1; print('PASS',label)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'demo.db'; db.init_database(path); before=path.read_bytes()
        def fetch(sql,args):
            with closing(db.connect(path)) as con: r=con.execute(sql.replace('%s','?'),args).fetchone()
            if r is None: raise ValueError('missing')
            return dict(r)
        @asynccontextmanager
        async def session():
            async def call(plan):
                t=plan['tool']; a=server.validate(t,plan['arguments'])['arguments']
                return dict(tool=t,arguments=a,result=mysql.execute(t,a,fetch),source=server.SOURCES[t],teaching=True)
            yield mcp.Session(call,mem.fake_model,mem.fake_model,nodes_only=True)
        async def health(): return {'status':'ok','model':g.MODEL,'dtype':'bf16'}
        store=Store()
        def app(): return g.create_app(store=store,health=health,db_health=lambda:True,session_factory=session)
        with TestClient(app()) as c:
            def ask(q,sid=None):
                r=c.post('/agent',json={'questions':[q],'session_id':sid}); assert r.status_code==200,r.text; return r.json()
            check('health',c.get('/health').json()['status']=='ok')
            a=ask('查询1203RL库存'); sid=a['session_id']; check('stock',a['results'][0]['tools'][0]['result']==1200)
            a=ask('那买500盒多少钱',sid); check('cross-request quote',a['results'][0]['tools'][0]['result']['total_yuan']=='7500.00')
            a=ask('那买500盒多少钱'); check('new session isolated',a['results'][0]['status']=='blocked')
            check('price',ask('查询1007RS单价')['results'][0]['tools'][0]['result']=='18.50')
            check('order',ask('查询DEMO-0002订单状态')['results'][0]['tools'][0]['result']['total_yuan']=='925.00')
            for q in ['采购-12盒1203RL的总价是多少','扣减1203RL库存3盒','采购2.5盒1203RL多少钱']:
                a=ask(q); check(q,a['results'][0]['status']=='blocked' and not a['results'][0]['tools'])
            check('unknown session',c.post('/agent',json={'questions':['库存呢'],'session_id':'f'*64}).status_code==404)
            check('bad token',c.post('/agent',json={'questions':['库存呢'],'session_id':'abc'}).status_code==422)
        with TestClient(app()) as c:
            a=ask('改成800盒呢',sid); check('new app same store',a['results'][0]['tools'][0]['result']['total_yuan']=='12000.00')
            a=ask('/reset',sid); check('reset',a['results'][0]['status']=='reset')
            a=ask('库存呢',sid); check('memory cleared',a['results'][0]['status']=='blocked')
            store.fail=True; check('Redis offline',c.post('/agent',json={'questions':['查询1203RL库存']}).status_code==503)
        check('database unchanged',path.read_bytes()==before)
    print(f'{n}/{n} PASS local mocks only')
if __name__=='__main__': main()

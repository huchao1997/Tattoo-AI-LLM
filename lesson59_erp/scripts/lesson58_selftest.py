"""Mock DB/Redis/MCP; real FastAPI/JWT/password hashing. No live network services."""
import asyncio, tempfile, secrets, time
from pathlib import Path
from contextlib import asynccontextmanager,closing
from concurrent.futures import ThreadPoolExecutor
from fastapi.testclient import TestClient
import lesson58_gateway as g
import lesson58_auth as auth
import lesson57_selftest as prior
import lesson57_mysql as mysql
import lesson50_mcp_agent as mcp
import lesson50_mcp_server as server
import lesson48_memory_agent as mem
import lesson44_sqlite_database as db
class Store(prior.Store):
    def __init__(self): super().__init__(); self.count={}
    async def eval(self,script,n,key,ttl):
        await self.ping(); self.count[key]=self.count.get(key,0)+1; return self.count[key]
class Repo:
    def __init__(self): self.users={}; self.logs=[]; self.fail=False
    def create(self,name,pwd,role):
        if name in self.users: raise ValueError()
        u=dict(uid=secrets.token_hex(16),username=name,role=role,password_hash=auth.password_hash(pwd)); self.users[name]=u
        return {k:u[k] for k in ('uid','username','role')}
    def by_name(self,name): return self.users.get(name)
    def by_uid(self,uid): return next((x for x in self.users.values() if x['uid']==uid),None)
    def audit(self,rid,actor,event,status):
        if self.fail: raise ConnectionError()
        self.logs.append(dict(request_id=rid,actor=actor,event=event,status=status))
    def recent(self): return self.logs[-100:]
    def health(self): return True

def main():
    n=0
    def ck(name,v):
        nonlocal n
        assert v,name; n+=1; print('PASS',name,flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'demo.db'; db.init_database(path); before=path.read_bytes(); calls=[]
        def fetch(sql,args):
            with closing(db.connect(path)) as c: row=c.execute(sql.replace('%s','?'),args).fetchone()
            if row is None: raise ValueError('missing')
            return dict(row)
        @asynccontextmanager
        async def session():
            async def call(plan):
                calls.append(plan); await asyncio.sleep(.04); t=plan['tool']; a=server.validate(t,plan['arguments'])['arguments']
                return dict(tool=t,arguments=a,result=mysql.execute(t,a,fetch),source=server.SOURCES[t],teaching=True)
            yield mcp.Session(call,mem.fake_model,mem.fake_model,nodes_only=True)
        async def health(): return {'status':'ok','model':g.MODEL,'dtype':'bf16'}
        repo=Repo(); store=Store(); key=secrets.token_hex(32); pwd='test_password_1234'; repo.create('admin',pwd,'admin')
        def app(): return g.create_app(repo=repo,store=store,key=key,health=health,db_health=lambda:True,session_factory=session,rate_cap=12,queue_cap=2)
        with TestClient(app()) as c:
            def login(name,p=pwd): return c.post('/login',json={'username':name,'password':p})
            def headers(t): return {'Authorization':'Bearer '+t}
            def ask(t,q,sid=None): return c.post('/agent',headers=headers(t),json={'questions':[q],'session_id':sid})
            def make(name,role,t): return c.post('/users',headers=headers(t),json={'username':name,'password':pwd,'role':role})
            def row(r): assert r.status_code==200,r.text; return r.json()['results'][0]
            ck('health',c.get('/health').status_code==200)
            ck('no auth',c.post('/agent',json={'questions':['查询1203RL库存']}).status_code==401)
            ck('wrong password',login('admin','wrong').status_code==401)
            a=login('admin').json()['access_token']; ck('JWT login',c.get('/me',headers=headers(a)).json()['role']=='admin')
            ck('invalid JWT',c.get('/me',headers=headers(a+'x')).status_code==401)
            import jwt
            expired=jwt.encode({'sub':repo.by_name('admin')['uid'],'iat':int(time.time())-2000,'exp':int(time.time())-1,'iss':'tattoo59','aud':'tattoo59-gateway','jti':'test'},key,algorithm='HS256')
            ck('expired JWT',c.get('/me',headers=headers(expired)).status_code==401)
            ck('admin create sales',make('sales','sales',a).status_code==201)
            ck('admin create staff',make('staff','staff',a).status_code==201)
            ck('duplicate user',make('sales','sales',a).status_code==409)
            ck('cannot create admin',make('other','admin',a).status_code==422)
            s=login('sales').json()['access_token']; f=login('staff').json()['access_token']
            ck('staff cannot create',make('bad','sales',f).status_code==403)
            ck('staff cannot read audit',c.get('/audit',headers=headers(f)).status_code==403)
            q=ask(s,'查询1203RL库存'); sid=q.json()['session_id']; ck('sales stock',row(q)['tools'][0]['result']==1200)
            ck('sales follow-up',row(ask(s,'那买500盒多少钱',sid))['tools'][0]['result']['total_yuan']=='7500.00')
            ck('cross-user token rejected',ask(f,'库存呢',sid).status_code==404)
            ck('staff stock',row(ask(f,'查询1007RS库存'))['tools'][0]['result']==600)
            before_calls=len(calls); x=row(ask(f,'查询1007RS单价')); ck('staff price denied before tool',x['status']=='forbidden' and not x['tools'] and len(calls)==before_calls)
            x=row(ask(f,'查询DEMO-0002订单状态')); ck('staff order denied',x['status']=='forbidden' and not x['tools'])
            x=row(ask(s,'采购-12盒1203RL的总价是多少')); ck('invalid qty blocked',x['status']=='blocked' and not x['tools'])
            with ThreadPoolExecutor(2) as pool:
                f1=pool.submit(ask,s,'查询1203RL库存'); f2=pool.submit(ask,f,'查询1007RS库存')
                ck('parallel users isolated',row(f1.result())['tools'][0]['result']==1200 and row(f2.result())['tools'][0]['result']==600)
            ck('audit metadata',any(x['event']=='agent' and x['status']=='forbidden' for x in c.get('/audit',headers=headers(a)).json()['records']))
            ck('no secrets in logs',pwd not in str(repo.logs) and s not in str(repo.logs) and sid not in str(repo.logs))
            statuses=[ask(s,'库存呢','f'*64).status_code for _ in range(13)]; ck('rate limit',429 in statuses and all(x in (404,429) for x in statuses))
            store.fail=True; ck('Redis fail closed',ask(f,'查询1203RL库存').status_code==503); store.fail=False
            repo.fail=True; ck('audit fail closed',ask(f,'查询1203RL库存').status_code==503); repo.fail=False
            ck('business DB unchanged',path.read_bytes()==before)
        # New gateway, same store/key; tokens and memory survive recreation in mock.
        store.count.clear()
        with TestClient(app()) as c:
            ck('restart memory',row(ask(s,'改成800盒呢',sid))['tools'][0]['result']['total_yuan']=='12000.00')
    print(f'{n}/{n} PASS local mock service tests')
if __name__=='__main__':main()

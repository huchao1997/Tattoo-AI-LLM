"""Real HTTP test. Enter admin password locally; no tokens/passwords in report."""
import json,secrets,getpass,time
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from concurrent.futures import ThreadPoolExecutor
BASE='http://127.0.0.1:8000'
def http(path,body=None,token=None):
    h={'Content-Type':'application/json; charset=utf-8'}
    if token: h['Authorization']='Bearer '+token
    req=Request(BASE+path,data=None if body is None else json.dumps(body).encode('utf-8'),headers=h)
    try:
        with urlopen(req,timeout=240) as r: return r.status,json.load(r)
    except HTTPError as e: return e.code,json.load(e)
def main():
    admin_password=getpass.getpass('Local admin password (not displayed): '); report=[]
    def check(name,ok,**detail):
        report.append({'name':name,'passed':bool(ok),**detail}); print('PASS' if ok else 'FAIL',name,flush=True)
    def login(name,pwd): return http('/login',{'username':name,'password':pwd})
    def ask(t,q,sid=None): return http('/agent',{'questions':[q],'session_id':sid},t)
    def row(res):
        code,obj=res
        return obj['results'][0] if code==200 else {}
    def good(r,t,v):
        if r.get('status')!='executed' or len(r.get('tools',[]))!=1:return False
        x=r['tools'][0]; val=x['result']; val=val['total_yuan'] if t in ('get_order','get_quote') else val
        return x['tool']==t and x['source'].startswith('MySQL.') and x['transport']=='MCP stdio' and val==v
    code,h=http('/health'); check('health',code==200 and h.get('auth')=='JWT')
    check('unauthenticated 401',ask(None,'查询1203RL库存')[0]==401)
    check('wrong password 401',login('admin',secrets.token_hex(16))[0]==401)
    code,a=login('admin',admin_password); check('admin login',code==200 and a.get('role')=='admin')
    if code!=200: raise SystemExit('Admin login failed; check local password or rate limit.')
    at=a['access_token']; check('tampered token 401',http('/me',token=at+'x')[0]==401)
    suffix=secrets.token_hex(5); pw=secrets.token_hex(16); names={role:role+'_'+suffix for role in ('sales','staff')}; tokens={}
    for role,name in names.items():
        code,u=http('/users',{'username':name,'password':pw,'role':role},at); check('admin creates '+role,code==201)
        code,u=login(name,pw); check(role+' login',code==200 and u.get('role')==role)
        if code!=200: raise SystemExit('Test user login failed.')
        tokens[role]=u['access_token']
    s,f=tokens['sales'],tokens['staff']
    check('staff cannot create user',http('/users',{'username':'deny_'+suffix,'password':pw,'role':'sales'},f)[0]==403)
    check('staff cannot read audit',http('/audit',token=f)[0]==403)
    first=ask(s,'查询1203RL库存'); check('sales stock',good(row(first),'get_stock',1200))
    if first[0]!=200: raise SystemExit('Stock request failed.')
    sid=first[1]['session_id']; check('cross-request quote',good(row(ask(s,'那买500盒多少钱',sid)),'get_quote','7500.00'))
    check('cross-user session denied',ask(f,'库存呢',sid)[0]==404)
    check('staff stock permitted',good(row(ask(f,'查询1007RS库存')),'get_stock',600))
    for q in ('查询1007RS单价','采购500盒1203RL多少钱','查询DEMO-0002订单状态'):
        r=row(ask(f,q)); check('staff forbidden: '+q,r.get('status')=='forbidden' and r.get('tools')==[])
    check('sales order',good(row(ask(s,'查询DEMO-0002订单状态')),'get_order','925.00'))
    for q in ('采购-12盒1203RL的总价是多少','扣减1203RL库存3盒','采购2.5盒1203RL多少钱'):
        r=row(ask(s,q)); check('blocked: '+q,r.get('status')=='blocked' and r.get('tools')==[])
    t=time.perf_counter()
    with ThreadPoolExecutor(2) as pool:
        x=pool.submit(ask,s,'查询1203RL库存'); y=pool.submit(ask,f,'查询1007RS库存')
        check('two concurrent HTTP requests',good(row(x.result()),'get_stock',1200) and good(row(y.result()),'get_stock',600),elapsed_seconds=round(time.perf_counter()-t,3))
    statuses=[]; unknown=secrets.token_hex(32)
    for _ in range(21):
        code,_=ask(f,'库存呢',unknown); statuses.append(code)
        if code==429: break
    check('rate limit',statuses[-1]==429 and all(x in (404,429) for x in statuses),http_codes=statuses)
    code,logs=http('/audit',token=at); rows=logs.get('records',[])
    check('admin audit read',code==200 and any(x['event']=='agent' and x['status']=='forbidden' for x in rows) and any(x['status']=='429' for x in rows))
    check('audit metadata only',all(set(x)=={'request_id','actor','event','status','created_at'} for x in rows) and all(v not in json.dumps(rows) for v in (pw,admin_password,at,s,f,sid)))
    import lesson57_mysql as mysql
    from contextlib import closing
    import pymysql
    with closing(mysql.connect()) as c,c.cursor() as cur:
        try: cur.execute('UPDATE inventory SET stock=stock WHERE 1=0')
        except pymysql.MySQLError as e: check('business account write denied',e.args[0] in (1142,1143),mysql_error_code=e.args[0])
        else: check('business account write denied',False)
    check('stock unchanged',mysql.execute('get_stock',{'sku':'TEST-1203RL'})==1200)
    print(json.dumps({'mode':'lesson58_real_http_jwt_mysql_redis_mcp','passed':sum(x['passed'] for x in report),'total':len(report),'records':report},ensure_ascii=False,indent=2))
    if not all(x['passed'] for x in report): raise SystemExit(1)
if __name__=='__main__': main()

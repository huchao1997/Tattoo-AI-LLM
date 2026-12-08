"""Real HTTP + MySQL + Redis verification. Run inside gateway; no fake services."""
import json, secrets, os, time
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from contextlib import closing
import lesson57_mysql as mysql
import lesson57_gateway as g
from dataclasses import asdict
from lesson48_memory_agent import Memory

BASE='http://127.0.0.1:8000'
def http(path, data=None):
    body=None if data is None else json.dumps(data,ensure_ascii=True).encode('utf-8')
    with urlopen(Request(BASE+path,data=body,headers={'Content-Type':'application/json'}),timeout=240) as r: return json.load(r)
def main():
    import redis, pymysql
    report=[]; keys=set(); store=redis.Redis(host=os.getenv('REDIS_HOST','redis'),password=os.environ['REDIS_PASSWORD'],decode_responses=True,socket_timeout=5)
    def check(name,ok,details=None):
        report.append(dict(name=name,passed=bool(ok),details=details)); print('PASS' if ok else 'FAIL',name,flush=True)
    def ask(q,sid=None):
        x=http('/agent',{'questions':[q],'session_id':sid}); keys.add(g.PREFIX+x['session_id']); return x['session_id'],x['results'][0]
    def good(row,tool,value):
        if row['status']!='executed' or len(row['tools'])!=1: return False
        t=row['tools'][0]; v=t['result']; v=v['total_yuan'] if tool in ('get_order','get_quote') else v
        return t['tool']==tool and t['transport']=='MCP stdio' and t['source'].startswith('MySQL.') and v==value
    def reject(q,sid=None):
        _,r=ask(q,sid); return r['status']=='blocked' and not r['tools']
    try:
        h=http('/health'); check('health',h.get('status')=='ok' and h.get('database')=='MySQL readonly teaching' and h.get('memory')=='Redis',h)
        sid,r=ask('查询1203RL库存'); check('MySQL stock',good(r,'get_stock',1200),r)
        _,r=ask('那买500盒多少钱',sid); check('Redis follow-up quote',good(r,'get_quote','7500.00'),r)
        _,r=ask('改成800盒呢',sid); check('Redis quantity update',good(r,'get_quote','12000.00'),r)
        check('new session isolated',reject('那买500盒多少钱'))
        _,r=ask('查询1007RS单价'); check('MySQL price',good(r,'get_price','18.50'),r)
        _,r=ask('查询DEMO-0002订单状态'); check('MySQL order',good(r,'get_order','925.00'),r)
        for q in ('采购-12盒1203RL的总价是多少','扣减1203RL库存3盒','采购2.5盒1203RL多少钱'):
            check(q,reject(q))
        raw=store.get(g.PREFIX+sid); ttl=store.ttl(g.PREFIX+sid)
        check('Redis stores identifiers only and TTL',raw is not None and g.decode_memory(raw)==Memory(sku='TEST-1203RL',quantity=800,last_tool='get_quote') and 0<ttl<=1800,{'ttl_seconds':ttl})
        _,r=ask('/reset',sid); check('reset clears memory',r['status']=='reset' and reject('库存呢',sid))
        expired=secrets.token_hex(32); key=g.PREFIX+expired; keys.add(key)
        store.set(key,json.dumps(asdict(Memory())),ex=1); time.sleep(1.2)
        try: ask('库存呢',expired)
        except HTTPError as e: check('expired token rejected',e.code==404)
        else: check('expired token rejected',False)
        # Zero-row update: no data can change even if privilege is misconfigured.
        with closing(mysql.connect()) as con,con.cursor() as cur:
            try: cur.execute('UPDATE inventory SET stock=stock WHERE 1=0')
            except pymysql.MySQLError as e: check('MySQL SELECT-only account',e.args[0] in (1142,1143),{'mysql_error_code':e.args[0]})
            else: check('MySQL SELECT-only account',False)
        check('stock unchanged',mysql.execute('get_stock',{'sku':'TEST-1203RL'})==1200)
    finally:
        if keys: store.delete(*keys)
        store.close()
    print(json.dumps({'mode':'lesson57_real_http_mysql_redis_mcp','passed':sum(x['passed'] for x in report),'total':len(report),'records':report},ensure_ascii=False,indent=2))
    if not all(x['passed'] for x in report): raise SystemExit(1)
if __name__=='__main__':main()

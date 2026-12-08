"""Lesson 57: fixed parameterized MySQL SELECTs, integer cents."""
import os
from contextlib import closing
import lesson44_sqlite_database as db
from lesson47_order_agent_v1_1 import ORDER_STATUS

def connect():
    import pymysql
    return pymysql.connect(host=os.environ.get('MYSQL_HOST','mysql'),user='tattoo_reader',password=os.environ['MYSQL_READER_PASSWORD'],database='tattoo',charset='utf8mb4',autocommit=True,connect_timeout=5,read_timeout=5,write_timeout=5,cursorclass=pymysql.cursors.DictCursor)

def one(sql,args):
    with closing(connect()) as con, con.cursor() as cur:
        cur.execute(sql,args)
        r=cur.fetchone()
    if not r: raise ValueError('记录不存在或不完整')
    return r

def execute(tool,a,fetch=one):
    if tool=='get_stock':
        return fetch('SELECT stock FROM inventory WHERE sku=%s',(a['sku'],))['stock']
    if tool=='get_price':
        return db.money(fetch('SELECT price_cents FROM prices WHERE sku=%s',(a['sku'],))['price_cents'])
    if tool=='get_quote':
        n=a['quantity']; sku=a['sku']
        if type(n) is not int or not 1<=n<=1000000: raise ValueError('非法数量')
        r=fetch('SELECT i.stock,p.price_cents FROM inventory i JOIN prices p ON i.sku=p.sku WHERE i.sku=%s',(sku,))
        return dict(sku=sku,stock=r['stock'],unit_price_yuan=db.money(r['price_cents']),quantity=n,total_yuan=db.money(n*r['price_cents']),shortage=max(0,n-r['stock']))
    if tool=='get_order':
        r=fetch('SELECT order_id,sku,quantity,unit_price_cents,status FROM orders WHERE order_id=%s',(a['order_id'],))
        return dict(r,unit_price_yuan=db.money(r['unit_price_cents']),total_yuan=db.money(r['unit_price_cents']*r['quantity']),status_cn=ORDER_STATUS[r['status']])
    raise ValueError('未授权工具')

def health():
    with closing(connect()) as con,con.cursor() as cur:
        for sql in ('SELECT COUNT(*) FROM products','SELECT COUNT(*) FROM inventory','SELECT COUNT(*) FROM prices','SELECT COUNT(*) FROM orders'):
            cur.execute(sql); cur.fetchone()
    return True

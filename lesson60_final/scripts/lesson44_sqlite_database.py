# -*- coding: utf-8 -*-
"""第44课：SQLite企业业务数据库。仅教学数据，不连接真实工厂。
初始化由操作员明确执行；查询函数只读。金额以整数分保存。
"""
import argparse
import json
import re
import sqlite3
import tempfile
from contextlib import closing
from decimal import Decimal
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DEFAULT_DB = BASE / '10_agent' / 'database' / 'tattoo_demo.db'
# 延续第41课五个模拟产品的库存和价格；规格来自教学表。
PRODUCTS = [
    ('TEST-1203RL', 'RL', 3, 35, 1200, 1500),
    ('TEST-1205RL', 'RL', 5, 35, 800, 1600),
    ('TEST-1007RS', 'RS', 7, 30, 600, 1850),
    ('TEST-1209M1', 'M1', 9, 35, 400, 2000),
    ('TEST-1013RM', 'RM', 13, 30, 300, 2200),
]
# 新增三条完全虚构的教学订单。历史单价独立于当前价格。
ORDERS = [
    ('DEMO-0001', 'TEST-1203RL', 100, 1500, 'SHIPPED'),
    ('DEMO-0002', 'TEST-1007RS', 50, 1850, 'PROCESSING'),
    ('DEMO-0003', 'TEST-1013RM', 20, 2200, 'PENDING'),
]
SCHEMA = '''
CREATE TABLE products (
    sku TEXT PRIMARY KEY NOT NULL,
    needle_type TEXT NOT NULL CHECK(needle_type IN ('RL','RS','M1','RM')),
    needle_count INTEGER NOT NULL CHECK(typeof(needle_count)='integer' AND needle_count > 0),
    diameter_hundredths_mm INTEGER NOT NULL CHECK(typeof(diameter_hundredths_mm)='integer' AND diameter_hundredths_mm > 0)
);
CREATE TABLE inventory (
    sku TEXT PRIMARY KEY NOT NULL REFERENCES products(sku),
    stock INTEGER NOT NULL CHECK(typeof(stock)='integer' AND stock >= 0)
);
CREATE TABLE prices (
    sku TEXT PRIMARY KEY NOT NULL REFERENCES products(sku),
    price_cents INTEGER NOT NULL CHECK(typeof(price_cents)='integer' AND price_cents >= 0)
);
CREATE TABLE orders (
    order_id TEXT PRIMARY KEY NOT NULL,
    sku TEXT NOT NULL REFERENCES products(sku),
    quantity INTEGER NOT NULL CHECK(typeof(quantity)='integer' AND quantity BETWEEN 1 AND 1000000),
    unit_price_cents INTEGER NOT NULL CHECK(typeof(unit_price_cents)='integer' AND unit_price_cents >= 0),
    status TEXT NOT NULL CHECK(status IN ('PENDING','PROCESSING','SHIPPED','CANCELLED'))
);
'''


def connect(db, readonly=True):
    path = Path(db).resolve()
    # mode=ro 不会意外创建数据库，也拒绝写入。
    con = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True) if readonly else sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.execute('PRAGMA foreign_keys = ON')
    return con


def init_database(db=DEFAULT_DB):
    """仅初始化全新教学库。已有文件不覆盖、不自动重置。"""
    db = Path(db).resolve()
    db.parent.mkdir(parents=True, exist_ok=True)
    # 独占创建，防止覆盖已有文件。
    try:
        with db.open('xb'):
            pass
    except FileExistsError:
        print(f'数据库文件已存在，未修改：{db}')
        return False
    try:
        with closing(connect(db, readonly=False)) as con:
            con.executescript('BEGIN IMMEDIATE;\n' + SCHEMA)
            try:
                con.executemany('INSERT INTO products VALUES (?,?,?,?)', [p[:4] for p in PRODUCTS])
                con.executemany('INSERT INTO inventory VALUES (?,?)', [(p[0], p[4]) for p in PRODUCTS])
                con.executemany('INSERT INTO prices VALUES (?,?)', [(p[0], p[5]) for p in PRODUCTS])
                con.executemany('INSERT INTO orders VALUES (?,?,?,?,?)', ORDERS)
                con.commit()
            except Exception:
                con.rollback()
                raise
    except Exception:
        # 不删除可能有价值的文件；初始化失败留给操作员检查。
        raise RuntimeError(f'初始化失败，文件保留供检查：{db}') from None
    print(f'教学数据库创建成功：{db}')
    return True


def normalize_sku(sku):
    sku = sku.strip().upper()
    if not re.fullmatch(r'(?:TEST-)?[0-9]{4}(?:RL|RS|RM|M1)', sku):
        raise ValueError('型号格式错误')
    return sku if sku.startswith('TEST-') else 'TEST-' + sku


def money(cents):
    return f'{Decimal(cents) / 100:.2f}'


def get_product(sku, db=DEFAULT_DB):
    sku = normalize_sku(sku)
    with closing(connect(db)) as con:
        # 问号是绑定参数，不拼接用户输入到SQL。
        row = con.execute('''SELECT p.sku, p.needle_type, p.needle_count,
            p.diameter_hundredths_mm, i.stock, r.price_cents
            FROM products p JOIN inventory i ON p.sku=i.sku
            JOIN prices r ON p.sku=r.sku WHERE p.sku=?''', (sku,)).fetchone()
    if row is None:
        raise ValueError(f'未找到完整教学产品记录：{sku}')
    return dict(row)


def get_stock(sku, db=DEFAULT_DB):
    return get_product(sku, db)['stock']


def get_price(sku, db=DEFAULT_DB):
    return Decimal(get_product(sku, db)['price_cents']) / 100


def get_quote(sku, quantity, db=DEFAULT_DB):
    if type(quantity) is not int or not 1 <= quantity <= 1000000:
        raise ValueError('采购数量必须为1至1000000之间的整数')
    row = get_product(sku, db)  # 一个SQL语句读取库存及价格
    return {'sku': row['sku'], 'stock': row['stock'], 'unit_price_yuan': money(row['price_cents']),
            'quantity': quantity, 'total_yuan': money(row['price_cents'] * quantity),
            'shortage': max(0, quantity-row['stock']), 'note': '教学理论报价；未预留、未扣减库存，不代表可交货'}


def get_order(order_id, db=DEFAULT_DB):
    with closing(connect(db)) as con:
        row = con.execute('SELECT * FROM orders WHERE order_id=?', (order_id.strip().upper(),)).fetchone()
    if row is None:
        raise ValueError('未找到教学订单')
    r = dict(row)
    r['unit_price_yuan'] = money(r['unit_price_cents'])
    r['total_yuan'] = money(r['unit_price_cents'] * r['quantity'])
    return r


def inspect_database(db=DEFAULT_DB):
    with closing(connect(db)) as con:
        # 固定SQL，不接受外部表名或任意SQL。
        counts = {name: con.execute(sql).fetchone()[0] for name, sql in [
            ('products','SELECT COUNT(*) FROM products'), ('inventory','SELECT COUNT(*) FROM inventory'),
            ('prices','SELECT COUNT(*) FROM prices'), ('orders','SELECT COUNT(*) FROM orders')]}
        return {'tables': counts, 'integrity': con.execute('PRAGMA integrity_check').fetchone()[0],
                'foreign_key_errors': len(con.execute('PRAGMA foreign_key_check').fetchall())}


def dump(value):
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def demo(db):
    print('【教学模拟数据，不代表真实工厂】')
    dump(inspect_database(db))
    dump(get_product('1203RL', db))
    dump(get_quote('1203RL', 500, db))
    dump(get_quote('1013RM', 1000, db))
    dump(get_order('DEMO-0002', db))


def self_test():
    passed = []
    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        passed.append(name)
        print('[PASS]', name)
    def rejected(fn, exc=ValueError):
        try:
            fn()
        except exc:
            return True
        return False
    with tempfile.TemporaryDirectory() as folder:
        db = Path(folder) / 'test.db'
        check('缺失数据库不会自动创建', rejected(lambda: get_product('1203RL',db), sqlite3.OperationalError) and not db.exists())
        check('数据库创建', init_database(db) and db.exists())
        check('四表行数', inspect_database(db)['tables']=={'products':5,'inventory':5,'prices':5,'orders':3})
        check('数据库完整性及外键', inspect_database(db)['integrity']=='ok' and inspect_database(db)['foreign_key_errors']==0)
        check('库存查询', get_stock('1203RL',db)==1200)
        check('单价查询', get_price('1007RS',db)==Decimal('18.50'))
        check('金额计算', get_quote('1203RL',500,db)['total_yuan']=='7500.00')
        check('分币精度', get_quote('1007RS',3,db)['total_yuan']=='55.50')
        check('库存不足', get_quote('1013RM',1000,db)['shortage']==700)
        check('未知型号', rejected(lambda:get_stock('9999RL',db)))
        check('非法采购数量', all(rejected(lambda:get_quote('1203RL',q,db)) for q in [0,-1,1.5,True,1000001]))
        check('订单查询', get_order('DEMO-0002',db)['total_yuan']=='925.00')
        check('SQL参数绑定', rejected(lambda:get_order("' OR 1=1 --",db)))
        with closing(connect(db)) as con:
            check('只读连接禁止写入', rejected(lambda:con.execute('UPDATE inventory SET stock=0'),sqlite3.OperationalError))
        with closing(connect(db,readonly=False)) as con:
            check('负库存约束', rejected(lambda:con.execute("UPDATE inventory SET stock=-1 WHERE sku='TEST-1203RL'"),sqlite3.IntegrityError))
            con.rollback()
            check('外键约束', rejected(lambda:con.execute("INSERT INTO inventory VALUES ('TEST-9999RL',10)"),sqlite3.IntegrityError))
            con.rollback()
        before=db.read_bytes()
        check('重复初始化不覆盖', not init_database(db) and db.read_bytes()==before)
        check('重新连接数据持久化且查询不扣库存', get_stock('1203RL',db)==1200 and get_stock('1013RM',db)==300)
    print(f'自检完成：{len(passed)}/18组通过（临时数据库，未修改正式教学库）')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db',type=Path,default=DEFAULT_DB)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--init',action='store_true')
    group.add_argument('--self-test',action='store_true')
    group.add_argument('--demo',action='store_true')
    group.add_argument('--inspect',action='store_true')
    group.add_argument('--product')
    group.add_argument('--stock')
    group.add_argument('--price')
    group.add_argument('--quote',nargs=2,metavar=('SKU','QUANTITY'))
    group.add_argument('--order')
    args=parser.parse_args()
    try:
        if args.self_test: self_test(); return
        if args.init: init_database(args.db); return
        print('【教学模拟数据｜只读查询】')
        if args.demo: demo(args.db)
        elif args.inspect: dump(inspect_database(args.db))
        elif args.product: dump(get_product(args.product,args.db))
        elif args.stock: dump({'stock':get_stock(args.stock,args.db)})
        elif args.price: dump({'price_yuan':f'{get_price(args.price,args.db):.2f}'})
        elif args.quote: dump(get_quote(args.quote[0],int(args.quote[1]),args.db))
        elif args.order: dump(get_order(args.order,args.db))
    except (ValueError,sqlite3.Error,OSError,RuntimeError) as exc:
        parser.exit(1,f'操作失败：{exc}\n')

if __name__=='__main__':
    main()

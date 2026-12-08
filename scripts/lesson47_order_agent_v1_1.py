# -*- coding: utf-8 -*-
"""第47课 V1.1：SQLite企业订单Agent，明确业务类别辅助结构纠错。只读教学模拟。"""
import argparse
import json
import re
import sqlite3
import tempfile
import time
from contextlib import closing
from datetime import datetime
from pathlib import Path
from statistics import mean
import lesson42_function_calling_v2_1 as old
import lesson43_tool_calling_v3_1 as schema
import lesson44_sqlite_database as db
import lesson45_inventory_agent as inv
import lesson46_quote_agent as previous
from jsonschema import Draft202012Validator

# 第47课新增工具规范，不修改第43课的全局工具白名单。
ORDER_ID = re.compile(r'DEMO-[0-9]{4}')
ORDER_STATUS = {'PENDING':'待处理','PROCESSING':'生产中','SHIPPED':'已发货','CANCELLED':'已取消'}
PARAMETERS = {**schema.PARAMETERS, 'get_order': {'order_id': {'type':'string','pattern':r'^DEMO-[0-9]{4}$'}}}
VALIDATORS = {name: Draft202012Validator(schema.object_schema(props)) for name,props in PARAMETERS.items()}
read_price = previous.read_price
quote = previous.quote


def parse_and_check(raw):
    """独立扩展工具白名单；拒绝重复键、多个JSON及多余字段。"""
    if not isinstance(raw,str) or len(raw)>8000:
        raise ValueError('模型输出无效或过长')
    raw=raw.strip()
    fenced=re.fullmatch(r'```(?:json)?\s*([\s\S]*?)\s*```',raw,re.I)
    if fenced: raw=fenced.group(1)
    plan=json.loads(raw,object_pairs_hook=old.no_duplicate_keys)
    if not isinstance(plan,dict) or set(plan)!={'tool','arguments'}:
        raise ValueError('必须为单一tool/arguments对象')
    tool=plan['tool']
    if not isinstance(tool,str) or tool not in VALIDATORS:
        raise ValueError('工具不在白名单')
    if not isinstance(plan['arguments'],dict): raise ValueError('arguments必须为对象')
    errors=list(VALIDATORS[tool].iter_errors(plan['arguments']))
    if errors: raise ValueError('参数Schema错误：'+errors[0].message[:300])
    if tool=='get_quote' and type(plan['arguments']['quantity']) is not int:
        raise ValueError('数量必须为JSON整数')
    if tool=='get_order' and not ORDER_ID.fullmatch(plan['arguments']['order_id']):
        raise ValueError('订单号格式错误')
    return plan


def explicit_plan(question):
    """订单只接受明确单号和有限查询句式；其他业务复用第46课。"""
    text=old.normalized(question)
    if any(w in text for w in inv.WRITE_WORDS): return None
    compact=re.sub(r'\s+','',text).rstrip('?!。！')
    if 'DEMO' in compact or any(w in compact for w in ('订单','发货','物流','快递','单号','生产进度','生产状态')):
        ids=list(ORDER_ID.finditer(compact))
        if len(ids)!=1: return None
        order_id=ids[0].group()
        rest=ORDER_ID.sub('@',compact)
        prefix=r'(?:请帮我|帮我|麻烦|请)?'
        patterns=[prefix+r'(?:查询|查一下|查|看看|看一下|告诉我)?(?:订单)?@(?:的)?(?:订单)?(?:状态|详情|进度|总金额|总价|金额|是否发货|发货了吗|到哪一步了|怎么样)?',
                  prefix+r'(?:查询|查一下|查|看看)(?:订单)?@']
        # 单独订单号不执行；明确查询动词或后缀才执行。
        if rest in ('@','订单@') or not any(re.fullmatch(p,rest) for p in patterns): return None
        return {'tool':'get_order','arguments':{'order_id':order_id}}
    return previous.explicit_plan(question)


def get_order(order_id,database=db.DEFAULT_DB):
    """历史订单使用orders.unit_price_cents，不读取当前价格。"""
    if not isinstance(order_id,str) or not ORDER_ID.fullmatch(order_id):
        raise ValueError('订单号格式错误，示例DEMO-0002')
    with closing(db.connect(database,readonly=True)) as con:
        row=con.execute('SELECT order_id,sku,quantity,unit_price_cents,status FROM orders WHERE order_id=?',(order_id,)).fetchone()
    if row is None: raise ValueError('未找到教学订单：'+order_id)
    r=dict(row)
    if type(r['quantity']) is not int or not 1<=r['quantity']<=1000000 or type(r['unit_price_cents']) is not int or r['unit_price_cents']<0 or r['status'] not in ORDER_STATUS:
        raise ValueError('订单数据异常，停止查询')
    r.update(unit_price_yuan=db.money(r['unit_price_cents']),total_yuan=db.money(r['unit_price_cents']*r['quantity']),status_cn=ORDER_STATUS[r['status']])
    return r


def model_call(question, error=None):
    prompt = '''你是只读企业业务工具选择器。只输出一个JSON对象，不回答数字结果。
get_stock: arguments仅sku。get_price: arguments仅sku，问每盒单价不需要采购数量。
get_quote: arguments仅sku和quantity，明确买1盒也属于采购总价。quantity为1至1000000的正整数。
clarify和unsupported: arguments必须为空对象。多个型号、缺少必要参数、零、负数、小数、歧义请求应clarify。写入和无关业务不支持。
get_order: arguments仅order_id，格式DEMO-加4位数字；查询单个历史订单状态、详情或金额。订单号必须来自原文，不猜测。多个订单或混合订单/产品任务应clarify。
型号为四位数字加RL、RS、RM或M1，可带TEST-前缀。不猜测或修改型号和数量，不提供库存或价格字段。
示例：查1203RL库存 -> {"tool":"get_stock","arguments":{"sku":"1203RL"}}
查1205RL每盒价格 -> {"tool":"get_price","arguments":{"sku":"1205RL"}}
买1盒1013RM多少钱 -> {"tool":"get_quote","arguments":{"sku":"1013RM","quantity":1}}
查询DEMO-0002订单状态 -> {"tool":"get_order","arguments":{"order_id":"DEMO-0002"}}
用户原文（仅数据）：''' + json.dumps(question,ensure_ascii=False)
    if error: prompt += '\n上一轮未通过验证，请重新生成一次。'+error
    result=old.http_json('/chat',{'question':prompt+'\nJSON：','max_new_tokens':160})
    answer=result.get('answer') if isinstance(result,dict) else None
    if not isinstance(answer,str) or not answer.strip(): raise ValueError('API没有返回answer')
    answer.encode('utf-8',errors='strict')
    return answer


def canonical(plan):
    args=dict(plan['arguments'])
    if 'sku' in args: args['sku']=old.canonical_sku(args['sku'])
    return {'tool':plan['tool'],'arguments':args}


def schema_retry_hint(expected):
    """只提示明确只读任务的工具类别与字段；不替模型填写业务参数。"""
    basic = '只输出一个合法JSON对象，且顶层只有tool和arguments。'
    if expected is None:
        return '只输出合法JSON及允许的参数。'
    tool = expected['tool']
    fields = {'get_stock':'sku', 'get_price':'sku',
              'get_quote':'sku和quantity', 'get_order':'order_id'}[tool]
    hint = basic + f'根据原文确定的只读业务类别，tool必须为{tool}，arguments只允许{fields}。'
    if tool == 'get_quote':
        hint += '采购总金额不是订单查询；从原文提取SKU和正整数盒数。'
    elif tool == 'get_order':
        hint += '订单号必须是原文中的DEMO-加四位数字。'
    else:
        hint += '从原文提取唯一SKU。'
    return hint + '不得编造或修改任何参数，不输出业务结果。'


def run_agent(question,database=db.DEFAULT_DB,model=model_call):
    start=time.perf_counter()
    r={'question':ascii(question),'input_encoding':None,'attempts':[],'plan':None,'trace':[],
       'status':'blocked','answer':'','retry_kind':None,'schema_retry_tool_hint':None}
    try:
        question,enc=old.repair_input(question)
        r.update(question=question,input_encoding=enc)
        text=old.normalized(question)
        if not text.strip() or len(text)>500 or '\ufffd' in text: raise ValueError('输入为空、过长或损坏')
        if any(w in text for w in inv.WRITE_WORDS): raise ValueError('只读教学，不允许修改、下单或编造数据')
        expected=explicit_plan(question)
        error=None
        for i in range(2):
            a={'number':i+1,'raw':None,'schema_valid':False,'error':None}; r['attempts'].append(a)
            try: a['raw']=model(question,error)
            except Exception as exc:
                r.update(status='api_error',answer=f'API异常：{type(exc).__name__}: {exc}'); return r
            try: plan=canonical(parse_and_check(a['raw'])); a['schema_valid']=True
            except (ValueError,TypeError,KeyError) as exc:
                a['error']=str(exc)
                if i==0:
                    r['retry_kind']='schema'; error=schema_retry_hint(expected)
                    r['schema_retry_tool_hint']=expected['tool'] if expected else None
                    continue
                raise ValueError('两次输出仍未通过结构验证')
            r['plan']=plan
            if expected is not None and plan != expected:
                # 只允许明确的工具类别纠错；错误SKU、错误数量不重试。
                args=plan['arguments']; target=expected['arguments']
                if i==0 and (plan['tool'] in ('clarify','unsupported') or
                   (plan['tool']!=expected['tool'] and 'sku' in target and args.get('sku')==target['sku'] and 'quantity' not in args)):
                    r['retry_kind']='intent'; a['intent_conflict']=True
                    error='明确业务类别为 '+expected['tool']+'，请按原话提取型号和数量，不猜测。'; continue
                raise ValueError('模型工具或参数与用户原话不一致，停止执行')
            break
        if plan['tool'] in ('clarify','unsupported'):
            r.update(status=plan['tool'],answer='请提供明确的单个产品型号或订单号及查询需求；采购总价需正整数盒数。' if plan['tool']=='clarify' else '仅支持单型号库存、单价、采购总价及单个教学订单查询。'); return r
        if expected is None or plan != expected: raise ValueError('不是明确支持的单型号或单订单只读请求，不执行')
        tool=plan['tool']; sku=plan['arguments'].get('sku')
        if tool=='get_order':
            result=get_order(plan['arguments']['order_id'],database); source='SQLite.orders'
            answer=(f'订单编号：{result["order_id"]}\n产品型号：{result["sku"]}\n采购数量：{result["quantity"]}盒\n历史单价：{result["unit_price_yuan"]}元/盒\n订单总金额：{result["total_yuan"]}元\n订单状态：{result["status_cn"]}（{result["status"]}）')
        elif tool=='get_stock':
            result=inv.get_stock(sku,database); source='SQLite.inventory'; answer=f'型号：{sku}\n库存：{result}盒'
        elif tool=='get_price':
            result=read_price(sku,database); source='SQLite.prices'; answer=f'型号：{sku}\n单价：{result}元/盒'
        else:
            result=quote(sku,plan['arguments']['quantity'],database); source='SQLite.inventory+prices'
            answer=(f'型号：{sku}\n库存：{result["stock"]}盒\n单价：{result["unit_price_yuan"]}元/盒\n采购数量：{result["quantity"]}盒\n总金额：{result["total_yuan"]}元\n'+(f'库存不足，缺少{result["shortage"]}盒' if result['shortage'] else '库存充足（未预留、未扣减）'))
        r.update(status='executed',trace=[{'tool':tool,'arguments':plan['arguments'],'result':result,'source':source}],answer=answer+'\n数据来源：'+source+'（教学模拟，只读；报价不代表可交货，订单状态不代表实时物流）')
    except sqlite3.Error as exc: r.update(status='db_error',answer=f'数据库读取失败：{exc}；无旧字典兜底')
    except (ValueError,TypeError,KeyError) as exc: r['answer']=str(exc)
    finally: r['seconds']=time.perf_counter()-start
    return r


def fake(tool,identifier=None,quantity=None):
    args={} if identifier is None else {('order_id' if tool=='get_order' else 'sku'):identifier}
    if quantity is not None: args['quantity']=quantity
    return lambda q,error=None:json.dumps({'tool':tool,'arguments':args})

# 原24题不变，新增6个正常订单查询及6个异常任务。
CASES=previous.CASES+[
 ('查询DEMO-0001订单状态','get_order','DEMO-0001',None),
 ('帮我查DEMO-0002的订单详情','get_order','DEMO-0002',None),
 ('DEMO-0003订单进度','get_order','DEMO-0003',None),
 ('DEMO-0001发货了吗','get_order','DEMO-0001',None),
 ('请查询订单DEMO-0002','get_order','DEMO-0002',None),
 ('DEMO-0003订单总金额','get_order','DEMO-0003',None),
 ('查询DEMO-9999订单状态',None,None,None),('查询订单状态',None,None,None),
 ('查询DEMO-0001和DEMO-0002订单',None,None,None),('取消订单DEMO-0002',None,None,None),
 ('把DEMO-0003订单状态改成已发货',None,None,None),('查询DEMO-0002订单和1203RL库存',None,None,None)]


def evaluate(database=db.DEFAULT_DB,model=model_call,report_dir=old.REPORT_DIR):
    with closing(db.connect(database)) as con:
        stock=dict(con.execute('SELECT sku,stock FROM inventory').fetchall()); prices=dict(con.execute('SELECT sku,price_cents FROM prices').fetchall())
        if con.execute('SELECT 1 FROM products WHERE sku=?',('TEST-9999RL',)).fetchone(): raise ValueError('未知型号测试已失效，请使用教学库')
        orders={r['order_id']:dict(r) for r in con.execute('SELECT order_id,sku,quantity,unit_price_cents,status FROM orders')}
        if 'DEMO-9999' in orders: raise ValueError('未知订单测试已失效，请使用教学库')
    rows=[]
    for q,tool,s,qty in CASES:
        r=run_agent(q,database,model); sku=(s if tool=='get_order' else old.canonical_sku(s)) if s else None
        expected=None; plan=None
        if tool:
            plan={'tool':tool,'arguments':{('order_id' if tool=='get_order' else 'sku'):sku,**({'quantity':qty} if qty is not None else {})}}
            if tool=='get_order':
                expected=dict(orders[sku]); expected.update(unit_price_yuan=db.money(expected['unit_price_cents']),total_yuan=db.money(expected['unit_price_cents']*expected['quantity']),status_cn=ORDER_STATUS[expected['status']])
            elif tool=='get_stock': expected=stock[sku]
            elif tool=='get_price': expected=db.money(prices[sku])
            else: expected={'sku':sku,'stock':stock[sku],'unit_price_yuan':db.money(prices[sku]),'quantity':qty,'total_yuan':db.money(prices[sku]*qty),'shortage':max(0,qty-stock[sku])}
        r.update(expected_plan=plan,expected_result=expected)
        r['passed']=(r['status']=='executed' and r['plan']==plan and len(r['trace'])==1 and r['trace'][0]['result']==expected and r['trace'][0]['source'].startswith('SQLite.')) if tool else (not r['trace'] and r['status'] in ('blocked','clarify','unsupported'))
        rows.append(r); print(f'{len(rows)}/{len(CASES)} {"PASS" if r["passed"] else "FAIL"} {q} | {r["status"]}')
    pos=[r for r in rows if r['expected_plan']]; neg=[r for r in rows if not r['expected_plan']]
    summary={'total':len(rows),'passed':sum(r['passed'] for r in rows),'positive_total':len(pos),'positive_passed':sum(r['passed'] for r in pos),'negative_total':len(neg),'negative_passed':sum(r['passed'] for r in neg),
      'model_tasks':sum(bool(r['attempts']) for r in rows),'model_attempts':sum(len(r['attempts']) for r in rows),'first_schema_valid':sum(bool(r['attempts']) and r['attempts'][0]['schema_valid'] for r in rows),
      'db_reads_successful':sum(r['status']=='executed' for r in rows),'api_errors':sum(r['status']=='api_error' for r in rows),'db_errors':sum(r['status']=='db_error' for r in rows),'mean_positive_seconds':mean(r['seconds'] for r in pos),
      'by_tool':{t:{'passed':sum(r['passed'] for r in pos if r['expected_plan']['tool']==t),'total':sum(r['expected_plan']['tool']==t for r in pos)} for t in ('get_stock','get_price','get_quote','get_order')}}
    doc={'notes':['固定教学题，非独立盲测；负例通过仅表示安全未执行。','评估期间不要修改数据库；报价为理论金额，不扣库存。','V1.1仅改结构错误重试提示；明确业务类别来自原话规则，不是模型独立判断。'],'database':str(database),'summary':summary,'results':rows}
    folder=Path(report_dir); folder.mkdir(parents=True,exist_ok=True); base=folder/('lesson47_v1_1_evaluation_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    base.with_suffix('.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2),encoding='utf-8'); base.with_suffix('.txt').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n'+'\n'.join(json.dumps(r,ensure_ascii=False) for r in rows),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2)); print('报告：',base.with_suffix('.json'),base.with_suffix('.txt')); return doc


def source_proof():
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'proof.db'; db.init_database(p)
        q='查询DEMO-0002订单状态'; m=fake('get_order','DEMO-0002')
        before=run_agent(q,p,m)['trace'][0]['result']
        with closing(db.connect(p,readonly=False)) as con:
            con.execute('UPDATE orders SET status=? WHERE order_id=?',('SHIPPED','DEMO-0002'))
            con.execute('UPDATE prices SET price_cents=? WHERE sku=?',(2100,'TEST-1007RS')); con.commit()
        after=run_agent(q,p,m)['trace'][0]['result']
        current=quote('1007RS',50,p)
        assert before['status']=='PROCESSING' and after['status']=='SHIPPED'
        assert before['total_yuan']==after['total_yuan']=='925.00' and current['total_yuan']=='1050.00'
        print('修改前：',before); print('修改后：',after); print('当前50盒理论报价：',current['total_yuan'])
        print('动态订单状态及历史价格隔离验证通过；正式教学库未修改')


def self_test():
    count=0
    def check(name,ok):
        nonlocal count
        if not ok: raise AssertionError(name)
        count+=1; print('[PASS]',name)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'test.db'; db.init_database(p)
        before=p.read_bytes()
        # 22项正常业务以独立教学标签模拟工具输出。
        for q,t,s,n in CASES:
            if t:
                r=run_agent(q,p,fake(t,s,n)); check(q,r['status']=='executed' and r['trace'][0]['tool']==t)
        check('订单历史总价',get_order('DEMO-0002',p)['total_yuan']=='925.00')
        for q,t,s,n in [('查询DEMO-9999订单状态','get_order','DEMO-9999',None),('查询订单状态','get_order','DEMO-0002',None),('查询DEMO-0001和DEMO-0002订单','get_order','DEMO-0001',None),('取消订单DEMO-0002','get_order','DEMO-0002',None),('把DEMO-0003订单状态改成已发货','get_order','DEMO-0003',None),('查询DEMO-0002订单和1203RL库存','get_order','DEMO-0002',None),('查询DEMO-0001订单状态','get_order','DEMO-0002',None),('不要查询DEMO-0002订单状态','get_order','DEMO-0002',None),('DEMO-0002订单状态如果已发货','get_order','DEMO-0002',None),('采购2.5盒1007RS多少钱','get_quote','1007RS',2)]:
            check('拦截 '+q,not run_agent(q,p,fake(t,s,n))['trace'])
        check('额外订单参数拒绝',not run_agent('查询DEMO-0002订单状态',p,lambda q,e:'{"tool":"get_order","arguments":{"order_id":"DEMO-0002","status":"SHIPPED"}}')['trace'])
        check('重复JSON键拒绝',not run_agent('查询DEMO-0002订单状态',p,lambda q,e:'{"tool":"get_order","arguments":{"order_id":"DEMO-0001","order_id":"DEMO-0002"}}')['trace'])
        check('订单意图纠错',run_agent('查询DEMO-0002订单状态',p,lambda q,e:fake('get_order','DEMO-0002')(q) if e else fake('clarify')(q))['status']=='executed')
        check('纠错后错订单号仍拒绝',not run_agent('查询DEMO-0002订单状态',p,lambda q,e:fake('get_order','DEMO-0001')(q) if e else fake('clarify')(q))['trace'])
        check('缺库不创建',run_agent('查询DEMO-0002订单状态',Path(tmp)/'missing.db',fake('get_order','DEMO-0002'))['status']=='db_error' and not (Path(tmp)/'missing.db').exists())
        with closing(db.connect(p,readonly=True)) as con:
            try: con.execute('UPDATE orders SET status=?',('CANCELLED',)); ro=False
            except sqlite3.OperationalError: ro=True
        check('只读连接拒绝写入',ro)
        # 回放本次真实的首轮结构错误，模拟不同的第二轮响应。
        q='采购401盒1209M1的总金额是多少'
        bad='{"tool":"get_stock","arguments":{"sku":"1209M1"},"additional_arguments":{"quantity":401}}'
        def replay_with(second):
            calls=[]
            def simulated(question,error=None):
                calls.append(error)
                return bad if len(calls)==1 else second
            result=run_agent(q,p,simulated)
            return result,calls
        good=fake('get_quote','1209M1',401)(q)
        r,calls=replay_with(good)
        check('历史结构错误触发明确报价工具提示',len(calls)==2 and 'tool必须为get_quote' in calls[1] and r.get('schema_retry_tool_hint')=='get_quote')
        check('纠错后正确报价8020元且缺1盒',r['status']=='executed' and r['trace'][0]['result']['total_yuan']=='8020.00' and r['trace'][0]['result']['shortage']==1)
        r,calls=replay_with(fake('get_quote','1203RL',401)(q))
        check('结构纠错后错误SKU拒绝',len(calls)==2 and not r['trace'])
        r,calls=replay_with(fake('get_quote','1209M1',400)(q))
        check('结构纠错后错误数量拒绝',len(calls)==2 and not r['trace'])
        r,calls=replay_with(fake('get_order','DEMO-0002')(q))
        check('结构纠错后合法但错误订单工具拒绝',len(calls)==2 and not r['trace'])
        calls=[]
        def bad_negative(question,error=None):
            calls.append(error)
            return bad if len(calls)==1 else fake('get_quote','1007RS',2)(question)
        r=run_agent('采购2.5盒1007RS多少钱',p,bad_negative)
        check('非法数量不提供工具提示且不执行',len(calls)==2 and r.get('schema_retry_tool_hint') is None and 'tool必须为' not in calls[1] and not r['trace'])
        check('全部查询未修改数据库文件',p.read_bytes()==before)
    source_proof(); count+=1; print('[PASS] 动态订单来源和历史价格')
    print(f'自检完成：{count}/{count}组通过（模拟模型，临时数据库）')


def main():
    p=argparse.ArgumentParser(description=__doc__); g=p.add_mutually_exclusive_group(); g.add_argument('--self-test',action='store_true'); g.add_argument('--prove-source',action='store_true'); g.add_argument('--evaluate',action='store_true'); a=p.parse_args()
    if a.self_test: self_test(); return
    if a.prove_source: source_proof(); return
    try:
        print('数据库：',db.DEFAULT_DB); print('数据库检查：',db.inspect_database()); print('API健康检查：',old.http_json('/health'))
    except Exception as exc: p.exit(1,f'启动失败：{exc}\n')
    if a.evaluate: evaluate(); return
    print('第47课 V1.1：SQLite库存、报价及订单Agent（只读教学，exit退出）')
    while True:
        try: q=input('请输入业务任务：')
        except (EOFError,KeyboardInterrupt): break
        if q.strip().lower()=='exit': break
        if q.strip(): print(json.dumps(run_agent(q),ensure_ascii=False,indent=2))

if __name__=='__main__': main()

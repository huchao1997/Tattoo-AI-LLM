# -*- coding: utf-8 -*-
"""Lesson 41: rule-based tool-calling workflow (demo only, no LLM or database)."""
import argparse
import json
import re
from decimal import Decimal

# 教学模拟数据：不是工厂真实库存或报价，程序不会修改这些数据。
PRODUCTS = {
    "TEST-1203RL": {"stock": 1200, "price": Decimal("15.00")},
    "TEST-1205RL": {"stock": 800, "price": Decimal("16.00")},
    "TEST-1007RS": {"stock": 600, "price": Decimal("18.50")},
    "TEST-1209M1": {"stock": 400, "price": Decimal("20.00")},
    "TEST-1013RM": {"stock": 300, "price": Decimal("22.00")},
}
SKU = r"(?P<sku>(?:TEST-)?[0-9]{4}(?:RL|RS|M1|RM))"
QTY = r"(?P<qty>[0-9]{1,9})盒"
MAX_QTY = 1000000


def get_product(sku):
    if sku not in PRODUCTS:
        raise ValueError(f"未找到教学产品型号：{sku}")
    return PRODUCTS[sku]


def get_stock(sku):
    return get_product(sku)["stock"]


def get_price(sku):
    return get_product(sku)["price"]


def calculate_total(price, quantity):
    if type(quantity) is not int or not 1 <= quantity <= MAX_QTY:
        raise ValueError("采购数量必须为1至1000000之间的整数盒数")
    if not isinstance(price, Decimal) or not price.is_finite() or price < 0:
        raise ValueError("无效单价")
    return (price * quantity).quantize(Decimal("0.01"))


# 只允许执行登记过的工具；不执行用户提供的Python代码。
TOOLS = {
    "get_stock": get_stock,
    "get_price": get_price,
    "calculate_total": calculate_total,
}


def parse_task(question):
    """规则路由：仅支持下面明确列出的句式，不是大模型理解。"""
    q = re.sub(r"\s+", "", question.strip()).upper().strip("。！？?！")
    q = re.sub(r"^(?:请|帮我|请帮我)", "", q, count=1)
    patterns = [
        ("stock_and_quote", rf"查询{SKU}(?:的)?库存[，,]?(?:并|再)?计算采购{QTY}(?:的)?总金额"),
        ("stock", rf"查询{SKU}(?:的)?库存"),
        ("stock", rf"{SKU}(?:的)?库存(?:有)?多少(?:盒)?"),
        ("price", rf"查询{SKU}(?:的)?(?:单价|价格)"),
        ("price", rf"{SKU}(?:的)?单价(?:是)?多少(?:钱)?"),
        ("quote", rf"采购{QTY}{SKU}(?:需要)?多少钱"),
        ("quote", rf"购买{SKU}{QTY}(?:需要)?多少钱"),
        ("quote", rf"计算{SKU}{QTY}(?:的)?总金额"),
    ]
    for intent, pattern in patterns:
        m = re.fullmatch(pattern, q)
        if m:
            sku = m.group("sku")
            sku = sku if sku.startswith("TEST-") else "TEST-" + sku
            qty = m.groupdict().get("qty")
            qty = int(qty) if qty is not None else None
            if qty is not None and not 1 <= qty <= MAX_QTY:
                raise ValueError("采购数量必须为1至1000000之间的整数盒数")
            return {"intent": intent, "sku": sku, "quantity": qty}
    raise ValueError("暂不支持此句式或业务，请使用示例中的查询、报价或组合任务；不会执行写入、下单或修改库存。")


def make_plan(task):
    intent = task["intent"]
    if intent == "stock":
        return ["get_stock"]
    if intent == "price":
        return ["get_price"]
    if intent in ("quote", "stock_and_quote"):
        return ["get_stock", "get_price", "calculate_total"]
    raise ValueError("未知任务类型")


def run_agent(question):
    trace = []
    try:
        task = parse_task(question)
        get_product(task["sku"])
        plan = make_plan(task)
        observations = {}
        for name in plan:
            if name == "calculate_total":
                args = {"price": observations["get_price"], "quantity": task["quantity"]}
            else:
                args = {"sku": task["sku"]}
            result = TOOLS[name](**args)
            observations[name] = result
            trace.append({"tool": name, "arguments": args, "result": result})
        lines = [f"型号：{task['sku']}"]
        if "get_stock" in observations:
            lines.append(f"库存：{observations['get_stock']}盒")
        if "get_price" in observations:
            lines.append(f"单价：{observations['get_price']:.2f}元/盒")
        if "calculate_total" in observations:
            qty = task["quantity"]
            stock = observations["get_stock"]
            lines.extend([f"采购数量：{qty}盒", f"总金额：{observations['calculate_total']:.2f}元",
                          "库存充足（未预留、未扣减）" if stock >= qty else f"库存不足，缺少{qty-stock}盒；金额仅为理论报价，不代表可交货。"])
        return {"ok": True, "task": task, "plan": plan, "trace": trace, "answer": "\n".join(lines)}
    except ValueError as exc:
        return {"ok": False, "trace": trace, "answer": str(exc)}


def show(result):
    print("\n【教学模拟数据｜非实际工厂库存与价格】")
    if result["ok"]:
        print("[1] 任务识别：", json.dumps(result["task"], ensure_ascii=False))
        print("[2] 执行计划：", " -> ".join(result["plan"]))
        for step in result["trace"]:
            print("[3] 工具调用：", json.dumps(step, ensure_ascii=False, default=str))
    else:
        print("[拒绝执行]")
    print("[4] 最终结果：\n" + result["answer"])


EXAMPLES = [
    "查询TEST-1203RL的库存",
    "查询TEST-1205RL的单价",
    "采购500盒TEST-1203RL多少钱",
    "帮我查询TEST-1203RL的库存，并计算采购500盒的总金额",
    "采购1000盒TEST-1013RM多少钱",
    "查询TEST-9999RL的库存",
]


def self_test():
    tests = [
        ("库存", EXAMPLES[0], True, "1200盒"),
        ("单价", EXAMPLES[1], True, "16.00元/盒"),
        ("报价", EXAMPLES[2], True, "7500.00元"),
        ("组合任务", EXAMPLES[3], True, "库存充足"),
        ("库存不足", EXAMPLES[4], True, "缺少700盒"),
        ("未知型号", EXAMPLES[5], False, "未找到"),
        ("零数量", "采购0盒TEST-1203RL多少钱", False, "采购数量"),
        ("负数量", "采购-2盒TEST-1203RL多少钱", False, "暂不支持"),
        ("小数数量", "采购1.5盒TEST-1203RL多少钱", False, "暂不支持"),
        ("过大数量", "采购1000001盒TEST-1203RL多少钱", False, "采购数量"),
        ("不支持操作", "把TEST-1203RL库存改成0", False, "暂不支持"),
        ("金额精度", "采购3盒TEST-1007RS多少钱", True, "55.50元"),
        ("简写型号", "查询1203RL库存", True, "1200盒"),
    ]
    for title, question, ok, expected in tests:
        r = run_agent(question)
        assert r["ok"] == ok and expected in r["answer"], (title, r)
        print("[PASS]", title)
    combo = run_agent(EXAMPLES[3])
    assert [x["tool"] for x in combo["trace"]] == ["get_stock", "get_price", "calculate_total"]
    assert get_stock("TEST-1203RL") == 1200
    print("[PASS] 工具执行顺序及库存未修改")
    print(f"自检完成：{len(tests)+1}/{len(tests)+1}组通过。")


def main():
    parser = argparse.ArgumentParser(description="第41课：规则型工具调用教学Agent")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--self-test", action="store_true")
    group.add_argument("--query", help="执行一次教学任务")
    group.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.query is not None:
        show(run_agent(args.query))
    elif args.demo:
        for question in EXAMPLES:
            print("\n用户：" + question)
            show(run_agent(question))
    else:
        print("第41课：Tattoo AI Agent V1.0（规则型教学原型）")
        print("全部为模拟数据，不连接实际业务系统，不修改库存，不下单。")
        print("支持示例：")
        for x in EXAMPLES[:4]:
            print(" - " + x)
        while True:
            try:
                q = input("\n请输入任务（exit退出）：").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n已退出。")
                break
            if q.lower() in ("exit", "quit", "退出"):
                print("已退出。")
                break
            if q:
                show(run_agent(q))


if __name__ == "__main__":
    main()

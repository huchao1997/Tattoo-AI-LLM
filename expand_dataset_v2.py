# -*- coding: utf-8 -*-
"""教学实验：保留已有25条，追加75条训练样例和25条留出评估样例。
这些新增问答是基于既有知识和业务规则编写的示例，并非真实客户记录。
请人工审核后再训练。运行本脚本不训练模型，不修改原始25条数据。
"""
import json
import re
import unicodedata
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / '03_dataset' / 'V2'
SOURCE = DATA / 'tattoo_dataset_v2.json'
OUT = DATA / 'experiment_125'

# 75条补充训练样例：术语、采购、安全、定制、外贸与未知信息处理。
TRAIN = '''RL这两个字母对应的英文是什么？|RL是Round Liner的缩写，主要用于线条勾勒。
RS的英文全称叫什么？|RS是Round Shader的缩写，通常用于小面积上色和打雾。
想采购主要用于勾线的针，优先了解哪一种针型？|可以优先了解RL针型，再确认具体规格和设备兼容性。
客户希望小面积上色，哪种圆针值得优先考虑？|可以优先考虑RS针型，具体规格需要进一步确认。
客户想采购大面积上色用的针型，M1是否值得考虑？|可以考虑M1，它是一种常见的Magnum针型，通常用于较大面积上色。
客户询问弧形排列的Magnum针，有什么常见标识？|RM是一种弧形排列的Magnum针型。
RL和RS有什么用途区别？|RL主要用于线条勾勒；RS通常用于小面积上色和打雾。
RS和M1的常见用途有何区别？|RS通常用于小面积上色和打雾；M1通常用于较大面积上色。
M1和RM的标识能否直接当作完全相同的针型？|不能直接视为相同。RM是弧形排列的Magnum针型，M1是另一种常见的Magnum标识，采购时需要确认具体规格。
客户只说想买Magnum针，能直接确定具体型号吗？|不能。应先确认客户需要的针型、针数、针径、针尖规格和设备兼容性。
只知道RL标识就能确定针数吗？|不能。RL表示针型，针数还需要单独确认。
知道RS针型就能确定针径吗？|不能。针径是需要单独确认的采购参数。
客户提供M1标识但没有针尖规格，怎么回复？|请客户补充针尖规格，并核对针数、针径及设备兼容性。
客户问RM的具体尺寸但未提供型号，怎么办？|请客户提供具体型号或规格资料，不能仅凭RM标识确定尺寸。
客户询问不同针型是否可以随意替换，如何回答？|不同针型有不同设计和用途，应结合所需用途、产品规格和设备兼容性确认。
客户发来一张产品图片但没有文字规格，如何询价？|先确认产品型号、针型、针数、针径、针尖规格、设备兼容性和采购数量，再核实报价。
采购针具前应核对哪些技术规格？|应核对针型、针数、针径、针尖规格和设备兼容性。
订单只写了针径，采购资料完整吗？|不完整，还需要确认针型、针数、针尖规格和设备兼容性。
客户只告诉我采购100盒，下一步要问什么？|请客户补充产品型号、针具规格、包装要求和交货要求，再确认订单。
客户只提供了设备品牌，能马上承诺针盒适配吗？|不能，应询问具体设备型号并核对产品兼容性资料。
客户发来两个不同规格的采购要求，能合并成一个型号吗？|应分别确认两种规格，不应在未经确认时将不同型号合并。
客户问是否能按照旧订单继续采购，需要核对什么？|应核对旧订单的产品型号、规格、数量、包装和交货要求是否仍然适用。
采购订单的针数和针径写得不一致怎么办？|应向客户确认实际需求，核对产品资料后再继续处理订单。
客户询问某个针盒的报价，但没有说采购量，怎么回复？|请客户提供产品型号、规格、采购数量及包装要求，再核实报价。
报价表缺少产品型号时可以直接确认订单吗？|不宜直接确认，应先补齐产品型号并核实其他采购要求。
客户已经确定数量，但包装没有说明，是否需要再次询问？|需要，应确认包装要求以及产品规格和交货要求。
交货地点与时间没有确定，应该先做什么？|应向客户确认具体交货要求，并核实生产和交付安排。
客户临时更改针径，怎么处理原订单？|记录变更，重新确认产品规格、报价和交货安排，不应默认原条件仍然适用。
同一个产品名对应多个规格时怎么避免下错订单？|按产品型号、针型、针数、针径、针尖规格逐项核对，必要时请客户书面确认。
客户询问纹身针墨盒里面有几种颜料，如何避免误解？|先确认客户指的是纹身针墨盒还是颜料产品；针盒采购应核对针型和规格，不应擅自承诺颜料颜色。
一次性针具只使用过一次，能清洗后再次使用吗？|不能，一次性纹身针不得重复使用。
客户说一次性针看起来仍然干净，可以继续使用吗？|不可以，外观干净不能改变一次性使用要求。
无菌针盒的包装出现裂口，客服应该怎么答复？|不应继续使用包装破损的无菌纹身针，应更换符合要求的产品。
客户收到外包装疑似破损的无菌针具，应如何处理？|先暂停使用并核实无菌屏障是否完好；无菌包装破损的产品不得继续使用。
客户想把使用过的一次性针留到下次使用，能否同意？|不能，一次性纹身针不得重复使用。
能否只看针具外观判断无菌状态？|不能仅凭外观作出无菌保证，应核实包装完整性及经确认的产品资料。
客户要求提供某产品灭菌证明，但手里没有文件，如何答复？|说明需要核实相关产品文件，不能编造灭菌证明或未经确认的质量承诺。
客户询问产品是否符合某项标准，但资料没有说明怎么办？|应先核实适用标准和产品证明文件，在确认前不能作出符合标准的承诺。
客户报告包装损坏，能直接保证所有产品都没有问题吗？|不能，应记录具体产品和包装情况，核实后答复；破损的无菌包装产品不得继续使用。
针具包装完好但客户问是否能够多次使用，怎样回答？|一次性纹身针不得重复使用，包装是否完好不改变一次性使用要求。
客户希望用自己的品牌销售产品，属于什么类型的业务？|这可以属于OEM定制业务，应确认产品规格、包装设计和质量验收标准。
客户想在包装上印自己的标识，需要先确认什么？|应确认产品规格、包装设计、标识要求及质量验收标准。
客户已经提供包装图稿但没提供针型，能立即确认生产吗？|不宜，应先确认产品规格、包装设计和质量验收标准。
OEM订单只提供品牌名称，资料够不够？|不够，还应确认产品规格、包装设计及质量验收标准。
客户想更换包装设计但产品不变，需重新核对什么？|应确认新的包装设计及其验收要求，并核实对报价和交货安排的影响。
OEM订单的质量验收条件由谁确认？|应由相关双方确认适用的质量验收标准，不能由客服擅自承诺未核实的要求。
客户想定制针数但未说明针径，如何继续？|请客户补充针径等完整规格，再核实定制可行性、包装和验收要求。
客户要定制一批产品却没提供包装图稿，应该怎么回复？|请客户提供包装要求或设计资料，同时确认产品规格和质量验收标准。
客户要求在未核对样品规格前确认量产，怎样处理？|应先确认产品规格及质量验收要求，并核实生产安排后再答复。
定制订单中产品规格和包装设计都确认了，还缺什么关键要求？|还需要确认质量验收标准，并核实采购数量、价格和交货安排。
客户问能不能按他发来的规格生产，工厂尚未确认怎么办？|应先核实生产可行性，再答复，不应直接承诺可以生产。
客户要修改定制订单的质量标准，客服如何处理？|应记录变更并向相关人员核实，与客户重新确认质量验收标准及相关订单条件。
客户询问OEM最低起订量，但没有正式政策资料，如何回复？|应先核实对应产品的最低起订量，不应编造具体数量。
客户要求提供准确交期，但定制生产周期还没确认，怎么答复？|应先核实生产周期和交货要求，确认后再给出交期。
客户要求确认定制价格，但包装设计还未确定，怎么处理？|请客户补充包装设计和产品规格，核实报价后再确认价格。
What does RL stand for in tattoo needles?|RL stands for Round Liner and is mainly used for lining.
What is the usual purpose of RS tattoo needles?|RS stands for Round Shader and is commonly used for small-area coloring and shading.
What is M1 commonly used for?|M1 is a common Magnum needle type, typically used for coloring larger areas.
What kind of needle configuration is RM?|RM is a curved arrangement of Magnum needles.
What specifications should I check before ordering tattoo needles?|Confirm the needle configuration, needle count, diameter, tip specification and equipment compatibility.
Can a disposable tattoo needle be reused?|No. A single-use tattoo needle must not be reused.
Can I use a sterile needle if its sterile packaging is torn?|No. Do not use a sterile tattoo needle if its sterile packaging is damaged.
What information do you need for a cartridge order?|Please confirm the product model, order quantity, packaging requirements and delivery requirements.
What should we agree on for an OEM order?|Confirm product specifications, packaging design and quality acceptance criteria.
Can you guarantee compatibility without my machine model?|No. Please provide the machine model so compatibility can be checked against the product information.
客户说竞争对手报价很低，能直接给出同样的价格吗？|不能在未经确认时承诺价格，应先核实对应规格、数量和报价。
客户问今天能不能发货，但没有库存数据，怎么答复？|应先核实库存和实际交货安排，不能承诺未经确认的发货时间。
客户询问500盒是否有现货，系统没有库存记录怎么办？|应核实该产品型号及实际库存后再回复，不能直接保证有货。
客户想知道特定型号的针径，但产品目录缺少数据，怎么办？|应先向相关人员核实产品规格，不能猜测针径。
客户要求给出一个大概的认证编号，客服应该怎么做？|认证编号必须根据真实文件核实，不能随意编造。
客户没有提供规格就要求立即下单，先做什么？|应先询问产品型号、针型、针数、针径、针尖规格及其他采购要求，再确认订单。
客户说所有设备都能用这种针盒，客服能直接认可吗？|不能，应根据具体设备型号和产品兼容性资料核实。
客户希望提前锁定交货日期，但生产计划尚未确认，如何处理？|应先核实生产周期和交货安排，不能作出未经确认的承诺。
客户询问某个型号是否仍在生产，现有资料不清楚，怎么办？|应核实该型号的生产状态，再向客户答复。
产品规格表和客户提供的信息相互矛盾时，客服应如何处理？|应暂停确认订单，核实产品资料，并请客户确认实际所需规格。'''

# 12条验证题：与训练题文字不同，覆盖组合情景。
VAL = '''买家要做勾线和小面积打雾，分别应该了解哪些针型？|勾线可以考虑RL（Round Liner），小面积打雾可以考虑RS（Round Shader）。
客户要弧形Magnum但没说具体针数，客服需要怎样确认？|可以先了解RM，并进一步确认针数、针径、针尖规格和设备兼容性。
客户确认了产品型号和包装，却没有说明数量及交货时间，还应问什么？|应补充确认采购数量和交货要求。
客户说只用过一次而且消毒了，是否可以再次使用一次性针？|不可以，一次性纹身针不得重复使用。
无菌包装已经开裂，买家要求继续使用，客服如何回复？|不应继续使用，应更换包装完好且符合要求的无菌产品。
客户想定制自己的品牌，同时更改针径，需先确认哪些事项？|应确认产品规格（含针径）、包装设计及质量验收标准。
客户要求今天确认订单价格和库存，系统都没有记录，应该如何处理？|先核实价格与库存，不能编造报价或承诺未经确认的库存。
客户提供了设备型号，但是查不到对应适配资料，能确认可以使用吗？|不能直接确认，应先核实产品与该设备的兼容性。
A buyer needs needles for coloring a larger area. Which type could be considered?|M1 is a common Magnum type that can be considered for larger-area coloring; confirm the exact specifications.
Our logo artwork is ready, but the product specifications are missing. Can we confirm OEM production?|Not yet. Confirm product specifications, packaging design and quality acceptance criteria first.
客户需要一个具体的交货日，但还不知道生产周期和库存，怎么处理？|应先核实生产周期、库存和交货安排，再答复交货日期。
客户仅给出针数和针型，技术规格还缺少什么？|还需要确认针径、针尖规格和设备兼容性。'''

# 13条测试题：仅供本轮最终评估，不进入训练集或验证集。
TEST = '''买家把RL和RS当成同一个针型，怎样用一句话解释区别？|RL是Round Liner，主要用于线条勾勒；RS是Round Shader，通常用于小面积上色和打雾。
客户要大面积上色，同时特别询问弧形Magnum，应该介绍哪两种标识？|可以介绍常用于较大面积上色的M1，以及弧形排列的Magnum针型RM，再核对实际规格。
如果客户只报了设备型号和购买数量，采购针具还要确认哪些技术参数？|还应确认针型、针数、针径和针尖规格，并核实与该设备的兼容性。
买家说针具包装有洞但针没有使用过，是否还能当无菌针使用？|不能继续使用包装破损的无菌纹身针。
一次性针具能否仅限同一位客户再次使用？|不能，一次性纹身针不得重复使用。
客户提出贴牌生产，提供了规格和包装设计，但是未约定如何验收，下一步是什么？|应与客户确认质量验收标准，再核实生产及其他订单条件。
客户询问1000盒产品的单价和最早交付时间，但价格和生产计划都未核实，应该回答什么？|应先核实对应规格、数量的报价和生产周期，不能编造单价或承诺未确认的交付时间。
客户想下单但不确定针盒能不能装在自己的设备上，如何避免错误承诺？|请客户提供具体设备型号，并核实产品兼容性资料后再确认。
I need needles for lining, not shading. Which configuration should I ask about?|Ask about RL (Round Liner), which is mainly used for lining, and confirm the exact specifications.
What should I do if the sterile package arrives with a hole?|Do not use the sterile needle if its sterile packaging is damaged.
Can you confirm stock and a delivery date before checking your records?|No. Stock and delivery arrangements must be verified before making a commitment.
For a custom-brand order, we have agreed on the specifications but not the package design or inspection criteria. What is missing?|Confirm packaging design and quality acceptance criteria before finalizing the OEM requirements.
客户同时提供了针盒型号、规格和包装设计，却要求不用确认采购数量就报价，怎么处理？|应先确认采购数量并核实对应报价，不应给出未经确认的价格。'''


def parse(text):
    rows = []
    for i, line in enumerate(text.strip().splitlines(), 1):
        if line.count('|') != 1:
            raise ValueError(f'第{i}行分隔符错误')
        q, a = (x.strip() for x in line.split('|'))
        if not q or not a:
            raise ValueError(f'第{i}行存在空值')
        rows.append({'instruction': q, 'input': '', 'output': a})
    return rows


def normalized(text):
    text = unicodedata.normalize('NFKC', text).casefold()
    return re.sub(r'[\W_]+', '', text)


def validate(groups):
    expected = {'tattoo_train': 100, 'tattoo_val': 12, 'tattoo_test': 13}
    seen = {}
    for name, rows in groups.items():
        if len(rows) != expected[name]:
            raise ValueError(f'{name} 数量错误：{len(rows)}，应为{expected[name]}')
        for item in rows:
            if not isinstance(item, dict) or not all(isinstance(item.get(k), str) for k in ('instruction', 'input', 'output')):
                raise ValueError(f'{name} 字段格式错误')
            if not item['instruction'].strip() or not item['output'].strip():
                raise ValueError(f'{name} 存在空问题或答案')
            key = normalized(item['instruction'] + ' ' + item['input'])
            if not key or key in seen:
                raise ValueError(f'重复问题：{item["instruction"]}，集合：{seen.get(key)} / {name}')
            seen[key] = name


def main():
    if not SOURCE.is_file():
        raise SystemExit(f'找不到上一课的数据集：{SOURCE}')
    old = json.loads(SOURCE.read_text(encoding='utf-8-sig'))
    if not isinstance(old, list) or len(old) != 25:
        raise SystemExit('上一课数据集应恰好为25条，请先检查。')
    groups = {'tattoo_train': old + parse(TRAIN), 'tattoo_val': parse(VAL), 'tattoo_test': parse(TEST)}
    validate(groups)
    OUT.mkdir(parents=True, exist_ok=True)
    # 防止覆盖已经审核或修改过的实验数据。
    names = [name + '.json' for name in groups] + ['dataset_info.json', 'review.txt']
    if any((OUT / name).exists() for name in names):
        raise SystemExit(f'输出文件已存在，为保护数据，本次不覆盖：{OUT}')
    def write(name, obj):
        (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for name, rows in groups.items():
        write(name + '.json', rows)
        print(f'{name}: {len(rows)} 条')
    write('dataset_info.json', {name: {'file_name': name + '.json', 'formatting': 'alpaca', 'columns': {'prompt': 'instruction', 'query': 'input', 'response': 'output'}} for name in ('tattoo_train', 'tattoo_val')})
    review = ['教学示例，尚未经过企业人工审核。', '只检查格式及规范化后的重复问题，不代表事实正确或语义独立。', '训练、验证、测试共享行业知识，用于测量已知知识在新问法与组合情境中的表现。']
    for name, rows in groups.items():
        review.append('\n========== ' + name + ' ==========')
        for i, item in enumerate(rows, 1):
            review.append(f'{i}. 问：{item["instruction"]}\n答：{item["output"]}')
    (OUT / 'review.txt').write_text('\n'.join(review), encoding='utf-8')
    print('合计：125 条')
    print('格式与规范化重复问题检查：通过')
    print('人工事实审核：尚未完成')
    print('输出目录：', OUT)
    print('原始25条数据及V1模型未修改。')

if __name__ == '__main__':
    main()

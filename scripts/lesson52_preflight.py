# -*- coding: utf-8 -*-
"""Lesson 52: read-only preflight; does not train or modify existing files."""
import argparse
import hashlib
import importlib.metadata as md
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPECTED = {'tattoo_v3_train.json': 'e2a14e26e50566b89a38e0a82376a007cf6ae5c2f46fd77f9e8163edb5a6711f', 'tattoo_v3_val.json': '4468f9c3c0cfe2208f362430fdb6138ed8eda53241ea65636865c0708de950eb', 'tattoo_v3_test.json': '62390522fe4f5b4782afa84c3b1b79f0a12af823ccf193d67adcf07b427e6279', 'dataset_info.json': '90573b6a7ad28b24b242dcadc30b4f10af96610e9c58557814a2ec75ddc29755', 'manifest.json': 'e428cf70a890a0899b321edf94f3293884bd51d1dc31a2dd2a7bac99adad08a6'}
COUNTS = {"tattoo_v3_train.json":456,"tattoo_v3_val.json":60,"tattoo_v3_test.json":60}

def fail(message):
    raise SystemExit("停止：" + message)

def check_data(folder):
    loaded = {}
    for name, digest in EXPECTED.items():
        file = folder / name
        if not file.is_file():
            fail("缺少文件：" + str(file))
        raw = file.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            fail("文件哈希与第51课验收文件不同：" + name + "；先核查，不要直接训练。")
        loaded[name] = json.loads(raw.decode("utf-8-sig"))
    for name, count in COUNTS.items():
        rows = loaded[name]
        if len(rows) != count or any(
            set(r) != {"instruction","input","output"} or
            not all(isinstance(v,str) for v in r.values()) or
            not r["instruction"].strip() or not r["output"].strip()
            for r in rows):
            fail("格式或条数错误：" + name)
        print("PASS", name, count, "条，SHA256一致")
    info=loaded["dataset_info.json"]
    if set(info) != {"tattoo_v3_train","tattoo_v3_val"}:
        fail("训练配置注册异常")
    for name in ("train","val"):
        if info["tattoo_v3_"+name]["file_name"] != "tattoo_v3_"+name+".json":
            fail("数据集映射异常")
    print("PASS 训练配置没有注册测试集")
    return loaded

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data-dir",type=Path,default=ROOT/"03_dataset"/"V3"/"lesson51"/"approved")
    parser.add_argument("--files-only",action="store_true",help="仅验证数据，不检查GPU")
    args=parser.parse_args()
    rows=check_data(args.data_dir)
    if args.files_only:
        print("数据检查通过；未检查CUDA或训练环境。")
        return
    base=ROOT/"04_models"/"Qwen2.5-3B-Instruct"
    out=ROOT/"06_output"/"tattoo_lora_v3"
    cfg=ROOT/"05_training"/"lesson52_v3_qlora.yaml"
    for file in (base/"config.json",base/"tokenizer_config.json",cfg):
        if not file.is_file(): fail("缺少文件："+str(file))
    if not list(base.glob("*.safetensors")) and not list(base.glob("pytorch_model*.bin")):
        fail("找不到原始模型权重")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        fail("V3输出目录非空；不要覆盖已有实验："+str(out))
    cli=Path(sys.executable).parent/"llamafactory-cli"
    if not cli.is_file(): fail("当前虚拟环境没有llamafactory-cli")
    try:
        import torch
        import bitsandbytes
        import yaml
        from transformers import AutoTokenizer
        from llamafactory.hparams import get_train_args
    except Exception as e:
        fail("训练依赖导入失败："+repr(e))
    for pkg in ("torch","transformers","peft","bitsandbytes","llamafactory","accelerate","datasets"):
        try: print(pkg,md.version(pkg))
        except md.PackageNotFoundError: print(pkg,"版本元数据不可用")
    if not torch.cuda.is_available(): fail("CUDA不可用")
    if not torch.cuda.is_bf16_supported(): fail("当前CUDA环境不支持BF16")
    free,total=torch.cuda.mem_get_info()
    print("GPU:",torch.cuda.get_device_name(0))
    print("GPU可用显存：%.2f / %.2f GiB"%(free/2**30,total/2**30))
    if free < 12*2**30:
        fail("当前可用显存低于教学预检阈值12 GiB；关闭模型API及其他GPU任务后复查。此阈值不是实际训练显存保证。")
    config=yaml.safe_load(cfg.read_text(encoding="utf-8"))
    for key,value in {"model_name_or_path":str(base),"dataset_dir":str(args.data_dir),
                      "dataset":"tattoo_v3_train","eval_dataset":"tattoo_v3_val",
                      "output_dir":str(out),"overwrite_output_dir":False,
                      "cutoff_len":1024,"quantization_bit":4,"template":"qwen"}.items():
        if config.get(key)!=value: fail("配置与本次实验不一致："+key)
    if config.get("adapter_name_or_path") or config.get("resume_from_checkpoint"):
        fail("本次必须从原始基础模型独立训练")
    try:
        get_train_args(config)
    except Exception as e:
        fail("LLaMA Factory配置解析失败："+repr(e))
    print("PASS LLaMA Factory配置参数解析")
    tokenizer=AutoTokenizer.from_pretrained(str(base),local_files_only=True)
    for name in ("tattoo_v3_train.json","tattoo_v3_val.json"):
        sizes=[]
        for r in rows[name]:
            question=r["instruction"]+("\n"+r["input"] if r["input"] else "")
            ids=tokenizer.apply_chat_template(
                [{"role":"user","content":question},{"role":"assistant","content":r["output"]}],
                tokenize=True,add_generation_prompt=False)
            sizes.append(len(ids))
        print(name,"最大token数（Qwen原生chat模板估算）:",max(sizes))
        if max(sizes)>config["cutoff_len"]-32:
            fail("样本接近或超过截断长度，需复查实际训练模板")
    print("PASS 训练前检查完成；尚未加载完整模型或实际训练。")
    print("配置：",cfg)
    print("输出：",out)
    print("CLI：",cli)

if __name__=="__main__":
    main()

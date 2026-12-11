#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_moe_quant.py —— DeepSeek-V2-Lite 的 4bit 量化兼容性验证（Modal 云端版）

为什么必须是 Modal 版：
    你本地没有 GPU，这个检查必须在云端 GPU 上跑。
    Modal 会按需分配一张卡，跑完自动释放，只按秒计费。

用法（在 Codespaces 或能访问 api.modal.com 的机器上）：
    pip install modal
    modal setup                       # 一次性授权（浏览器点一下）
    modal run test_moe_quant.py       # 开始检查

成本：A10（24GB）约 $1.10/小时，本脚本约 10 分钟，花费约 $0.18。

判读结果：
    [OK]   量化覆盖正常 → 可以继续 QLoRA
    [WARN] MoE 专家层没量化全 → 换 A100-80GB 用 BF16，放弃 4bit
    [FAIL] 完全没有量化 → bitsandbytes 版本或加载参数有问题
"""

import modal

app = modal.App("specforge-moe-check")

# GPU 侧环境（只在云端安装，本地不装）
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.4.0",
        "transformers==4.44.2",
        "accelerate==0.33.0",
        "bitsandbytes==0.43.3",
        "sentencepiece",
        "protobuf",
        "huggingface_hub",
    )
)


@app.function(
    image=image,
    gpu="A10",              # 24GB，验证够用；要更快可改 "A100-80GB"
    timeout=1800,
    retries=1,
)
def check(model_id: str = "deepseek-ai/DeepSeek-V2-Lite-Chat"):
    import os
    import time

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    from torch.nn import Linear

    print("=" * 66)
    print("1. GPU 环境")
    print("=" * 66)
    if not torch.cuda.is_available():
        print("[!] 云端也没有 GPU，检查 Modal 的 gpu 参数")
        return {"status": "no_gpu"}
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"  GPU{i}: {p.name}  显存 {p.total_memory/1024**3:.1f} GB")

    print("\n" + "=" * 66)
    print("2. 加载模型（4bit NF4 + 双重量化）")
    print("=" * 66)
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb,
        device_map="auto",
        trust_remote_code=True,
    )
    load_s = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1024**3
    n_param = sum(p.numel() for p in model.parameters())
    print(f"  加载耗时   : {load_s:.1f}s")
    print(f"  参数量     : {n_param/1e9:.2f}B")
    print(f"  显存峰值   : {peak:.2f} GB")
    print(f"  权重 dtype : {next(model.parameters()).dtype}")

    print("\n" + "=" * 66)
    print("3. Linear 层量化统计")
    print("=" * 66)
    try:
        from bitsandbytes.nn import Linear4bit, Linear8bitLt
    except ImportError:
        return {"status": "no_bnb"}

    total = q4 = q8 = 0
    plain = []
    for name, mod in model.named_modules():
        if isinstance(mod, Linear4bit):
            total += 1
            q4 += 1
        elif isinstance(mod, Linear8bitLt):
            total += 1
            q8 += 1
        elif isinstance(mod, Linear):
            total += 1
            if len(plain) < 30:
                plain.append(f"{name}  {tuple(mod.weight.shape)}  {mod.weight.dtype}")

    print(f"  Linear 总数     : {total}")
    print(f"  已转 Linear4bit : {q4}")
    print(f"  已转 Linear8bit : {q8}")
    print(f"  仍是普通 Linear : {total - q4 - q8}")
    if plain:
        print("  未量化样例（前 30）:")
        for s in plain:
            print("    ", s)

    print("\n" + "=" * 66)
    print("4. MoE 专家层专项检查")
    print("=" * 66)
    m_layers = e_total = e_quant = 0
    e_sample = []
    for name, mod in model.named_modules():
        cls = type(mod).__name__
        if "MoE" in cls or "Expert" in cls:
            m_layers += 1
        if ".experts." in name and isinstance(mod, Linear):
            e_total += 1
            if isinstance(mod, Linear4bit):
                e_quant += 1
            elif len(e_sample) < 10:
                e_sample.append(f"{name}  {tuple(mod.weight.shape)}  {mod.weight.dtype}")

    print(f"  MoE 模块数       : {m_layers}")
    print(f"  专家 Linear 总数 : {e_total}")
    print(f"  已量化           : {e_quant}")
    ratio = (e_quant / e_total * 100) if e_total else 0
    print(f"  量化覆盖率       : {ratio:.1f}%")
    if e_sample:
        print("  未量化样例:")
        for s in e_sample:
            print("    ", s)

    print("\n" + "=" * 66)
    print("5. 前向推理验证")
    print("=" * 66)
    prompt = "用一句话说明什么是栈。"
    try:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True, return_tensors="pt",
        ).to(model.device)
    except Exception:
        ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)

    t0 = time.time()
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=32, do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
    gen_s = time.time() - t0
    n_out = out.shape[1] - ids.shape[1]
    text = tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
    print(f"  生成 {n_out} tokens，{gen_s:.1f}s（{n_out/gen_s:.1f} tok/s）")
    print(f"  输出: {text[:200]}")

    print("\n" + "=" * 66)
    print("结论")
    print("=" * 66)
    if q4 == 0:
        verdict = "FAIL"
        print("  [FAIL] 没有任何层被量化")
    elif e_total > 0 and e_quant < e_total * 0.9:
        verdict = "WARN"
        print("  [WARN] MoE 专家层量化不完整")
        print("         对策：改用 A100-80GB + BF16，放弃 4bit")
    else:
        verdict = "OK"
        print(f"  [OK] 量化正常（{q4}/{total}），MoE 专家层已量化")
    print(f"  显存峰值 {peak:.2f} GB")

    return {
        "status": verdict,
        "gpu": torch.cuda.get_device_name(0),
        "peak_gb": round(peak, 2),
        "linear_total": total,
        "linear_q4": q4,
        "expert_total": e_total,
        "expert_q4": e_quant,
    }


@app.local_entrypoint()
def main(model_id: str = "deepseek-ai/DeepSeek-V2-Lite-Chat"):
    r = check.remote(model_id)
    print("\n" + "=" * 66)
    print("返回结果:", r)
    print("=" * 66)

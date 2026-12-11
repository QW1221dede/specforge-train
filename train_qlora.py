#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_qlora.py —— DeepSeek-V2-Lite QLoRA 微调（Modal 云端版）

前置：先跑 test_moe_quant.py 确认 4bit 量化正常。

用法：
    # 1. 把语料上传到 Modal 的持久化卷（只需做一次，之后会一直保留）
    modal volume create specforge-data
    modal volume put specforge-data ./data/train.jsonl /train.jsonl

    # 2. 启动训练（A100-80GB，约 $2.50/小时）
    modal run train_qlora.py

    # 3. 训练完把 adapter 拉回本地
    modal volume get specforge-output ./lora_out

语料格式（JSONL，每行一条）：
    {"messages": [{"role": "user", "content": "..."},
                  {"role": "assistant", "content": "..."}]}

成本估算：
    A100-80GB $2.50/时；4500 步约 4-6 小时，约 $10-15。
    $30 免费额度够跑两轮。

显存估算（4bit 权重 8GB + LoRA + 激活）：
    seq 2048 / bs 1 / grad_accum 8 → 约 20-28 GB，A100 80GB 宽裕。
"""

import modal

app = modal.App("specforge-qlora")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.4.0",
        "transformers==4.44.2",
        "peft==0.12.0",
        "accelerate==0.33.0",
        "bitsandbytes==0.43.3",
        "datasets==2.20.0",
        "sentencepiece",
        "protobuf",
        "huggingface_hub",
    )
)

data_vol = modal.Volume.from_name("specforge-data", create_if_missing=True)
out_vol = modal.Volume.from_name("specforge-output", create_if_missing=True)

DATA_PATH = "/data/train.jsonl"
OUT_PATH = "/out"


@app.function(
    image=image,
    gpu="A100-80GB",        # 想省钱可改 "A100" (40GB)，但 seq 要降到 1024
    timeout=6 * 3600,       # 6 小时上限
    volumes={"/data": data_vol, "/out": out_vol},
)
def train(
    model_id: str = "deepseek-ai/DeepSeek-V2-Lite-Chat",
    max_seq_len: int = 2048,
    epochs: int = 2,
    lr: float = 2e-4,
    batch_size: int = 1,
    grad_accum: int = 8,
    lora_r: int = 16,
    lora_alpha: int = 32,
    max_steps: int = -1,     # >0 时限制步数，用于先跑小规模验证
):
    import json
    import os
    import time

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )

    # ---------- 1. 检查语料 ----------
    if not os.path.exists(DATA_PATH):
        print(f"[!] 找不到语料 {DATA_PATH}")
        print("    请先执行：modal volume put specforge-data ./train.jsonl /train.jsonl")
        return {"status": "no_data"}

    rows = []
    with open(DATA_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    print(f"[1] 语料 {len(rows)} 条")

    # ---------- 2. 加载模型 ----------
    print("[2] 加载 4bit 模型…")
    torch.cuda.reset_peak_memory_stats()
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=bnb, device_map="auto", trust_remote_code=True
    )
    model = prepare_model_for_kbit_training(model)
    print(f"    加载完成，显存 {torch.cuda.memory_allocated()/1024**3:.1f} GB")

    # ---------- 3. 挂 LoRA ----------
    # target_modules 必须覆盖 MoE 的专家层（gate/up/down），否则只有注意力被训练
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[3] 可训练参数 {trainable/1e6:.1f}M / 总量 {total/1e9:.2f}B "
          f"({trainable/total*100:.2f}%)")

    # ---------- 4. 构造数据集 ----------
    def to_ids(rec):
        msgs = rec.get("messages") or rec.get("conversations")
        if not msgs:
            return {"input_ids": [], "attention_mask": []}
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        enc = tokenizer(text, truncation=True, max_length=max_seq_len, padding=False)
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}

    ds = Dataset.from_list(rows).map(to_ids, remove_columns=None)
    ds = ds.filter(lambda x: len(x["input_ids"]) > 8)
    print(f"[4] 有效样本 {len(ds)} 条")

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    steps_per_epoch = max(1, len(ds) // (batch_size * grad_accum))
    total_steps = steps_per_epoch * epochs
    if max_steps > 0:
        total_steps = min(total_steps, max_steps)
    print(f"[5] 预计 {total_steps} 步（每轮 {steps_per_epoch} 步 × {epochs} 轮）")

    args = TrainingArguments(
        output_dir=os.path.join(OUT_PATH, "checkpoints"),
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=epochs,
        max_steps=max_steps if max_steps > 0 else -1,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        save_steps=200,
        save_total_limit=2,
        bf16=True,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        report_to=[],
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds,
        data_collator=collator,
    )

    print("[6] 开始训练…")
    t0 = time.time()
    trainer.train()
    dur = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1024**3

    final_dir = os.path.join(OUT_PATH, "lora_final")
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    out_vol.commit()

    print(f"[7] 完成：{dur/3600:.2f} 小时，显存峰值 {peak:.1f} GB")
    print(f"    adapter 已存到卷 specforge-output:{final_dir}")
    print(f"    本地取回：modal volume get specforge-output ./lora_out")
    return {"status": "ok", "hours": round(dur / 3600, 2), "peak_gb": round(peak, 1),
            "steps": total_steps}


@app.local_entrypoint()
def main(
    max_steps: int = -1,
    epochs: int = 2,
    max_seq_len: int = 2048,
    dry_run: bool = False,
):
    """dry_run=True 时只跑 20 步，用于验证链路是否通。"""
    if dry_run:
        print(">>> DRY RUN：只跑 20 步验证链路")
        r = train.remote(max_steps=20, epochs=1, max_seq_len=1024)
    else:
        r = train.remote(max_steps=max_steps, epochs=epochs, max_seq_len=max_seq_len)
    print("结果:", r)

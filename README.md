# specforge-train

DeepSeek-V2-Lite 的 QLoRA 微调，跑在 Modal 云端 GPU 上。

**为什么需要这个仓库：** 本机所在网络对 `modal.com` / `api.modal.com` 做了按域名的 TLS 重置，
本地没法直接提交任务。所以借 GitHub Codespaces（美国机器）当跳板：
代码在这里，执行在 Codespaces，算力在 Modal。

---

## 环境链路

```
GitHub Codespaces (美国, 免费 60 核时/月)
        │  modal run xxx.py     ← 只发 HTTP 请求，几百 KB
        ▼
Modal 云端 GPU (A100-80GB, $2.50/时, Starter 每月 $30 免费额度)
        │  真正的训练
        ▼
Modal Volume (持久化存储，存语料和 adapter)
```

本地不装 CUDA，不跑训练，不需要自己的服务器。

---

## 第一次使用

**1. 开 Codespaces**

仓库页 → `Code` → `Codespaces` → `Create codespace on main`。
容器会自动 `pip install -r requirements.txt`。

**2. 登录 Modal**

在 Codespaces 终端里：

```bash
modal setup
```

会给一个链接，点开授权即可。凭证存在 Codespaces 里，重开容器还在。

**3. 验证 4bit 量化能不能吃下 MoE（必做）**

```bash
modal run test_moe_quant.py
```

约 10 分钟、$0.18。这是整个方案唯一的未知数，务必先跑。

| 结果 | 含义 | 下一步 |
|---|---|---|
| `[OK]` | 量化正常，专家层已量化 | 继续第 4 步 |
| `[WARN]` | 专家层没量化全 | 改用 A100-80GB + BF16 |
| `[FAIL]` | 完全没量化 | 检查 bitsandbytes 版本 |

**4. 上传语料**

```bash
modal volume create specforge-data
modal volume put specforge-data ./train.jsonl /train.jsonl
```

JSONL 每行一条，格式：

```json
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

**5. 先跑 20 步验证链路**

```bash
modal run train_qlora.py --dry-run
```

花几分钟、不到 $0.5，确认数据加载、LoRA 挂载、梯度回传都正常。

**6. 正式训练**

```bash
modal run train_qlora.py --epochs 2
```

A100-80GB 约 $2.50/时。4500 步大约 4–6 小时，约 $10–15。

**7. 取回 adapter**

```bash
modal volume get specforge-output ./lora_out
```

---

## 关键参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--epochs` | 2 | 训练轮数 |
| `--max-steps` | -1 | 大于 0 时限制步数 |
| `--max-seq-len` | 2048 | 序列长度，40GB 卡建议降到 1024 |
| `--dry-run` | false | 只跑 20 步验证链路 |

LoRA 配置在 `train_qlora.py` 里：`r=16, alpha=32, dropout=0.05`，
`target_modules` 覆盖了 `q/k/v/o_proj` 和 **`gate/up/down_proj`**。
最后三个是 MoE 专家层的投影，**漏了它们等于只训了注意力，专家还是原样**。

---

## 费用速查

| GPU | 单价 | $30 可跑 |
|---|---|---|
| T4 | $0.59/时 | 50.8 小时 |
| A10 | $1.10/时 | 27.2 小时 |
| A100 40GB | $2.10/时 | 14.3 小时 |
| **A100 80GB** | **$2.50/时** | **12.0 小时** |
| H100 | $3.95/时 | 7.6 小时 |

建议分配：验证 $0.2 + dry run $0.5 + 正式训练 $10–15，一轮下来 $12–16，
**每月 $30 额度够跑两轮完整 SFT 还有余**。

---

## 备选：GitHub Actions

不想开 Codespaces 的话，用 Actions 也能提交：

1. 仓库 `Settings → Secrets and variables → Actions` 添加
   `MODAL_TOKEN_ID` 和 `MODAL_TOKEN_SECRET`（本机 `modal token new` 可生成）
2. `Actions` 标签页 → 选 `Submit Modal Job` → `Run workflow`

缺点是看不到实时日志，调试不如 Codespaces。

---

## 常见问题

**Q: 本地能直接 `modal run` 吗？**
不能，`api.modal.com` 被重置。必须在 Codespaces 或 Actions 里跑。

**Q: 训练中断了怎么办？**
Modal Volume 里的 checkpoint 会保留（`/out/checkpoints`），重新提交时把
`train_qlora.py` 里的 `resume_from_checkpoint` 指过去即可。

**Q: 语料有敏感内容，放 Modal 安全吗？**
Modal 的容器是隔离的，但数据在对方存储上。敏感语料建议先做脱敏。

**Q: 为什么不用 A100 40GB 省钱？**
40GB 跑 seq 2048 比较紧张，要降到 1024。先跑 `test_moe_quant.py` 看峰值显存再定。

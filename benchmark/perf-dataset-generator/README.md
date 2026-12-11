# 性能测试数据集生成工具 (`gen_perf_dataset.py`)

一个用于生成**随机长度正态分布**性能测试数据集的 Python 脚本，特别适合大模型（LLM）推理压测与 KV / Prefix Cache 命中率基准测试（如 SGLang、vLLM、EvalScope、AISBench 等场景）。

默认字符模式**零第三方依赖**（仅使用 Python 3 标准库）；传入 `--tokenizer` 时按需加载 `transformers` 或 `tiktoken`，实现精确 Token 级长度与前缀对齐控制。

---

## 核心特性

- **截断正态分布与自动边界换算**：
  - 支持指定平均长度 `--mean-len`、最大长度 `--max-len`、最小长度 `--min-len` 和标准差 `--std`。
  - 仅指定 `--max-len` 时自动对称换算最小长度：$\text{min} = \max(1, \text{round}(2 \times \text{mean} - \text{max}))$；仅指定 `--min-len` 时自动对称换算最大长度：$\text{max} = \text{round}(2 \times \text{mean} - \text{min})$。
  - 未指定 `--std` 时按 $3\sigma$ 原则自动推算：$\sigma = \max(\text{max} - \text{mean},\ \text{mean} - \text{min}) / 3$。
  - 采用**截断正态采样**（拒绝采样 + 逆 CDF 精确回退），避免直接 clamp 导致边界尖峰堆积。
- **可选输出长度分布（OSL）**：支持以同样规则生成每条样本的目标输出长度 `--output-mean-len` 等，便于大模型输入/输出联合压测。
- **双单位长度控制（字符 / Token）**：
  - 默认按**字符数**精确生成，速度快、无依赖。
  - 传入 `--tokenizer`（HuggingFace 模型名/本地路径，或 `tiktoken:<encoding>`）时按**精确 Token 数**生成，内置 BPE 边界合并防护与多字节 UTF-8 安全切分，确保拼接后的前缀 Token ID 严格一致。
- **前缀共享 Prefix Cache 建模**：
  - 通过 `--cache-hit-rate` 控制每条请求前 $r\%$ 共享公共前缀、后 $(1-r)\%$ 为唯一后缀；后缀起始位置使用当前字符集进行确定性去碰撞编码，避免跨样本偶然前缀重合。
  - 支持多前缀分组（`--prefix-groups`）、分组热点分布（`uniform` / `zipf`）、KV Cache Block 对齐（`--block-size`）及输出顺序控制（`shuffle` / `grouped` / `interleaved`）。
- **字符集与真实词表模式**：
  - 内置 7 种字符级预设与 4 种真实词表预设（避免纯随机单字符导致 tokenizer 压缩率失真），同时支持自定义字符 `--custom-chars` 与外部词表 `--vocab-file`。
- **多进程并发与流式落盘（适合 64K–128K 超长上下文）**：
  - 支持 `-w / --workers` 多进程并发生成（默认 `0` 自动按数据规模与 CPU 核数决策；`1` 为单进程）；每条样本使用独立确定性子种子，**无论单进程还是多进程，相同 `--seed` 产出字节级完全一致**。
  - 母前缀仅在主进程构建一次，Worker 只并发生成唯一后缀，主进程拼接后**流式写入磁盘**（`jsonl`/`sharegpt`/`csv`），大幅降低内存峰值与 IPC 开销。
  - Token 模式采用**升序单遍增量前缀索引** + **尾部 16-token 锚点 BPE 校验**，无需对整条超长前缀重复编解码。
- **多导出格式与自动校验报告**：
  - 支持 `jsonl`、`sharegpt`（直接适配 vLLM / SGLang `bench_serving`）、`csv`。
  - 支持 `--seed` 复现，生成后内置**压缩前缀树（Radix Tree）**实测冷启动命中率并输出完整分位数统计摘要（可选 `--stats-json` 导出）。

---

## 环境要求

- **Python 3.8+**
- 字符模式：无需安装任何第三方库。
- Token 模式（仅在使用 `--tokenizer` 时按需安装）：
  ```bash
  # 使用 HuggingFace Tokenizer
  pip install transformers

  # 或使用 tiktoken
  pip install tiktoken
  ```

---

## 快速开始

### 1. 基础用法（字符模式，JSONL 输出）

生成 500 条英文词表样本，平均长度 500 字符、最大 800 字符（自动换算最小 200、标准差 100），目标输出长度均值 128、最小 64（自动换算最大 192），Prefix Cache 命中率 60%、分 4 组前缀：

```bash
python gen_perf_dataset.py \
  -n 500 \
  --mean-len 500 --max-len 800 \
  --output-mean-len 128 --output-min-len 64 \
  --cache-hit-rate 0.6 --prefix-groups 4 \
  --charset en_words --seed 42 \
  -o perf_500.jsonl --stats-json perf_500_stats.json
```

> Windows PowerShell 中将行尾续行符 `\` 替换为反引号 `` ` `` 即可。

### 2. LLM 精确 Token 模式 + ShareGPT 格式（适配 vLLM / SGLang）

生成 1000 条中文词表样本，按指定模型 Tokenizer 精确控制输入 Token（均值 2048，最大 3072）与输出 Token（均值 256，最大 512），70% 前缀共享，8 组 Zipf 热点前缀，按 16 Token KV Block 对齐：

```bash
python gen_perf_dataset.py \
  -n 1000 \
  --mean-len 2048 --max-len 3072 \
  --output-mean-len 256 --output-max-len 512 \
  --cache-hit-rate 0.7 --prefix-groups 8 --prefix-group-dist zipf --block-size 16 \
  --charset zh_words \
  --tokenizer Qwen/Qwen2.5-7B-Instruct \
  -f sharegpt -o sharegpt_bench.json
```

使用 `tiktoken` 编码器：

```bash
python gen_perf_dataset.py \
  -n 200 --mean-len 1024 --min-len 512 \
  --cache-hit-rate 0.5 --charset code_words \
  --tokenizer tiktoken:cl100k_base \
  -o code_1k.jsonl
```

### 3. 自定义字符集 / 外部词表 + CSV 导出

```bash
# 自定义字符集
python gen_perf_dataset.py \
  -n 200 --mean-len 256 --min-len 128 \
  --cache-hit-rate 0.5 --custom-chars "ABCDEF0123456789" \
  -f csv -o hex_bench.csv

# 外部词表文件（每行一个词或空白分隔）
python gen_perf_dataset.py \
  -n 200 --mean-len 512 --max-len 768 \
  --cache-hit-rate 0.4 --vocab-file my_vocab.txt \
  -o custom_vocab.jsonl
```

---

## 参数说明

### 输入长度分布（截断正态）

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `-n`, `--num-samples` | `100` | 生成的数据条数 |
| `--mean-len` | **必填** | 目标平均输入长度（字符数或 Token 数） |
| `--max-len` | `None` | 最大输入长度；未传 `--min-len` 时自动对称换算 |
| `--min-len` | `None` | 最小输入长度；未传 `--max-len` 时自动对称换算 |
| `--std` | `None` | 标准差；未传时按 $3\sigma$ 规则自动推导 |

### 输出长度分布（可选）

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--output-mean-len` | `None` | 目标平均输出长度（传入此项即启用输出长度生成） |
| `--output-max-len` | `None` | 最大输出长度（缺最小自动换算） |
| `--output-min-len` | `None` | 最小输出长度（缺最大自动换算） |
| `--output-std` | `None` | 输出长度标准差（未传按 $3\sigma$ 自动推导） |

### Prefix Cache 模拟

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--cache-hit-rate` | `0.0` | 目标前缀共享比例，范围 `[0.0, 1.0]` |
| `--prefix-groups` | `1` | 独立共享前缀的分组数（模拟多业务 / 多 System Prompt） |
| `--prefix-group-dist` | `uniform` | 分组分配策略：`uniform`（均匀）或 `zipf`（热点幂律分布） |
| `--block-size` | `1` | KV Cache Block 对齐粒度（如 `16`、`64`） |
| `--order` | `shuffle` | 样本输出顺序：`shuffle`（随机打乱）、`grouped`（按组聚集）、`interleaved`（轮询交替） |

### 字符集、词表与分词器

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--charset` | `en_words` | 内置字符集或词表预设（见下表） |
| `--custom-chars` | `None` | 自定义字符集字符串（覆盖 `--charset`） |
| `--vocab-file` | `None` | 自定义词表文件路径（覆盖 `--charset`） |
| `--tokenizer` | `None` | 启用 Token 精确模式：HuggingFace 模型名/本地路径，或 `tiktoken:<encoding>` |

**内置 `--charset` 预设：**

- **词表级（推荐用于 LLM 压测，更贴近真实分词压缩率）**：
  - `en_words`：常用英文单词（空格分隔）
  - `zh_words`：常用中文词组（技术与通用词汇）
  - `mixed_words`：中英混合词表
  - `code_words`：常见代码关键字与标识符
- **字符级**：
  - `ascii`：ASCII 字母 + 数字 + 标点 + 空格
  - `alnum`：ASCII 字母 + 数字
  - `alpha`：ASCII 字母
  - `digits`：数字 `0-9`
  - `zh`：常用现代汉字
  - `mixed`：常用汉字 + ASCII 字母数字 + 空格
  - `code`：代码常用字符集

### 输出、并发与可复现性

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `-o`, `--output` | `dataset.jsonl` | 输出文件路径 |
| `-f`, `--format` | `jsonl` | 输出格式：`jsonl` / `sharegpt` / `csv` |
| `-w`, `--workers` | `0` | 并发工作进程数（`0` 为按负载自动决策，`1` 为单进程） |
| `--seed` | `42` | 随机种子（相同参数与种子保证字节级完全复现，与 `--workers` 无关） |
| `--stats-json` | `None` | 可选，将分布与缓存校验统计保存为 JSON 文件 |
| `--quiet` | `False` | 静默模式，不在终端打印统计摘要与进度 |

---

## 输出格式示例

### JSONL (`-f jsonl`)

每行一条 JSON 记录（未配置 `--output-mean-len` 时不包含 `output_len` 字段）：

```json
{"id": 0, "prompt": "...", "input_len": 512, "prefix_len": 307, "suffix_len": 205, "prefix_group": 2, "unit": "char", "output_len": 128}
```

### ShareGPT (`-f sharegpt`)

标准 ShareGPT JSON 数组，可直接配合 vLLM / SGLang `bench_serving --dataset-name sharegpt` 使用：

```json
[
  {
    "id": "0",
    "conversations": [
      {"from": "human", "value": "..."},
      {"from": "gpt", "value": "..."}
    ],
    "metadata": {
      "input_len": 512,
      "prefix_len": 307,
      "prefix_group": 2,
      "unit": "char",
      "output_len": 128
    }
  }
]
```

> 当配置了 `--output-mean-len` 时，`gpt` 轮次内容会按对应 `output_len` 生成；未配置时填入占位文本 `"OK"`。

### CSV (`-f csv`)

UTF-8 编码标准 CSV，表头为：`id,prompt,input_len,prefix_len,suffix_len,prefix_group,unit`（启用输出长度时额外包含 `output_len`）。

---

## 统计摘要说明

脚本每次生成完成后会打印统计报告，例如：

```text
================ Dataset Generation Summary ================
Output File   : perf_500.jsonl (jsonl)
Samples       : 500 | Unit: char
Charset/Vocab : en_words (word-level) | Seed: 42
Performance   : 0.915s (546.4 samples/s, workers=4)

[Input Length Distribution]
  Target Spec : mean=500.0, min=200 (auto), max=800, std=100.00 (auto)
  Actual      : mean=503.33, std=95.82, min=220, max=758
  Percentiles : P50=505.5, P90=621.0, P95=657.0, P99=720.04 (total=251663 chars)

[Prefix Cache Verification]
  Groups      : 4 (active=4, dist=uniform, order=shuffle, block_size=1)
  Target Rate : 60.00%
  Steady-State: 60.00% (shared prefix ratio)
  Cold-Start  : 59.31% (Radix Tree sim, raw LCP=59.31%)
============================================================
```

- **Steady-State**：稳态共享前缀比例（$\sum \text{prefix\_len} / \sum \text{input\_len}$），对应缓存预热后的理论命中率。
- **Cold-Start**：按输出顺序将全部请求依次插入压缩前缀树（Radix Tree）模拟得到的**冷启动实测命中率**；当 `--block-size > 1` 时会按块向下对齐统计。每组前缀首次出现会产生冷启动未命中，因此略低于稳态值属于正常现象。

# FlashAttention 非分页 `out=` 原地写回契约复现工具 (`flash_attn_out_repro.py`)

用于最小复现并定责 **非分页变长 FlashAttention（`flash_attn_varlen_func(..., out=target)`）的调用契约缺陷**：判断算子在传入预分配 `out` 缓冲区时，究竟是**计算本身有精度错误**，还是**高层 Python 包装层静默丢弃了 `out` 参数导致未原地写回**。

## 问题背景

在推理引擎（如 vLLM）中部署双向编码器/重排模型（例如社区公开的 `BAAI/bge-reranker-v2-m3`，`causal=False`、`block_table=None`）时，外层统一注意力入口（如 `unified_attention_with_output`）通常预先分配好输出缓冲区 `output`，以 `out=output` 传给后端并**丢弃函数返回值**，依赖后端原地写入该缓冲区。

如果底层某版 `flash_attn_varlen_func` 的非分页分支未把 `out` 转发给原生 C++/pybind 内核（实际传了 `None`），会出现非常隐蔽的症状：

- 原生内核自己新分配张量并算出了**完全正确的结果**（因此直接取返回值的框架如 Transformers 表现正常）；
- 但调用方预分配的 `out` 缓冲区**一个元素也没被写入**，保留未初始化内存内容，导致 `/score`、`/v1/rerank` 分数聚集或乱序。

## 复现原理（三路径对照）

脚本在 CPU 上构造逐比特确定的 BF16/FP16 `Q/K/V` 张量（支持输出 `input_sha256` 跨平台比对），并算出精确的 **CPU FP32 逐序列注意力参考值**。随后对每条路径先把调用方缓冲区 `target` 全部预填为 `NaN`，依次执行三组对照：

| 路径 | 调用方式 | 检验目标 |
| --- | --- | --- |
| `wrapper_out` | `flash_attn_varlen_func(..., out=target)` | 检验高层 Python 包装层是否真正原地写入 `target` |
| `native_none` | `varlen_fwd(..., out=None)` | 模拟包装层丢弃 `out` 的基线行为（预期 `written=0, aliases_out=False`） |
| `native_out` | `varlen_fwd(..., out=target)` | 直接调用底层 C++/pybind 内核，验证内核本身是否支持原地写回（预期 `written=total, aliases_out=True`） |

若 `native_out` 全部写入且误差达标，而 `wrapper_out` 的 `written == 0`（`wrapper_drops_out: true`），即可一锤定音：**底层内核计算与写回均正常，缺陷位于 Python 包装层未转发 `out` 参数（或调用层未承接返回张量）**。

## 快速开始

### 1. 在海光 DCU 容器内复现（默认最小用例：2 条序列长度 `1,2`、1 头、64 维、BF16、`causal=False`）

```bash
python flash_attn_out_repro.py dcu
# 也兼容别名：python flash_attn_out_repro.py hcu
```

### 2. 在 NVIDIA CUDA（vLLM 镜像）内对照复现

```bash
python flash_attn_out_repro.py cuda
# 也兼容别名：python flash_attn_out_repro.py nv
```

### 3. 自定义变长序列、头数与因果模式

例如模拟真实重排请求中两条长度 `10` 和 `43`、16 头、64 维的双向注意力输入：

```bash
python flash_attn_out_repro.py dcu --seqlens 10,43 --heads 16 --head-dim 64 --dtype bf16
```

### 4. 无 GPU 环境的 CPU 自检

验证确定性输入构造与 CPU FP32 参考注意力计算：

```bash
python flash_attn_out_repro.py --cpu-self-check
```

## 参数说明

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `backend` | 必填（除非 `--cpu-self-check`） | 目标后端：`dcu`（别名 `hcu`）或 `cuda`（别名 `nv`） |
| `--seqlens` | `1,2` | 逗号分隔的变长序列长度列表 |
| `--heads` | `1` | 注意力头数 |
| `--head-dim` | `64` | 单头维度 |
| `--dtype` | `bf16` | 输入精度：`bf16` 或 `fp16` |
| `--causal` | `False` | 是否开启因果掩码（双向编码器保持默认关闭） |
| `--softmax-scale` | `1 / sqrt(head_dim)` | 自定义 softmax 缩放因子（64 维默认 `0.125`） |
| `--atol` | `0.01` | 与 CPU FP32 参考结果的最大绝对误差断言阈值 |
| `--fa-version` | `2` | CUDA 分支传给 `vllm_flash_attn` 的版本号 |
| `--no-assert` | `False` | 即使断言不通过也打印完整 JSON 报告而不中止 |
| `--cpu-self-check` | `False` | 仅运行 CPU 参考实现自检（不调用加速卡） |

## 典型对照结果解读

默认参数（`--seqlens 1,2 --heads 1 --head-dim 64 --dtype bf16`，总计 `3 × 1 × 64 = 192` 个元素）下，存在该缺陷的 DCU `flash_attn` 版本与正常 CUDA 环境的典型对比如下：

| 环境与路径 | `written / total` | `aliases_out` | `caller_out_head`（前 6 项） | `returned_head`（前 6 项） |
| --- | :---: | :---: | --- | --- |
| 存在缺陷的 DCU `wrapper_out` | **0 / 192** | `false` | `["nan", "nan", "nan", "nan", "nan", "nan"]` | `[-0.03125, 0.234375, 0.5, -0.75, -0.484375, -0.046875]` |
| NVIDIA CUDA（如 L20）`wrapper_out` | **192 / 192** | `true` | `[-0.03125, 0.234375, 0.5, -0.75, -0.484375, -0.046875]` | `[-0.03125, 0.234375, 0.5, -0.75, -0.484375, -0.046875]` |
| 同台 DCU `native_out` | **192 / 192** | `true` | `[-0.03125, 0.234375, 0.5, -0.75, -0.484375, -0.046875]` | `[-0.03125, 0.234375, 0.5, -0.75, -0.484375, -0.046875]` |

**结论与修复方向**：

- **接口层修复（根治）**：在 `flash_attn_varlen_func` 非分页分支中将 `out` 正确透传到底层 `varlen_fwd`，与上游 CUDA 实现保持一致。
- **调用方兜底（推理框架侧防御）**：编码器注意力适配层接收 `flash_attn_varlen_func` 返回值；若返回张量与预分配 `output` 地址不同（`result.data_ptr() != output.data_ptr()`），执行 `output.copy_(result)` 写回。

# dcu-test-tools

面向海光 DCU（兼容 ROCm / NVIDIA CUDA 对照环境）的大模型推理**测试工具存档与复用仓库**。

按场景分类归档日常推理压测、系统/驱动内存诊断与算子调用契约复现脚本，所有工具均坚持**自包含、可配置、可复现、可直接拷入容器运行**的原则，并配有独立说明文档与离线自检测试。

## 工具总览

| 目录 | 工具 | 分类 | 运行依赖 | 离线单测 | 用途 |
| --- | --- | --- | --- | :---: | --- |
| [`benchmark/perf-dataset-generator/`](benchmark/perf-dataset-generator) | `gen_perf_dataset.py` | 性能压测 | Python >= 3.8（字符模式零依赖；Token 模式按需 `transformers` / `tiktoken`） | ✅ | 生成截断正态分布长度 + 可控 Prefix Cache 命中率的 LLM 压测数据集（支持 `jsonl` / `sharegpt` / `csv`） |
| [`diagnostics/pinned-memory-probe/`](diagnostics/pinned-memory-probe) | `pinned_memory_probe.py` | 系统/内存诊断 | 仅环境勘察零依赖；锁页压测需 `torch` + DCU/CUDA | ✅ | 多进程并发锁页内存（Pinned Host Memory）上限探测，分层定位 `memlock` / cgroup / TTM / KFD 限额导致的 OOM |
| [`operators/flash-attn-out-repro/`](operators/flash-attn-out-repro) | `flash_attn_out_repro.py` | 算子契约复现 | `torch` + `flash_attn`（DCU）或 `vllm_flash_attn`（CUDA） | ✅ | 最小复现非分页 `flash_attn_varlen_func(..., out=target)` 原地写回契约问题，三路径对照定位包装层与底层算子归责 |

## 按场景快速导航

| 你遇到的问题 / 任务 | 推荐工具 | 常用入口命令 |
| --- | --- | --- |
| 需要构造可控长度分布与 Prefix Cache 命中率的 vLLM / SGLang 压测集 | [`perf-dataset-generator`](benchmark/perf-dataset-generator/README.md) | `python benchmark/perf-dataset-generator/gen_perf_dataset.py -n 1000 --mean-len 2048 --max-len 3072 --cache-hit-rate 0.7 -f sharegpt -o bench.json` |
| 多卡推理启用 CPU Offload 或大块 pinned buffer 启动报 `hipErrorOutOfMemory` / `CUDA out of memory` | [`pinned-memory-probe`](diagnostics/pinned-memory-probe/README.md) | `python diagnostics/pinned-memory-probe/pinned_memory_probe.py --workers 4 --chunks 128 --chunk-mb 256` |
| 双向 Encoder（如 `BAAI/bge-reranker-v2-m3`）走 `FLASH_ATTN` 分数异常，怀疑 `out=` 缓冲区未写回 | [`flash-attn-out-repro`](operators/flash-attn-out-repro/README.md) | `python operators/flash-attn-out-repro/flash_attn_out_repro.py dcu` |

## 仓库目录结构

```text
dcu-test-tools/
├── benchmark/                    # 性能压测与数据集构造
│   └── perf-dataset-generator/
├── diagnostics/                  # 系统、驱动、显存与锁页内存诊断
│   └── pinned-memory-probe/
├── operators/                    # 算子数值精度与调用契约最小复现
│   └── flash-attn-out-repro/
└── tests/                        # 离线单元测试与仓库自检
    └── test_tools.py
```

## 离线自检

仓库内置离线单元测试（无需 DCU/GPU 与网络），用于校验核心 CLI、算法确定性、参数边界和脚本语法：

```bash
python -m unittest discover -s tests -v
```

## 新增工具约定

后续向本仓库补充新工具时，请遵循以下约定以保持长期可复用性：

1. **按职责归类**：放入 `benchmark/`、`diagnostics/`、`operators/`（或新增清晰的顶层分类目录），每个工具使用独立子目录，包含可执行脚本与配套 `README.md`。
2. **默认零硬编码与最小依赖**：优先使用 Python 标准库；涉及具体硬件/框架的脚本应把卡号、并发数、形状、精度等参数命令行化，并尽量提供 `--probe-only` 或 CPU 校验模式。
3. **公开仓库脱敏规范**：禁止提交内网 IP、私有镜像仓库地址、凭据/Token、内部主机名或未公开发布的硬件/模型代号；文档示例统一采用社区公开模型（如 `Qwen/Qwen2.5-7B-Instruct`、`BAAI/bge-reranker-v2-m3`）与通用硬件描述。
4. **统一 LF 行尾符**：`.py` / `.sh` / `.md` 统一使用 LF，便于直接复制到 Linux 容器运行。

## License

[MIT](LICENSE)

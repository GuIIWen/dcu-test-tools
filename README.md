# dcu-test-tools

> **开跑前拦住测错的问题，跑完告诉我这次提速能不能信、还缺哪一轮。**

面向海光 DCU（兼容 ROCm / NVIDIA CUDA 对照环境）的大模型推理**实验评测门禁与离线诊断工具集**。

核心本地工作流坚持 **Python 3.8+ 纯标准库零依赖**，直接对接标准 `vllm bench serve` / `sglang.bench_serving` 明细输出（同时提供轻量旁路记录器供自定义流式脚本接入）；远端采集与诊断脚本均保持**单文件自包含、可直接拷入容器运行**。

## 日常 3 步主流程（完整可复现 2 轮 A/B 对比）

### 第 1 步：开跑前冻结基线与候选计划（`plan`）

```bash
# 1a. 冻结基线实验（定义核心问题、目标最小上下文、冷缓存与主指标）
python dcu_tools.py plan exp-a --single-run-baseline \
  --question "验证 FP8 KV Cache 在 32K 长上下文下能否稳定提升输出吞吐" \
  --purpose target --min-context-length 32768 --cache-mode cold \
  --workload-hash "sha256:dataset-v1" \
  --primary-metric output_token_throughput --window full --confirm

# 1b. 冻结候选实验：自动继承 exp-a 的负载、缓存模式、上下文门槛与主指标，无需重复敲参数
python dcu_tools.py plan exp-b --from exp-a \
  --question "候选方案 B（FP8 KV Cache）相比基线 A 能否稳定提速" --confirm
```

> **推荐（开跑前硬预检）**：上卡前用一条命令检查磁盘/KFD/CPU 边界（默认自动加载内置 `generic_rules.v1.json`，私有包用 `--extra-rules` 追加）：
> ```bash
> python dcu_tools.py collect-env --mode preflight --work-dir /work --out env_preflight.json
> python dcu_tools.py preflight exp-b --env env_preflight.json
> ```

### 第 2 步：执行并导入压测（`run` 一键包装 或 `import-bench --evidence-dir`）

**方式 A（推荐一键包装 `run`）**：自动在压测前后抓 `/metrics`、后台按 1Hz 采样宿主机 + 单进程线程级 CPU（`/proc/<pid>/task/*`，不含独立多进程 worker）与 cgroup 遥测、抓取窗内 `env_runtime.json` 并完成导入审计（默认正式获胜门槛要求至少 **2 轮同向有效配对** 且中位变化 `>= 1.0%`；正式单因素对比时基线与候选须保持同镜像，除非在计划中显式声明 `intended_variables`）：

```bash
# 基线两轮（A01 / A02）与候选两轮（B01 / B02）各一条命令完成（以 A01 / B01 为例，按同法各跑第二轮 A02 / B02）
python dcu_tools.py run exp-a A01 --metrics-url http://127.0.0.1:8000/metrics \
  --server-log server_a.log --image-digest sha256:img-v1 -- \
  vllm bench serve --model Qwen/Qwen2.5-7B-Instruct --save-result --save-detailed --result-filename a01.json

python dcu_tools.py run exp-b B01 --metrics-url http://127.0.0.1:8000/metrics \
  --server-log server_b.log --image-digest sha256:img-v1 -- \
  vllm bench serve --model Qwen/Qwen2.5-7B-Instruct --save-result --save-detailed --result-filename b01.json
```

**方式 B（离线批量导入 `import-bench --evidence-dir`）**：如果已在远端跑完压测，把以下约定命名的证据文件放进同一目录即可一条命令自动发现并导入（跨时区导入可显式传 `--date-tz +08:00`）：
- 压测明细（按优先顺序自动匹配其一）：`bench.json`、`bench.jsonl`、`result.json`、`vllm.json`、`sglang.jsonl`、`requests_log.jsonl`
- 附加运行期证据（按存在情况自动加载）：`metrics_before.prom`/`.txt`、`metrics_after.prom`/`.txt`、`server.log`、`env_runtime.json`、`cpu_telemetry.csv`

```bash
python dcu_tools.py import-bench exp-a A01 --evidence-dir ./ev_a01
python dcu_tools.py import-bench exp-a A02 --evidence-dir ./ev_a02
python dcu_tools.py import-bench exp-b B01 --evidence-dir ./ev_b01
python dcu_tools.py import-bench exp-b B02 --evidence-dir ./ev_b02
```

### 第 3 步：自动配对并输出首屏可信度结论（`report`）

```bash
# 自动按序配对 (A01, B01) 与 (A02, B02)，支持重复运行幂等查看
python dcu_tools.py report exp-b
```

首屏结论（`comparison.md`）直接回答“能不能信、为什么、最小补测是什么”：

```markdown
# 正式比较成立：候选方案 B 稳定胜出（有效配对 2/2，中位变化 +11.73%）。

## 主指标
- `output_token_throughput`（窗口：`full`，聚合方式：valid pairs 中位数）

## 已观测配对
- `A01 → B01`: `+11.11%` — 有效
- `A02 → B02`: `+12.36%` — 有效

## 正式结论
- 断言状态：通过（PASS）
- 可比性裁决：符合目标场景正式比较条件
- 有效配对：`2 / 2`（门槛：`>= 2` 且中位差值 `>= 1.0%`）
- 正式单因素排名：**入选**

## 原始证据
- `comparisons/exp-a--exp-b-2p-<hash>/comparison.json`
- `comparisons/exp-a--exp-b-2p-<hash>/members.json`
```

自定义流式压测脚本可直接复用纯标准库 `dcu_test_tools.raw_recorder`（`RawInputRecorder` + `AsyncLoopLagProbe`）记录 `submitted.jsonl` / `requests.jsonl` / `events.jsonl`，在 `audit` 中复算精确 `20%–80%` 稳态吞吐。

### 统一 CLI 退出码

| 退出码 | 含义 | 适用场景 |
| :-: | :--- | :--- |
| `0` | `READY` / `PASS` | 计划检查通过、预检通过、正式 A/B 对比成立 |
| `1` | `FAIL` / 错误 | 已证实的关键断言失败（如冷缓存污染、未达上下文门槛）或参数/文件错误 |
| `2` | `NEEDS_CLARIFICATION` / `INCONCLUSIVE` | 计划缺少必答项、证据不足或未达稳定性门槛（单轮/方向冲突/低于阈值） |
| `3` | `BLOCKED` | 硬阻断（基线拓扑错配、静默降级、预检规则阻断、轮数不匹配） |
| `4` | `CONFLICT` | 不可变计划或已冻结轮次/输入摘要冲突 |

## 工具总览

| 路径 | 工具 | 分类 | 运行依赖 | 离线单测 | 用途 |
| --- | --- | --- | --- | :---: | --- |
| [`dcu_tools.py`](dcu_tools.py) | `dcu_tools.py` | 评测主工作流 | Python >= 3.8 纯标准库 | ✅ | 统一 CLI：`plan` / `run` / `import-bench` / `report` / `collect-env` / `preflight` / `compare` / `audit` |
| [`diagnostics/collect-env/`](diagnostics/collect-env/README.md) | `collect_env.py` | 远端环境采集 | Python >= 3.6 纯标准库（单文件零依赖） | ✅ | 白名单脱敏采集主机/CPU 边界/KFD/磁盘多卷/RDMA/`hy-smi` 驱动与锁频/1Hz 宿主+进程线程 CPU 遥测（支持 `--mock-root`） |
| [`benchmark/perf-dataset-generator/`](benchmark/perf-dataset-generator/README.md) | `gen_perf_dataset.py` | 性能压测 | Python >= 3.8（字符模式零依赖；Token 模式按需 `transformers` / `tiktoken`） | ✅ | 生成截断正态分布长度 + 可控 Prefix Cache 命中率的 LLM 压测数据集（支持 `jsonl` / `sharegpt` / `csv`） |
| [`diagnostics/pinned-memory-probe/`](diagnostics/pinned-memory-probe/README.md) | `pinned_memory_probe.py` | 系统/内存诊断 | 仅环境勘察零依赖；锁页压测需 `torch` + DCU/CUDA | ✅ | 多进程并发锁页内存（Pinned Host Memory）上限探测，分层定位 `memlock` / cgroup / TTM / KFD 限额导致的 OOM |
| [`operators/flash-attn-out-repro/`](operators/flash-attn-out-repro/README.md) | `flash_attn_out_repro.py` | 算子契约复现 | `torch` + `flash_attn`（DCU）或 `vllm_flash_attn`（CUDA） | ✅ | 最小复现非分页 `flash_attn_varlen_func(..., out=target)` 原地写回契约问题，三路径对照定位包装层与底层算子归责 |

## 离线自检

核心纯标准库测试与完整测试套件（含可选 `torch` 用例）均可在无卡无网环境下运行：

```bash
# 核心纯标准库契约 + 20 项验收 + 纯 CLI 端到端闭环测试
python -m unittest tests/test_schemas_golden.py tests/test_p0_e2e.py -v

# 全量离线单测与仓库脱敏/LF/Schema 零差异自检
python -m unittest discover -s tests -v
```

## 新增工具与公开仓库约定

1. **按职责归类**：远端可单文件交付工具放入 `benchmark/`、`diagnostics/`、`operators/`（各自配独立 `README.md` 且禁止导入仓内模块）；本地评测工作流收敛在 `dcu_tools.py` + `dcu_test_tools/`。
2. **默认零硬编码与最小依赖**：核心引擎与采集脚本严守 Python 3.8+ 纯标准库；涉及框架/硬件的诊断工具保留显式命令行参数与 `--probe-only` / CPU 自检模式。
3. **公开仓库脱敏规范**：禁止提交内网 IP、私有镜像仓库地址、凭据/Token、内部主机名或未公开发布的硬件/模型代号；文档与单测样本统一使用 RFC 5737 示例地址（如 `198.51.100.10`）与社区公开模型（如 `Qwen/Qwen2.5-7B-Instruct`）。
4. **统一 LF 行尾符**：全部代码、文档、Schema 与数据文件统一使用 LF。

## 附录：仓库目录结构

```text
dcu-test-tools/
├── dcu_tools.py                          # 统一评测 CLI 入口
├── dcu_test_tools/                       # 核心纯标准库评测引擎
│   ├── spec.py                           # 唯一结构定义源、规范化 JSON 与 Schema 导出
│   ├── validator.py                      # 严格 RFC3339 与 manifest/evidence/raw_input 校验
│   ├── workspace.py                      # 不可变实验目录、OS 独占创建与远端对账状态机
│   ├── plan_gate.py                      # 第一步目标对齐、基线继承与追问阻断门禁
│   ├── preflight.py                      # 有界深度声明式预检与多包摘要校验
│   ├── adapters.py                       # 官方 vllm/sglang bench + Prometheus /metrics 转换器
│   ├── raw_recorder.py                   # 轻量通用流式旁路记录器与 asyncio 滞后探针
│   ├── bench_audit.py                    # 原始日志独立复算、冷缓存与 CPU 联合审计
│   └── compare_runs.py                   # 字段级可比性、多轮中位数稳定性与七条件排行榜门禁
├── schemas/                              # 自动生成的公开契约（manifest/evidence/raw_input v1）
├── scripts/
│   └── export_schemas.py                 # 维护者脚本：从 spec.py 重生成 schemas/
├── diagnostics/
│   ├── collect-env/                      # 单文件白名单环境与宿主机 CPU 遥测采集探针
│   ├── deployment-preflight/rules/       # 通用公开预检规则包（generic_rules.v1.json）
│   └── pinned-memory-probe/              # 锁页内存上限诊断
├── benchmark/
│   └── perf-dataset-generator/           # 可控长度分布与前缀缓存命中率数据集生成器
├── operators/
│   └── flash-attn-out-repro/             # flash_attn_varlen_func(..., out=) 最小复现
└── tests/
    ├── test_tools.py                     # 仓库脱敏/LF/许可自检 + 既有单文件工具单测
    ├── test_schemas_golden.py            # Schema 零差异、RFC3339/规范摘要与跨仓 verdict 校验
    └── test_p0_e2e.py                    # 20 项参数化验收 + 物理统计回归 + 纯 CLI 2 轮闭环测试
```

## License

[MITNC-1.0](LICENSE)（MIT + NO CLAUDE License，详见 [LICENSE](LICENSE)）。

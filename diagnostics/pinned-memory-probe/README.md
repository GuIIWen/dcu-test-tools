# 多进程锁页内存上限探测工具 (`pinned_memory_probe.py`)

用于复现和分层定位大模型多卡推理启动时的 **CPU 锁页内存（Pinned Host Memory）分配失败**（典型报错如 `hipErrorOutOfMemory`、`CUDA out of memory` 或 `RuntimeError: HIP error: out of memory`）。

当节点物理内存（RAM）和加速卡显存（VRAM）都很充裕，但多卡推理服务在加载 CPU Offload 权重表、大块 pinned host buffer 或多进程初始化阶段仍然报 OOM 时，通常触发的是 **Linux `RLIMIT_MEMLOCK`、容器 cgroup 内存限额、内核 TTM 配额，或 KFD/驱动层 System Memory 限额**。本工具可在不启动完整推理框架的前提下，几秒内复现并定位卡点所在层级。

## 工作原理

脚本按三个阶段执行：

1. **只读采集环境限额快照**：读取 `/proc/meminfo`、`RLIMIT_MEMLOCK`、cgroup v1/v2 内存上限、`/sys/module/ttm/parameters/*`、`/sys/kernel/debug/kfd/mem_limit`（可读时）以及驱动相关模块参数。
2. **极小块探针（4 KiB）**：每个 worker 先申请一块 `4 KiB` pinned memory，快速区分“容器 `ulimit -l` 被限制在 64 KiB / 设备不可用”与“大额累计分配撞上限”。
3. **多进程并发累加分配 + Barrier 同步**：使用 `multiprocessing("spawn")` 拉起 `--workers` 个进程，各自绑定对应逻辑卡并循环申请 `--chunks` 块锁页张量，全部到位后在 `Barrier` 同步持有（模拟 TP 启动期各 rank 同时持仓峰值），任意 rank 失败即精确打印失败块号与已持有 GiB。

## 环境要求

- **仅查看系统限额与分配计划（`--probe-only`）**：Python >= 3.8，**零第三方依赖**。
- **实际执行锁页分配探测**：Linux 容器或宿主机，已安装对应加速卡环境的 PyTorch（Hygon DCU / ROCm / NVIDIA CUDA）。

## 快速开始

### 1. 只读勘察环境限额（不申请内存）

```bash
python pinned_memory_probe.py --probe-only --workers 4 --chunks 128 --chunk-mb 256
```

### 2. 单进程探测单卡/整机锁页上限

以每块 `256 MiB`、最多 `512` 块（上限 `128 GiB`）探测单个进程实际能拿到多少锁页内存：

```bash
python pinned_memory_probe.py --workers 1 --chunks 512 --chunk-mb 256
```

### 3. 模拟 TP=4 多卡并发大块锁页分配

模拟 4 个推理 worker 各自并发持有 `128 × 300 MiB`（约 `37.5 GiB / rank`，合计 `150 GiB`）：

```bash
python pinned_memory_probe.py --workers 4 --chunks 128 --chunk-mb 300
```

如需精确复现特定 2D/多维表形状（例如 `1250028 × 128` BF16 约 `305.18 MiB / chunk`）并指定可见卡号、保持 10 秒便于外部监控观察：

```bash
python pinned_memory_probe.py \
  --workers 4 \
  --devices 0,1,2,3 \
  --chunks 128 \
  --shape 1250028,128 \
  --dtype bf16 \
  --hold-seconds 10 \
  --json
```

> 若容器内通过 `HIP_VISIBLE_DEVICES=4,5,6,7` 或 `CUDA_VISIBLE_DEVICES=4,5,6,7` 做了卡隔离，容器内逻辑设备号通常从 `0` 开始，保持默认 `--devices 0,1,2,3` 即可。

## 参数说明

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--workers`, `--tp` | `4` | 并发 worker 进程数（`1` 测单进程上限，`4`/`8` 模拟 TP 并发） |
| `--devices` | `0..workers-1` | 逗号分隔的逻辑设备号列表，数量须与 `--workers` 一致 |
| `--chunks`, `--tables` | `128` | 每个 worker 分配的锁页张量块数 |
| `--chunk-mb` | `256.0` | 每块大小（MiB）；未指定 `--shape` 时生效 |
| `--shape` | `None` | 显式张量形状（如 `1250028,128`），优先级高于 `--chunk-mb` |
| `--dtype` | `bf16` | 张量数据类型：`bf16` / `fp16` / `fp32` / `uint8` |
| `--hold-seconds` | `0.0` | 全员到达 Barrier 后继续持有的秒数，便于同时观察系统监控 |
| `--log-interval` | `32` | 每分配多少块打印一次进度 |
| `--probe-only` | `False` | 仅采集主机/容器限额并打印计划，不加载 PyTorch 或分配内存 |
| `--json` | `False` | 结束时输出结构化 JSON 摘要 |

## 四层限额排查指南

根据失败阶段与主机信息，可按以下顺序快速定位根因：

| 现象 | 优先检查层 | 常见根因与验证方式 |
| --- | --- | --- |
| 在 `4 KiB tiny probe` 就报错，且日志显示 `memlock=(65536, 65536)` | **1. 容器 `RLIMIT_MEMLOCK`** | Docker 启动未加 `--ulimit memlock=-1:-1`，默认仅 64 KiB。 |
| `torch.cuda.is_available() is False` 或设备初始化失败 | **2. 容器设备节点挂载** | 宿主机重启或驱动重载后 `/dev/dri/renderD*` 编号变化，旧容器仍持有过期的设备快照，需重建容器。 |
| `memlock=(-1, -1)` 正常，累计分配远小于物理 `MemAvailable` 时失败 | **3. cgroup 内存上限 / TTM 配额** | 检查输出中的 `cgroup memory.max` 与 `/sys/module/ttm/parameters/pages_limit`（按 4 KiB 页换算）。 |
| `MemTotal` 与 TTM 配额均远大于失败点，但累计持仓精确卡在某个偏低阈值 | **4. KFD System Memory 限额** | 在宿主机查看 `/sys/kernel/debug/kfd/mem_limit` 中的 `System mem used ... out of ...`。若驱动加载时系统 Page Cache 占用较高且驱动按 `MemFree` 计算上限，可能导致该上限被锁在远低于总内存的数值。 |

## 典型输出示例

```text
[host] MemTotal=2318942208 kB MemFree=54525952 kB MemAvailable=2180123456 kB Cached=2110456789 kB Mlocked=0 kB
[host] RLIMIT_MEMLOCK soft=-1 hard=-1
[host] TTM /sys/module/ttm/parameters/pages_limit=296897024
[plan] workers=4 devices=[0, 1, 2, 3] chunks=128 shape=(1250028, 128) dtype=bf16 per_worker=38.15 GiB total=152.59 GiB
[rank 0] pid=12041 device=cuda:0 (Hygon DCU) memlock=(-1, -1) vram_free=142.80/144.00 GiB
[rank 1] pid=12042 device=cuda:1 (Hygon DCU) memlock=(-1, -1) vram_free=142.80/144.00 GiB
...
[rank 2] FAILED at chunk 26/128 (already held ~7.45 GiB): RuntimeError: HIP error: out of memory
[main] exit_codes=[1, 1, 1, 1]
```

当 `MemAvailable`、显存与 `memlock` 均充裕，而 4 个 rank 合计仅持有 ~30 GiB 即全部报 `HIP error: out of memory` 时，可结合宿主机 `strace -f -e ioctl,mmap` 观察 `AMDKFD_IOC_ALLOC_MEMORY_OF_GPU` 是否返回 `ENOMEM`，并核对 `/sys/kernel/debug/kfd/mem_limit`。

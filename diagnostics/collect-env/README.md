# collect-env

纯 Python 3.6+ 标准库、单文件自包含、严格白名单脱敏的环境与 1Hz 宿主机/进程线程 CPU 遥测采集器。可直接拷入裸机（含 RHEL/CentOS 8 Python 3.6.8）或 Linux 容器运行，不依赖任何第三方包，也无仓库内 `import`。

## 安全与时间窗原则

- **严格白名单**：绝不导出完整环境变量、敏感启动命令或原始 `docker inspect`；主机名以短哈希输出。
- **区分预检与运行窗**：
  - `--mode preflight`：占卡前预检专用（喂给 `dcu_tools.py preflight`），**不得冒充运行期 `verified` 证据**；
  - `--mode in-window`：压测运行窗内复采，携带微秒级 `clock_anchor`（`boot_id` + 单调时钟与 UTC 锚点），并可同时采样 `/proc/stat` 与 cgroup v1/v2 `cpu.stat` 生成 `cpu_telemetry.csv`。
  - `--client-pid` / `--server-pid` 仅采样该单进程内的线程 CPU（`/proc/<pid>/task/*`），不包含独立多进程 worker 子进程。

## 常用命令

```bash
# 1. 占卡前预检快照
python3 diagnostics/collect-env/collect_env.py \
  --mode preflight --work-dir /work --check-bin python3 --out env_preflight.json

# 2. 运行窗内实测快照 + 1Hz 宿主机/进程线程级 CPU & cgroup v1/v2 遥测
python3 diagnostics/collect-env/collect_env.py \
  --mode in-window --work-dir /work \
  --image-digest sha256:example --client-pid 12345 --server-pid 23456 \
  --out env_runtime.json --cpu-telemetry-out cpu_telemetry.csv --sample-cpu-sec 10

# 3. 离线模拟测试（不依赖真实宿主机/GPU）
python3 diagnostics/collect-env/collect_env.py --mock-root /path/to/mock_sys --probe-only
```

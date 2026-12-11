#!/usr/bin/env python3
"""
Synthetic Performance Benchmark Dataset Generator (Concurrent & Streaming).

Generates performance testing datasets (especially for LLM inference & KV/Prefix
Cache benchmarking) with:
  - Truncated normal input length distribution (and optional output length
    distribution), with automatic symmetric min/max conversion and 3-sigma std
    inference.
  - Both character-level (zero third-party deps) and exact token-level
    (`--tokenizer` via HuggingFace transformers or tiktoken) length control.
  - Fast incremental master-prefix indexing and tail-anchor BPE seam checks so
    long-context (64K-128K+) token generation avoids re-encoding shared prefixes.
  - Multi-process concurrency (`--workers`) with per-sample deterministic seeds
    (byte-identical output across any worker count) and streaming disk writes.
  - Prefix-sharing cache hit rate simulation with configurable prefix groups,
    group distribution (uniform / zipf), KV block alignment, and sample order.
  - Built-in character sets AND real-word vocabularies (English, Chinese,
    mixed, code), plus custom characters and external vocabulary files.
  - Output formats: JSONL (default), ShareGPT JSON (vLLM / SGLang compatible),
    and CSV.
  - Built-in Radix Tree prefix cache verification and distribution statistics.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ProcessPoolExecutor
import csv
import json
import math
import os
import random
import statistics
import string
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Built-in character sets and realistic word vocabularies
# ---------------------------------------------------------------------------

COMMON_ZH_CHARS = (
    "的一是在不了有和人这中大为上个国我以要他时来用们生到作地于出就分对成会可主发年动同工也能下过子说产种面而方后多定行学法所民得经十三之进着等部度家电力里如水化高自二理起小物现实加量都两体制机当使点从业本去把性好应开它合还因由其些然前外天政四日那社义事平形相全表间样与关各重新线内数正心反你明看原又么利比或但质气第向道命此变条只没结解问意建月公无系军很情者最立代想已通并提直题党程展五果料象员革位入常文总次品式活设及管特件长求老头基资边流路级少图山统接知较将组见计别她手角期根论运农指几九区强放决西被干做必战先回则任取据处队南给色光门即保治北造百规热领七海口东导器压志世金增争济阶油思术极交受联什认六共权收证改清己美再采转更单风切打白教速花带安场身车例真务具万每目至达走积示议声报斗完类八离华名确才科张信马节话米整空元况今集温传土许步群广石记需段研界拉林律叫且究观越织装影算低持音众书布复容儿须际商非验连断深难近矿千周委素技备半办青省列习响约支般史感劳便团往酸历市克何除消构府称太准精值号率族维划选标写存候毛亲快效斯院查江型眼王按格养易置派层片始却专状育厂京识适属圆包火住调满县局照参红细引听该铁价严"
    "龙飞凤舞山河湖海日月星辰风云雷电春夏秋冬东西南北金木水火土智勇仁义礼信忠孝廉耻科技信息数据网络计算智能模型推理缓存延迟吞吐并发内存显存带宽集群节点容器镜像调度路由平衡监控日志指标告警测试基准性能精度优化编译加速算子矩阵张量向量序列长度前缀后缀分组采样分布均值方差概率统计引擎服务接口协议标准规范文档代码函数变量对象类型模块框架系统平台架构设计方案流程任务目标结果报告分析评估验证部署运维安全稳定可靠高效灵活扩展兼容"
)

EN_WORDS = [
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "it",
    "for", "not", "on", "with", "as", "you", "do", "at", "this", "but",
    "by", "from", "they", "we", "say", "or", "an", "will", "my", "one",
    "all", "would", "there", "their", "what", "so", "up", "out", "if", "about",
    "who", "get", "which", "go", "me", "when", "make", "can", "like", "time",
    "no", "just", "know", "take", "people", "into", "year", "your", "good", "some",
    "could", "them", "see", "other", "than", "then", "now", "look", "only", "come",
    "its", "over", "think", "also", "back", "after", "use", "two", "how", "our",
    "work", "first", "well", "way", "even", "new", "want", "because", "any", "these",
    "give", "day", "most", "us", "system", "model", "data", "service", "request", "response",
    "cache", "prefix", "token", "batch", "queue", "latency", "throughput", "memory", "compute", "cluster",
    "server", "client", "worker", "engine", "runtime", "kernel", "tensor", "matrix", "vector", "layer",
    "weight", "prompt", "context", "window", "length", "sample", "random", "normal", "metric", "report",
    "config", "option", "target", "output", "input", "stream", "buffer", "socket", "thread", "process",
    "device", "driver", "network", "packet", "router", "switch", "bridge", "proxy", "gateway", "endpoint",
    "schema", "format", "record", "column", "header", "parser", "loader", "writer", "reader", "storage",
    "volume", "backup", "mirror", "region", "policy", "access", "secret", "status", "health", "monitor",
    "signal", "action", "result", "detail", "summary", "review", "design", "module", "method", "object",
    "string", "number", "filter", "search", "update", "delete", "create", "insert", "append", "commit",
    "branch", "deploy", "launch", "verify", "enable", "manage", "handle", "render", "decode", "encode",
    "simple", "direct", "global", "shared", "unique", "common", "custom", "active", "static", "linear",
    "manual", "sorted", "stable", "robust", "modern", "native", "remote", "hybrid", "serial", "steady",
    "parallel", "dynamic", "optimal", "average", "maximum", "minimum", "default", "current", "initial", "primary",
    "general", "logical", "virtual", "elastic", "compact", "precise", "aligned", "grouped", "uniform", "popular",
    "analyse", "compare", "connect", "control", "convert", "deliver", "display", "execute", "extract", "collect",
    "forward", "improve", "include", "inspect", "install", "iterate", "measure", "observe", "operate", "perform",
    "predict", "prepare", "prevent", "produce", "profile", "provide", "publish", "receive", "recover", "persist",
    "refresh", "release", "replace", "require", "resolve", "restore", "retrieve", "schedule", "select", "support",
    "sustain", "trigger", "upgrade", "validate", "version", "warning", "feature", "history", "session", "channel",
    "pipeline", "workflow", "benchmark", "workload", "capacity", "overhead", "fragment", "sequence", "priority", "topology",
    "scheduler", "allocator", "optimizer", "tokenizer", "attention", "inference", "prefill", "decoding", "sampling", "quantize",
]

ZH_WORDS = [
    "人工智能", "大模型", "推理引擎", "性能测试", "基准评测", "并发请求", "平均延迟", "首字延迟", "吞吐量", "显存占用",
    "前缀缓存", "命中率", "注意力机制", "长上下文", "分词器", "批处理", "动态组批", "连续批处理", "调度策略", "负载均衡",
    "分布式集群", "节点部署", "容器镜像", "网络带宽", "通信开销", "算子融合", "矩阵乘法", "张量并行", "流水线并行", "数据并行",
    "专家混合", "稀疏激活", "量化加速", "精度校验", "数值稳定", "梯度下降", "参数规模", "权重加载", "检查点", "配置文件",
    "系统架构", "微服务", "接口协议", "流式输出", "异步队列", "连接池", "超时重试", "熔断降级", "监控告警", "日志分析",
    "核心指标", "分位数", "正态分布", "标准差", "随机采样", "样本数量", "字符集", "词表映射", "数据格式", "结构化",
    "自动化", "可复现", "随机种子", "实验记录", "对照分析", "回归验证", "压测脚本", "流量回放", "热点分布", "冷启动",
    "多轮对话", "系统提示词", "知识库", "检索增强", "文档摘要", "代码生成", "逻辑推理", "任务规划", "工具调用", "智能体",
    "操作系统", "内核调度", "内存管理", "页面缓存", "磁盘读写", "文件系统", "多线程", "协程并发", "锁竞争", "上下文切换",
    "编译器", "中间表示", "指令集", "向量化", "流水线", "分支预测", "缓存行", "局部性", "数据对齐", "零拷贝",
    "云计算", "虚拟化", "弹性伸缩", "高可用", "容错机制", "故障恢复", "主从复制", "一致性", "持久化", "对象存储",
    "数据库", "索引优化", "查询计划", "事务隔离", "读写分离", "分库分表", "消息队列", "事件驱动", "发布订阅", "背压控制",
    "网络安全", "访问控制", "身份认证", "加密传输", "证书校验", "防火墙", "代理网关", "域名解析", "路由转发", "心跳检测",
    "前端界面", "交互体验", "响应速度", "渲染性能", "状态管理", "组件封装", "模块化", "工程规范", "代码审查", "持续集成",
    "单元测试", "集成测试", "压力测试", "稳定性", "可扩展", "低延迟", "高吞吐", "资源利用率", "成本优化", "能效比",
    "因此", "同时", "并且", "通过", "基于", "结合", "采用", "实现", "支持", "提供",
    "用于", "针对", "包括", "涉及", "需要", "可以", "能够", "确保", "提升", "降低",
    "优化", "分析", "评估", "验证", "部署", "运行", "执行", "处理", "生成", "输出",
    "输入", "计算", "统计", "记录", "监控", "管理", "调度", "分配", "回收", "复用",
    "场景", "环境", "条件", "参数", "结果", "报告", "方案", "策略", "机制", "模式",
    "阶段", "过程", "环节", "步骤", "维度", "层面", "范围", "边界", "上限", "下限",
    "企业", "团队", "开发者", "工程师", "研究者", "用户", "业务", "应用", "产品", "服务",
    "数据", "信息", "内容", "文本", "序列", "片段", "前缀", "后缀", "分组", "比例",
]

CODE_WORDS = [
    "def", "class", "return", "import", "from", "async", "await", "for", "while", "if",
    "else", "elif", "try", "except", "finally", "with", "as", "yield", "lambda", "raise",
    "const", "let", "var", "function", "struct", "enum", "impl", "trait", "pub", "fn",
    "int", "float", "str", "bool", "dict", "list", "tuple", "None", "True", "False",
    "self", "args", "kwargs", "config", "context", "request", "response", "payload", "headers", "status",
    "cache", "prefix", "suffix", "tokens", "batch", "queue", "worker", "router", "engine", "client",
    "server", "socket", "stream", "buffer", "offset", "length", "stride", "kernel", "tensor", "matrix",
    "index", "value", "score", "count", "limit", "state", "event", "error", "retry", "timeout",
    "latency", "metrics", "logger", "handler", "manager", "factory", "builder", "adapter", "wrapper", "checker",
    "init", "start", "stop", "close", "flush", "reset", "clear", "parse", "encode", "decode",
    "fetch", "store", "write", "read", "merge", "split", "slice", "shift", "align", "match",
    "compute", "forward", "predict", "sample", "filter", "update", "delete", "create", "verify", "render",
    "=", "==", "!=", "+=", "->", ":", "(", ")", "[", "]", "{", "}", ",", ".", ";",
    "0", "1", "2", "4", "8", "16", "32", "64", "128", "256", "512", "1024", "2048", "4096",
]

CHAR_PRESETS: Dict[str, str] = {
    "ascii": string.ascii_letters + string.digits + string.punctuation + " ",
    "alnum": string.ascii_letters + string.digits,
    "alpha": string.ascii_letters,
    "digits": string.digits,
    "zh": COMMON_ZH_CHARS,
    "mixed": COMMON_ZH_CHARS + string.ascii_letters + string.digits + " ",
    "code": string.ascii_letters + string.digits + "_()[]{}:;,=.+-*/<>\"' ",
}

WORD_PRESETS: Dict[str, Tuple[List[str], str]] = {
    "en_words": (EN_WORDS, " "),
    "zh_words": (ZH_WORDS, ""),
    "mixed_words": (EN_WORDS + ZH_WORDS, " "),
    "code_words": (CODE_WORDS, " "),
}

ALL_CHARSET_PRESETS = sorted(list(CHAR_PRESETS.keys()) + list(WORD_PRESETS.keys()))

TAIL_ANCHOR_TOKENS = 16


# ---------------------------------------------------------------------------
# Truncated Normal Distribution Helpers
# ---------------------------------------------------------------------------

@dataclass
class LengthSpec:
    mean: float
    min_len: int
    max_len: int
    std: float
    min_inferred: bool = False
    max_inferred: bool = False
    std_inferred: bool = False


def resolve_length_spec(
    mean: float,
    min_len: Optional[int],
    max_len: Optional[int],
    std: Optional[float],
    label: str = "input",
) -> LengthSpec:
    """Resolve mean/min/max/std with symmetric auto-conversion and 3-sigma std."""
    if mean < 1:
        raise ValueError(f"--{label}-mean-len must be >= 1, got {mean}")

    min_inferred = False
    max_inferred = False
    std_inferred = False

    if min_len is not None and min_len < 1:
        raise ValueError(f"--{label}-min-len must be >= 1, got {min_len}")
    if max_len is not None and max_len < 1:
        raise ValueError(f"--{label}-max-len must be >= 1, got {max_len}")
    if std is not None and std < 0:
        raise ValueError(f"--{label}-std must be >= 0, got {std}")

    if min_len is None and max_len is not None:
        if max_len < mean:
            raise ValueError(
                f"{label}: max_len ({max_len}) must be >= mean_len ({mean})"
            )
        min_len = max(1, int(round(2.0 * mean - max_len)))
        min_inferred = True
    elif max_len is None and min_len is not None:
        if min_len > mean:
            raise ValueError(
                f"{label}: min_len ({min_len}) must be <= mean_len ({mean})"
            )
        max_len = max(min_len, int(round(2.0 * mean - min_len)))
        max_inferred = True
    elif min_len is None and max_len is None:
        if std is None:
            std = max(1.0, mean * 0.2)
            std_inferred = True
        min_len = max(1, int(round(mean - 3.0 * std)))
        max_len = max(min_len, int(round(mean + 3.0 * std)))
        min_inferred = True
        max_inferred = True
    else:
        assert min_len is not None and max_len is not None
        if min_len > max_len:
            raise ValueError(
                f"{label}: min_len ({min_len}) must be <= max_len ({max_len})"
            )
        if not (min_len <= mean <= max_len):
            raise ValueError(
                f"{label}: mean_len ({mean}) must lie within [min_len ({min_len}), max_len ({max_len})]"
            )

    if std is None:
        if min_len == max_len:
            std = 0.0
        else:
            half_span = max(max_len - mean, mean - min_len)
            std = half_span / 3.0
        std_inferred = True

    return LengthSpec(
        mean=mean,
        min_len=min_len,
        max_len=max_len,
        std=std,
        min_inferred=min_inferred,
        max_inferred=max_inferred,
        std_inferred=std_inferred,
    )


def _std_normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _std_normal_ppf(p: float) -> float:
    """Inverse standard normal CDF via bisection (stdlib-only, ~1e-12 precision)."""
    p = min(max(p, 1e-15), 1.0 - 1e-15)
    lo, hi = -10.0, 10.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _std_normal_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def sample_truncated_normal_int(spec: LengthSpec, rng: random.Random) -> int:
    """Sample an integer from a truncated normal distribution on [min_len, max_len]."""
    if spec.min_len == spec.max_len or spec.std <= 0.0:
        return min(max(int(round(spec.mean)), spec.min_len), spec.max_len)

    # Fast path: rejection sampling
    for _ in range(32):
        val = int(round(rng.gauss(spec.mean, spec.std)))
        if spec.min_len <= val <= spec.max_len:
            return val

    # Exact fallback via inverse-CDF on continuous bounds [min-0.5, max+0.5]
    a = (spec.min_len - 0.5 - spec.mean) / spec.std
    b = (spec.max_len + 0.5 - spec.mean) / spec.std
    cdf_a = _std_normal_cdf(a)
    cdf_b = _std_normal_cdf(b)
    if cdf_b - cdf_a < 1e-12:
        return min(max(int(round(spec.mean)), spec.min_len), spec.max_len)
    u = rng.uniform(cdf_a, cdf_b)
    z = _std_normal_ppf(u)
    val = int(round(spec.mean + z * spec.std))
    return min(max(val, spec.min_len), spec.max_len)


# ---------------------------------------------------------------------------
# Tokenizer Adapter (lazy optional imports)
# ---------------------------------------------------------------------------

class TokenizerAdapter:
    """Unified wrapper over HuggingFace transformers or tiktoken tokenizers."""

    def __init__(self, spec: str) -> None:
        self.spec = spec
        if spec.startswith("tiktoken:"):
            encoding_name = spec[len("tiktoken:"):]
            try:
                import tiktoken  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "tiktoken is not installed. Run `pip install tiktoken`."
                ) from exc
            try:
                self._enc = tiktoken.get_encoding(encoding_name)
            except ValueError:
                self._enc = tiktoken.encoding_for_model(encoding_name)
            self._backend = "tiktoken"
        else:
            try:
                from transformers import AutoTokenizer  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "transformers is not installed. Run `pip install transformers` "
                    "or use `--tokenizer tiktoken:cl100k_base`."
                ) from exc
            self._tok = AutoTokenizer.from_pretrained(spec, trust_remote_code=True)
            self._backend = "hf"

    def encode(self, text: str) -> List[int]:
        if self._backend == "tiktoken":
            return list(self._enc.encode(text, disallowed_special=()))
        return list(self._tok.encode(text, add_special_tokens=False))

    def decode(self, ids: Sequence[int]) -> str:
        if self._backend == "tiktoken":
            return self._enc.decode(list(ids))
        return self._tok.decode(list(ids), skip_special_tokens=False)


# ---------------------------------------------------------------------------
# Text Unit Source (char-level or word-level)
# ---------------------------------------------------------------------------

class TextSource:
    """Generates random text in char mode or word-vocab mode, honoring charset."""

    def __init__(
        self,
        units: Sequence[str],
        sep: str,
        is_word_mode: bool,
        name: str,
    ) -> None:
        seen = set()
        dedup: List[str] = []
        for u in units:
            if u and u not in seen:
                seen.add(u)
                dedup.append(u)
        if not dedup:
            raise ValueError("Character set / vocabulary must not be empty.")
        self.units: List[str] = dedup
        self.sep: str = sep
        self.is_word_mode: bool = is_word_mode
        self.name: str = name
        non_ws = [u for u in dedup if u.strip()]
        self.marker_units: List[str] = non_ws if non_ws else dedup
        self._shortest_unit: str = min(self.marker_units, key=len)
        self._avg_unit_chars: float = (
            sum(len(u) for u in dedup) / len(dedup) + len(sep)
        )

    @classmethod
    def from_args(
        cls,
        charset: str,
        custom_chars: Optional[str],
        vocab_file: Optional[str],
    ) -> "TextSource":
        if vocab_file:
            with open(vocab_file, "r", encoding="utf-8") as f:
                raw = f.read()
            lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
            words: List[str] = []
            for ln in lines:
                words.extend(ln.split())
            if not words:
                raise ValueError(f"Vocabulary file '{vocab_file}' is empty.")
            ascii_ratio = sum(1 for w in words[:100] if w.isascii()) / min(len(words), 100)
            sep = " " if ascii_ratio >= 0.5 else ""
            return cls(words, sep=sep, is_word_mode=True, name=f"vocab_file:{vocab_file}")

        if custom_chars is not None:
            if not custom_chars:
                raise ValueError("--custom-chars must not be empty.")
            return cls(list(custom_chars), sep="", is_word_mode=False, name="custom_chars")

        if charset in CHAR_PRESETS:
            return cls(list(CHAR_PRESETS[charset]), sep="", is_word_mode=False, name=charset)

        if charset in WORD_PRESETS:
            words, sep = WORD_PRESETS[charset]
            return cls(words, sep=sep, is_word_mode=True, name=charset)

        raise ValueError(
            f"Unknown --charset '{charset}'. Supported presets: {', '.join(ALL_CHARSET_PRESETS)}. "
            "For custom characters use --custom-chars, or --vocab-file for a custom word list."
        )

    def unique_marker_units(self, sample_id: int, total_samples: int) -> List[str]:
        """Little-endian base-K encoding of sample_id using only allowed units.

        Index 0 varies fastest so consecutive samples diverge immediately at the
        start of their unique suffix without introducing characters outside the
        selected charset.
        """
        base = len(self.marker_units)
        if base == 1:
            return [self.marker_units[0]]
        width = max(1, int(math.ceil(math.log(max(total_samples, 2), base))))
        out: List[str] = []
        n = sample_id
        for _ in range(width):
            out.append(self.marker_units[n % base])
            n //= base
        return out

    def gen_chars(
        self,
        target_chars: int,
        rng: random.Random,
        leading_units: Optional[Sequence[str]] = None,
    ) -> str:
        """Generate a string of EXACT character length `target_chars` using bulk C-speed choices."""
        if target_chars <= 0:
            return ""

        if not self.is_word_mode:
            prefix = "".join(leading_units) if leading_units else ""
            if len(prefix) >= target_chars:
                return prefix[:target_chars]
            rem = target_chars - len(prefix)
            return prefix + "".join(rng.choices(self.units, k=rem))

        # Word mode: bulk rng.choices + join, avoiding per-word Python loops
        parts: List[str] = list(leading_units) if leading_units else []
        lead_text = self.sep.join(parts)
        if len(lead_text) >= target_chars:
            text = lead_text
        else:
            rem_chars = target_chars - len(lead_text)
            est_k = max(1, int(math.ceil(rem_chars / max(1.0, self._avg_unit_chars) * 1.15)) + 4)
            parts.extend(rng.choices(self.units, k=est_k))
            text = self.sep.join(parts)
            while len(text) < target_chars:
                deficit = target_chars - len(text)
                extra_k = max(2, int(math.ceil(deficit / max(1.0, self._avg_unit_chars) * 1.3)) + 4)
                extra = self.sep.join(rng.choices(self.units, k=extra_k))
                text = text + self.sep + extra if self.sep else text + extra

        if len(text) == target_chars:
            return text

        trimmed = text[:target_chars]
        if self.sep and trimmed.endswith(self.sep) and target_chars >= len(self._shortest_unit):
            replacement_char = self._shortest_unit[0]
            trimmed = trimmed[:-len(self.sep)] + replacement_char[:len(self.sep)]
        return trimmed

    def gen_raw_stream(
        self,
        num_units: int,
        rng: random.Random,
        leading_units: Optional[Sequence[str]] = None,
    ) -> str:
        """Generate text from `num_units` chosen units (used as chunk builder in token mode)."""
        chosen: List[str] = list(leading_units) if leading_units else []
        rem = max(0, num_units - len(chosen))
        if rem > 0:
            chosen.extend(rng.choices(self.units, k=rem))
        return self.sep.join(chosen)


# ---------------------------------------------------------------------------
# Fast Exact Token-Mode Prompt & Prefix Generator
# ---------------------------------------------------------------------------

class TokenTextGenerator:
    """Generates text with exact token counts and verified prefix token alignment.

    Optimized for long contexts (64K-128K+):
      - Builds all needed prefix cut points per group in a SINGLE ascending pass.
      - Generates suffixes by verifying ONLY the small 16-token prefix tail
        anchor + suffix, avoiding re-encoding tens of thousands of prefix tokens.
    """

    def __init__(self, source: TextSource, tokenizer: TokenizerAdapter, rng: random.Random) -> None:
        self.source = source
        self.tok = tokenizer
        self.rng = rng

        # Calibrate average units per token
        sample_chunk = source.gen_raw_stream(200, rng)
        sample_ids = tokenizer.encode(sample_chunk)
        self.units_per_token = max(0.1, 200.0 / max(1, len(sample_ids)))

        # Find units that cleanly encode to 1 token for precise fine-tuning
        self.single_token_units: List[Tuple[str, int]] = []
        candidates = list(source.marker_units)
        if source.sep:
            candidates = [source.sep + u for u in candidates] + candidates
        for cand in candidates[:512]:
            ids = tokenizer.encode(cand)
            if len(ids) == 1:
                self.single_token_units.append((cand, ids[0]))
            if len(self.single_token_units) >= 64:
                break

        self._boundary_breakers: List[str] = []
        if source.sep:
            self._boundary_breakers.append(source.sep)
        self._boundary_breakers.extend(source.marker_units[:16])

    def _extract_tail_anchor(
        self,
        full_text: str,
        full_ids: List[int],
        max_tail: int = TAIL_ANCHOR_TOKENS,
    ) -> Tuple[List[int], str]:
        """Extract a verified trailing `(tail_ids, tail_text)` suffix of `full_text`."""
        if not full_ids:
            return [], ""
        k_max = min(len(full_ids), max_tail)
        for k in range(k_max, 0, -1):
            t_ids = full_ids[-k:]
            t_text = self.tok.decode(t_ids)
            if "\ufffd" in t_text:
                continue
            if full_text.endswith(t_text) and self.tok.encode(t_text) == t_ids:
                return list(t_ids), t_text
        # Fallback: decode up to k_max tokens directly
        t_ids = full_ids[-k_max:]
        t_text = self.tok.decode(t_ids).replace("\ufffd", "")
        return self.tok.encode(t_text), t_text

    def build_master_prefix(
        self,
        max_prefix_tokens: int,
        leading_units: Optional[Sequence[str]] = None,
    ) -> Tuple[List[int], List[int]]:
        """Build a master token sequence of length >= max_prefix_tokens."""
        if max_prefix_tokens <= 0:
            return [], [0]

        est_units = int(math.ceil(max_prefix_tokens * self.units_per_token * 1.25)) + 32
        chunks = [self.source.gen_raw_stream(est_units, self.rng, leading_units=leading_units)]
        text = "".join(chunks)
        ids = self.tok.encode(text)
        while len(ids) < max_prefix_tokens + 16:
            extra_units = int(math.ceil((max_prefix_tokens + 16 - len(ids)) * self.units_per_token * 1.35)) + 16
            if self.source.sep:
                chunks.append(self.source.sep)
            chunks.append(self.source.gen_raw_stream(extra_units, self.rng))
            text = "".join(chunks)
            ids = self.tok.encode(text)

        return ids[: max_prefix_tokens + 16], []

    def build_master_prefix_index(
        self,
        max_prefix_tokens: int,
        needed_p_lens: Iterable[int],
        leading_units: Optional[Sequence[str]] = None,
    ) -> Tuple[str, List[int], Dict[int, Tuple[int, int, List[int], str]]]:
        """Build master prefix text, verified token IDs, and cut table in ONE ascending pass.

        Returns:
            (master_text, verified_master_ids, cuts)
            where cuts[requested_p] = (actual_p_tokens, char_end_offset, tail_ids, tail_text)
        """
        sorted_p = sorted({p for p in needed_p_lens if p > 0})
        if max_prefix_tokens <= 0 or not sorted_p:
            return "", [], {}

        raw_ids, _ = self.build_master_prefix(max_prefix_tokens, leading_units=leading_units)

        built_parts: List[str] = []
        built_chars = 0
        verified_ids: List[int] = []
        prev_cut = 0
        prev_tail_ids: List[int] = []
        prev_tail_text = ""
        cuts: Dict[int, Tuple[int, int, List[int], str]] = {}

        for req_p in sorted_p:
            if req_p <= prev_cut:
                cuts[req_p] = (prev_cut, built_chars, list(prev_tail_ids), prev_tail_text)
                continue

            chosen_text = ""
            chosen_seg_ids: List[int] = []
            matched = False

            # Try exact cut or walk back a few tokens if UTF-8 char boundary was split
            for cut in range(req_p, max(prev_cut, req_p - 8), -1):
                seg_ids = raw_ids[prev_cut:cut]
                seg_text = self.tok.decode(seg_ids)
                if "\ufffd" in seg_text:
                    continue
                check_ids = self.tok.encode(prev_tail_text + seg_text)
                if check_ids == prev_tail_ids + seg_ids:
                    chosen_text = seg_text
                    chosen_seg_ids = seg_ids
                    matched = True
                    break

            if not matched:
                # Fallback: decode segment and keep actual round-tripped tokens
                seg_text = self.tok.decode(raw_ids[prev_cut:req_p]).replace("\ufffd", "")
                check_ids = self.tok.encode(prev_tail_text + seg_text)
                if prev_tail_ids and check_ids[: len(prev_tail_ids)] == prev_tail_ids:
                    chosen_text = seg_text
                    chosen_seg_ids = check_ids[len(prev_tail_ids) :]
                else:
                    # Full re-verify on the accumulated prefix (rare fallback)
                    full_so_far = "".join(built_parts) + seg_text
                    full_re_ids = self.tok.encode(full_so_far)
                    chosen_text = seg_text
                    verified_ids = full_re_ids
                    built_parts.append(chosen_text)
                    built_chars += len(chosen_text)
                    prev_cut = len(verified_ids)
                    tail_window = "".join(built_parts)[-256:]
                    prev_tail_ids, prev_tail_text = self._extract_tail_anchor(tail_window, verified_ids)
                    cuts[req_p] = (prev_cut, built_chars, list(prev_tail_ids), prev_tail_text)
                    continue

            built_parts.append(chosen_text)
            built_chars += len(chosen_text)
            verified_ids.extend(chosen_seg_ids)
            prev_cut = len(verified_ids)

            # Extract a tiny tail anchor from the end of built text (O(1))
            tail_window = (prev_tail_text + chosen_text)[-256:]
            prev_tail_ids, prev_tail_text = self._extract_tail_anchor(tail_window, verified_ids)
            cuts[req_p] = (prev_cut, built_chars, list(prev_tail_ids), prev_tail_text)

        return "".join(built_parts), verified_ids, cuts

    def slice_prefix(self, master_ids: List[int], prefix_len: int) -> Tuple[str, List[int]]:
        """Direct single-slice helper (kept for compatibility / standalone usage)."""
        if prefix_len <= 0:
            return "", []
        for cut in range(prefix_len, max(0, prefix_len - 8), -1):
            sub_ids = master_ids[:cut]
            text = self.tok.decode(sub_ids)
            if "\ufffd" in text:
                continue
            re_ids = self.tok.encode(text)
            if re_ids == sub_ids:
                return text, re_ids
        text = self.tok.decode(master_ids[:prefix_len]).replace("\ufffd", "")
        re_ids = self.tok.encode(text)
        return text, re_ids

    def _generate_suffix_chunk(
        self,
        needed_tokens: int,
        rng: random.Random,
        leading_units: Optional[Sequence[str]] = None,
    ) -> str:
        est_units = max(1, int(math.ceil(needed_tokens * self.units_per_token * 1.2)) + 8)
        raw = self.source.gen_raw_stream(est_units, rng, leading_units=leading_units)
        if self.source.sep and not raw.startswith(self.source.sep):
            return self.source.sep + raw
        return raw

    def generate_suffix_fast(
        self,
        tail_text: str,
        tail_ids: Sequence[int],
        need_suffix_tokens: int,
        rng: random.Random,
        leading_units: Optional[Sequence[str]] = None,
    ) -> Tuple[str, List[int], int]:
        """Generate a suffix of `need_suffix_tokens` verifying ONLY against the small prefix tail anchor.

        Returns:
            (suffix_text, suffix_ids, matched_tail_tokens)
        """
        t_ids = list(tail_ids)
        t_len = len(t_ids)
        if need_suffix_tokens <= 0:
            return "", [], t_len

        target_seam_len = t_len + need_suffix_tokens
        suffix_text = self._generate_suffix_chunk(need_suffix_tokens, rng, leading_units=leading_units)

        seam_ids = self.tok.encode(tail_text + suffix_text)
        if t_len > 0 and seam_ids[:t_len] != t_ids:
            for breaker in self._boundary_breakers:
                cand_suffix = breaker + suffix_text
                cand_ids = self.tok.encode(tail_text + cand_suffix)
                if cand_ids[:t_len] == t_ids:
                    suffix_text = cand_suffix
                    seam_ids = cand_ids
                    break

        # Grow if too short
        grow_guard = 0
        while len(seam_ids) < target_seam_len and grow_guard < 16:
            grow_guard += 1
            deficit = target_seam_len - len(seam_ids)
            suffix_text += self._generate_suffix_chunk(deficit, rng)
            seam_ids = self.tok.encode(tail_text + suffix_text)

        # Trim if too long
        if len(seam_ids) > target_seam_len:
            trimmed_ids = seam_ids[t_len:target_seam_len]
            suffix_text = self.tok.decode(trimmed_ids)
            while "\ufffd" in suffix_text and trimmed_ids:
                trimmed_ids = trimmed_ids[:-1]
                suffix_text = self.tok.decode(trimmed_ids)
            seam_ids = self.tok.encode(tail_text + suffix_text)

        # Fine-tune exact length (typically 0..2 iterations)
        adjust_guard = 0
        while len(seam_ids) != target_seam_len and adjust_guard < 24:
            adjust_guard += 1
            diff = target_seam_len - len(seam_ids)
            if diff > 0:
                if self.single_token_units:
                    unit_str, _ = rng.choice(self.single_token_units)
                    cand_suffix = suffix_text + unit_str
                else:
                    cand_suffix = (
                        suffix_text
                        + (self.source.sep if self.source.sep else "")
                        + rng.choice(self.source.marker_units)
                    )
                cand_ids = self.tok.encode(tail_text + cand_suffix)
                if len(cand_ids) <= target_seam_len and (t_len == 0 or cand_ids[:t_len] == t_ids):
                    suffix_text = cand_suffix
                    seam_ids = cand_ids
                elif len(cand_ids) > target_seam_len:
                    sub_ids = cand_ids[t_len:target_seam_len]
                    sub_text = self.tok.decode(sub_ids).replace("\ufffd", "")
                    re_ids = self.tok.encode(tail_text + sub_text)
                    if len(re_ids) <= target_seam_len:
                        suffix_text = sub_text
                        seam_ids = re_ids
            else:
                keep = max(0, target_seam_len - t_len)
                sub_ids = seam_ids[t_len : t_len + keep]
                while sub_ids:
                    sub_text = self.tok.decode(sub_ids)
                    if "\ufffd" not in sub_text:
                        re_ids = self.tok.encode(tail_text + sub_text)
                        if len(re_ids) <= target_seam_len:
                            suffix_text = sub_text
                            seam_ids = re_ids
                            break
                    sub_ids = sub_ids[:-1]
                else:
                    break

        matched_tail = 0
        limit = min(len(seam_ids), t_len)
        while matched_tail < limit and seam_ids[matched_tail] == t_ids[matched_tail]:
            matched_tail += 1

        suffix_ids = seam_ids[matched_tail:]
        return suffix_text, suffix_ids, matched_tail

    def generate_with_prefix(
        self,
        prefix_text: str,
        prefix_ids: List[int],
        target_total_tokens: int,
        leading_units: Optional[Sequence[str]] = None,
    ) -> Tuple[str, int, int]:
        """Generate `prefix_text + suffix_text` with exact total tokens and preserved prefix IDs."""
        p_len = len(prefix_ids)
        if target_total_tokens <= p_len:
            if target_total_tokens == p_len:
                return prefix_text, p_len, p_len
            sub_text, sub_ids = self.slice_prefix(prefix_ids, target_total_tokens)
            return sub_text, len(sub_ids), len(sub_ids)

        tail_ids, tail_text = self._extract_tail_anchor(prefix_text[-256:], prefix_ids)
        need_suffix = target_total_tokens - p_len
        suffix_text, suffix_ids, matched_tail = self.generate_suffix_fast(
            tail_text=tail_text,
            tail_ids=tail_ids,
            need_suffix_tokens=need_suffix,
            rng=self.rng,
            leading_units=leading_units,
        )
        full_text = prefix_text + suffix_text
        if matched_tail == len(tail_ids):
            return full_text, p_len + len(suffix_ids), p_len

        # Fallback exact check if tail anchor diverged
        full_ids = self.tok.encode(full_text)
        actual_prefix = 0
        limit = min(len(full_ids), p_len)
        while actual_prefix < limit and full_ids[actual_prefix] == prefix_ids[actual_prefix]:
            actual_prefix += 1
        return full_text, len(full_ids), actual_prefix

    def generate_standalone(self, target_tokens: int, rng: Optional[random.Random] = None) -> Tuple[str, int]:
        use_rng = rng if rng is not None else self.rng
        text, ids, _ = self.generate_suffix_fast("", [], target_tokens, rng=use_rng)
        return text, len(ids)


# ---------------------------------------------------------------------------
# Compressed Radix Tree for Exact Cold-Start Prefix Cache Simulation
# ---------------------------------------------------------------------------

class _RadixNode:
    __slots__ = ("children",)

    def __init__(self) -> None:
        self.children: Dict[Any, Tuple[Sequence[Any], _RadixNode]] = {}


class RadixPrefixCacheSimulator:
    """Simulates a global prefix cache (like SGLang RadixAttention / vLLM APC)
    over an ordered stream of sequences (strings or token ID lists).

    Returns exact Longest Common Prefix (LCP) against all previously inserted
    requests in O(log(matched)) slice checks and O(N) nodes total.
    """

    def __init__(self, block_size: int = 1) -> None:
        self.root = _RadixNode()
        self.block_size = max(1, block_size)

    def insert_and_count_hit(self, seq: Sequence[Any]) -> Tuple[int, int]:
        """Insert `seq` and return `(raw_lcp_len, block_aligned_hit_len)`."""
        node = self.root
        pos = 0
        seq_len = len(seq)

        while pos < seq_len:
            key = seq[pos]
            entry = node.children.get(key)
            if entry is None:
                new_node = _RadixNode()
                node.children[key] = (seq[pos:], new_node)
                break

            edge, child = entry
            edge_len = len(edge)
            rem = seq_len - pos
            max_cmp = edge_len if edge_len < rem else rem

            # Fast slice comparison + binary search works for both str and list[int]
            if seq[pos : pos + max_cmp] == edge[:max_cmp]:
                matched = max_cmp
            else:
                lo, hi = 0, max_cmp
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if seq[pos : pos + mid] == edge[:mid]:
                        lo = mid
                    else:
                        hi = mid - 1
                matched = lo

            pos += matched
            if matched < edge_len:
                split_node = _RadixNode()
                split_node.children[edge[matched]] = (edge[matched:], child)
                if pos < seq_len:
                    leaf = _RadixNode()
                    split_node.children[seq[pos]] = (seq[pos:], leaf)
                node.children[key] = (edge[:matched], split_node)
                break

            node = child

        raw_lcp = pos
        aligned_hit = (raw_lcp // self.block_size) * self.block_size
        return raw_lcp, aligned_hit


# ---------------------------------------------------------------------------
# Multi-Process Worker Pool Helpers (spawn-safe on Windows & Linux)
# ---------------------------------------------------------------------------

_WORKER_CTX: Dict[str, Any] = {}


def _worker_init(
    source: TextSource,
    tokenizer_spec: Optional[str],
    prefix_tails: Dict[Tuple[int, int], Tuple[int, int, List[int], str]],
    num_samples: int,
    is_sharegpt: bool,
    base_seed: int,
) -> None:
    """Initialize per-worker tokenizer and lightweight metadata ONCE per process."""
    tok_gen: Optional[TokenTextGenerator] = None
    if tokenizer_spec:
        tok = TokenizerAdapter(tokenizer_spec)
        tok_gen = TokenTextGenerator(source, tok, random.Random(base_seed))

    _WORKER_CTX.clear()
    _WORKER_CTX["source"] = source
    _WORKER_CTX["tok_gen"] = tok_gen
    _WORKER_CTX["prefix_tails"] = prefix_tails
    _WORKER_CTX["num_samples"] = num_samples
    _WORKER_CTX["is_sharegpt"] = is_sharegpt


def _worker_generate_batch(
    tasks: List[Tuple[int, int, int, int, Optional[int], int]],
) -> List[Tuple[int, int, int, int, int, str, Optional[int], Optional[str], Optional[List[int]]]]:
    """Generate unique suffixes (and optional ShareGPT responses) for a batch of samples.

    Each input task:  (idx, group_id, target_len, p_len, output_len, sample_seed)
    Each output item: (idx, group_id, actual_len, actual_p_len, char_end,
                       suffix_text, actual_output_len, assistant_text, suffix_ids)
    """
    source: TextSource = _WORKER_CTX["source"]
    tok_gen: Optional[TokenTextGenerator] = _WORKER_CTX["tok_gen"]
    prefix_tails: Dict[Tuple[int, int], Tuple[int, int, List[int], str]] = _WORKER_CTX["prefix_tails"]
    num_samples: int = _WORKER_CTX["num_samples"]
    is_sharegpt: bool = _WORKER_CTX["is_sharegpt"]

    results: List[Tuple[int, int, int, int, int, str, Optional[int], Optional[str], Optional[List[int]]]] = []

    for idx, g, target_len, p_len, output_len, sample_seed in tasks:
        rng = random.Random(sample_seed)
        assistant_text: Optional[str] = None
        actual_out_len: Optional[int] = output_len

        if tok_gen is None:
            # ---- Character mode ----
            s_len = target_len - p_len
            if s_len > 0:
                marker = source.unique_marker_units(idx, num_samples)
                suffix_text = source.gen_chars(s_len, rng, leading_units=marker)
            else:
                suffix_text = ""

            if output_len is not None and is_sharegpt:
                assistant_text = source.gen_chars(output_len, rng)

            results.append((
                idx, g, target_len, p_len, p_len,
                suffix_text, actual_out_len, assistant_text, None,
            ))
        else:
            # ---- Token mode (fast seam-only verification) ----
            if p_len > 0:
                actual_p, char_end, tail_ids, tail_text = prefix_tails[(g, p_len)]
            else:
                actual_p, char_end, tail_ids, tail_text = 0, 0, [], ""

            need_suffix = target_len - actual_p
            if need_suffix > 0:
                marker = source.unique_marker_units(idx, num_samples)
                suffix_text, suffix_ids, matched_tail = tok_gen.generate_suffix_fast(
                    tail_text=tail_text,
                    tail_ids=tail_ids,
                    need_suffix_tokens=need_suffix,
                    rng=rng,
                    leading_units=marker,
                )
                actual_p_final = actual_p - (len(tail_ids) - matched_tail)
                actual_len = actual_p_final + len(suffix_ids)
            else:
                suffix_text = ""
                suffix_ids = []
                actual_p_final = actual_p
                actual_len = actual_p

            if output_len is not None and is_sharegpt:
                assistant_text, actual_out_len = tok_gen.generate_standalone(output_len, rng=rng)

            results.append((
                idx, g, actual_len, actual_p_final, char_end,
                suffix_text, actual_out_len, assistant_text, suffix_ids,
            ))

    return results


# ---------------------------------------------------------------------------
# Streaming Output Writers
# ---------------------------------------------------------------------------

class StreamingDatasetWriter:
    """Writes records directly to disk in jsonl, sharegpt, or csv format with O(1) memory."""

    def __init__(self, output_path: str, fmt: str, has_output_len: bool) -> None:
        self.output_path = output_path
        self.fmt = fmt
        self.has_output_len = has_output_len
        self._count = 0

        parent = os.path.dirname(os.path.abspath(output_path))
        if parent:
            os.makedirs(parent, exist_ok=True)

        if fmt == "csv":
            self._fp = open(output_path, "w", encoding="utf-8", newline="")
            self._fieldnames = ["id", "prompt", "input_len", "prefix_len", "suffix_len", "prefix_group", "unit"]
            if has_output_len:
                self._fieldnames.append("output_len")
            self._csv_writer = csv.DictWriter(self._fp, fieldnames=self._fieldnames)
            self._csv_writer.writeheader()
        elif fmt == "jsonl":
            self._fp = open(output_path, "w", encoding="utf-8")
            self._csv_writer = None
        elif fmt == "sharegpt":
            self._fp = open(output_path, "w", encoding="utf-8")
            self._fp.write("[\n")
            self._csv_writer = None
        else:
            raise ValueError(f"Unsupported format '{fmt}'")

    def write_record(self, rec: Dict[str, Any], assistant_text: Optional[str] = None) -> None:
        if self.fmt == "jsonl":
            self._fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
        elif self.fmt == "sharegpt":
            item: Dict[str, Any] = {
                "id": str(rec["id"]),
                "conversations": [
                    {"from": "human", "value": rec["prompt"]},
                    {"from": "gpt", "value": assistant_text if assistant_text is not None else "OK"},
                ],
                "metadata": {
                    "input_len": rec["input_len"],
                    "prefix_len": rec["prefix_len"],
                    "prefix_group": rec["prefix_group"],
                    "unit": rec["unit"],
                },
            }
            if "output_len" in rec:
                item["metadata"]["output_len"] = rec["output_len"]
            if self._count > 0:
                self._fp.write(",\n")
            self._fp.write(json.dumps(item, ensure_ascii=False))
        elif self.fmt == "csv":
            assert self._csv_writer is not None
            self._csv_writer.writerow({k: rec[k] for k in self._fieldnames})
        self._count += 1

    def close(self) -> None:
        if self.fmt == "sharegpt":
            self._fp.write("\n]\n")
        self._fp.close()

    def __enter__(self) -> "StreamingDatasetWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Group Assignment, Helpers & Statistics
# ---------------------------------------------------------------------------

def assign_prefix_groups(
    num_samples: int,
    prefix_groups: int,
    dist: str,
    order: str,
    rng: random.Random,
) -> List[int]:
    """Assign each sample to a prefix group ID in [0, prefix_groups - 1]."""
    if prefix_groups == 1:
        return [0] * num_samples

    if dist == "uniform":
        groups = [i % prefix_groups for i in range(num_samples)]
    elif dist == "zipf":
        weights = [1.0 / (k + 1) for k in range(prefix_groups)]
        groups = rng.choices(range(prefix_groups), weights=weights, k=num_samples)
    else:
        raise ValueError(f"Unsupported --prefix-group-dist '{dist}'")

    if order == "shuffle":
        rng.shuffle(groups)
    elif order == "grouped":
        groups.sort()
    elif order == "interleaved":
        buckets: Dict[int, List[int]] = {g: [] for g in range(prefix_groups)}
        for g in groups:
            buckets[g].append(g)
        interleaved: List[int] = []
        active = [g for g in range(prefix_groups) if buckets[g]]
        while active:
            next_active: List[int] = []
            for g in active:
                interleaved.append(buckets[g].pop())
                if buckets[g]:
                    next_active.append(g)
            active = next_active
        groups = interleaved
    else:
        raise ValueError(f"Unsupported --order '{order}'")

    return groups


def align_prefix_length(raw_prefix: int, total_len: int, block_size: int) -> int:
    if raw_prefix <= 0:
        return 0
    if raw_prefix >= total_len:
        if block_size <= 1:
            return total_len
        return (total_len // block_size) * block_size
    if block_size <= 1:
        return raw_prefix
    aligned = (raw_prefix // block_size) * block_size
    return min(aligned, total_len)


def percentile(sorted_vals: Sequence[int], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = int(math.floor(k))
    c = int(math.ceil(k))
    if f == c:
        return float(sorted_vals[f])
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def summarize_lengths(vals: Sequence[int]) -> Dict[str, Any]:
    s = sorted(vals)
    mean_v = statistics.fmean(s) if s else 0.0
    std_v = statistics.pstdev(s) if len(s) > 1 else 0.0
    return {
        "count": len(s),
        "min": s[0] if s else 0,
        "max": s[-1] if s else 0,
        "mean": round(mean_v, 2),
        "std": round(std_v, 2),
        "p50": round(percentile(s, 50), 2),
        "p90": round(percentile(s, 90), 2),
        "p95": round(percentile(s, 95), 2),
        "p99": round(percentile(s, 99), 2),
        "total": sum(s),
    }


def resolve_worker_count(
    requested_workers: int,
    num_samples: int,
    total_suffix_units: int,
    is_token_mode: bool,
) -> int:
    """Resolve effective worker count (`0` = auto heuristic to avoid spawn overhead on tiny jobs)."""
    if requested_workers < 0:
        raise ValueError(f"--workers must be >= 0, got {requested_workers}")
    if requested_workers == 1 or num_samples <= 1:
        return 1
    cpu_cnt = os.cpu_count() or 1
    if requested_workers > 1:
        return min(requested_workers, num_samples)

    # Auto mode (requested_workers == 0)
    # Only spawn processes when suffix generation work exceeds spawn/import overhead
    if is_token_mode:
        threshold = 50_000
    else:
        threshold = 15_000_000 if os.name == "nt" else 5_000_000
    if total_suffix_units < threshold:
        return 1
    return max(1, min(cpu_cnt, 8, num_samples))


# ---------------------------------------------------------------------------
# Main Concurrent & Streaming Generation Pipeline
# ---------------------------------------------------------------------------

def generate_dataset(
    args: argparse.Namespace,
    stream_to_disk: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    t_start = time.perf_counter()

    if args.num_samples < 1:
        raise ValueError("--num-samples must be >= 1")
    if not (0.0 <= args.cache_hit_rate <= 1.0):
        raise ValueError("--cache-hit-rate must be in [0.0, 1.0]")
    if args.prefix_groups < 1:
        raise ValueError("--prefix-groups must be >= 1")
    if args.block_size < 1:
        raise ValueError("--block-size must be >= 1")

    input_spec = resolve_length_spec(
        mean=args.mean_len,
        min_len=args.min_len,
        max_len=args.max_len,
        std=args.std,
        label="input",
    )

    output_spec: Optional[LengthSpec] = None
    if args.output_mean_len is not None:
        output_spec = resolve_length_spec(
            mean=args.output_mean_len,
            min_len=args.output_min_len,
            max_len=args.output_max_len,
            std=args.output_std,
            label="output",
        )
    elif any(v is not None for v in (args.output_min_len, args.output_max_len, args.output_std)):
        raise ValueError("--output-mean-len is required when setting output length parameters.")

    rng = random.Random(args.seed)
    source = TextSource.from_args(args.charset, args.custom_chars, args.vocab_file)
    tokenizer = TokenizerAdapter(args.tokenizer) if args.tokenizer else None
    unit_name = "token" if tokenizer else "char"

    # 1. Sample target lengths, prefix groups, and deterministic per-sample seeds
    target_input_lens = [sample_truncated_normal_int(input_spec, rng) for _ in range(args.num_samples)]
    target_output_lens: Optional[List[int]] = (
        [sample_truncated_normal_int(output_spec, rng) for _ in range(args.num_samples)]
        if output_spec is not None
        else None
    )
    groups = assign_prefix_groups(
        num_samples=args.num_samples,
        prefix_groups=args.prefix_groups,
        dist=args.prefix_group_dist,
        order=args.order,
        rng=rng,
    )
    target_prefix_lens = [
        align_prefix_length(int(round(length * args.cache_hit_rate)), length, args.block_size)
        for length in target_input_lens
    ]
    sample_seeds = [rng.randrange(0, 1 << 63) for _ in range(args.num_samples)]

    # Group -> set of needed prefix lengths & max prefix length
    group_needed_p: Dict[int, set] = {}
    max_prefix_per_group: Dict[int, int] = {}
    for g, p_len in zip(groups, target_prefix_lens):
        if p_len > 0:
            group_needed_p.setdefault(g, set()).add(p_len)
            if p_len > max_prefix_per_group.get(g, 0):
                max_prefix_per_group[g] = p_len

    # 2. Build ONE master prefix per group in main process (never shipped to workers!)
    group_master_texts: Dict[int, str] = {}
    group_master_ids: Dict[int, List[int]] = {}
    prefix_tails: Dict[Tuple[int, int], Tuple[int, int, List[int], str]] = {}

    if tokenizer is None:
        for g in sorted(max_prefix_per_group.keys()):
            max_p = max_prefix_per_group[g]
            if max_p > 0:
                g_marker = source.unique_marker_units(g, args.prefix_groups) if args.prefix_groups > 1 else None
                group_master_texts[g] = source.gen_chars(max_p, rng, leading_units=g_marker)
            else:
                group_master_texts[g] = ""
    else:
        tok_gen_main = TokenTextGenerator(source, tokenizer, rng)
        for g in sorted(max_prefix_per_group.keys()):
            max_p = max_prefix_per_group[g]
            if max_p > 0:
                g_marker = source.unique_marker_units(g, args.prefix_groups) if args.prefix_groups > 1 else None
                m_text, m_ids, cuts = tok_gen_main.build_master_prefix_index(
                    max_prefix_tokens=max_p,
                    needed_p_lens=group_needed_p.get(g, set()),
                    leading_units=g_marker,
                )
                group_master_texts[g] = m_text
                group_master_ids[g] = m_ids
                for req_p, cut_info in cuts.items():
                    prefix_tails[(g, req_p)] = cut_info
            else:
                group_master_texts[g] = ""
                group_master_ids[g] = []

    # 3. Prepare tasks & resolve concurrency
    all_tasks: List[Tuple[int, int, int, int, Optional[int], int]] = [
        (
            idx,
            groups[idx],
            target_input_lens[idx],
            target_prefix_lens[idx],
            target_output_lens[idx] if target_output_lens is not None else None,
            sample_seeds[idx],
        )
        for idx in range(args.num_samples)
    ]

    total_suffix_units = sum(t[2] - t[3] for t in all_tasks)
    if args.format == "sharegpt" and target_output_lens is not None:
        total_suffix_units += sum(target_output_lens)

    workers = resolve_worker_count(
        requested_workers=getattr(args, "workers", 0),
        num_samples=args.num_samples,
        total_suffix_units=total_suffix_units,
        is_token_mode=(tokenizer is not None),
    )

    # Split into balanced batches for smooth progress & bounded memory
    target_batches = max(1, workers * 4) if workers > 1 else max(1, min(args.num_samples, 16))
    batch_size = max(1, int(math.ceil(args.num_samples / target_batches)))
    batches = [all_tasks[i : i + batch_size] for i in range(0, args.num_samples, batch_size)]

    # 4. Execute batches (single-process or ProcessPoolExecutor) and stream results in exact order
    records: List[Dict[str, Any]] = []
    cache_sim = RadixPrefixCacheSimulator(block_size=args.block_size)
    total_sim_raw_hits = 0
    total_sim_block_hits = 0
    actual_input_lens: List[int] = []
    actual_prefix_lens: List[int] = []
    actual_output_lens: List[int] = []
    completed = 0
    last_progress_time = t_start
    show_progress = (not getattr(args, "quiet", False)) and (
        total_suffix_units >= (100_000 if tokenizer else 5_000_000) or args.num_samples >= 5000
    )

    writer: Optional[StreamingDatasetWriter] = (
        StreamingDatasetWriter(args.output, args.format, has_output_len=(output_spec is not None))
        if stream_to_disk
        else None
    )

    def consume_batch(
        batch_out: List[Tuple[int, int, int, int, int, str, Optional[int], Optional[str], Optional[List[int]]]]
    ) -> None:
        nonlocal total_sim_raw_hits, total_sim_block_hits, completed, last_progress_time
        for (
            idx, g, actual_len, actual_p_len, char_end,
            suffix_text, actual_out_len, assistant_text, suffix_ids
        ) in batch_out:
            prefix_text = group_master_texts.get(g, "")[:char_end] if char_end > 0 else ""
            prompt = prefix_text + suffix_text

            if tokenizer is None:
                raw_lcp, block_hit = cache_sim.insert_and_count_hit(prompt)
            else:
                p_ids = group_master_ids.get(g, [])[:actual_p_len] if actual_p_len > 0 else []
                full_ids = p_ids + (suffix_ids or [])
                raw_lcp, block_hit = cache_sim.insert_and_count_hit(full_ids)

            total_sim_raw_hits += raw_lcp
            total_sim_block_hits += block_hit

            rec: Dict[str, Any] = {
                "id": idx,
                "prompt": prompt,
                "input_len": actual_len,
                "prefix_len": actual_p_len,
                "suffix_len": actual_len - actual_p_len,
                "prefix_group": g,
                "unit": unit_name,
            }
            if actual_out_len is not None:
                rec["output_len"] = actual_out_len
                actual_output_lens.append(actual_out_len)

            actual_input_lens.append(actual_len)
            actual_prefix_lens.append(actual_p_len)

            if writer is not None:
                writer.write_record(rec, assistant_text=assistant_text)
            else:
                if assistant_text is not None:
                    rec["_assistant_response"] = assistant_text
                records.append(rec)

            completed += 1

        if show_progress:
            now = time.perf_counter()
            if completed == args.num_samples or (now - last_progress_time) >= 1.0:
                elapsed = max(1e-6, now - t_start)
                rate = completed / elapsed
                print(
                    f"  [progress] {completed}/{args.num_samples} "
                    f"({completed * 100.0 / args.num_samples:.1f}%) | "
                    f"{rate:.1f} samples/s | workers={workers}",
                    file=sys.stderr,
                )
                last_progress_time = now

    try:
        if workers == 1:
            _worker_init(
                source=source,
                tokenizer_spec=args.tokenizer,
                prefix_tails=prefix_tails,
                num_samples=args.num_samples,
                is_sharegpt=(args.format == "sharegpt"),
                base_seed=args.seed,
            )
            for b in batches:
                consume_batch(_worker_generate_batch(b))
        else:
            # Bounded in-flight window preserves output order while keeping RAM flat
            max_in_flight = workers * 2
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_worker_init,
                initargs=(
                    source,
                    args.tokenizer,
                    prefix_tails,
                    args.num_samples,
                    (args.format == "sharegpt"),
                    args.seed,
                ),
            ) as executor:
                pending: List[Future] = []
                batch_iter = iter(batches)
                for _ in range(min(max_in_flight, len(batches))):
                    pending.append(executor.submit(_worker_generate_batch, next(batch_iter)))

                while pending:
                    fut = pending.pop(0)
                    batch_out = fut.result()
                    try:
                        next_b = next(batch_iter)
                        pending.append(executor.submit(_worker_generate_batch, next_b))
                    except StopIteration:
                        pass
                    consume_batch(batch_out)
    finally:
        if writer is not None:
            writer.close()

    elapsed_sec = round(time.perf_counter() - t_start, 3)

    # 5. Build summary statistics
    total_input_units = sum(actual_input_lens)
    total_shared_prefix_units = sum(actual_prefix_lens)
    steady_state_hit_rate = (
        total_shared_prefix_units / total_input_units if total_input_units > 0 else 0.0
    )
    cold_start_raw_hit_rate = (
        total_sim_raw_hits / total_input_units if total_input_units > 0 else 0.0
    )
    cold_start_block_hit_rate = (
        total_sim_block_hits / total_input_units if total_input_units > 0 else 0.0
    )

    group_counts: Dict[int, int] = {}
    for g in groups:
        group_counts[g] = group_counts.get(g, 0) + 1

    warnings: List[str] = []
    if args.cache_hit_rate > 0 and args.prefix_groups >= args.num_samples:
        warnings.append(
            f"prefix_groups ({args.prefix_groups}) >= num_samples ({args.num_samples}): "
            "each group appears at most once, so cold-start cache hit rate will be ~0%."
        )
    if args.block_size > 1 and args.cache_hit_rate > 0 and input_spec.mean * args.cache_hit_rate < args.block_size:
        warnings.append(
            f"mean_len * cache_hit_rate ({input_spec.mean * args.cache_hit_rate:.1f}) < block_size ({args.block_size}): "
            "block alignment truncates most prefix lengths to 0."
        )

    summary: Dict[str, Any] = {
        "config": {
            "num_samples": args.num_samples,
            "unit": unit_name,
            "tokenizer": args.tokenizer,
            "charset": source.name,
            "word_mode": source.is_word_mode,
            "format": args.format,
            "output_path": args.output,
            "seed": args.seed,
            "workers": workers,
            "elapsed_sec": elapsed_sec,
            "cache_hit_rate_target": args.cache_hit_rate,
            "prefix_groups": args.prefix_groups,
            "prefix_group_dist": args.prefix_group_dist,
            "block_size": args.block_size,
            "order": args.order,
            "input_spec": {
                "mean": input_spec.mean,
                "min": input_spec.min_len,
                "max": input_spec.max_len,
                "std": round(input_spec.std, 4),
                "min_inferred": input_spec.min_inferred,
                "max_inferred": input_spec.max_inferred,
                "std_inferred": input_spec.std_inferred,
            },
            "output_spec": (
                {
                    "mean": output_spec.mean,
                    "min": output_spec.min_len,
                    "max": output_spec.max_len,
                    "std": round(output_spec.std, 4),
                    "min_inferred": output_spec.min_inferred,
                    "max_inferred": output_spec.max_inferred,
                    "std_inferred": output_spec.std_inferred,
                }
                if output_spec is not None
                else None
            ),
        },
        "input_length_stats": summarize_lengths(actual_input_lens),
        "prefix_length_stats": summarize_lengths(actual_prefix_lens),
        "output_length_stats": summarize_lengths(actual_output_lens) if actual_output_lens else None,
        "cache_stats": {
            "target_hit_rate": round(args.cache_hit_rate, 4),
            "steady_state_prefix_ratio": round(steady_state_hit_rate, 4),
            "simulated_cold_start_raw_hit_rate": round(cold_start_raw_hit_rate, 4),
            "simulated_cold_start_block_hit_rate": round(cold_start_block_hit_rate, 4),
            "active_prefix_groups": len(group_counts),
            "samples_per_group_min": min(group_counts.values()),
            "samples_per_group_max": max(group_counts.values()),
        },
        "warnings": warnings,
    }
    return records, summary


def write_dataset(records: List[Dict[str, Any]], output_path: str, fmt: str) -> None:
    """Write an in-memory list of records (for programmatic callers of generate_dataset)."""
    has_out = bool(records and "output_len" in records[0])
    with StreamingDatasetWriter(output_path, fmt, has_output_len=has_out) as writer:
        for rec in records:
            assistant_text = rec.get("_assistant_response")
            clean = {k: v for k, v in rec.items() if not k.startswith("_")}
            writer.write_record(clean, assistant_text=assistant_text)


def print_summary(summary: Dict[str, Any]) -> None:
    cfg = summary["config"]
    ispec = cfg["input_spec"]
    istats = summary["input_length_stats"]
    cstats = summary["cache_stats"]
    unit = cfg["unit"]
    elapsed = max(1e-6, cfg["elapsed_sec"])
    sps = cfg["num_samples"] / elapsed

    def tag(inferred: bool) -> str:
        return " (auto)" if inferred else ""

    lines = [
        "================ Dataset Generation Summary ================",
        f"Output File   : {cfg['output_path']} ({cfg['format']})",
        f"Samples       : {cfg['num_samples']} | Unit: {unit}"
        + (f" ({cfg['tokenizer']})" if cfg["tokenizer"] else ""),
        f"Charset/Vocab : {cfg['charset']} ({'word-level' if cfg['word_mode'] else 'char-level'}) | Seed: {cfg['seed']}",
        f"Performance   : {cfg['elapsed_sec']:.3f}s ({sps:.1f} samples/s, workers={cfg['workers']})",
        "",
        "[Input Length Distribution]",
        f"  Target Spec : mean={ispec['mean']}, min={ispec['min']}{tag(ispec['min_inferred'])}, "
        f"max={ispec['max']}{tag(ispec['max_inferred'])}, std={ispec['std']:.2f}{tag(ispec['std_inferred'])}",
        f"  Actual      : mean={istats['mean']}, std={istats['std']}, min={istats['min']}, max={istats['max']}",
        f"  Percentiles : P50={istats['p50']}, P90={istats['p90']}, P95={istats['p95']}, P99={istats['p99']} "
        f"(total={istats['total']} {unit}s)",
    ]

    if summary["output_length_stats"] is not None:
        ospec = cfg["output_spec"]
        ostats = summary["output_length_stats"]
        lines.extend([
            "",
            "[Output Length Distribution]",
            f"  Target Spec : mean={ospec['mean']}, min={ospec['min']}{tag(ospec['min_inferred'])}, "
            f"max={ospec['max']}{tag(ospec['max_inferred'])}, std={ospec['std']:.2f}{tag(ospec['std_inferred'])}",
            f"  Actual      : mean={ostats['mean']}, std={ostats['std']}, min={ostats['min']}, max={ostats['max']}",
            f"  Percentiles : P50={ostats['p50']}, P90={ostats['p90']}, P95={ostats['p95']}, P99={ostats['p99']} "
            f"(total={ostats['total']} {unit}s)",
        ])

    lines.extend([
        "",
        "[Prefix Cache Verification]",
        f"  Groups      : {cfg['prefix_groups']} (active={cstats['active_prefix_groups']}, "
        f"dist={cfg['prefix_group_dist']}, order={cfg['order']}, block_size={cfg['block_size']})",
        f"  Target Rate : {cstats['target_hit_rate'] * 100:.2f}%",
        f"  Steady-State: {cstats['steady_state_prefix_ratio'] * 100:.2f}% (shared prefix ratio)",
        f"  Cold-Start  : {cstats['simulated_cold_start_block_hit_rate'] * 100:.2f}% "
        f"(Radix Tree sim, raw LCP={cstats['simulated_cold_start_raw_hit_rate'] * 100:.2f}%)",
    ])

    if summary["warnings"]:
        lines.append("")
        lines.append("[Warnings]")
        for w in summary["warnings"]:
            lines.append(f"  ! {w}")

    lines.append("============================================================")
    print("\n".join(lines))


# ---------------------------------------------------------------------------
# CLI Argument Parser
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Generate a synthetic performance benchmark dataset with normal length distribution and prefix cache control.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    g_in = p.add_argument_group("Input length distribution (truncated normal)")
    g_in.add_argument("-n", "--num-samples", type=int, default=100, help="Number of samples to generate.")
    g_in.add_argument("--mean-len", type=float, required=True, help="Target mean input length (chars or tokens).")
    g_in.add_argument("--max-len", type=int, default=None, help="Max input length (if --min-len omitted, inferred symmetrically as max(1, 2*mean - max)).")
    g_in.add_argument("--min-len", type=int, default=None, help="Min input length (if --max-len omitted, inferred symmetrically as 2*mean - min).")
    g_in.add_argument("--std", type=float, default=None, help="Standard deviation (if omitted, inferred via 3-sigma from max/min).")

    g_out = p.add_argument_group("Output length distribution (optional, for LLM benchmarking)")
    g_out.add_argument("--output-mean-len", type=float, default=None, help="Target mean output length.")
    g_out.add_argument("--output-max-len", type=int, default=None, help="Max output length (auto-converts min if omitted).")
    g_out.add_argument("--output-min-len", type=int, default=None, help="Min output length (auto-converts max if omitted).")
    g_out.add_argument("--output-std", type=float, default=None, help="Std for output length (auto-inferred via 3-sigma if omitted).")

    g_cache = p.add_argument_group("Prefix cache simulation")
    g_cache.add_argument("--cache-hit-rate", type=float, default=0.0, help="Target prefix share ratio in [0.0, 1.0].")
    g_cache.add_argument("--prefix-groups", type=int, default=1, help="Number of distinct shared prefix groups.")
    g_cache.add_argument("--prefix-group-dist", choices=["uniform", "zipf"], default="uniform", help="How samples are distributed across prefix groups.")
    g_cache.add_argument("--block-size", type=int, default=1, help="KV cache block alignment granularity (e.g., 16 or 64).")
    g_cache.add_argument("--order", choices=["shuffle", "grouped", "interleaved"], default="shuffle", help="Sample ordering across prefix groups.")

    g_text = p.add_argument_group("Charset, vocabulary & unit")
    g_text.add_argument(
        "--charset",
        type=str,
        default="en_words",
        help=f"Built-in preset. Char-level: {', '.join(CHAR_PRESETS.keys())}. Word-level: {', '.join(WORD_PRESETS.keys())}.",
    )
    g_text.add_argument("--custom-chars", type=str, default=None, help="Custom character set string (overrides --charset).")
    g_text.add_argument("--vocab-file", type=str, default=None, help="Path to custom word/phrase file (overrides --charset).")
    g_text.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Optional tokenizer for exact token-level length (HuggingFace model name/path, or 'tiktoken:<encoding>').",
    )

    g_io = p.add_argument_group("Output, concurrency & reproducibility")
    g_io.add_argument("-o", "--output", type=str, default="dataset.jsonl", help="Output dataset file path.")
    g_io.add_argument("-f", "--format", choices=["jsonl", "sharegpt", "csv"], default="jsonl", help="Output dataset format.")
    g_io.add_argument("-w", "--workers", type=int, default=0, help="Concurrent worker processes (0=auto, 1=single-process).")
    g_io.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    g_io.add_argument("--stats-json", type=str, default=None, help="Optional path to save summary statistics as JSON.")
    g_io.add_argument("--quiet", action="store_true", help="Suppress stdout summary.")

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        _, summary = generate_dataset(args, stream_to_disk=True)
        if args.stats_json:
            parent = os.path.dirname(os.path.abspath(args.stats_json))
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(args.stats_json, "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
        if not args.quiet:
            print_summary(summary)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Offline unit tests and repository hygiene checks for dcu-test-tools.

Runs without GPU/DCU hardware or network access:
  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import ast
import importlib.util
import json
import py_compile
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
GEN_SCRIPT = REPO_ROOT / "benchmark" / "perf-dataset-generator" / "gen_perf_dataset.py"
PROBE_SCRIPT = REPO_ROOT / "diagnostics" / "pinned-memory-probe" / "pinned_memory_probe.py"
COLLECT_ENV_SCRIPT = REPO_ROOT / "diagnostics" / "collect-env" / "collect_env.py"
FA_SCRIPT = REPO_ROOT / "operators" / "flash-attn-out-repro" / "flash_attn_out_repro.py"

HYGIENE_TEXT_EXTS = {
    ".py",
    ".md",
    ".sh",
    ".toml",
    ".json",
    ".jsonl",
    ".csv",
    ".log",
    ".txt",
    ".yml",
    ".yaml",
}

# BEGIN_SENSITIVE_PATTERN_DEF
_SENSITIVE_RE = re.compile(
    r"(qwen4|bw1[0-9]{3}|bw6[0-9]|nmz[0-9]+|zhiwang|songjiajun|"
    r"harbor\.sourcefind|dtk26\.(04|10)|dtk\s*26\.(04|10)|vllm_hcu|engram|"
    r"(?<!\d)192\.168\.\d+\.\d+(?!\d)|"
    r"(?<!\d)10\.\d+\.\d+\.\d+(?!\d)|"
    r"(?<!\d)172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+(?!\d)|"
    r"(?<!\d)13\.13\.\d+\.\d+(?!\d))",
    re.IGNORECASE,
)
# END_SENSITIVE_PATTERN_DEF


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _strip_pattern_block(text: str) -> str:
    return re.sub(
        r"# BEGIN_SENSITIVE_PATTERN_DEF.*?# END_SENSITIVE_PATTERN_DEF",
        "",
        text,
        flags=re.DOTALL,
    )


class TestRepoHygiene(unittest.TestCase):
    def test_all_python_scripts_compile(self) -> None:
        for py_file in REPO_ROOT.rglob("*.py"):
            if ".git" in py_file.parts:
                continue
            with self.subTest(file=str(py_file.relative_to(REPO_ROOT))):
                py_compile.compile(str(py_file), doraise=True)

    def test_python_version_syntax_compatibility(self) -> None:
        # Bare-metal DCU host probe must stay Python 3.6 syntax-compatible
        ce_src = COLLECT_ENV_SCRIPT.read_text(encoding="utf-8")
        ast.parse(ce_src, filename=str(COLLECT_ENV_SCRIPT), feature_version=(3, 6))
        # Core local CLI & package must stay Python 3.8 syntax-compatible
        core_files = [REPO_ROOT / "dcu_tools.py"] + sorted((REPO_ROOT / "dcu_test_tools").glob("*.py"))
        for py_file in core_files:
            with self.subTest(file=str(py_file.relative_to(REPO_ROOT))):
                ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file), feature_version=(3, 8))

    def test_no_sensitive_internal_identifiers(self) -> None:
        self_path = Path(__file__).resolve()
        for path in REPO_ROOT.rglob("*"):
            if not path.is_file() or ".git" in path.parts:
                continue
            if path.suffix.lower() not in HYGIENE_TEXT_EXTS:
                continue
            text = path.read_text(encoding="utf-8", errors="strict")
            if path.resolve() == self_path:
                text = _strip_pattern_block(text)
            match = _SENSITIVE_RE.search(text)
            self.assertIsNone(
                match,
                f"Sensitive pattern {match.group(0)!r} found in {path.relative_to(REPO_ROOT)}"
                if match
                else None,
            )

    def test_each_standalone_tool_has_readme_and_zero_repo_imports(self) -> None:
        for script in (GEN_SCRIPT, PROBE_SCRIPT, COLLECT_ENV_SCRIPT, FA_SCRIPT):
            with self.subTest(script=str(script.relative_to(REPO_ROOT))):
                self.assertTrue(script.is_file(), f"Missing script: {script}")
                self.assertTrue((script.parent / "README.md").is_file(), f"Missing README next to {script}")
                src = script.read_text(encoding="utf-8")
                self.assertNotIn("dcu_test_tools", src, f"Standalone remote tool must not import repo package: {script}")

    def test_lf_line_endings(self) -> None:
        for path in REPO_ROOT.rglob("*"):
            if not path.is_file() or ".git" in path.parts:
                continue
            if path.suffix.lower() not in HYGIENE_TEXT_EXTS and path.name not in {"LICENSE", ".gitattributes"}:
                continue
            raw = path.read_bytes()
            self.assertNotIn(b"\r\n", raw, f"CRLF found in {path.relative_to(REPO_ROOT)}")

    def test_mitnc_license_present(self) -> None:
        lic = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("MIT + NO CLAUDE License (MITNC-1.0)", lic)
        self.assertIn("LicenseRef-MITNC-1.0", lic)
        self.assertIn("Copyright (c) 2026 EricSong", lic)
        self.assertIn("NO CLAUDE EXCLUSION", lic)


class TestPerfDatasetGenerator(unittest.TestCase):
    def test_char_mode_determinism_and_stats(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out1 = tmp / "run1.jsonl"
            out2 = tmp / "run2.jsonl"
            stats_path = tmp / "stats.json"

            common = [
                sys.executable,
                str(GEN_SCRIPT),
                "-n",
                "40",
                "--mean-len",
                "200",
                "--max-len",
                "320",
                "--output-mean-len",
                "64",
                "--output-min-len",
                "32",
                "--cache-hit-rate",
                "0.5",
                "--prefix-groups",
                "2",
                "--charset",
                "en_words",
                "--seed",
                "123",
                "--quiet",
            ]
            res1 = subprocess.run(
                common + ["-w", "1", "-o", str(out1), "--stats-json", str(stats_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res1.returncode, 0, res1.stderr)

            res2 = subprocess.run(
                common + ["-w", "2", "-o", str(out2)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res2.returncode, 0, res2.stderr)

            self.assertEqual(out1.read_bytes(), out2.read_bytes())

            lines = [json.loads(line) for line in out1.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(lines), 40)
            for row in lines:
                self.assertEqual(len(row["prompt"]), row["input_len"])
                self.assertGreaterEqual(row["input_len"], 80)
                self.assertLessEqual(row["input_len"], 320)
                self.assertIn("output_len", row)

            stats = json.loads(stats_path.read_text(encoding="utf-8"))
            self.assertEqual(stats["config"]["num_samples"], 40)
            self.assertAlmostEqual(stats["cache_stats"]["target_hit_rate"], 0.5, places=4)
            self.assertGreater(stats["cache_stats"]["simulated_cold_start_raw_hit_rate"], 0.35)

    def test_sharegpt_output_format(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "bench.json"
            res = subprocess.run(
                [
                    sys.executable,
                    str(GEN_SCRIPT),
                    "-n",
                    "10",
                    "--mean-len",
                    "128",
                    "--max-len",
                    "192",
                    "--cache-hit-rate",
                    "0.5",
                    "--charset",
                    "zh_words",
                    "-f",
                    "sharegpt",
                    "--seed",
                    "42",
                    "--quiet",
                    "-o",
                    str(out_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            rows = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(len(rows), 10)
            self.assertEqual(rows[0]["conversations"][0]["from"], "human")
            self.assertEqual(rows[0]["conversations"][1]["from"], "gpt")


class TestPinnedMemoryProbe(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = load_module("pinned_memory_probe", PROBE_SCRIPT)

    def test_parse_shape_and_devices(self) -> None:
        self.assertEqual(self.mod.parse_shape("1250028,128"), (1250028, 128))
        self.assertEqual(self.mod.parse_devices(None, 4), [0, 1, 2, 3])
        self.assertEqual(self.mod.parse_devices("2,3", 2), [2, 3])
        with self.assertRaises(ValueError):
            self.mod.parse_devices("0,1,2", 2)

    def test_resolve_chunk_spec(self) -> None:
        shape, nbytes = self.mod.resolve_chunk_spec(None, 256.0, "bf16")
        self.assertEqual(nbytes, 256 * 1024 * 1024)
        self.assertEqual(shape, (128 * 1024 * 1024,))

        shape2, nbytes2 = self.mod.resolve_chunk_spec((1024, 128), 10.0, "fp32")
        self.assertEqual(shape2, (1024, 128))
        self.assertEqual(nbytes2, 1024 * 128 * 4)

    def test_probe_only_cli_json(self) -> None:
        res = subprocess.run(
            [
                sys.executable,
                str(PROBE_SCRIPT),
                "--probe-only",
                "--workers",
                "2",
                "--devices",
                "0,1",
                "--chunks",
                "16",
                "--chunk-mb",
                "128",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        json_start = res.stdout.index("{")
        payload = json.loads(res.stdout[json_start:])
        self.assertEqual(payload["plan"]["workers"], 2)
        self.assertEqual(payload["plan"]["devices"], [0, 1])
        self.assertAlmostEqual(payload["plan"]["per_worker_gib"], 2.0, places=4)
        self.assertAlmostEqual(payload["plan"]["total_target_gib"], 4.0, places=4)


class TestFlashAttnOutRepro(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = load_module("flash_attn_out_repro", FA_SCRIPT)

    def test_parse_seqlens_and_backend_aliases(self) -> None:
        self.assertEqual(self.mod.parse_seqlens("1,2"), [1, 2])
        self.assertEqual(self.mod.parse_seqlens("10, 43, 64"), [10, 43, 64])
        self.assertEqual(self.mod.normalize_backend("hcu"), "dcu")
        self.assertEqual(self.mod.normalize_backend("dcu"), "dcu")
        self.assertEqual(self.mod.normalize_backend("nv"), "cuda")
        self.assertEqual(self.mod.normalize_backend("cuda"), "cuda")

    def test_cli_help(self) -> None:
        res = subprocess.run(
            [sys.executable, str(FA_SCRIPT), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("--seqlens", res.stdout)
        self.assertIn("--cpu-self-check", res.stdout)

    def test_cpu_self_check_if_torch_installed(self) -> None:
        if importlib.util.find_spec("torch") is None:
            self.skipTest("torch not installed in local offline environment")
        res = subprocess.run(
            [sys.executable, str(FA_SCRIPT), "--cpu-self-check"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        payload = json.loads(res.stdout)
        self.assertEqual(payload["seqlens"], [1, 2])
        self.assertEqual(len(payload["reference_head"]), 6)


if __name__ == "__main__":
    unittest.main()

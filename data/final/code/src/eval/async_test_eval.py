"""Asynchronous GPU-2 `test-789` evaluation manager triggered strictly on `best_ckpt` updates.

Design guarantees:
1. Passive audit only: never feeds metrics back into validation selection or early stopping.
2. Immutable snapshots: copies `best_ckpt` to `best_snapshots/step_<N>/` synchronously
   before queuing GPU-2 evaluation so later updates can never overwrite weights mid-eval.
3. Zero training slowdown: runs `scripts/eval_stage1_test.py` on a dedicated idle GPU
   (default GPU 2, port 29598) in a serialized background worker thread.
4. Trigger discipline: ONLY called when validation strictly improves `best_ckpt`.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any


class AsyncTestEvaluator:
    """Serialized background FIFO worker running `eval_stage1_test.py` on an idle GPU."""

    def __init__(
        self,
        version_tag: str,
        run_dir: Path,
        project_root: Path,
        gpu: str = "2",
        vllm_port: int = 29598,
        seed: int = 44,
        enabled: bool = True,
        eval_script: Path | None = None,
        python_bin: str | None = None,
    ) -> None:
        self.version_tag = str(version_tag)
        self.run_dir = Path(run_dir).resolve()
        self.project_root = Path(project_root).resolve()
        self.gpu = str(gpu)
        self.vllm_port = int(vllm_port)
        self.seed = int(seed)
        self.enabled = bool(enabled)
        self.eval_script = (
            Path(eval_script).resolve()
            if eval_script is not None
            else (self.project_root / "scripts" / "eval_stage1_test.py")
        )
        self.python_bin = python_bin or sys.executable

        self.snapshots_root = self.run_dir / "best_snapshots"
        self.test_evals_root = self.run_dir / "test_evals"
        self.history_path = self.run_dir / "test_eval_history.jsonl"

        self._queue: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._lock = threading.Lock()
        self._active_proc: subprocess.Popen[Any] | None = None
        self._stop_requested = False
        self._history: list[dict[str, Any]] = []
        self._triggered_steps: list[int] = []
        self._worker: threading.Thread | None = None

        if self.enabled:
            self.snapshots_root.mkdir(parents=True, exist_ok=True)
            self.test_evals_root.mkdir(parents=True, exist_ok=True)
            self._worker = threading.Thread(
                target=self._worker_loop,
                name=f"async-test-eval-{self.version_tag}",
                daemon=True,
            )
            self._worker.start()

    @property
    def triggered_steps(self) -> list[int]:
        with self._lock:
            return list(self._triggered_steps)

    @property
    def history(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._history)

    def trigger_on_best_update(
        self,
        step: int,
        best_ckpt_dir: Path,
        val_summary: dict[str, Any] | None = None,
    ) -> Path | None:
        """Snapshot `best_ckpt_dir` immediately and enqueue GPU-2 `test-789` evaluation."""
        if not self.enabled:
            return None

        best_ckpt_dir = Path(best_ckpt_dir).resolve()
        if not best_ckpt_dir.exists():
            print(
                f"[{self.version_tag}][AsyncTestEval] Skip step={step}: missing {best_ckpt_dir}",
                flush=True,
            )
            return None

        snap_dir = self.snapshots_root / f"step_{int(step):04d}"
        if snap_dir.exists():
            shutil.rmtree(snap_dir)
        shutil.copytree(best_ckpt_dir, snap_dir)

        out_dir = self.test_evals_root / f"step_{int(step):04d}"
        out_dir.mkdir(parents=True, exist_ok=True)

        job = {
            "step": int(step),
            "snap_dir": snap_dir,
            "out_dir": out_dir,
            "val_summary": dict(val_summary or {}),
            "enqueued_at": time.time(),
        }
        with self._lock:
            self._triggered_steps.append(int(step))
        self._queue.put(job)
        print(
            f"[{self.version_tag}][AsyncTestEval] Triggered test-789 on GPU {self.gpu} "
            f"(port {self.vllm_port}) for new best step={step} -> {snap_dir.name}",
            flush=True,
        )
        return snap_dir

    def _run_one_job(self, job: dict[str, Any]) -> None:
        step = int(job["step"])
        snap_dir = Path(job["snap_dir"])
        out_dir = Path(job["out_dir"])
        val_summary = job["val_summary"]
        log_path = out_dir / "eval_test789.log"

        cmd = [
            self.python_bin,
            "-u",
            str(self.eval_script),
            "--version-tag",
            f"{self.version_tag}-step{step}",
            "--ckpt-dir",
            str(snap_dir),
            "--out-dir",
            str(out_dir),
            "--project-root",
            str(self.project_root),
            "--split",
            "test",
            "--gpu",
            self.gpu,
            "--vllm-port",
            str(self.vllm_port),
            "--seed",
            str(self.seed),
        ]

        t0 = time.time()
        rc = -1
        try:
            child_env = os.environ.copy()
            child_env.pop("CUDA_VISIBLE_DEVICES", None)
            with open(log_path, "w", encoding="utf-8") as log_fp:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(self.project_root),
                    env=child_env,
                    stdout=log_fp,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                with self._lock:
                    self._active_proc = proc
                rc = proc.wait()
        except Exception as exc:
            print(
                f"[{self.version_tag}][AsyncTestEval] ERROR launching step={step}: {exc}",
                flush=True,
            )
            rc = -1
        finally:
            with self._lock:
                self._active_proc = None

        elapsed_min = round((time.time() - t0) / 60.0, 2)
        report_path = out_dir / "test789_ceiling_report.json"
        rec: dict[str, Any] = {
            "version_tag": self.version_tag,
            "step": step,
            "snapshot_dir": str(snap_dir),
            "report_path": str(report_path),
            "returncode": int(rc),
            "elapsed_min": elapsed_min,
            "val_summary": val_summary,
            "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

        if rc == 0 and report_path.exists():
            try:
                rep = json.loads(report_path.read_text(encoding="utf-8"))
                m_raw = rep.get("test789_raw_greedy", {})
                m_trie = rep.get("test789_trie_greedy", {})
                m_m8 = rep.get("test789_mbr8", {})
                m_m16 = rep.get("test789_mbr16", {})
                rec.update(
                    {
                        "raw_jaccard": m_raw.get("jaccard"),
                        "raw_f1": m_raw.get("f1"),
                        "raw_ddi": m_raw.get("ddi_rate"),
                        "raw_parse": m_raw.get("format_parse_rate"),
                        "trie_jaccard": m_trie.get("jaccard"),
                        "trie_f1": m_trie.get("f1"),
                        "trie_ddi": m_trie.get("ddi_rate"),
                        "trie_meds": m_trie.get("avg_pred_meds"),
                        "mbr8_jaccard": m_m8.get("jaccard"),
                        "mbr8_f1": m_m8.get("f1"),
                        "mbr8_ddi": m_m8.get("ddi_rate"),
                        "mbr16_jaccard": m_m16.get("jaccard"),
                        "mbr16_f1": m_m16.get("f1"),
                        "mbr16_ddi": m_m16.get("ddi_rate"),
                        "mbr16_meds": m_m16.get("avg_pred_meds"),
                        "oracle_pass8": rep.get("test789_oracle_pass_at_8"),
                        "oracle_safe_pass8": rep.get("test789_oracle_safe_pass_at_8"),
                        "oracle_pass16": rep.get("test789_oracle_pass_at_16"),
                        "oracle_safe_pass16": rep.get("test789_oracle_safe_pass_at_16"),
                    }
                )
                print(
                    f"[{self.version_tag}][AsyncTestEval DONE s={step} ({elapsed_min:.1f}m)] "
                    f"Raw J={rec['raw_jaccard']*100:.2f}% (DDI {rec['raw_ddi']*100:.2f}%) | "
                    f"Trie J={rec['trie_jaccard']*100:.2f}% F1={rec['trie_f1']*100:.2f}% "
                    f"(DDI {rec['trie_ddi']*100:.2f}%, Meds {rec['trie_meds']:.2f}) | "
                    f"MBR@8 J={rec['mbr8_jaccard']*100:.2f}% (DDI {rec['mbr8_ddi']*100:.2f}%) | "
                    f"MBR@16 J={rec['mbr16_jaccard']*100:.2f}% F1={rec['mbr16_f1']*100:.2f}% "
                    f"(DDI {rec['mbr16_ddi']*100:.2f}%)",
                    flush=True,
                )
            except Exception as exc:
                rec["parse_error"] = str(exc)
                print(
                    f"[{self.version_tag}][AsyncTestEval WARN s={step}] Report parse error: {exc}",
                    flush=True,
                )
        else:
            print(
                f"[{self.version_tag}][AsyncTestEval FAIL s={step}] rc={rc}, see {log_path}",
                flush=True,
            )

        with self._lock:
            self._history.append(rec)
        with open(self.history_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _worker_loop(self) -> None:
        while True:
            job = self._queue.get()
            try:
                if job is None:
                    return
                if not self._stop_requested:
                    self._run_one_job(job)
            finally:
                self._queue.task_done()

    def shutdown(self, wait_pending: bool = True, timeout_sec: float | None = None) -> None:
        """Stop the background worker cleanly, optionally draining queued evaluations first."""
        if not self.enabled or self._worker is None:
            return
        if not wait_pending:
            self._stop_requested = True
            with self._lock:
                proc = self._active_proc
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except Exception:
                    proc.terminate()
        self._queue.put(None)
        self._worker.join(timeout=timeout_sec)

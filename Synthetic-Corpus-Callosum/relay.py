"""Run an SCC experiment using an external artifact directory."""

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PORTABLE = {"bind": "bind", "data": "data", "train": "train", "infer": "inference"}
PROGRAMS = {
    "train-base": "training/relay_single_pass_train.py",
    "train-bidirectional": "training/relay_bidirectional_a800.py",
    "train-instruct": "training/train_instr.py",
    "train-mamba": "training/mamba_train.py",
    "train-qwen3": "training/heavy_relay_train.py",
    "prepare-windows": "training/relay_single_pass_data.py",
    "publish-windows": "training/relay_stream_publish.py",
    "align-plans": "training/relay_plan_stream.py",
    "audit-alignment": "training/common_endpoint_audit.py",
    "benchmark-base": "evaluation/base/eval.py",
    "benchmark-instruct": "evaluation/instruct/eval.py",
    "benchmark-mamba": "evaluation/mamba/eval.py",
    "long-base": "evaluation/base/long_eval.py",
    "long-mamba": "evaluation/mamba/long_eval.py",
    "diagnose-base": "evaluation/base/diag.py",
    "diagnose-mamba": "evaluation/mamba/diag.py",
    "judge": "evaluation/base/judge.py",
    "inspect": "analysis/inspect_checkpoint.py",
    "prepare-benchmark": "evaluation/base/prepare.py",
    "qwen3-choices": "evaluation/qwen3/relay_base_bench.py",
    "qwen3-answers": "evaluation/qwen3/relay_full_generation_bench.py",
    "compare": "analysis/compare.py",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, default=Path.cwd())
    parser.add_argument("operation", choices=[*PORTABLE, *PROGRAMS])
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    opts = parser.parse_args()
    workdir = opts.workdir.resolve()
    if not workdir.is_dir():
        parser.error(f"Missing experiment directory: {workdir}")
    if opts.operation in PORTABLE:
        sys.path.insert(0, str(ROOT))
        os.chdir(workdir)
        from importlib import import_module

        sys.argv = [opts.operation, *opts.arguments]
        return import_module("layer_relay." + PORTABLE[opts.operation]).main()
    script = ROOT / PROGRAMS[opts.operation]
    env = os.environ.copy()
    paths = [str(ROOT / "evaluation/base"), str(ROOT / "training")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    os.chdir(workdir)
    os.execve(sys.executable, [sys.executable, str(script), *opts.arguments], env)


if __name__ == "__main__":
    main()

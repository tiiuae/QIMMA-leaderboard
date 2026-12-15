#!/usr/bin/env python3
"""run_qimma_lmeval.py for multi-node runs (run_evals.sh --nnodes N > 1).

The launcher plans TP and DP from this node's GPUs only, and refuses a model
that does not fit on one node. This runs it unchanged except for that plan:
TP = GPUs per node, DP = 1. The start-up hook (qimma/site/sitecustomize.py)
then adds pipeline_parallel_size = QIMMA_PP_SIZE and the Ray executor, so one
vLLM engine spans every node of the Ray cluster. With DP = 1 lm-eval keeps that
single in-process engine for the whole run.
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("run_qimma_lmeval", os.path.join(HERE, "run_qimma_lmeval.py"))
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)
GPUS_PER_NODE = int(os.environ.get("GPUS_PER_NODE", "8"))


def infer_parallelism(gpus, weight_bytes, heads):
    nodes = int(os.environ.get("QIMMA_PP_SIZE", "1"))
    print(f"Multi-node plan: TP={GPUS_PER_NODE} per node x PP={nodes} nodes, DP=1", flush=True)
    return GPUS_PER_NODE, 1


launcher.infer_parallelism = infer_parallelism
if __name__ == "__main__":
    sys.argv = ["run_qimma_lmeval.py"] + sys.argv[1:]
    try:
        raise SystemExit(launcher.main())
    except (RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

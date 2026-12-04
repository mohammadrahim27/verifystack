"""Layer 5: the diagnosis agent (designed interface; only simple rules for now).

When a candidate fails (it won't build, its accuracy drops, or it misses the
timing budget), a Diagnoser looks at the failure and proposes *fixes*: new
configs to try. The verifier stays the judge: a fix is only accepted if the
new candidate passes verification. That is what makes it safe to let an LLM
propose fixes later. The LLM can be wrong, but it can't ship a wrong model.

Contract:
    Diagnoser.diagnose(failure: dict) -> list of Proposal

failure = {
    "backend": "ort-cpu", "config": {...}, "stage": "build" | "accuracy" | "timing",
    "error": "text of the exception, if stage == build",
    "verify_report": {... verifier report, if it got that far ...},
    "model_summary": {"inputs": [...], "ops": {"Conv": 52, ...}, "first_nodes": [...], "last_nodes": [...]},
}
"""
from collections import Counter


class Proposal(object):
    def __init__(self, reason, config_patch, confidence=0.5):
        self.reason = reason                # plain-English explanation for the user
        self.config_patch = config_patch    # dict merged into the failed config
        self.confidence = confidence

    def to_dict(self):
        return {"reason": self.reason, "config_patch": self.config_patch, "confidence": self.confidence}


class Diagnoser(object):
    def diagnose(self, failure):
        raise NotImplementedError


def model_summary(model_path, n_edge_nodes=2):
    """Small description of the model graph, for diagnosers (and later an LLM prompt)."""
    try:
        import onnx
    except ImportError:
        return {}
    m = onnx.load(model_path, load_external_data=False)
    nodes = [n for n in m.graph.node]
    heavy = [n.name for n in nodes if n.name and n.op_type in ("Conv", "Gemm", "MatMul", "ConvTranspose")]
    return {"ops": dict(Counter(n.op_type for n in nodes)), "n_nodes": len(nodes),
            "first_nodes": heavy[:n_edge_nodes], "last_nodes": heavy[-n_edge_nodes:]}


class RuleBasedDiagnoser(Diagnoser):
    """Hand-written rules covering the most common porting failures."""

    def diagnose(self, failure):
        stage, cfg = failure.get("stage"), failure.get("config", {})
        precision = cfg.get("precision")
        summary = failure.get("model_summary") or {}
        err = (failure.get("error") or "").lower()
        out = []
        if stage == "accuracy" and precision == "int8":
            edges = (summary.get("first_nodes") or []) + (summary.get("last_nodes") or [])
            if failure.get("backend") == "ort-cpu" and edges and not cfg.get("exclude_nodes"):
                out.append(Proposal(
                    "INT8 lost accuracy. The first and last layers are usually the most sensitive to "
                    "8-bit rounding; keep them in FP32 (mixed precision).",
                    {"exclude_nodes": edges}, 0.6))
            out.append(Proposal("INT8 lost accuracy; FP16 is usually close to FP32 accuracy.",
                                {"precision": "fp16"} if failure.get("backend") == "tensorrt"
                                else {"precision": "fp32"}, 0.4))
            out.append(Proposal("Calibrate INT8 on real frames from your camera (--images or --inputs); "
                                "random inputs give poor INT8 scales.", {}, 0.3))
        elif stage == "accuracy" and precision == "fp16":
            out.append(Proposal("FP16 changed the outputs. Often a layer overflows FP16's range "
                                "(e.g. large sums before a softmax); try FP32.", {"precision": "fp32"}, 0.5))
        elif stage == "build":
            if "int8" in err:
                out.append(Proposal("This chip can't do fast INT8; use FP16.", {"precision": "fp16"}, 0.8))
            elif "parse" in err or "unsupported" in err or "opset" in err:
                out.append(Proposal("The engine can't read part of the model. Re-export the model with an "
                                    "older ONNX opset (e.g. 11 or 13 for TensorRT 8.2) or simplify it with "
                                    "onnx-simplifier.", {}, 0.5))
        elif stage == "timing":
            if cfg.get("spin") is False:
                out.append(Proposal("Too slow with thread spinning off; try spinning on.", {"spin": True}, 0.3))
            if precision == "fp32":
                out.append(Proposal("Too slow in FP32; try lower precision.",
                                    {"precision": "fp16" if failure.get("backend") == "tensorrt" else "int8"}, 0.5))
        return out


class LLMDiagnoser(Diagnoser):
    """Planned: ask an LLM to read the failure (logs, verifier report, model summary) and propose patches.

    Sketch:
      prompt = system rules + json.dumps(failure) + list of allowed config keys per backend
      ask for JSON: [{"reason": ..., "config_patch": {...}, "confidence": 0-1}]
      validate keys against backend.config_space(), drop anything unknown
      return Proposals (the tuner then verifies every one; nothing unverified is kept)
    """

    def __init__(self, client=None, model=None):
        self.client, self.model = client, model

    def diagnose(self, failure):
        raise NotImplementedError("LLM diagnoser is a designed interface; not built yet")

"""Lets vLLM load pplx-decider-v1.3 (OpenJev 1.0) as its D3ForSequenceClassification model.

vLLM 0.34 already serves this kind of checkpoint: a bare Qwen3_5Model, readout.safetensors (one
row per answer code) and decision_config.json. It reads the readout at the last prompt token, with
the full-attention layers noncausal and the Gated DeltaNet layers causal. In Perplexity's
`separate` mode, the one OpenJev uses, every question is its own sequence and its readout marker
is the last token, so that is Decider's own computation.

vLLM checks decision_config.json for format_version 1; pplx-decider-v1.3 writes 2. Its fields are
the ones vLLM reads (attention_mode, pooling, codes, token_ids). The prompt protocol, which differs
from earlier Deciders, lives in joint_config.json and is built by OpenJev, not by vLLM. So a
version-2 config passes vLLM's check once its protocol is the one OpenJev builds (version 4).
"""
import json
import os
from pathlib import Path

PROTOCOL_VERSION = 4


def accept_format_2():
    from vllm.model_executor.models import config as models_config

    base = models_config.MODELS_CONFIG_MAP["D3ForSequenceClassification"]
    if getattr(base, "openjev", False):
        return

    class DeciderConfig(base):
        openjev = True

        @staticmethod
        def verify_and_update_model_config(model_config):
            hf_config = model_config.hf_config
            decision = getattr(hf_config, "decision_config", None)
            if not (isinstance(decision, dict) and decision.get("format_version") == 2):
                return base.verify_and_update_model_config(model_config)
            joint = Path(model_config.model) / "joint_config.json"
            if not joint.is_file() or json.loads(joint.read_text()).get("version") != PROTOCOL_VERSION:
                raise ValueError("decision_config.json format_version 2 needs joint_config.json protocol version 4")
            hf_config.decision_config = {**decision, "format_version": 1}
            try:
                base.verify_and_update_model_config(model_config)
            finally:
                hf_config.decision_config = decision

    models_config.MODELS_CONFIG_MAP["D3ForSequenceClassification"] = DeciderConfig


def register():
    """vllm.general_plugins entry point: also for `vllm serve` on these checkpoints. With
    OPENJEV_DECIDER_ISOLATED=1 it also installs the isolated-question layout (decider_isolated)."""
    accept_format_2()
    if os.environ.get("OPENJEV_DECIDER_ISOLATED") == "1":
        from .decider_isolated import install

        install()

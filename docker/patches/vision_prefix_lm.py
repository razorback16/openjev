"""Give DiffusionGemma's image tokens the bidirectional attention it was trained with.

DiffusionGemma's checkpoint config sets ``use_bidirectional_attention: "vision"``, so
tokens inside one image are meant to see each other in both directions. vLLM already
does this for Gemma4: the generic model state calls ``compute_mm_prefix_ranges`` and
hands the ranges to ``build_attn_metadata``, which the Triton backend applies.
DiffusionGemma has its own ``prepare_attn`` and never passes them, so image tokens are
prefilled causally and each patch sees only the patches before it.

This edits the installed vLLM source in the image. It is deliberately narrow: two
anchors, both of which must match exactly once, or the build fails rather than guesses.
Upstream fix pending; drop this once DiffusionGemma passes the ranges itself.
"""
import pathlib
import sys

IMPORT_ANCHOR = "from vllm.v1.worker.gpu.attn_utils import build_attn_metadata\n"
CALL_ANCHOR = """        return build_attn_metadata(
            attn_groups=attn_groups,"""
GUARD = """        # Image tokens attend bidirectionally within their own span, as the
        # checkpoint's use_bidirectional_attention="vision" asks. Same helper
        # and the same conditions the generic model state uses for Gemma4.
        _mm_ranges = None
        if (
            self.supports_mm_inputs
            and self.encoder_cache is not None
            and self.model_config.is_mm_prefix_lm
        ):
"""
TAIL = """        return build_attn_metadata(
            mm_req_doc_ranges=_mm_ranges,
            attn_groups=attn_groups,"""

# vLLM up to October 2026 (OpenJev 0.7): the helper sits in attn_utils and takes request ids
OLD_API = (
    "from vllm.v1.worker.gpu.attn_utils import build_attn_metadata, compute_mm_prefix_ranges\n",
    GUARD + """            _mm_ranges = compute_mm_prefix_ranges(
                req_ids=input_batch.req_ids,
                mm_features=self.encoder_cache.mm_features,
                sliding_window=self.model_config.get_sliding_window(),
            )
""" + TAIL)
# vLLM 0.34: the helper moved to the attention backends' utils and takes each request's
# features; the arguments are the ones vllm/v1/worker/gpu/model_states/default.py passes
NEW_API = (
    IMPORT_ANCHOR + "from vllm.v1.attention.backends.utils import compute_mm_prefix_ranges\n",
    GUARD + """            _mm_features = self.encoder_cache.mm_features
            _model = getattr(self, "model", None)
            _mm_ranges = compute_mm_prefix_ranges(
                [_mm_features.get(req_id, ()) for req_id in input_batch.req_ids],
                sliding_window=self.model_config.get_sliding_window(),
                clamp_sliding_window=getattr(_model, "mm_prefix_clamp_sliding_window", False)
                or getattr(self.model_config.hf_text_config, "mm_prefix_clamp_sliding_window", False),
                span_pad=getattr(_model, "mm_prefix_span_leading_pad_modulus", 0),
            )
""" + TAIL)


def patch(text: str, new_api: bool) -> str:
    import_new, call_new = NEW_API if new_api else OLD_API
    for anchor, new in ((IMPORT_ANCHOR, import_new), (CALL_ANCHOR, call_new)):
        if text.count(anchor) != 1:
            raise SystemExit(f"vision patch: expected exactly one match for {anchor.splitlines()[0]!r}, "
                             f"found {text.count(anchor)}. The pinned vLLM source moved.")
        text = text.replace(anchor, new)
    return text


def main() -> None:
    path = pathlib.Path(sys.argv[1])  # vllm/model_executor/models/diffusion_gemma.py
    utils = path.parents[2] / "v1" / "attention" / "backends" / "utils.py"
    new_api = utils.exists() and "def compute_mm_prefix_ranges(\n    mm_features_per_req" in utils.read_text()
    patched = patch(path.read_text(), new_api)
    compile(patched, str(path), "exec")  # never leave a file that cannot import
    path.write_text(patched)
    print(f"vision patch applied to {path}")


if __name__ == "__main__":
    main()

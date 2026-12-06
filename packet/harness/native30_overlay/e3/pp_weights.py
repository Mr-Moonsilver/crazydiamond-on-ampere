"""Build-6 target weight ownership; consulted only while constructing the model."""
import os

from vllm.model_executor.models.utils import PPMissingLayer


class RemotePipelineWeight(PPMissingLayer):
    def forward(self, *args, **kwargs):
        raise RuntimeError("non-owner attempted to use a pipeline-local weight")


def omit(vllm_config, is_owner):
    enabled = os.environ.get("FLASH_S5_DROP_UNUSED_PP_WEIGHTS", "0")
    if enabled == "0":
        return False
    if enabled != "1":
        raise ValueError("FLASH_S5_DROP_UNUSED_PP_WEIGHTS expects 0 or 1")
    if vllm_config.speculative_config is not None:
        # D3 (seam_ppweights.py): P7 binds the drafter's input to the host table and its head to the target's
        from .mtp_inputs import drafter_input_owner_check

        qualified, why = drafter_input_owner_check(vllm_config)
        if not qualified:
            raise ValueError("PP target weight removal needs a qualified drafter input owner: %s" % (why,))
    if vllm_config.model_config.hf_text_config.tie_word_embeddings:
        raise ValueError("PP target weight removal requires untied weights")
    return not is_owner

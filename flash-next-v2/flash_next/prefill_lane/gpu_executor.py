"""GPU chunk forward executor for the prefill lane on latest vLLM (b338d2085f).

Executes one bounded prefill ChunkDispatch on private InputBuffers, a dedicated workspace
lane, the prefill green-context stream, and isolated TP/PP communicators, synchronizing a
GPU completion event before reporting the chunk done (completion != submission, V2 §3).
"""

from __future__ import annotations

import contextlib
from typing import Any

import numpy as np

from flash_next.prefill_lane.gpu_comm import use_prefill_tp_comm
from flash_next.prefill_lane.scheduler_state import ChunkDispatch
from flash_next.prefill_lane.topology import StageTransport, TopologySpec, TpCommunicator


class GpuPrefillChunkExecutor:
    """Runs bounded eager prefill chunks against a shared vLLM GPUModelRunner."""

    def __init__(
        self,
        runner: Any,
        topology: TopologySpec,
        max_chunk_tokens: int,
        prefill_stream: Any | None = None,
        workspace_lane: int = 1,
    ) -> None:
        self._runner = runner
        self._topology = topology
        self._max_chunk_tokens = max_chunk_tokens
        self._prefill_stream = prefill_stream
        self._workspace_lane = workspace_lane
        self._input_buffers: Any = None

    def _ensure_buffers(self) -> Any:
        if self._input_buffers is not None:
            return self._input_buffers
        from vllm.v1.worker.gpu.input_batch import InputBuffers

        self._input_buffers = InputBuffers(
            max_num_reqs=1,
            max_num_tokens=self._max_chunk_tokens,
            device=self._runner.device,
        )
        return self._input_buffers

    def execute_chunk(
        self,
        chunk: ChunkDispatch,
        topology: TopologySpec,
        stage_transport: StageTransport,
        tp_comm: TpCommunicator,
    ) -> bool:
        """Run one chunk on the prefill stream and wait for its completion event."""
        if not chunk.token_ids:
            raise ValueError(f"chunk for {chunk.req_id} missing token_ids for GPU execution")
        if len(chunk.token_ids) != chunk.num_tokens:
            raise ValueError(
                f"chunk token_ids len ({len(chunk.token_ids)}) != num_tokens ({chunk.num_tokens})"
            )
        if chunk.num_tokens > self._max_chunk_tokens:
            raise ValueError(
                f"chunk num_tokens ({chunk.num_tokens}) exceeds max_chunk_tokens ({self._max_chunk_tokens})"
            )

        import torch
        from vllm.config.compilation import CUDAGraphMode
        from vllm.forward_context import BatchDescriptor, set_forward_context
        from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
        from vllm.v1.worker.gpu.input_batch import InputBatch
        from vllm.v1.worker.workspace import use_workspace_lane

        runner = self._runner
        bufs = self._ensure_buffers()
        n = chunk.num_tokens
        end_pos = chunk.start_token + n
        stream = self._prefill_stream
        is_cuda = getattr(runner.device, "type", "") == "cuda"
        stream_ctx = torch.cuda.stream(stream) if (stream is not None and is_cuda) else contextlib.nullcontext()
        ws_ctx = use_workspace_lane(self._workspace_lane) if self._workspace_lane > 0 else contextlib.nullcontext()

        with (
            torch.inference_mode(),
            stream_ctx,
            ws_ctx,
            use_prefill_tp_comm(tp_comm, stream=stream),
        ):
            # Populate private InputBuffers (never touches decode's runner.input_buffers).
            bufs.input_ids[:n].copy_(
                torch.tensor(chunk.token_ids, dtype=torch.int32, device=runner.device),
                non_blocking=is_cuda,
            )
            bufs.positions[:n].copy_(
                torch.arange(chunk.start_token, end_pos, dtype=torch.int64, device=runner.device),
                non_blocking=is_cuda,
            )
            bufs.is_padding[:n].zero_()
            bufs.query_start_loc[0] = 0
            bufs.query_start_loc[1] = n
            bufs.seq_lens[0] = end_pos

            # Build per-group HMA block tables and slot mappings (preserves distinct groups
            # on hybrid attention + Mamba/GDN models like Qwen4).
            # shortcut: assumes per-group paged block_size slot indexing; verify GDN/Mamba state slot mapping on live Qwen4 GPU run
            default_block_size = int(runner.vllm_config.cache_config.block_size)
            kv_groups = runner.kv_cache_config.kv_cache_groups
            groups_blocks = chunk.block_ids_by_group or ((chunk.block_ids,) if chunk.block_ids else ())
            pos = bufs.positions[:n]
            block_table_list = []
            slot_rows = []
            for g_idx, grp in enumerate(kv_groups):
                g_blocks = groups_blocks[g_idx] if g_idx < len(groups_blocks) else groups_blocks[0]
                g_spec = getattr(grp, "kv_cache_spec", None)
                g_bs = int(getattr(g_spec, "block_size", default_block_size) or default_block_size)
                bt = torch.tensor([list(g_blocks)], dtype=torch.int32, device=runner.device)
                block_table_list.append(bt)
                blk_idx = torch.clamp(pos // g_bs, max=max(0, bt.shape[1] - 1))
                slot_rows.append(bt[0, blk_idx] * g_bs + (pos % g_bs))
            block_tables = tuple(block_table_list)
            slot_mappings = torch.stack(slot_rows, dim=0).contiguous()
            slot_mappings_by_layer = build_slot_mappings_by_layer(slot_mappings, runner.kv_cache_config)

            input_batch = InputBatch(
                req_ids=[chunk.req_id],
                num_reqs=1,
                num_reqs_after_padding=1,
                idx_mapping=torch.zeros(1, dtype=torch.int64, device=runner.device),
                idx_mapping_np=np.zeros(1, dtype=np.intp),
                expanded_idx_mapping=torch.zeros(n, dtype=torch.int64, device=runner.device),
                expanded_local_pos=torch.arange(n, dtype=torch.int32, device=runner.device),
                num_scheduled_tokens=np.array([n], dtype=np.int32),
                num_tokens=n,
                num_tokens_after_padding=n,
                num_draft_tokens=0,
                num_draft_tokens_per_req=None,
                query_start_loc=bufs.query_start_loc[:2],
                query_start_loc_np=np.array([0, n], dtype=np.int32),
                seq_lens=bufs.seq_lens[:1],
                seq_lens_cpu_upper_bound=torch.tensor([end_pos], dtype=torch.int32),
                dcp_local_seq_lens=None,
                num_computed_tokens_np=np.array([chunk.start_token], dtype=np.int32),
                prefill_len_np=np.array([end_pos], dtype=np.int32),
                num_computed_prefill_tokens_np=np.array([chunk.start_token], dtype=np.int32),
                is_prefilling_np=np.array([True], dtype=np.bool_),
                has_prefill=True,
                decode_graph_eligible=False,
                input_ids=bufs.input_ids[:n],
                positions=bufs.positions[:n],
                is_padding=bufs.is_padding[:n],
                logits_indices=torch.tensor([n - 1], dtype=torch.int64, device=runner.device),
                cu_num_logits=torch.tensor([0, 1], dtype=torch.int32, device=runner.device),
                cu_num_logits_np=np.array([0, 1], dtype=np.int32),
                has_structured_output_reqs=False,
                prompt_lens=None,
            )

            attn_metadata = runner.model_state.prepare_attn(
                input_batch,
                CUDAGraphMode.NONE,
                block_tables,
                slot_mappings,
                runner.attn_groups,
                runner.kv_cache_config,
                for_capture=False,
            )

            intermediate = None
            if topology.has_pp and not topology.is_first_stage:
                dtype = getattr(getattr(runner, "model_config", None), "dtype", None) or getattr(runner, "dtype", None)
                recv_buffers = runner.model.make_empty_intermediate_tensors(
                    batch_size=n, dtype=dtype, device=runner.device
                )
                intermediate = stage_transport.recv_prev(
                    chunk.generation, stream=stream, buffers=recv_buffers
                )

            model_inputs = {
                "input_ids": None if (topology.has_pp and not topology.is_first_stage) else input_batch.input_ids,
                "positions": input_batch.positions,
                "inputs_embeds": None,
                "intermediate_tensors": intermediate,
            }

            with set_forward_context(
                attn_metadata,
                runner.vllm_config,
                num_tokens=n,
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
                batch_descriptor=BatchDescriptor(num_tokens=n, num_active_loras=0),
                slot_mapping=slot_mappings_by_layer,
                skip_compiled=True,
                is_padding=input_batch.is_padding,
            ):
                output = runner.model(**model_inputs)

            if topology.has_pp and not topology.is_last_stage:
                stage_transport.send_next(chunk.generation, output, stream=stream)

            # Synchronize a dedicated GPU event before emitting completion (V2 §3).
            if is_cuda:
                done_event = torch.cuda.Event()
                done_event.record(stream if stream is not None else torch.cuda.current_stream(runner.device))
                done_event.synchronize()
        return True

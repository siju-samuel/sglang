# SPDX-License-Identifier: Apache-2.0
"""
KT Expert Parallelism Wrapper for MoE layers.

This module provides a generic wrapper that enables CPU-GPU expert parallelism
for any MoE quantization method. It coordinates parallel execution of GPU experts
(using any quantization method) and CPU experts (using AMX/AVX instructions).
"""

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.arg_groups.model_override_base import model_config_of
from sglang.srt.environ import envs
from sglang.srt.layers.quantization.base_config import FusedMoEMethodBase
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import (
    get_exec,
    get_parallel,
    get_schedule,
)
from sglang.srt.utils import get_compiler_backend

if TYPE_CHECKING:
    from sglang.srt.layers.moe import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )
    from sglang.srt.server_args import ServerArgs

try:
    from kt_kernel import KTMoEWrapper

    KTRANSFORMERS_AVAILABLE = True
except ImportError:
    KTRANSFORMERS_AVAILABLE = False


@dataclass
class KTConfig:
    """Configuration for KTransformers heterogeneous computing CPU part.

    Args:
        layer_idx: Layer index in the model
        num_gpu_experts: Number of experts to run on GPU
        cpuinfer_threads: Number of CPU inference threads
        threadpool_count: Number of thread pools for CPU computation
        weight_path: Path to CPU quantized weights
        chunked_prefill_size: Chunk size for prefill computation
        method: CPU computation method (e.g., "int4")
        num_layers: Total number of layers in the model (optional)
    """

    layer_idx: int
    num_gpu_experts: int
    cpuinfer_threads: int
    threadpool_count: int
    weight_path: str
    chunked_prefill_size: int
    max_deferred_experts_per_token: int
    method: str
    num_layers: Optional[int] = None


def create_kt_config_from_server_args(
    server_args: "ServerArgs", layer_idx: int
) -> Optional[KTConfig]:
    """Create KTConfig from ServerArgs if KT is configured.

    Args:
        server_args: Global server arguments
        layer_idx: Layer index in the model

    Returns:
        KTConfig if KT is configured, None otherwise
    """
    if get_exec().moe.kt_weight_path is None:
        return None

    num_layers = getattr(
        model_config_of(server_args).hf_config, "num_hidden_layers", None
    )

    return KTConfig(
        layer_idx=layer_idx,
        num_gpu_experts=get_exec().moe.kt_num_gpu_experts,
        cpuinfer_threads=get_exec().moe.kt_cpuinfer,
        threadpool_count=get_exec().moe.kt_threadpool_count,
        weight_path=get_exec().moe.kt_weight_path,
        chunked_prefill_size=get_schedule().chunked_prefill_size,
        method=get_exec().moe.kt_method,
        max_deferred_experts_per_token=get_exec().moe.kt_max_deferred_experts_per_token,
        num_layers=num_layers,
    )


@torch.compile(dynamic=True, backend=get_compiler_backend())
def mask_cpu_expert_ids(topk_ids: torch.Tensor, num_gpu_experts: int) -> torch.Tensor:
    """Mask CPU expert IDs by setting them to -1.

    This function masks expert IDs that should be computed on CPU (IDs >= num_gpu_experts)
    so they won't be computed on GPU. The masked IDs are set to -1, which causes the
    GPU MoE kernel to skip those experts.

    Args:
        topk_ids: Tensor of shape [num_tokens, top_k] containing expert IDs
        num_gpu_experts: Number of experts that should run on GPU (experts 0 to num_gpu_experts-1)

    Returns:
        Modified topk_ids tensor with CPU expert IDs masked as -1
    """
    topk_ids[topk_ids >= num_gpu_experts] = -1
    return topk_ids


# One kt_mc_join per process, shared by every MoE layer (created on first use).
_TP_JOIN_ID: Optional[int] = None

# Test only: routing replay and recording (SGLANG_TEST_KT_REPLAY_ROUTING, SGLANG_TEST_KT_RECORD_ROUTING).
_REPLAY: dict = {"table": None, "by_dtype": {}, "offsets": None, "rows": None, "req_off": None}
_RECORD: dict = {"chunks": {}, "count": {}, "saved": False}
_REPLAY_REQ_SLOTS = 1 << 14  # request-pool slots the per-request offsets can address


def _replay_request_offsets(device) -> torch.Tensor:
    if _REPLAY["req_off"] is None:
        _REPLAY["req_off"] = torch.zeros(_REPLAY_REQ_SLOTS, dtype=torch.int64, device=device)
    return _REPLAY["req_off"]


def set_replay_request_offsets(req_pool_indices, prompts, device) -> None:
    """Host side, before an extend forward (SGLANG_TEST_KT_REPLAY_ROUTING_BY_REQUEST).

    Stores each request's replay offset, a deterministic hash of its whole prompt, in its
    request-pool slot, where the decode graphs gather it through the static req_pool_indices.
    """
    idx, val = [], []
    for slot, ids in zip(req_pool_indices, prompts):
        h = 0
        for k, t in enumerate(ids):
            h = (h * 1000003 + (int(t) + 1) * (k + 1)) & 0x7FFFFFFF
        assert 0 <= slot < _REPLAY_REQ_SLOTS, slot
        idx.append(int(slot))
        val.append(h)
    if idx:
        off = _replay_request_offsets(device)
        off.index_copy_(
            0,
            torch.tensor(idx, dtype=torch.int64).to(device, non_blocking=True),
            torch.tensor(val, dtype=torch.int64).to(device, non_blocking=True),
        )


def set_replay_positions(positions: torch.Tensor, forward_batch=None) -> None:
    """Called by the model once per forward: the replay rows of this forward's tokens.

    Row (position + 977 * token index) mod rows of every layer's recorded table, or, with
    SGLANG_TEST_KT_REPLAY_ROUTING_BY_REQUEST, row (position + the request's offset) mod rows. In
    a captured graph `positions` and `req_pool_indices` are static buffers, so the rows are
    recomputed on every replay.
    """
    if _REPLAY["table"] is None:
        table = torch.load(envs.SGLANG_TEST_KT_REPLAY_ROUTING.get(), map_location="cpu")
        assert table.dim() == 3, "routing table: [layers, rows, top-k]"
        _REPLAY["table"] = table.to(device=positions.device, dtype=torch.int32).contiguous()
        _REPLAY["offsets"] = 977 * torch.arange(1 << 16, device=positions.device, dtype=torch.int64)
    pos = positions.view(-1)
    n = pos.shape[0]
    rows_n = _REPLAY["table"].shape[1]
    fb = forward_batch
    if (
        envs.SGLANG_TEST_KT_REPLAY_ROUTING_BY_REQUEST.get()
        and fb is not None
        and fb.req_pool_indices is not None
        and (fb.forward_mode.is_decode() or fb.forward_mode.is_extend())
    ):
        off = _replay_request_offsets(positions.device)
        if fb.forward_mode.is_decode():
            tok_req = fb.req_pool_indices.view(-1)[:n]  # one token per request
        else:
            lens = fb.extend_seq_lens_cpu
            tok_req = torch.repeat_interleave(
                fb.req_pool_indices.view(-1)[: len(lens)],
                torch.tensor(lens, dtype=torch.int64).to(positions.device, non_blocking=True),
                output_size=sum(lens),
            )
            if tok_req.shape[0] < n:  # padded tokens take slot 0
                tok_req = torch.cat([tok_req, tok_req.new_zeros(n - tok_req.shape[0])])
        assert tok_req.shape[0] == n, (tok_req.shape, n)
        _REPLAY["rows"] = torch.remainder(
            pos.to(torch.int64) + off.index_select(0, tok_req.to(torch.int64)), rows_n
        )
        return
    _REPLAY["rows"] = torch.remainder(pos.to(torch.int64) + _REPLAY["offsets"][:n], rows_n)


def _replay_routing(layer_idx: int, dispatch_output):
    topk_output = dispatch_output.topk_output
    ids = topk_output.topk_ids
    rows = _REPLAY["rows"]
    assert rows is not None and rows.shape[0] >= ids.shape[0], "replay rows not set for this forward"
    table = _REPLAY["by_dtype"].get(ids.dtype)
    if table is None:
        table = _REPLAY["table"].to(ids.dtype)
        _REPLAY["by_dtype"][ids.dtype] = table
    assert table.shape[2] == ids.shape[1], "routing table recorded with another top-k"
    new_ids = table[layer_idx].index_select(0, rows[: ids.shape[0]])
    return dispatch_output._replace(topk_output=topk_output._replace(topk_ids=new_ids))


def _record_routing(layer_idx: int, ids: torch.Tensor) -> None:
    if ids.shape[0] > 64 or _RECORD["saved"]:  # forwards of up to 64 tokens (almost all decode steps)
        return
    want = envs.SGLANG_TEST_KT_RECORD_ROUTING_ROWS.get()
    have = _RECORD["count"].get(layer_idx, 0)
    if have < want:
        _RECORD["chunks"].setdefault(layer_idx, []).append(ids.to("cpu", torch.int32))
        _RECORD["count"][layer_idx] = have + ids.shape[0]
    counts = _RECORD["count"]
    if layer_idx == max(counts) and min(counts.values()) >= want:
        table = torch.zeros(max(counts) + 1, want, ids.shape[1], dtype=torch.int32)
        for l, chunks in _RECORD["chunks"].items():
            table[l] = torch.cat(chunks)[:want]
        path = envs.SGLANG_TEST_KT_RECORD_ROUTING.get()
        torch.save(table, path)
        _RECORD["saved"] = True
        print(f"KT routing: recorded {want} decode rows of {len(counts)} layers to {path}", flush=True)


def _current_stream_handle(device: torch.device) -> int:
    # kt-kernel orders its CPU work on this raw handle: a sycl::queue* on XPU,
    # a cudaStream_t on CUDA and ROCm.
    stream = torch.get_device_module(device).current_stream(device)
    if device.type == "xpu":
        return stream.sycl_queue
    return stream.cuda_stream


class KTEPWrapperMethod(FusedMoEMethodBase):
    """Wrapper for any MoE quantization method to enable CPU-GPU expert parallelism.

    This wrapper coordinates parallel execution of:
    - GPU experts (0 to num_gpu_experts-1) using any quantization method
    - CPU experts (num_gpu_experts to total_experts-1) using AMX/AVX instructions

    The wrapper implements the submit-compute-sync pattern:
    1. Submit CPU expert computation (non-blocking)
    2. Execute GPU expert computation in parallel
    3. Synchronize and merge CPU+GPU results

    Example:
        # Wrap any GPU method with AMX/AVX CPU expert support
        gpu_method = CompressedTensorsWNA16MoE(quant_config, prefix)
        kt_config = KTConfig(layer_idx=0, num_gpu_experts=4, ...)
        method = KTEPWrapperMethod(gpu_method, kt_config)
    """

    def __init__(
        self,
        gpu_method: FusedMoEMethodBase,
        kt_config: KTConfig,
    ):
        """Initialize the KT EP wrapper.

        Args:
            gpu_method: The quantization method to use for GPU experts
            kt_config: Configuration for KT CPU expert computation
        """
        if not KTRANSFORMERS_AVAILABLE:
            raise ImportError(
                "kt_kernel is not installed. To use KTransformers EP wrapper, please install kt_kernel."
            )

        self.gpu_method = gpu_method
        self.kt_config = kt_config
        self.num_gpu_experts = kt_config.num_gpu_experts
        self.override_num_local_experts = True
        self.gpu_method.num_gpu_experts = self.num_gpu_experts
        self.tp_rank = get_parallel().tp_rank

        # KT wrapper will be initialized in create_weights
        self.wrapper: Optional[KTMoEWrapper] = None

        # GPU-initiated hand-off (XPU): token limit, poll bound and the mailbox id once created.
        self._gi_max_tokens = envs.SGLANG_KT_GPU_INITIATED_MAX_TOKENS.get()
        self._gi_max_polls = envs.SGLANG_KT_GPU_INITIATED_MAX_POLLS.get()
        self._gi_mailbox: Optional[int] = None
        self._tp_join = envs.SGLANG_KT_ENABLE_TP_JOIN.get()
        self._tp_join_early_ar = envs.SGLANG_KT_USE_EARLY_ALL_REDUCE.get()
        self._tp_join_early_max = envs.SGLANG_KT_EARLY_ALL_REDUCE_MAX_TOKENS.get()
        self._tp_join_handoff = envs.SGLANG_KT_USE_TP_JOIN_HANDOFF.get()
        self._tp_join_concurrent_ar = envs.SGLANG_TEST_KT_CONCURRENT_ALL_REDUCE.get()
        self._tp_join_skip_ar = envs.SGLANG_TEST_KT_SKIP_MOE_ALL_REDUCE.get()
        self._tp_join_layers: set = set()
        self._replay_routing = envs.SGLANG_TEST_KT_REPLAY_ROUTING.get() is not None
        self._record_routing = envs.SGLANG_TEST_KT_RECORD_ROUTING.get() is not None

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        """Create weights for both GPU and CPU experts.

        Args:
            layer: The MoE layer module
            num_experts: Total number of experts (GPU + CPU)
            hidden_size: Hidden dimension size
            intermediate_size_per_partition: Intermediate size per TP partition
            params_dtype: Data type for parameters
            **extra_weight_attrs: Additional weight attributes
        """
        self.global_num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size_per_partition = intermediate_size_per_partition

        # Get required parameters from layer object
        # top_k: number of experts selected per token
        num_experts_per_tok = layer.top_k

        # intermediate_size_full: full intermediate size before TP partitioning
        intermediate_size_full = (
            layer.intermediate_size_per_partition * layer.moe_tp_size
        )

        layer_max_deferred = self.kt_config.max_deferred_experts_per_token or 0
        if (
            self.kt_config.max_deferred_experts_per_token is not None
            and self.kt_config.num_layers is not None
            and self.kt_config.layer_idx == self.kt_config.num_layers - 1
        ):
            layer_max_deferred = 0

        # 1. Create weights for GPU experts using the wrapped method
        # GPU experts: 0 to num_gpu_experts-1
        self.gpu_method.create_weights(
            layer=layer,
            num_experts=self.num_gpu_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
            params_dtype=params_dtype,
            **extra_weight_attrs,
        )

        # 2. Initialize KT wrapper for CPU experts
        # CPU experts: num_gpu_experts to num_experts-1
        if self.tp_rank == 0:
            self.wrapper = KTMoEWrapper(
                layer_idx=self.kt_config.layer_idx,
                num_experts=num_experts,
                num_experts_per_tok=num_experts_per_tok,
                hidden_size=hidden_size,
                moe_intermediate_size=intermediate_size_full,
                # Physical ids, matching mask_cpu_expert_ids and the weight loader's prefix.
                gpu_experts_mask=torch.arange(num_experts) < self.num_gpu_experts,
                cpuinfer_threads=self.kt_config.cpuinfer_threads,
                threadpool_count=self.kt_config.threadpool_count,
                weight_path=self.kt_config.weight_path,
                chunked_prefill_size=self.kt_config.chunked_prefill_size,
                method=self.kt_config.method,
                max_deferred_experts_per_token=layer_max_deferred,
            )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Process weights after loading from checkpoint.

        Args:
            layer: The MoE layer module
        """
        # 1. Process GPU weights
        if hasattr(self.gpu_method, "process_weights_after_loading"):
            self.gpu_method.process_weights_after_loading(layer)

        # 2. Load CPU weights using KT wrapper
        if self.tp_rank == 0 and self.wrapper is not None:
            current_platform.synchronize()

            # Get expert location metadata for CPU expert mapping
            from sglang.srt.eplb.expert_location import (
                get_global_expert_location_metadata,
            )

            metadata = get_global_expert_location_metadata()
            if metadata is not None:
                physical_to_logical_map_cpu = metadata.physical_to_logical_map_cpu[
                    self.kt_config.layer_idx
                ].contiguous()
            else:
                # A model without expert-location metadata (Mixtral): the trivial placement.
                physical_to_logical_map_cpu = torch.arange(layer.num_experts)
            self.wrapper.load_weights(physical_to_logical_map_cpu)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: "MoeRunnerConfig"
    ):
        """Create MoE runner for computation.

        Args:
            layer: The MoE layer module
            moe_runner_config: Configuration for MoE runner
        """
        self.moe_runner_config = moe_runner_config
        if self.override_num_local_experts:
            moe_runner_config.num_local_experts = self.num_gpu_experts
        # Delegate to GPU method to create its runner
        self.gpu_method.create_moe_runner(layer, moe_runner_config)

    def get_moe_runner_backend(self, layer):
        return self.gpu_method.get_moe_runner_backend(layer)

    def get_moe_routing_method_type(self, layer, requested_method):
        return self.gpu_method.get_moe_routing_method_type(layer, requested_method)

    def submit(
        self,
        layer: torch.nn.Module,
        dispatch_output: "StandardDispatchOutput",
    ) -> None:
        """Submit CPU expert computation asynchronously (non-blocking).

        This method submits the CPU expert computation to AMX/AVX without waiting
        for completion, allowing GPU computation to proceed in parallel.

        Args:
            layer: The MoE layer module
            dispatch_output: Dispatched tokens and routing information
        """
        assert self.moe_runner_config.activation == "silu", (
            "Only SiLU activation is supported."
        )

        if self.tp_rank != 0 or self.wrapper is None:
            return

        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output
        topk_weights, topk_ids, _ = topk_output

        # Submit forward task to CPU (non-blocking)
        self.wrapper.submit_forward(
            x, topk_ids, topk_weights, _current_stream_handle(x.device)
        )

    def sync(self, x: torch.Tensor) -> torch.Tensor:
        """Synchronize and retrieve CPU expert computation results.

        This method waits for the CPU computation to complete and returns the results.

        Args:
            x: Reference tensor for shape and device information

        Returns:
            CPU expert computation results
        """
        if self.tp_rank != 0 or self.wrapper is None:
            return torch.zeros_like(x)

        # Wait for CPU computation and retrieve results
        return self.wrapper.sync_forward(x, _current_stream_handle(x.device))

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: "StandardDispatchOutput",
    ) -> "CombineInput":
        """Execute hybrid CPU+GPU MoE forward pass with parallelism.

        This is the main computation method that coordinates:
        1. Submit CPU expert computation (non-blocking)
        2. Execute GPU expert computation in parallel
        3. Synchronize CPU results and merge with GPU results

        Args:
            layer: The MoE layer module
            dispatch_output: Dispatched tokens and routing information

        Returns:
            Combined computation results from CPU and GPU experts
        """
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput
        from sglang.srt.layers.moe.topk import TopKOutputChecker

        layer.kt_output_reduced = False
        if TopKOutputChecker.format_is_bypassed(dispatch_output.topk_output):
            dispatch_output = dispatch_output._replace(
                topk_output=dispatch_output.topk_output.to_standard()
            )

        if is_in_breakable_cuda_graph():
            # The CPU experts' submit and sync are host work: the whole MoE step runs as
            # an eager break between captured graph segments.
            assert dispatch_output.hidden_states_scale is None, (
                "KT EP: breakable graphs need unquantized MoE inputs"
            )
            topk_output = dispatch_output.topk_output
            out = torch.empty_like(dispatch_output.hidden_states)
            self._run_eager_into(
                layer,
                dispatch_output.hidden_states,
                topk_output.topk_weights,
                topk_output.topk_ids,
                topk_output.router_logits,
                out,
            )
            return StandardCombineInput(hidden_states=out)

        return StandardCombineInput(
            hidden_states=self._forward_hybrid(layer, dispatch_output)
        )

    def _run_eager_into_impl(
        self, layer, hidden_states, topk_weights, topk_ids, router_logits, out
    ) -> None:
        # A break replays with the flat tensors it was captured with; rebuild the dispatch
        # output from them and fill the captured output buffer in place.
        from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        dispatch_output = StandardDispatchOutput(
            hidden_states=hidden_states,
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                router_logits=router_logits,
            ),
        )
        out.copy_(self._forward_hybrid(layer, dispatch_output))

    _run_eager_into = eager_on_graph(True)(_run_eager_into_impl)

    def _use_gpu_initiated(self, dispatch_output: "StandardDispatchOutput") -> bool:
        x = dispatch_output.hidden_states
        return (
            self._gi_max_tokens > 0
            and self.tp_rank == 0
            and self.wrapper is not None
            and x.device.type == "xpu"
            and x.dtype == torch.bfloat16
            and dispatch_output.hidden_states_scale is None
            and x.numel() // x.shape[-1] <= self._gi_max_tokens
        )

    def _forward_gpu_initiated(
        self, layer: torch.nn.Module, dispatch_output: "StandardDispatchOutput"
    ) -> torch.Tensor:
        # The CPU experts are handed over and collected by GPU kernels through a mailbox
        # in host memory: no host callback, event or copy command, so the step is plain
        # queue work and records into a full graph. A CPU thread in kt_gi_mailbox serves
        # the mailbox with this layer's kt-kernel experts.
        import kt_gi_mailbox

        x = dispatch_output.hidden_states.contiguous()
        topk_output = dispatch_output.topk_output
        topk_ids = topk_output.topk_ids
        topk_weights = topk_output.topk_weights.to(torch.float32).contiguous()
        num_tokens = x.numel() // x.shape[-1]
        queue = _current_stream_handle(x.device)
        if self._gi_mailbox is None:
            self._gi_mailbox = kt_gi_mailbox.create(
                queue, self._gi_max_tokens, x.shape[-1], topk_ids.shape[-1]
            )
            kt_gi_mailbox.register_layer(
                self._gi_mailbox,
                self.kt_config.layer_idx,
                *self.wrapper.moe.forward_entry(),
            )

        # Dispatch reads the ids before the mask below rewrites them in place: both are
        # commands on the same in-order queue.
        assert topk_ids.is_contiguous() and topk_ids.dtype in (torch.int32, torch.int64)
        kt_gi_mailbox.dispatch(
            queue,
            self._gi_mailbox,
            self.kt_config.layer_idx,
            x.data_ptr(),
            topk_ids.data_ptr(),
            8 * topk_ids.element_size(),
            topk_weights.data_ptr(),
            num_tokens,
        )

        masked_topk_ids = mask_cpu_expert_ids(topk_ids, self.num_gpu_experts)
        masked_dispatch_output = dispatch_output._replace(
            topk_output=topk_output._replace(topk_ids=masked_topk_ids)
        )
        output = self.gpu_method.apply(layer, masked_dispatch_output).hidden_states
        if output.dtype != torch.bfloat16 or not output.is_contiguous():
            output = output.to(torch.bfloat16).contiguous()

        # Waits (bounded) for the CPU experts and adds their output in place.
        kt_gi_mailbox.combine(
            queue, self._gi_mailbox, output.data_ptr(), num_tokens, self._gi_max_polls
        )
        return output

    def _use_tp_join(self, dispatch_output: "StandardDispatchOutput") -> bool:
        # Same answer on every TP rank: rank 0 always holds the CPU experts.
        x = dispatch_output.hidden_states
        return (
            self._tp_join
            and self._gi_max_tokens > 0
            and get_parallel().moe_tp_size > 1
            # the join is set up on the MoE TP group and reduces on the TP group: they must be one group
            and get_parallel().moe_tp_size == get_parallel().tp_size
            and (self.tp_rank != 0 or self.wrapper is not None)
            and x.device.type == "xpu"
            and x.dtype == torch.bfloat16
            and dispatch_output.hidden_states_scale is None
            and 0 < x.numel() // x.shape[-1] <= self._gi_max_tokens
        )

    def _tp_join_id(self, x: torch.Tensor, topk: int) -> int:
        global _TP_JOIN_ID
        if _TP_JOIN_ID is not None:
            return _TP_JOIN_ID
        import kt_mc_join

        from sglang.srt.distributed.parallel_state import get_moe_tp_group

        group = get_moe_tp_group()
        rank, world = group.rank_in_group, group.world_size
        names = [f"/ktmc_sglang_{os.getpid()}" if rank == 0 else None]
        torch.distributed.broadcast_object_list(
            names, src=group.ranks[0], group=group.cpu_group
        )
        queue = _current_stream_handle(x.device)
        if self._tp_join_handoff:
            # kGi (0) on rank 0 only: its proxy runs the CPU experts and writes their output to host
            # memory; the GPU adds it and the all-reduce follows. No shared segment, no peer regions.
            jid = -1
            if rank == 0:
                jid = kt_mc_join.create(
                    queue, self._gi_max_tokens, x.shape[-1], topk, rank, world, 0,
                    True, "", False, True, -1, False, False,
                )
            _TP_JOIN_ID = jid
            return jid

        def create():
            # kFused (1), direct, results pushed into each card; proxy cores from KT_MC_PROXY_CPU.
            # early_ar: no host reduction, the proxy writes only the CPU output into each card.
            return kt_mc_join.create(
                queue, self._gi_max_tokens, x.shape[-1], topk, rank, world, 1,
                rank == 0, names[0], rank == 0, True, -1, True, self._tp_join_early_ar,
            )

        jid = create() if rank == 0 else None
        torch.distributed.barrier(group=group.cpu_group)
        if rank != 0:
            jid = create()
        torch.distributed.barrier(group=group.cpu_group)
        if rank == 0:
            kt_mc_join.connect(jid)
            if self._tp_join_early_ar and self._tp_join_early_max > 0:
                kt_mc_join.set_early_max_tokens(jid, self._tp_join_early_max)
        torch.distributed.barrier(group=group.cpu_group)
        _TP_JOIN_ID = jid
        return jid

    def _forward_tp_join(
        self, layer: torch.nn.Module, dispatch_output: "StandardDispatchOutput"
    ) -> torch.Tensor:
        # Rank 0 dispatches the CPU experts to its proxy, then every rank computes its GPU-expert
        # partial. Three orders follow (switches in environ.py):
        #   handoff (control): rank 0 adds the CPU output from host memory, then the all-reduce;
        #   early_ar: the all-reduce of the partials runs during the CPU step, and every rank adds
        #     the CPU output that the proxy wrote into its own memory (above the token threshold,
        #     if one is set, today's order through the same graph);
        #   otherwise host reduction: a reducer thread sums the published partials and writes the
        #     sum with the CPU output into every card's memory, so no all-reduce follows.
        import kt_mc_join

        x = dispatch_output.hidden_states.contiguous()
        topk_output = dispatch_output.topk_output
        topk_ids = topk_output.topk_ids
        num_tokens = x.numel() // x.shape[-1]
        queue = _current_stream_handle(x.device)
        jid = self._tp_join_id(x, topk_ids.shape[-1])
        layer_idx = self.kt_config.layer_idx
        if self._tp_join_early_ar:
            kt_mc_join.bump(queue, jid, 3)
        if self.tp_rank == 0:
            if layer_idx not in self._tp_join_layers:
                kt_mc_join.register_layer(jid, layer_idx, *self.wrapper.moe.forward_entry())
                self._tp_join_layers.add(layer_idx)
            topk_weights = topk_output.topk_weights.to(torch.float32).contiguous()
            assert topk_ids.is_contiguous() and topk_ids.dtype in (torch.int32, torch.int64)
            kt_mc_join.dispatch(
                queue, jid, layer_idx, x.data_ptr(), topk_ids.data_ptr(),
                8 * topk_ids.element_size(), topk_weights.data_ptr(), num_tokens,
            )

        masked_topk_ids = mask_cpu_expert_ids(topk_ids, self.num_gpu_experts)
        masked_dispatch_output = dispatch_output._replace(
            topk_output=topk_output._replace(topk_ids=masked_topk_ids)
        )
        output = self.gpu_method.apply(layer, masked_dispatch_output).hidden_states
        if output.dtype != torch.bfloat16 or not output.is_contiguous():
            output = output.to(torch.bfloat16).contiguous()
        if self._tp_join_handoff:
            # Today's order through the join: rank 0 adds the CPU output, then the all-reduce.
            from sglang.srt.distributed import tensor_model_parallel_all_reduce

            if self._tp_join_concurrent_ar:
                # Test only: the same all-reduce early reduction runs during the CPU step, discarded.
                tensor_model_parallel_all_reduce(output.clone())
            if self.tp_rank == 0:
                kt_mc_join.combine_add(queue, jid, output.data_ptr(), num_tokens, self._gi_max_polls)
            if not self._tp_join_skip_ar:  # the test switch skips it to time it (wrong outputs)
                output = tensor_model_parallel_all_reduce(output)
        elif self._tp_join_early_ar:
            # The GPUs reduce their partials while the CPU experts run; each then adds the CPU
            # output that rank 0's proxy wrote into its own memory.
            from sglang.srt.distributed import tensor_model_parallel_all_reduce

            if 0 < self._tp_join_early_max < num_tokens:
                # Larger batches: today's order; rank 0 adds the CPU output from host memory, as today's add does.
                if self.tp_rank == 0:
                    host_add = getattr(kt_mc_join, "early_host_add", kt_mc_join.early_add)  # builds before v19
                    host_add(queue, jid, output.data_ptr(), num_tokens, self._gi_max_polls)
                output = tensor_model_parallel_all_reduce(output)
            else:
                output = tensor_model_parallel_all_reduce(output)
                kt_mc_join.early_add(queue, jid, output.data_ptr(), num_tokens, self._gi_max_polls)
        else:
            kt_mc_join.publish_partial(queue, jid, layer_idx, output.data_ptr(), num_tokens)
            kt_mc_join.wait_result(queue, jid, output.data_ptr(), num_tokens, self._gi_max_polls)
        layer.kt_output_reduced = True
        return output

    def _forward_hybrid(
        self, layer: torch.nn.Module, dispatch_output: "StandardDispatchOutput"
    ) -> torch.Tensor:
        if self._replay_routing:  # test only
            dispatch_output = _replay_routing(self.kt_config.layer_idx, dispatch_output)
        elif self._record_routing and self.tp_rank == 0:  # test only, eager
            _record_routing(self.kt_config.layer_idx, dispatch_output.topk_output.topk_ids)
        if self._use_tp_join(dispatch_output):
            return self._forward_tp_join(layer, dispatch_output)
        if self._use_gpu_initiated(dispatch_output):
            return self._forward_gpu_initiated(layer, dispatch_output)

        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output

        # Step 1: Submit CPU expert computation (non-blocking)
        if self.tp_rank == 0:
            self.submit(layer, dispatch_output)

        # Step 2: Prepare GPU computation by masking CPU expert IDs
        # CPU expert IDs (>= num_gpu_experts) are set to -1 so GPU kernel skips them
        topk_ids = topk_output.topk_ids
        masked_topk_ids = mask_cpu_expert_ids(topk_ids, self.num_gpu_experts)

        # Create modified dispatch output for GPU computation
        masked_topk_output = topk_output._replace(topk_ids=masked_topk_ids)
        masked_dispatch_output = dispatch_output._replace(
            topk_output=masked_topk_output
        )

        # Step 3: Execute GPU expert computation (any quantization method)
        # This runs in parallel with CPU computation
        gpu_combine_input = self.gpu_method.apply(layer, masked_dispatch_output)

        # Step 4: Synchronize CPU results and merge with GPU results
        output = gpu_combine_input.hidden_states
        if self.tp_rank == 0:
            cpu_output = self.sync(x)
            output = output + cpu_output
        return output

    def __getattr__(self, name: str):
        """Delegate attribute access to the wrapped GPU method.

        This allows the wrapper to transparently expose attributes and methods
        from the wrapped GPU quantization method.

        Args:
            name: Attribute name

        Returns:
            Attribute value from gpu_method
        """
        # Avoid infinite recursion for internal attributes
        if name in ("gpu_method", "wrapper", "kt_config"):
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}'"
            )

        return getattr(self.gpu_method, name)

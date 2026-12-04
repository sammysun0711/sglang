import gc
import weakref
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.batch_overlap import two_batch_overlap
from sglang.srt.batch_overlap.operations import YieldOperation
from sglang.srt.batch_overlap.operations_strategy import (
    _compute_moe_mimov2_layer_operations_strategy_tbo,
)
from sglang.srt.layers.attention.tbo_backend import TboAttnBackend
from sglang.srt.managers.scheduler_components import dp_attn
from sglang.srt.managers.scheduler_components.dp_attn import SchedulerDPAttnAdapter
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardMode,
)
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
    get_batch_sizes_to_capture,
    is_tbo_cuda_graph_enabled,
)
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.models import mimo_v2


class _Ops:
    def op_prepare(self):
        pass

    def op_core(self):
        pass

    def op_gate(self):
        pass

    def op_select_experts(self):
        pass

    def op_tbo_no_ep_experts(self):
        pass

    def op_tbo_no_ep_all_reduce_launch(self):
        pass

    def op_tbo_no_ep_all_reduce_wait(self):
        pass

    def op_output(self):
        pass


class _Layer:
    is_layer_sparse = True
    self_attn = _Ops()
    mlp = _Ops()

    def op_comm_prepare_attn(self):
        pass

    def op_tbo_no_ep_attn_all_reduce_launch(self):
        pass

    def op_tbo_no_ep_attn_all_reduce_wait_prepare_mlp(self):
        pass

    def op_comm_postprocess_layer(self):
        pass


class _NoA2ABackend:
    @staticmethod
    def is_none():
        return True


@patch(
    "sglang.srt.batch_overlap.operations_strategy.get_moe_a2a_backend",
    return_value=_NoA2ABackend(),
)
def test_mimo_no_ep_prefill_strategy_has_two_collective_yields(_):
    strategy = _compute_moe_mimov2_layer_operations_strategy_tbo(
        _Layer(), ForwardMode.EXTEND
    )

    yield_indices = [
        index
        for index, operation in enumerate(strategy.operations)
        if isinstance(operation, YieldOperation)
    ]

    assert strategy.deep_gemm_num_sms is None
    assert strategy.tbo_delta_stages == 0
    assert yield_indices == [4, 10]
    assert strategy.operations[3].__name__ == "op_tbo_no_ep_attn_all_reduce_launch"
    assert (
        strategy.operations[5].__name__
        == "op_tbo_no_ep_attn_all_reduce_wait_prepare_mlp"
    )
    assert strategy.operations[9].__name__ == "op_tbo_no_ep_all_reduce_launch"
    assert strategy.operations[11].__name__ == "op_tbo_no_ep_all_reduce_wait"


class _FakeDevice:
    index = 0


class _FakeTensor:
    def __init__(self):
        self.device = _FakeDevice()
        self.recorded_streams = []

    def record_stream(self, stream):
        self.recorded_streams.append(stream)


class _FakeEvent:
    def __init__(self):
        self.recorded_streams = []

    def record(self, stream):
        self.recorded_streams.append(stream)


class _FakeStream:
    def __init__(self, name):
        self.name = name
        self.waited_events = []
        self.synchronize_count = 0

    def wait_event(self, event):
        self.waited_events.append(event)

    def synchronize(self):
        self.synchronize_count += 1


class _FakeGroup:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.inputs = []

    def all_reduce(self, input_tensor):
        self.inputs.append(input_tensor)
        return next(self.outputs)


class _RecordingAttentionBackend:
    def __init__(self, fill_value=1):
        self.token_to_kv_pool = object()
        self.req_to_token_pool = object()
        self.fill_value = fill_value
        self.calls = []

    def init_forward_metadata_out_graph(self, **kwargs):
        self.calls.append(("out_graph", kwargs))

    def init_forward_metadata_in_graph(self, **kwargs):
        self.calls.append(("in_graph", kwargs))

    def init_cuda_graph_state(self, **kwargs):
        self.calls.append(("graph_state", kwargs))

    def on_after_cuda_graph_warmup(self):
        self.calls.append(("after_warmup", {}))

    def get_cuda_graph_seq_len_fill_value(self):
        self.calls.append(("fill_value", {}))
        return self.fill_value


def test_no_a2a_tbo_cuda_graph_uses_primary_attention_backend_only():
    primary = _RecordingAttentionBackend()
    children = [_RecordingAttentionBackend(), _RecordingAttentionBackend()]
    wrapper = TboAttnBackend(
        primary=primary,
        children=children,
        enable_cuda_graph_children=False,
    )
    replay_batch = SimpleNamespace(tbo_children=None)
    capture_batch = SimpleNamespace(
        tbo_children=[
            SimpleNamespace(batch_size=1),
            SimpleNamespace(batch_size=1),
        ]
    )

    wrapper.init_cuda_graph_state(max_bs=128, max_num_tokens=128)
    wrapper.init_forward_metadata_out_graph(replay_batch)
    wrapper.init_forward_metadata_out_graph(capture_batch, in_capture=True)
    wrapper.init_forward_metadata_in_graph(replay_batch)
    wrapper.on_after_cuda_graph_warmup()

    assert wrapper.get_cuda_graph_seq_len_fill_value() == 1
    assert [name for name, _ in primary.calls] == [
        "graph_state",
        "out_graph",
        "out_graph",
        "in_graph",
        "after_warmup",
        "fill_value",
    ]
    assert children[0].calls == []
    assert children[1].calls == []


def test_no_a2a_tbo_keeps_eager_prefill_child_attention_metadata():
    primary = _RecordingAttentionBackend()
    children = [_RecordingAttentionBackend(), _RecordingAttentionBackend()]
    wrapper = TboAttnBackend(
        primary=primary,
        children=children,
        enable_cuda_graph_children=False,
    )
    parent = SimpleNamespace(
        tbo_children=[
            SimpleNamespace(batch_size=1),
            SimpleNamespace(batch_size=1),
        ]
    )

    wrapper.init_forward_metadata_out_graph(parent)

    assert [name for name, _ in primary.calls] == ["out_graph"]
    assert [name for name, _ in children[0].calls] == ["out_graph"]
    assert [name for name, _ in children[1].calls] == ["out_graph"]


def test_mimo_no_ep_tbo_reuses_stream_and_events_for_out_of_place_ar():
    two_batch_overlap._tbo_tp_comm_streams.clear()
    two_batch_overlap._tbo_tp_events.clear()
    compute_stream = _FakeStream("compute")
    comm_stream = _FakeStream("comm")
    events = []

    def make_event():
        event = _FakeEvent()
        events.append(event)
        return event

    inputs = [_FakeTensor(), _FakeTensor()]
    outputs = [_FakeTensor(), _FakeTensor()]
    group = _FakeGroup(outputs)

    with (
        patch.object(
            two_batch_overlap.torch.cuda,
            "Stream",
            return_value=comm_stream,
        ) as stream_ctor,
        patch.object(
            two_batch_overlap.torch.cuda,
            "Event",
            side_effect=make_event,
        ) as event_ctor,
        patch.object(
            two_batch_overlap.torch.cuda,
            "device",
            side_effect=lambda *_: nullcontext(),
        ),
        patch.object(
            two_batch_overlap.torch.cuda,
            "stream",
            side_effect=lambda *_: nullcontext(),
        ),
        patch.object(
            two_batch_overlap.torch.cuda,
            "current_stream",
            return_value=compute_stream,
        ),
    ):
        first = two_batch_overlap.launch_tbo_tp_all_reduce(
            inputs[0], group=group, event_key=("mimo_attention", 0)
        )
        assert two_batch_overlap.wait_tbo_tp_all_reduce(first) is outputs[0]
        second = two_batch_overlap.launch_tbo_tp_all_reduce(
            inputs[1], group=group, event_key=("mimo_attention", 0)
        )
        assert two_batch_overlap.wait_tbo_tp_all_reduce(second) is outputs[1]

    stream_ctor.assert_called_once()
    assert event_ctor.call_count == 2
    assert group.inputs == inputs
    assert comm_stream.waited_events == [events[0], events[0]]
    assert events[0].recorded_streams == [compute_stream, compute_stream]
    assert events[1].recorded_streams == [comm_stream, comm_stream]
    assert compute_stream.waited_events == [events[1], events[1]]
    assert inputs[0].recorded_streams == []
    assert inputs[1].recorded_streams == []
    assert outputs[0].recorded_streams == [compute_stream]
    assert outputs[1].recorded_streams == [compute_stream]

    two_batch_overlap._tbo_tp_comm_streams.clear()
    two_batch_overlap._tbo_tp_events.clear()


def test_mimo_no_ep_tbo_warms_each_tp_group_once_on_production_stream():
    two_batch_overlap._tbo_tp_warmup_devices.clear()
    compute_stream = _FakeStream("compute")
    device = _FakeDevice()
    attention_group = object()
    expert_group = object()
    warmup_tensors = [_FakeTensor(), _FakeTensor()]
    launched_handles = [object(), object()]
    waited_outputs = [object(), object()]

    with (
        patch.object(
            two_batch_overlap.torch,
            "zeros",
            side_effect=warmup_tensors,
        ) as zeros,
        patch.object(
            two_batch_overlap,
            "launch_tbo_tp_all_reduce",
            side_effect=launched_handles,
        ) as launch,
        patch.object(
            two_batch_overlap,
            "wait_tbo_tp_all_reduce",
            side_effect=waited_outputs,
        ) as wait,
        patch.object(
            two_batch_overlap.torch.cuda,
            "current_stream",
            return_value=compute_stream,
        ),
    ):
        groups = (
            ("attention", attention_group),
            ("expert", expert_group),
        )
        two_batch_overlap.warmup_tbo_tp_all_reduces(device, groups)
        two_batch_overlap.warmup_tbo_tp_all_reduces(device, groups)

    assert zeros.call_count == 2
    assert [call.kwargs for call in zeros.call_args_list] == [
        {"device": device},
        {"device": device},
    ]
    assert launch.call_args_list[0].args == (warmup_tensors[0],)
    assert launch.call_args_list[0].kwargs == {
        "group": attention_group,
        "event_key": ("startup_warmup", "attention"),
    }
    assert launch.call_args_list[1].args == (warmup_tensors[1],)
    assert launch.call_args_list[1].kwargs == {
        "group": expert_group,
        "event_key": ("startup_warmup", "expert"),
    }
    assert [call.args for call in wait.call_args_list] == [
        (launched_handles[0],),
        (launched_handles[1],),
    ]
    assert compute_stream.synchronize_count == 1

    two_batch_overlap._tbo_tp_warmup_devices.clear()


def test_mimo_no_ep_tbo_in_place_ar_does_not_record_stream():
    two_batch_overlap._tbo_tp_comm_streams.clear()
    two_batch_overlap._tbo_tp_events.clear()
    compute_stream = _FakeStream("compute")
    comm_stream = _FakeStream("comm")
    input_tensor = _FakeTensor()
    group = _FakeGroup([input_tensor])

    with (
        patch.object(two_batch_overlap.torch.cuda, "Stream", return_value=comm_stream),
        patch.object(two_batch_overlap.torch.cuda, "Event", side_effect=_FakeEvent),
        patch.object(
            two_batch_overlap.torch.cuda,
            "device",
            side_effect=lambda *_: nullcontext(),
        ),
        patch.object(
            two_batch_overlap.torch.cuda,
            "stream",
            side_effect=lambda *_: nullcontext(),
        ),
        patch.object(
            two_batch_overlap.torch.cuda,
            "current_stream",
            return_value=compute_stream,
        ),
    ):
        handle = two_batch_overlap.launch_tbo_tp_all_reduce(
            input_tensor, group=group, event_key=("mimo_expert", 0)
        )
        assert two_batch_overlap.wait_tbo_tp_all_reduce(handle) is input_tensor

    assert input_tensor.recorded_streams == []
    two_batch_overlap._tbo_tp_comm_streams.clear()
    two_batch_overlap._tbo_tp_events.clear()


def test_mimo_no_ep_tbo_handle_keeps_out_of_place_input_alive_until_wait():
    two_batch_overlap._tbo_tp_comm_streams.clear()
    two_batch_overlap._tbo_tp_events.clear()
    compute_stream = _FakeStream("compute")
    comm_stream = _FakeStream("comm")
    input_tensor = _FakeTensor()
    input_ref = weakref.ref(input_tensor)
    output_tensor = _FakeTensor()
    group = _FakeGroup([output_tensor])

    with (
        patch.object(two_batch_overlap.torch.cuda, "Stream", return_value=comm_stream),
        patch.object(two_batch_overlap.torch.cuda, "Event", side_effect=_FakeEvent),
        patch.object(
            two_batch_overlap.torch.cuda,
            "device",
            side_effect=lambda *_: nullcontext(),
        ),
        patch.object(
            two_batch_overlap.torch.cuda,
            "stream",
            side_effect=lambda *_: nullcontext(),
        ),
        patch.object(
            two_batch_overlap.torch.cuda,
            "current_stream",
            return_value=compute_stream,
        ),
    ):
        handle = two_batch_overlap.launch_tbo_tp_all_reduce(
            input_tensor, group=group, event_key=("mimo_attention", 1)
        )
        # The fake group records inputs for assertions in another test. Drop
        # that test-only reference so this check isolates the TBO handle.
        group.inputs.clear()
        del input_tensor
        gc.collect()
        assert input_ref() is not None
        assert two_batch_overlap.wait_tbo_tp_all_reduce(handle) is output_tensor
        del handle

    gc.collect()
    assert input_ref() is None
    assert output_tensor.recorded_streams == [compute_stream]
    two_batch_overlap._tbo_tp_comm_streams.clear()
    two_batch_overlap._tbo_tp_events.clear()


class _FakeNoEpBackend:
    @staticmethod
    def is_none():
        return True


def _make_forward_batch(forward_mode=ForwardMode.EXTEND, spec_info=None):
    children = [
        SimpleNamespace(tbo_padded_len=2048, forward_mode=forward_mode),
        SimpleNamespace(tbo_padded_len=2048, forward_mode=forward_mode),
    ]
    return SimpleNamespace(
        can_run_tbo=True,
        tbo_children=children,
        forward_mode=forward_mode,
        global_forward_mode=forward_mode,
        spec_info=spec_info,
    )


def _no_ep_tbo_reason(forward_batch, tp_size=8, attn_tp_size=None, dp_attention=False):
    model = SimpleNamespace(pp_group=SimpleNamespace(world_size=1))
    server_args = SimpleNamespace(
        attn_cp_size=1,
        enable_quant_communications=False,
        enable_aiter_allreduce_fusion=False,
    )
    with (
        patch.object(mimo_v2, "get_global_server_args", return_value=server_args),
        patch.object(
            mimo_v2, "get_tensor_model_parallel_world_size", return_value=tp_size
        ),
        patch.object(
            mimo_v2,
            "get_attention_tp_size",
            return_value=tp_size if attn_tp_size is None else attn_tp_size,
        ),
        patch.object(mimo_v2, "get_moe_expert_parallel_world_size", return_value=1),
        patch.object(mimo_v2, "is_dp_attention_enabled", return_value=dp_attention),
        patch.object(mimo_v2, "get_moe_a2a_backend", return_value=_FakeNoEpBackend()),
    ):
        return mimo_v2.MiMoV2Model._no_ep_tbo_ineligible_reason(model, forward_batch)


@pytest.mark.parametrize("tp_size", [4, 8])
def test_mimo_no_ep_tbo_gate_accepts_only_ordinary_prefill(tp_size):
    assert _no_ep_tbo_reason(_make_forward_batch(), tp_size=tp_size) is None

    target_verify = _make_forward_batch(ForwardMode.TARGET_VERIFY)
    assert "ordinary EXTEND" in _no_ep_tbo_reason(target_verify, tp_size=tp_size)

    speculative_extend = _make_forward_batch(spec_info=object())
    assert "speculative" in _no_ep_tbo_reason(speculative_extend, tp_size=tp_size)


def test_mimo_no_ep_tbo_gate_rejects_attention_sharding():
    batch = _make_forward_batch()
    assert "must match" in _no_ep_tbo_reason(batch, tp_size=4, attn_tp_size=2)
    assert "DP attention" in _no_ep_tbo_reason(batch, tp_size=4, dp_attention=True)
    assert "4 or 8" in _no_ep_tbo_reason(batch, tp_size=2)


def test_tbo_aux_capture_merge_restores_parent_order_and_trims_padding():
    parent = SimpleNamespace(
        tbo_children=[
            SimpleNamespace(tbo_parent_token_range=(0, 3)),
            SimpleNamespace(tbo_parent_token_range=(3, 5)),
        ]
    )
    capture_a = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    capture_b = torch.arange(12, dtype=torch.float32).reshape(4, 3) + 100
    sinks = [
        two_batch_overlap.TboAuxCaptureSink({1}, [capture_a]),
        two_batch_overlap.TboAuxCaptureSink({1}, [capture_b]),
    ]

    merged = two_batch_overlap._merge_tbo_aux_captures(sinks, parent, 5)

    assert len(merged) == 1
    torch.testing.assert_close(merged[0][:3], capture_a[:3])
    torch.testing.assert_close(merged[0][3:], capture_b[:2])


def test_tbo_aux_capture_merge_rejects_child_layer_mismatch():
    parent = SimpleNamespace(
        tbo_children=[
            SimpleNamespace(tbo_parent_token_range=(0, 2)),
            SimpleNamespace(tbo_parent_token_range=(2, 4)),
        ]
    )
    sinks = [
        two_batch_overlap.TboAuxCaptureSink({1}, [torch.zeros(2, 3)]),
        two_batch_overlap.TboAuxCaptureSink({1}),
    ]

    with pytest.raises(AssertionError, match="different auxiliary layer counts"):
        two_batch_overlap._merge_tbo_aux_captures(sinks, parent, 4)


def test_tbo_filter_only_threads_capture_sink_when_present():
    child = SimpleNamespace(tbo_parent_token_range=(0, 2), tbo_padded_len=2)
    inputs = dict(
        hidden_states=torch.zeros(4, 3),
        residual=torch.zeros(4, 3),
        positions=torch.arange(4),
        output_forward_batch=child,
        tbo_subbatch_index=0,
    )

    assert "aux_capture_sink" not in two_batch_overlap._model_forward_filter_inputs(
        **inputs
    )

    sink = two_batch_overlap.TboAuxCaptureSink({1})
    filtered = two_batch_overlap._model_forward_filter_inputs(
        **inputs, aux_capture_sink=sink
    )
    assert filtered["aux_capture_sink"] is sink


def test_mimo_tbo_capture_selects_requested_layer_and_preserves_sink():
    captured = []

    class FakeState(SimpleNamespace):
        def update(self, values):
            self.__dict__.update(values)

    class FakeCommunicator:
        def prepare_attn_and_capture_last_layer_outputs(
            self,
            hidden_states,
            residual,
            forward_batch,
            captured_last_layer_outputs,
            quant_format,
        ):
            if captured_last_layer_outputs is not None:
                captured_last_layer_outputs.append(hidden_states.clone())
            return hidden_states, residual

    layer = SimpleNamespace(
        layer_id=16,
        layer_communicator=FakeCommunicator(),
        _fused_rms_qkv_quant_format="fp8",
    )
    state = FakeState()
    sink = two_batch_overlap.TboAuxCaptureSink({16}, captured)
    hidden_states = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    forward_batch = object()

    mimo_v2.MiMoV2DecoderLayer.op_comm_prepare_attn(
        layer,
        state,
        positions=torch.arange(2),
        hidden_states=hidden_states,
        forward_batch=forward_batch,
        residual=None,
        tbo_subbatch_index=1,
        aux_capture_sink=sink,
    )

    assert len(captured) == 1
    torch.testing.assert_close(captured[0], hidden_states)
    assert state.aux_capture_sink is sink

    layer.layer_id = 17
    state = FakeState()
    mimo_v2.MiMoV2DecoderLayer.op_comm_prepare_attn(
        layer,
        state,
        positions=torch.arange(2),
        hidden_states=hidden_states,
        forward_batch=forward_batch,
        residual=None,
        tbo_subbatch_index=1,
        aux_capture_sink=sink,
    )
    assert len(captured) == 1


def test_mimo_model_threads_dflash_capture_through_tbo(monkeypatch):
    class FakeFirstLayer:
        layer_scatter_modes = SimpleNamespace(layer_output_mode=object())

        def __call__(self, _positions, hidden_states, _forward_batch, residual):
            return hidden_states + 1, residual

    class FakeNorm:
        def __call__(self, hidden_states, residual=None):
            assert residual is None
            return hidden_states

    model = object.__new__(mimo_v2.MiMoV2Model)
    torch.nn.Module.__init__(model)
    model.pp_group = SimpleNamespace(
        is_first_rank=True,
        is_last_rank=True,
        world_size=1,
    )
    model.config = SimpleNamespace(num_hidden_layers=3)
    model.layers = [FakeFirstLayer(), object(), object()]
    model.layers_to_capture = [1, 3]
    model.start_layer = 0
    model.end_layer = 3
    model.norm = FakeNorm()
    model._logged_no_ep_tbo = False
    model._logged_no_ep_tbo_fallback = False

    observed = {}

    def fake_model_forward_maybe_tbo(**kwargs):
        observed.update(kwargs)
        kwargs["captured_last_layer_outputs"].append(kwargs["hidden_states"].clone())
        return kwargs["hidden_states"] + 2, kwargs["residual"]

    forward_batch = SimpleNamespace(
        can_run_tbo=True,
        tbo_children=[
            SimpleNamespace(tbo_padded_len=4),
            SimpleNamespace(tbo_padded_len=4),
        ],
        return_hidden_states_before_norm=False,
    )
    input_embeds = torch.zeros((2, 4), dtype=torch.bfloat16)

    with (
        patch.object(
            mimo_v2,
            "get_moe_a2a_backend",
            return_value=SimpleNamespace(is_none=lambda: True),
        ),
        patch.object(
            mimo_v2.MiMoV2Model,
            "_no_ep_tbo_ineligible_reason",
            return_value=None,
        ),
        patch.object(mimo_v2, "get_tensor_model_parallel_world_size", return_value=4),
        patch.object(
            mimo_v2,
            "model_forward_maybe_tbo",
            side_effect=fake_model_forward_maybe_tbo,
        ),
    ):
        hidden_states, hidden_before_norm, captures = model.forward(
            input_ids=torch.zeros(2, dtype=torch.int64),
            positions=torch.arange(2),
            forward_batch=forward_batch,
            input_embeds=input_embeds,
        )

    assert observed["enable_tbo"]
    assert observed["layers_to_capture"] == [1, 3]
    assert observed["captured_last_layer_outputs"] is captures
    assert hidden_before_norm is None
    torch.testing.assert_close(hidden_states, torch.full_like(input_embeds, 3))
    assert len(captures) == 2
    torch.testing.assert_close(captures[0], torch.full_like(input_embeds, 1))
    torch.testing.assert_close(captures[1], torch.full_like(input_embeds, 3))


def test_tbo_forces_scheduler_split_metadata_without_dp_mlp_sync():
    marker = object()
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        spec_info=None,
        extend_num_tokens=8192,
        reqs=[SimpleNamespace(origin_input_ids=range(8192))],
    )
    adapter = SimpleNamespace(
        server_args=SimpleNamespace(
            enable_two_batch_overlap=True,
            moe_a2a_backend="none",
        ),
        get_require_mlp_sync=lambda: False,
        prepare_mlp_sync_batch=lambda batch: marker,
    )

    result = SchedulerDPAttnAdapter.maybe_prepare_mlp_sync_batch(
        adapter, batch, need_sync=False
    )

    assert result is marker


@pytest.mark.parametrize("attn_dp_size", [1, 2])
def test_tbo_sync_metadata_matches_tp_group_size(monkeypatch, attn_dp_size):
    # Replicated DP2/TP4 has attn_dp_size=1 and four ranks per collective.
    # DP attention instead gathers both attention-DP shards in one TP8 group.
    group_size = attn_dp_size * 4
    group = SimpleNamespace(
        cpu_group=object(),
        active_ranks_cpu=torch.ones(group_size, dtype=torch.int32),
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        spec_info=None,
        extend_num_tokens=8192,
        extend_lens=[4096, 4096],
        extend_logprob_start_lens=[4095, 4095],
        return_logprob=False,
        batch_size=lambda: 2,
        reqs=[SimpleNamespace(origin_input_ids=range(8192)) for _ in range(2)],
    )
    adapter = SimpleNamespace(
        server_args=SimpleNamespace(dp_size=2, disable_overlap_schedule=False),
        mega_verify_width=None,
        ps=SimpleNamespace(attn_dp_size=attn_dp_size, attn_tp_size=4, attn_cp_size=1),
        tp_group=group,
        get_idle_batch=lambda: pytest.fail("an active batch must not become idle"),
        offload_tags=set(),
    )

    def all_gather(output, local, group):
        assert output.numel() == local.numel() * group_size
        output.copy_(local.repeat(group_size))

    monkeypatch.setenv("SGLANG_SCHEDULER_SKIP_ALL_GATHER", "0")
    monkeypatch.setattr(dp_attn, "get_tp_group", lambda: group)
    monkeypatch.setattr(dp_attn, "cuda_graph_fully_disabled", lambda: True)
    monkeypatch.setattr(dp_attn, "require_mlp_tp_gather", lambda _: attn_dp_size > 1)
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", all_gather)
    monkeypatch.setattr(two_batch_overlap, "is_tbo_enabled", lambda: True)
    monkeypatch.setattr(two_batch_overlap, "get_moe_a2a_backend", _FakeNoEpBackend)
    monkeypatch.setattr(
        two_batch_overlap,
        "get_deepep_mode",
        lambda: SimpleNamespace(resolve=lambda _: None),
    )

    result = SchedulerDPAttnAdapter.prepare_mlp_sync_batch(adapter, batch)

    assert result is batch
    assert result.global_num_tokens == [8192] * attn_dp_size
    assert result.global_num_tokens_for_logprob == [2] * attn_dp_size
    assert result.tbo_split_seq_index == 1
    assert result.global_forward_mode == ForwardMode.EXTEND


@pytest.mark.parametrize(
    ("prompt_lens", "current_chunk_tokens", "expected"),
    [
        ([7999], [7999], False),
        ([8000], [4000], False),
        ([8000], [8000], True),
        ([16384], [4096], False),
        ([65536, 65536, 65536, 65536], [4096, 4096, 4096, 4096], True),
        ([8192, 4096], [4096, 4096], False),
        ([], [], False),
        (None, None, False),
    ],
)
def test_no_a2a_tbo_requires_original_isl_and_current_chunk_threshold(
    prompt_lens, current_chunk_tokens, expected
):
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        spec_info=None,
        extend_num_tokens=(
            sum(current_chunk_tokens) if current_chunk_tokens is not None else None
        ),
        reqs=(
            [SimpleNamespace(origin_input_ids=range(length)) for length in prompt_lens]
            if prompt_lens is not None
            else None
        ),
    )

    assert two_batch_overlap.is_no_a2a_tbo_eligible_batch(batch) is expected


def test_tbo_does_not_force_scheduler_split_metadata_below_minimum_isl():
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        spec_info=None,
        seq_lens_cpu=[7999],
        reqs=[SimpleNamespace(origin_input_ids=range(7999))],
        global_num_tokens=[7999],
        global_num_tokens_for_logprob=[1],
        tbo_split_seq_index=1,
        global_forward_mode=ForwardMode.EXTEND,
        is_extend_in_batch=True,
    )
    adapter = SimpleNamespace(
        server_args=SimpleNamespace(
            enable_two_batch_overlap=True,
            moe_a2a_backend="none",
        ),
        get_require_mlp_sync=lambda: False,
        prepare_mlp_sync_batch=lambda _: pytest.fail(
            "below-threshold TP-only prefill must not be split"
        ),
    )

    result = SchedulerDPAttnAdapter.maybe_prepare_mlp_sync_batch(
        adapter, batch, need_sync=False
    )

    assert result is batch
    assert batch.global_num_tokens is None
    assert batch.global_num_tokens_for_logprob is None
    assert batch.tbo_split_seq_index is None
    assert batch.global_forward_mode is None
    assert batch.is_extend_in_batch


@pytest.mark.parametrize(
    ("forward_mode", "spec_info"),
    [
        (ForwardMode.DECODE, None),
        (ForwardMode.TARGET_VERIFY, object()),
        (ForwardMode.MIXED, None),
        (ForwardMode.EXTEND, object()),
    ],
)
def test_tbo_does_not_force_scheduler_split_metadata_for_unsupported_no_a2a_batch(
    forward_mode, spec_info
):
    batch = SimpleNamespace(
        forward_mode=forward_mode,
        spec_info=spec_info,
        global_num_tokens=[4096],
        global_num_tokens_for_logprob=[1],
        tbo_split_seq_index=1,
        global_forward_mode=ForwardMode.EXTEND,
        is_extend_in_batch=True,
    )
    adapter = SimpleNamespace(
        server_args=SimpleNamespace(
            enable_two_batch_overlap=True,
            moe_a2a_backend="none",
        ),
        get_require_mlp_sync=lambda: False,
        prepare_mlp_sync_batch=lambda _: pytest.fail(
            "unsupported TP-only TBO batches must not be split"
        ),
    )

    result = SchedulerDPAttnAdapter.maybe_prepare_mlp_sync_batch(
        adapter, batch, need_sync=False
    )

    assert result is batch
    assert batch.global_num_tokens is None
    assert batch.global_num_tokens_for_logprob is None
    assert batch.tbo_split_seq_index is None
    assert batch.global_forward_mode is None
    assert batch.is_extend_in_batch == forward_mode.is_extend()


@pytest.mark.parametrize(
    ("forward_mode", "spec_info"),
    [
        (ForwardMode.DECODE, None),
        (ForwardMode.TARGET_VERIFY, object()),
        (ForwardMode.MIXED, None),
        (ForwardMode.EXTEND, object()),
    ],
)
def test_tbo_split_preparer_rejects_unsupported_no_a2a_batch(forward_mode, spec_info):
    batch = SimpleNamespace(forward_mode=forward_mode, spec_info=spec_info)
    preparer = two_batch_overlap.TboDPAttentionPreparer()

    with (
        patch.object(two_batch_overlap, "is_tbo_enabled", return_value=True),
        patch.object(
            two_batch_overlap,
            "get_moe_a2a_backend",
            return_value=_FakeNoEpBackend(),
        ),
        patch.object(two_batch_overlap, "get_deepep_mode"),
    ):
        can_run_tbo, local_forward_mode = preparer.prepare_all_gather(batch)

    assert not can_run_tbo
    assert local_forward_mode == forward_mode.value
    assert preparer.local_tbo_split_seq_index is None


def test_tbo_does_not_force_scheduler_split_metadata_for_a2a_backend():
    batch = SimpleNamespace()
    adapter = SimpleNamespace(
        server_args=SimpleNamespace(
            enable_two_batch_overlap=True,
            moe_a2a_backend="deepep",
        ),
        get_require_mlp_sync=lambda: False,
        prepare_mlp_sync_batch=lambda _: pytest.fail(
            "A2A TBO must retain the existing need_sync=False behavior"
        ),
    )

    result = SchedulerDPAttnAdapter.maybe_prepare_mlp_sync_batch(
        adapter, batch, need_sync=False
    )

    assert result is batch


@pytest.mark.parametrize(
    ("moe_a2a_backend", "expected"),
    [("none", False), ("deepep", True)],
)
def test_tbo_cuda_graph_policy_depends_on_a2a_backend(moe_a2a_backend, expected):
    server_args = SimpleNamespace(
        enable_two_batch_overlap=True,
        moe_a2a_backend=moe_a2a_backend,
    )

    assert is_tbo_cuda_graph_enabled(server_args) is expected


@pytest.mark.parametrize(
    ("moe_a2a_backend", "expected"),
    [("none", False), ("deepep", True)],
)
def test_model_runner_sets_tbo_attention_graph_child_policy(moe_a2a_backend, expected):
    marker = object()
    runner = SimpleNamespace(
        server_args=SimpleNamespace(
            enable_pdmux=False,
            enable_two_batch_overlap=True,
            moe_a2a_backend=moe_a2a_backend,
        ),
        is_draft_worker=False,
        _get_attention_backend=lambda: pytest.fail(
            "backend creator should be passed through, not called by this test"
        ),
    )

    with patch.object(TboAttnBackend, "init_new", return_value=marker) as init_new:
        ModelRunner.init_attention_backend(runner)

    assert runner.attn_backend is marker
    init_new.assert_called_once_with(
        runner._get_attention_backend,
        enable_cuda_graph_children=expected,
    )


def test_no_a2a_tbo_keeps_ordinary_decode_capture_sizes():
    server_args = SimpleNamespace(
        enable_two_batch_overlap=True,
        moe_a2a_backend="none",
        cuda_graph_config=SimpleNamespace(
            decode=SimpleNamespace(bs=[1, 2, 3, 4]),
        ),
        enable_torch_compile=False,
    )
    model_runner = SimpleNamespace(
        server_args=server_args,
        req_to_token_pool=SimpleNamespace(size=4),
    )

    with (
        patch(
            "sglang.srt.model_executor.runner.base_cuda_graph_runner.require_gathered_buffer",
            return_value=False,
        ),
        patch(
            "sglang.srt.model_executor.runner.base_cuda_graph_runner.get_attention_cp_size",
            return_value=1,
        ),
    ):
        capture_bs, compile_bs = get_batch_sizes_to_capture(
            model_runner, num_tokens_per_bs=5
        )

    assert capture_bs == [1, 2, 3, 4]
    assert compile_bs == []


def _make_decode_graph_runner(enable_tbo_cuda_graph):
    runner = DecodeCudaGraphRunner.__new__(DecodeCudaGraphRunner)
    runner.require_mlp_tp_gather = False
    runner.enable_pdmux = False
    runner.disable_padding = False
    runner.max_bs = 4
    runner.require_mlp_sync = False
    runner.is_encoder_decoder = False
    runner.capture_hidden_mode = CaptureHiddenMode.NULL
    runner.enable_tbo_cuda_graph = enable_tbo_cuda_graph
    runner.num_tokens_per_bs = 1
    runner.model_runner = SimpleNamespace(
        spec_algorithm=SimpleNamespace(
            is_ngram=lambda: False,
        )
    )
    return runner


def _make_decode_graph_forward_batch(forward_mode=ForwardMode.DECODE):
    return SimpleNamespace(
        replace_embeds=None,
        batch_size=1,
        can_run_tbo=False,
        capture_hidden_mode=CaptureHiddenMode.NULL,
        spec_info=None,
        forward_mode=forward_mode,
    )


@pytest.mark.parametrize(
    "forward_mode",
    [ForwardMode.DECODE, ForwardMode.TARGET_VERIFY],
)
def test_no_a2a_tbo_decode_graph_accepts_non_tbo_batch(forward_mode):
    runner = _make_decode_graph_runner(enable_tbo_cuda_graph=False)

    assert runner.can_run(_make_decode_graph_forward_batch(forward_mode))


def test_a2a_tbo_decode_graph_still_requires_tbo_batch():
    runner = _make_decode_graph_runner(enable_tbo_cuda_graph=True)

    assert not runner.can_run(_make_decode_graph_forward_batch())

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.layers.moe import mega_moe_flydsl as adapter
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-b-test-cpu")


@pytest.mark.parametrize(
    "mode,rows,extend,capture,small",
    [
        (ForwardMode.EXTEND, 3, True, False, False),
        (ForwardMode.IDLE, 0, True, False, False),
        (ForwardMode.DECODE, 3, True, False, False),
        (ForwardMode.IDLE, 0, False, False, True),
        (ForwardMode.DECODE, 3, False, False, True),
        (ForwardMode.TARGET_VERIFY, 3, False, True, True),
    ],
)
def test_all_ranks_select_the_same_collective(
    monkeypatch, mode, rows, extend, capture, small
):
    monkeypatch.setattr(adapter, "get_is_capture_mode", lambda: capture)
    monkeypatch.setattr(adapter, "get_is_extend_in_batch", lambda: extend)
    monkeypatch.setattr(
        adapter,
        "_fill_padded_rows",
        lambda ids, valid, fill: ids[int(valid) :].fill_(fill),
    )
    x = torch.ones((rows, 4), dtype=torch.bfloat16)
    weights = torch.empty(0)
    runtime = Mock(small_m_mtpr=8)
    layer = SimpleNamespace(
        top_k=2,
        w13_weight=weights,
        w13_weight_scale_inv=weights,
        w2_weight=weights,
        w2_weight_scale_inv=weights,
        _gfx942_mega_moe=runtime,
    )
    call = runtime.forward_small_m if small else runtime.forward
    call.side_effect = lambda x, *args, **kwargs: x
    ids = torch.full((rows, 2), 5, dtype=torch.int32)
    batch = SimpleNamespace(
        forward_mode=mode, num_token_non_padded=torch.tensor(min(rows, 1))
    )
    result = adapter.run_gfx942_mega_moe(layer, x, ids, ids.float(), batch)
    assert result.shape == x.shape
    actual_ids = call.call_args.args[2]
    expected = torch.full((max(rows, 1), 2), -1, dtype=torch.int32)
    if rows:
        expected[0] = 5
    torch.testing.assert_close(actual_ids, expected)
    if small:
        assert call.call_args.kwargs["max_tokens"] == 8


def test_capacity_accounts_for_tp_sharding_and_graph_padding(monkeypatch):
    args = SimpleNamespace(
        enable_dp_attention=True,
        dp_size=2,
        tp_size=8,
        attn_cp_size=1,
        enable_two_batch_overlap=False,
        moe_runner_backend="aiter",
        chunked_prefill_size=16384,
        disaggregation_mode="null",
        max_running_requests=514,
        speculative_num_draft_tokens=8,
        speculative_eagle_topk=None,
    )
    monkeypatch.setenv("SGLANG_USE_AITER", "1")
    monkeypatch.setenv("SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR", "4096")
    monkeypatch.setenv("SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR", "520")
    check = ServerArgs._validate_gfx942_megamoe_capacity
    check(args)
    monkeypatch.setenv("SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR", "519")
    with pytest.raises(ValueError, match="520 rows/rank"):
        check(args)
    monkeypatch.setenv("SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR", "0")
    args.chunked_prefill_size += 1
    with pytest.raises(ValueError, match="prefill"):
        check(args)
    args.disaggregation_mode = "decode"
    check(args)

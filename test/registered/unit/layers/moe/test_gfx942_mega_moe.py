from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.layers.moe import mega_moe_flydsl as adapter
from sglang.srt.managers.scheduler_components.dp_attn import _check_gfx942_megamoe_batch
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


def test_large_and_small_capacities_are_independent(monkeypatch):
    monkeypatch.setenv("SGLANG_USE_AITER", "1")
    monkeypatch.setenv("SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR", "128")
    monkeypatch.setenv("SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR", "514")
    ServerArgs._validate_gfx942_megamoe_capacity(
        SimpleNamespace(
            enable_two_batch_overlap=False, attn_cp_size=1, moe_runner_backend="aiter"
        )
    )


def test_prefill_uses_the_largest_actual_attention_shard(monkeypatch):
    monkeypatch.setenv("SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR", "4096")
    modes = [ForwardMode.IDLE, ForwardMode.EXTEND]
    _check_gfx942_megamoe_batch([0, 16383], modes, 4, 8)
    _check_gfx942_megamoe_batch([0, 16384], modes, 4, 8)
    with pytest.raises(ValueError, match="4097 rows/rank"):
        _check_gfx942_megamoe_batch([0, 16385], modes, 4, 8)


def test_decode_checks_token_rows_including_actual_graph_padding(monkeypatch):
    monkeypatch.setenv("SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR", "128")
    monkeypatch.setenv("SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR", "514")
    modes = [ForwardMode.DECODE, ForwardMode.DECODE]
    _check_gfx942_megamoe_batch([12, 257], modes, 4, 8)
    with pytest.raises(ValueError, match="516 rows/rank"):
        _check_gfx942_megamoe_batch([258, 12], modes, 4, 8)
    # An explicitly captured 260-request bucket really does dispatch 520 rows/rank.
    with pytest.raises(ValueError, match="520 rows/rank"):
        ServerArgs.check_gfx942_megamoe_rows(260 * 8, 4, decode=True)


def test_mixed_and_disabled_small_path_check_large_capacity(monkeypatch):
    monkeypatch.setenv("SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR", "64")
    monkeypatch.setenv("SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR", "2")
    _check_gfx942_megamoe_batch(
        [256, 30], [ForwardMode.EXTEND, ForwardMode.DECODE], 4, 8
    )
    with pytest.raises(ValueError, match="66 rows/rank"):
        _check_gfx942_megamoe_batch(
            [256, 33], [ForwardMode.EXTEND, ForwardMode.DECODE], 4, 8
        )
    monkeypatch.setenv("SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR", "0")
    _check_gfx942_megamoe_batch([32, 0], [ForwardMode.DECODE, ForwardMode.IDLE], 4, 8)
    with pytest.raises(ValueError, match="66 rows/rank"):
        _check_gfx942_megamoe_batch(
            [0, 33], [ForwardMode.IDLE, ForwardMode.DECODE], 4, 8
        )

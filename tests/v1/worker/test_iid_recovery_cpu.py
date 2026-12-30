# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from types import SimpleNamespace

import pytest
import torch

from tests.constraints.test_table import make_table
from vllm_gr.constraints.loader import _upload_cuda_backend
from vllm_gr.ops.cuda.beam_state import ERROR_INVALID_CANDIDATE
from vllm_gr.v1.beam.attention_context import BeamAttentionContext
from vllm_gr.v1.beam.iid_options import IIDSamplingOptions
from vllm_gr.v1.worker.cuda.beam_state import BeamSearchState
from vllm_gr.v1.worker.cuda.gpu_iid_sampling import GPUIIDSampling

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


class _StageOwner(SimpleNamespace):
    """GPUDynamicBeam holds a weak reference to its owner."""


def test_iid_bad_rows_recover_independently_per_member() -> None:
    device = torch.device("cpu")
    backend, _ = _upload_cuda_backend(make_table(), device=device, max_top_k=4, max_rows=16)
    backend.mark_ready()
    context = BeamAttentionContext(4, 4, 1, 3, 8, 1, device, torch.float16)
    state = BeamSearchState(context.decision, beam_width=4, max_new_tokens=3)
    owner = _StageOwner(
        backend=backend,
        bindings=(None,) * 4,
        beam=SimpleNamespace(state=state, session=SimpleNamespace(context=context)),
    )
    sampler = GPUIIDSampling(owner)
    options = IIDSamplingOptions(num_samples=4, temperature=1.0, top_k=0, top_p=1.0, seed=42)
    sampler.start(options, (0,) * 4)

    # The catalog allows only 1 and 3. Only the second user has a valid distribution.
    logits = torch.full((4, 6), -torch.inf)
    logits[:, 1] = torch.tensor([0.0, -torch.inf, 0.0, -torch.inf])
    logits[:, 3] = torch.tensor([torch.nan, 0.0, torch.inf, -torch.inf])
    sampler.sample(logits, 0, options.temperature)
    invalid = ERROR_INVALID_CANDIDATE
    assert state.error_code.tolist() == [invalid, 0, invalid, invalid]
    assert state.input_ids[:, 0].tolist() == [1, 3, 1, 1]
    assert sampler.counts.tolist() == [4, 4, 4, 4]
    assert sampler.scores.isfinite().all()

    # A queued Decode can run before the error receipt. Recovery follows legal
    # edges and the later healthy logits must not clear earlier member errors.
    logits.fill_(-torch.inf)
    logits[:, [2, 5]] = 0.0
    sampler.sample(logits, 1, options.temperature)
    assert state.sequence[:, 0, :2].tolist() == [[1, 2], [3, 5], [1, 2], [1, 2]]
    assert state.error_code.tolist() == [invalid, 0, invalid, invalid]
    assert sampler.counts.tolist() == [4, 4, 4, 4]

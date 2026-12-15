"""The breakable graph backend buffers a decode body's LogitsProcessorOutput.

Decode bodies return a LogitsProcessorOutput dataclass; the backend must allocate, fill and
slice a same-structure buffer for it instead of raising "Unsupported BCG output type".
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import (
    BreakableCudaGraphBackend,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _backend() -> BreakableCudaGraphBackend:
    # Only the output-buffer helpers are exercised; they read nothing set up by __init__
    # beyond the runner's row hook.
    backend = BreakableCudaGraphBackend.__new__(BreakableCudaGraphBackend)
    backend._cuda_graph_runner = SimpleNamespace(cuda_graph_output_rows=lambda out: None)
    return backend


class TestBreakableDataclassOutput(CustomTestCase):
    def test_logits_output_round_trip(self):
        backend = _backend()
        out = LogitsProcessorOutput(
            next_token_logits=torch.randn(3, 11), hidden_states=torch.randn(3, 4)
        )
        buffer = backend._alloc_full_buffer(out, size=8)
        self.assertIsInstance(buffer, LogitsProcessorOutput)
        self.assertEqual(tuple(buffer.next_token_logits.shape), (8, 11))
        self.assertEqual(tuple(buffer.hidden_states.shape), (8, 4))
        self.assertIsNone(buffer.next_token_logprobs)
        self.assertEqual(backend._output_rows(out, cap=8), 3)

        backend._copy_output_to_buffer(out, buffer, num_tokens=3)
        sliced = backend._slice_output(buffer, 3)
        self.assertIsInstance(sliced, LogitsProcessorOutput)
        torch.testing.assert_close(sliced.next_token_logits, out.next_token_logits)
        torch.testing.assert_close(sliced.hidden_states, out.hidden_states)

    def test_non_tensor_field_is_rejected(self):
        out = LogitsProcessorOutput(
            next_token_logits=torch.randn(2, 5), customized_info={"k": [1, 2]}
        )
        with self.assertRaises(TypeError):
            _backend()._alloc_full_buffer(out, size=4)

    def test_field_set_change_is_rejected(self):
        backend = _backend()
        captured = LogitsProcessorOutput(next_token_logits=torch.randn(2, 5))
        buffer = backend._alloc_full_buffer(captured, size=4)
        changed = LogitsProcessorOutput(
            next_token_logits=torch.randn(2, 5), hidden_states=torch.randn(2, 3)
        )
        with self.assertRaises(ValueError):
            backend._copy_output_to_buffer(changed, buffer, num_tokens=2)


if __name__ == "__main__":
    unittest.main()

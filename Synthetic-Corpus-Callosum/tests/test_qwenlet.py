import unittest
import torch
from transformers import Qwen3Config, Qwen3Model, Qwen3ForCausalLM
from qwenlet import split, forward


class CacheTest(unittest.TestCase):
    @torch.inference_mode()
    def test_split_identity_and_feedback(self):
        torch.manual_seed(2)
        c = Qwen3Config(vocab_size=41, hidden_size=32, intermediate_size=64,
                        num_hidden_layers=4, num_attention_heads=4,
                        num_key_value_heads=2, head_dim=8)
        b = Qwen3ForCausalLM(c).eval()
        import copy
        a = copy.deepcopy(b.model)
        ids = torch.tensor([[3, 19, 5, 10, 21]])
        ref = b(ids).logits
        a, b = split(a, b, 2)
        b.model.embed_tokens = None
        cache = (None, None)
        for i in range(2, 6):
            out, cache = forward(a, b, torch.nn.Identity(), ids[:, :2] if i == 2 else ids[:, i-1:i], cache)
            torch.testing.assert_close(out, ref[:, i-1], atol=1e-5, rtol=1e-5)
            self.assertEqual([x.get_seq_length() for x in cache], [i, i])

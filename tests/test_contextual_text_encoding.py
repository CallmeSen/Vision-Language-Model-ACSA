import types
import unittest

import torch
from torch import nn

from src.aspect_model import MultimodalACSAModel


class FakeContextualQwen(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(8, 4)
        self.lora_scale = nn.Parameter(torch.tensor(0.5))
        self.calls = []

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids, attention_mask, use_cache):
        self.calls.append((input_ids.detach().clone(), attention_mask.detach().clone(), use_cache))
        token_states = self.embedding(input_ids) * self.lora_scale
        position = torch.arange(input_ids.size(1), device=input_ids.device).view(1, -1, 1)
        contextual_states = token_states.cumsum(dim=1) + position
        return types.SimpleNamespace(last_hidden_state=contextual_states)


class ContextualTextEncodingTests(unittest.TestCase):
    def make_model(self, mode):
        model = MultimodalACSAModel.__new__(MultimodalACSAModel)
        nn.Module.__init__(model)
        model.text_encoder_mode = mode
        model.llm = FakeContextualQwen()
        return model

    def test_contextual_mode_runs_qwen_on_full_review_with_gradient(self):
        model = self.make_model("contextual")
        input_ids = torch.tensor([[1, 2, 3]])
        attention_mask = torch.tensor([[1, 1, 1]])

        states = model._encode_text(input_ids, attention_mask)
        states.square().sum().backward()

        self.assertEqual(tuple(states.shape), (1, 3, 4))
        self.assertEqual(len(model.llm.calls), 1)
        called_ids, called_mask, use_cache = model.llm.calls[0]
        self.assertTrue(torch.equal(called_ids, input_ids))
        self.assertTrue(torch.equal(called_mask, attention_mask))
        self.assertFalse(use_cache)
        self.assertIsNotNone(model.llm.lora_scale.grad)
        self.assertNotEqual(model.llm.lora_scale.grad.item(), 0.0)

    def test_contextual_states_retain_token_order_information(self):
        model = self.make_model("contextual")
        forward = model._encode_text(
            torch.tensor([[1, 2, 3]]), torch.ones(1, 3, dtype=torch.long)
        )
        reversed_order = model._encode_text(
            torch.tensor([[3, 2, 1]]), torch.ones(1, 3, dtype=torch.long)
        )

        self.assertFalse(torch.allclose(forward, reversed_order))

    def test_embedding_mode_preserves_legacy_encoder_for_controlled_ablation(self):
        model = self.make_model("embedding")
        input_ids = torch.tensor([[1, 2, 3]])

        states = model._encode_text(input_ids, torch.ones_like(input_ids))

        self.assertTrue(torch.equal(states, model.llm.get_input_embeddings()(input_ids)))
        self.assertEqual(model.llm.calls, [])


if __name__ == "__main__":
    unittest.main()

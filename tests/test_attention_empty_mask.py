import unittest

import torch

from src.attention import _CrossAttention


class EmptyCrossAttentionMaskTests(unittest.TestCase):
    def test_all_masked_rows_return_finite_zero_output_and_weights(self):
        torch.manual_seed(4)
        attention = _CrossAttention(d_h=8, num_heads=2)
        with torch.no_grad():
            attention.o_proj.bias.copy_(torch.arange(8, dtype=torch.float32))

        query = torch.randn(2, 8)
        keys = torch.randn(2, 3, 8)
        values = torch.randn(2, 3, 8)
        mask = torch.tensor([[0, 0, 0], [1, 0, 1]])

        output, weights = attention(query, keys, values, mask)

        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.isfinite(weights).all())
        self.assertTrue(torch.equal(output[0], torch.zeros_like(output[0])))
        self.assertTrue(torch.equal(weights[0], torch.zeros_like(weights[0])))
        self.assertEqual(weights[1, 1].item(), 0.0)
        self.assertAlmostEqual(weights[1].sum().item(), 1.0, places=6)

    def test_unmasked_rows_keep_normal_attention_behavior(self):
        attention = _CrossAttention(d_h=8, num_heads=2)
        output, weights = attention(
            torch.randn(2, 8),
            torch.randn(2, 3, 8),
            torch.randn(2, 3, 8),
            None,
        )

        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.isfinite(weights).all())
        self.assertTrue(torch.allclose(weights.sum(dim=-1), torch.ones(2)))


if __name__ == "__main__":
    unittest.main()

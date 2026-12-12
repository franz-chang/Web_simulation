import unittest

import torch

from gru4rec import GRU4Rec
from sasrec import SASRec


class SequenceInferenceTests(unittest.TestCase):
    def test_gru_uses_last_non_padding_item(self):
        torch.manual_seed(7)
        model = GRU4Rec(num_items=8, embedding_dim=4, hidden_dim=6).eval()
        sequence = torch.tensor([[0, 0, 2, 3], [4, 5, 0, 0]])
        with torch.no_grad():
            expected = model.forward(sequence)[torch.arange(2), torch.tensor([3, 1])]
            expected[:, 0] = -1e9
            actual = model.predict_scores(sequence)
        torch.testing.assert_close(actual, expected)

    def test_sasrec_short_left_padded_history_is_finite(self):
        torch.manual_seed(7)
        model = SASRec(num_items=8, max_len=4, hidden_dim=8, num_heads=2, num_layers=2).eval()
        sequence = torch.tensor([[0, 0, 0, 2], [0, 0, 3, 4]])
        with torch.no_grad():
            scores = model.predict_scores(sequence)
        self.assertTrue(torch.isfinite(scores[:, 1:]).all().item())
        self.assertEqual(tuple(scores.shape), (2, 9))


if __name__ == "__main__":
    unittest.main()

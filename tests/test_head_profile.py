import tempfile
import unittest
from pathlib import Path

import torch

from configs_head.head_profile import LAST_K, SKIP_FIRST_K, build_head_config, load_scores
from inference_head_profile import HeadProbe, frame_attention, mean_scores


class HeadProfileTest(unittest.TestCase):
    def test_online_matches_offline(self):
        rng = torch.Generator().manual_seed(4)
        q = torch.randn(1, 6, 2, 8, generator=rng)
        k = torch.randn(1, 21, 2, 8, generator=rng)
        logits = torch.einsum("bqhd,bkhd->bhqk", q, k) / 8**0.5
        ref = logits.softmax(-1).reshape(2, 2, 3, 7, 3).sum(-1).mean(2)
        torch.testing.assert_close(frame_attention(q, k, 3, tile_size=2), ref)
        probe = HeadProbe(7, 3)
        probe(0, q, k)
        scores = probe.scores(1)
        with tempfile.TemporaryDirectory() as directory:
            for head, attn in enumerate(ref):
                torch.save(dict(layer_idx=0, head_idx=head, attn=attn),
                           Path(directory) / f"{head}.pt")
            offline = load_scores(Path(directory), LAST_K, SKIP_FIRST_K)
        for key, score in offline.items():
            self.assertAlmostEqual(scores[key], score, places=6)

    def test_average_before_threshold(self):
        scores = mean_scores([{(0, 0): 0.6, (0, 1): 0.9}, {(0, 0): 1., (0, 1): 0.5}])
        layer = build_head_config(scores)["layers"][0]
        self.assertEqual(layer["static_head"], [0])
        self.assertEqual(layer["dynamic_head"], [1])

    def test_partial_window(self):
        with self.assertRaises(ValueError):
            HeadProbe(7, 3)(0, torch.zeros(1, 3, 2, 8), torch.zeros(1, 18, 2, 8))

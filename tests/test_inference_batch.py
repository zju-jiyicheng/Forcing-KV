import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from inference_batch import generate, read_prompts


class BatchInferenceTest(unittest.TestCase):
    def test_prompt_order_and_partial_batch(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prompts.txt"
            path.write_text("first\n\nsecond\nfirst\n", encoding="utf-8-sig")
            config = SimpleNamespace(output_folder=folder, num_samples=2, resolution=480,
                                     num_output_frames=3, inference_iter=-1, profile=False)
            batches = []
            saved = {}

            def infer(noise, text_prompts, **kwargs):
                batches.append(text_prompts)
                self.assertEqual(noise.shape, (len(text_prompts), 3, 16, 60, 104))
                return torch.stack([torch.full((2, 3, 4, 6), float(p == "second"))
                                    for p in text_prompts])

            def write(name, frames, fps):
                self.assertEqual(frames.shape, (2, 4, 6, 3))
                self.assertEqual(frames.dtype, torch.uint8)
                self.assertEqual(fps, 16)
                saved[Path(name).name] = frames[0, 0, 0, 0].item()

            pipeline = Mock()
            pipeline.inference = infer
            generate(pipeline, config, read_prompts(path), 2, "cpu", False, write)
            self.assertEqual(batches, [["first", "second"]] * 2 + [["first"]] * 2)
            self.assertEqual(saved, {f"{i:06d}-{j}.mp4": 255 if i == 1 else 0
                                     for i in range(3) for j in range(2)})
            self.assertEqual(pipeline.vae.model.clear_cache.call_count, 4)

"""Profile full-window self-attention on one GPU, one prompt at a time."""
import argparse
from pathlib import Path

import torch

from configs_head.head_profile import (
    LAST_K, SKIP_FIRST_K, build_head_config, compute_attn_score, save_json,
)


def frame_attention(query, key, tokens_per_frame, tile_size=128):
    """Reduce post-RoPE [1, tokens, heads, dim] Q/K to [heads, frames_q, frames_k]."""
    if query.size(0) != 1 or key.size(0) != 1:
        raise ValueError("Profile one prompt at a time")
    q = query[0].transpose(0, 1)
    kt = key[0].permute(1, 2, 0).float()
    scale = q.size(-1) ** -0.5
    frames = []
    for frame in q.split(tokens_per_frame, dim=1):
        mass = kt.new_zeros(q.size(0), key.size(1) // tokens_per_frame)
        for tile in frame.split(tile_size, dim=1):
            logits = torch.bmm(tile.float(), kt).mul_(scale)
            probs = logits.softmax(dim=-1)
            mass += probs.unflatten(-1, (-1, tokens_per_frame)).sum(dim=(1, 3))
            del logits, probs
        frames.append(mass / tokens_per_frame)
    return torch.stack(frames, dim=1)


class HeadProbe:
    def __init__(self, window, tokens_per_frame):
        self.window = window
        self.tokens_per_frame = tokens_per_frame
        self.layers = {}

    def __call__(self, layer, query, key):
        if key.size(1) != self.window * self.tokens_per_frame:
            raise ValueError("Probe requires a full KV window")
        if layer in self.layers:
            raise ValueError(f"Repeated probe for layer {layer}")
        self.layers[layer] = frame_attention(query, key, self.tokens_per_frame)

    def scores(self, num_layers):
        if set(self.layers) != set(range(num_layers)):
            raise RuntimeError(f"Incomplete probe, captured layers {sorted(self.layers)}")
        matrices = torch.stack([self.layers[i] for i in range(num_layers)]).cpu()
        return {
            (layer, head): compute_attn_score(attn, LAST_K, SKIP_FIRST_K)
            for layer, heads in enumerate(matrices)
            for head, attn in enumerate(heads)
        }


def mean_scores(records):
    totals = {}
    count = 0
    for scores in records:
        if count and scores.keys() != totals.keys():
            raise ValueError("Inconsistent layer/head coverage across prompts")
        for key, score in scores.items():
            totals[key] = totals.get(key, 0.0) + score
        count += 1
    if not count:
        raise ValueError("No prompts to profile")
    return {key: value / count for key, value in totals.items()}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config_path", type=Path,
                        default=Path("configs/causal-forcing/causal_forcing_inference.yaml"))
    parser.add_argument("--prompts", type=Path, required=True, help="One prompt per line")
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--chunk", type=int, help="1-based chunk (default: first full window)")
    args = parser.parse_args()
    prompts = [line.strip() for line in args.prompts.read_text(encoding="utf-8-sig").splitlines()
               if line.strip()]
    if not prompts:
        parser.error("Prompt file contains no non-empty lines")

    from omegaconf import OmegaConf
    config = OmegaConf.load(args.config_path)
    if config.method not in {"self_forcing", "causal_forcing", "longlive"}:
        parser.error("Use a baseline self_forcing, causal_forcing or longlive YAML")
    window = config.model_kwargs.local_attn_size
    if window == -1:
        window = 21  # Same cache capacity as CausalInferencePipeline_Self_Forcing.
    block = config.num_frame_per_block
    first_full = (window + block - 1) // block
    chunk = first_full if args.chunk is None else args.chunk
    if chunk < first_full or window < block + config.model_kwargs.get("sink_size", 0):
        parser.error(f"Need a full window with room for sink and chunk, chunk >= {first_full}")
    if not torch.cuda.is_available():
        parser.error("Profiling requires CUDA")

    from pipeline import CausalInferencePipeline_Self_Forcing
    from utils.inference_weights import load_inference_weights
    from utils.misc import set_seed
    from utils.wan_wrapper import WanTextEncoder

    set_seed(config.seed)
    config.distributed = False
    config.forcing.teacache_enabled = False
    config.model_kwargs.model_name = str(Path(config.model_name).resolve())
    device = torch.device("cuda")
    pipeline = CausalInferencePipeline_Self_Forcing(
        config, device=device, text_encoder=WanTextEncoder(config.model_kwargs.model_name),
        vae=torch.nn.Identity(),
    )
    load_inference_weights(pipeline, config)
    pipeline.eval().to(device=device, dtype=torch.bfloat16)
    height, width = {480: (60, 104), 720: (90, 160), 1080: (136, 240)}[config.resolution]

    def profile_prompts():
        for index, prompt in enumerate(prompts, 1):
            print(f"Prompt {index}/{len(prompts)}, chunk {chunk}, window {window}, t=0")
            probe = HeadProbe(window, height * width // 4)
            noise = torch.randn(1, chunk * block, 16, height, width,
                                device=device, dtype=torch.bfloat16)
            pipeline.inference(noise=noise, text_prompts=[prompt], head_probe=probe)
            yield probe.scores(pipeline.num_transformer_blocks)

    save_json(args.output_path, build_head_config(mean_scores(profile_prompts())))
    print(f"Saved head config to {args.output_path}")


if __name__ == "__main__":
    main()

"""Generate videos for batches of distinct prompts on a single GPU."""
import argparse
from pathlib import Path

import torch


LATENT_SIZES = {480: (60, 104), 720: (90, 160), 1080: (136, 240)}


def read_prompts(path):
    with Path(path).open(encoding="utf-8-sig") as lines:
        prompts = [line.strip() for line in lines if line.strip()]
    if not prompts:
        raise ValueError(f"No non-empty prompts in {path}")
    return prompts


@torch.no_grad()
def generate(pipeline, config, prompts, batch_size, device, low_memory, write_video):
    if batch_size < 1 or config.num_samples < 1:
        raise ValueError("batch_size and num_samples must be positive")
    output = Path(config.output_folder)
    output.mkdir(parents=True, exist_ok=True)
    height, width = LATENT_SIZES[config.resolution]
    for batch_idx, start in enumerate(range(0, len(prompts), batch_size)):
        if config.inference_iter >= 0 and batch_idx > config.inference_iter:
            break
        batch = prompts[start:start + batch_size]
        print(f"Generating prompts {start + 1}-{start + len(batch)} of {len(prompts)}")
        # Keep peak batch size independent of the number of samples per prompt.
        for sample in range(config.num_samples):
            noise = torch.randn(len(batch), config.num_output_frames, 16, height, width,
                                device=device, dtype=torch.bfloat16)
            videos = pipeline.inference(
                noise=noise, text_prompts=batch, low_memory=low_memory,
                profile=config.profile, num_output_frames=config.num_output_frames,
                sample_idx=start,
            )
            pipeline.vae.model.clear_cache()
            if videos.size(0) != len(batch):
                raise RuntimeError("Pipeline returned an unexpected number of videos")
            for index, video in enumerate(videos, start):
                path = output / f"{index:06d}-{sample}.mp4"
                frames = video.permute(0, 2, 3, 1).mul(255).to(dtype=torch.uint8, device="cpu")
                write_video(str(path), frames, fps=16)
            del video, videos, noise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config_path", required=True)
    parser.add_argument("--batch_size", type=int, help="Prompts per GPU batch (default: YAML or 1)")
    parser.add_argument("--prompts", type=Path, help="Override data_path with a UTF-8 text file")
    parser.add_argument("--output_folder", help="Override the YAML output folder")
    args = parser.parse_args()

    from omegaconf import OmegaConf
    config = OmegaConf.load(args.config_path)
    batch_size = args.batch_size if args.batch_size is not None else config.get("batch_size", 1)
    if not isinstance(batch_size, int) or batch_size < 1:
        parser.error("batch_size must be a positive integer")
    if args.output_folder:
        config.output_folder = args.output_folder
    prompts = read_prompts(args.prompts or config.data_path)
    if not torch.cuda.is_available():
        parser.error("Single-GPU inference requires CUDA")

    from torchvision.io import write_video
    from pipeline import CausalInferencePipeline_ForcingKV, CausalInferencePipeline_Self_Forcing
    from utils.inference_weights import load_inference_weights
    from utils.memory import DynamicSwapInstaller, get_cuda_free_memory_gb
    from utils.misc import set_seed
    from utils.wan_wrapper import WanTextEncoder, WanVAEWrapper

    if config.method == "forcingkv":
        pipeline_cls = CausalInferencePipeline_ForcingKV
    elif config.method in {"self_forcing", "causal_forcing", "longlive"}:
        pipeline_cls = CausalInferencePipeline_Self_Forcing
    else:
        parser.error(f"Unsupported batch inference method: {config.method}")

    device = torch.device("cuda")
    config.distributed = False
    set_seed(config.seed)
    low_memory = get_cuda_free_memory_gb(device) < 40
    model_dir = str(Path(config.model_name).resolve())
    config.model_kwargs.model_name = model_dir
    pipeline = pipeline_cls(config, device=device, text_encoder=WanTextEncoder(model_dir),
                            vae=WanVAEWrapper(model_dir))
    load_inference_weights(pipeline, config)
    pipeline.eval().to(dtype=torch.bfloat16)
    if low_memory:
        DynamicSwapInstaller.install_model(pipeline.text_encoder, device=device)
    pipeline.generator.to(device=device)
    pipeline.vae.to(device=device)
    generate(pipeline, config, prompts, batch_size, device, low_memory, write_video)


if __name__ == "__main__":
    main()

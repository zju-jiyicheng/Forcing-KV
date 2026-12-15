---
name: reproduce-forcing-kv
description: Reproduce Forcing-KV with Self Forcing on a CUDA GPU. Use for environment setup, online attention head classification, baseline and compressed inference, or VBench evaluation.
---

# Reproduce Forcing-KV

Run from the repository root in one Bash session. Default to a two-prompt Self Forcing smoke test. Run the full benchmark when requested. Reuse existing weights and environments where possible.

## 1. Environment

Use Linux with an NVIDIA GPU and a CUDA toolkit compatible with PyTorch and FlashAttention. For a fresh environment, run the following commands.

```bash
conda create -n forcingkv python=3.10 -y
conda activate forcingkv
python -m pip install torch torchvision torchaudio
python -m pip install -r requirements.txt
python -m pip install flash-attn --no-build-isolation
export CUDA_VISIBLE_DEVICES=0
python -c 'import torch, flash_attn, triton; from torchvision.io import write_video; print(torch.__version__, torch.cuda.get_device_name(0))'
hf download Wan-AI/Wan2.1-T2V-1.3B --local-dir pretrained/Wan2.1-T2V-1.3B
hf download gdhe17/Self-Forcing --local-dir pretrained/Self-Forcing
```

Use a torchvision release that provides `write_video`. Verify the actual checkpoint location and adjust `generator_ckpt` in both local YAML copies if necessary. The two inference entry points below read the Wan directory from `model_name`.

```bash
export ROOT="$PWD"
export RUN="$(mktemp -d "$ROOT/repro.XXXXXX")"
git rev-parse HEAD > "$RUN/revision.txt"
python -m pip freeze > "$RUN/packages.txt"
awk 'NF {print; if (++n == 2) exit}' prompts/example_prompts.txt > "$RUN/prompts.txt"
python - <<'PY'
import os
from pathlib import Path
from omegaconf import OmegaConf
root, run = Path(os.environ["ROOT"]), Path(os.environ["RUN"])
for name, src in [
    ("base", "configs/self-forcing/self_forcing_inference.yaml"),
    ("kv", "configs/forcing-kv/forcingkv_self_forcing_inference.yaml"),
]:
    cfg = OmegaConf.load(src)
    cfg.model_name = str(root / "pretrained/Wan2.1-T2V-1.3B")
    cfg.generator_ckpt = str(root / "pretrained/Self-Forcing/checkpoints/self_forcing_dmd.pt")
    cfg.output_folder = str(run / name)
    if name == "kv":
        cfg.forcingkv.use_offline_head = True
        cfg.forcingkv.offline_head_file = str(run / "heads.json")
    OmegaConf.save(cfg, run / f"{name}.yaml")
PY
```

## 2. Attention head classification

Use the baseline YAML. For task-specific calibration, replace the example TXT with one or more representative prompts, one per line. Keep benchmark evaluation prompts separate when measuring generalization.

```bash
bash inference_head_profile.sh --config_path "$RUN/base.yaml" \
  --prompts "$RUN/prompts.txt" --output-path "$RUN/heads.json"
```

The probe runs at `t=0` on the first chunk that fills the KV window. It averages per-head scores across prompts before applying the 0.8 threshold. Check that each of the 30 layers assigns heads 0–11 exactly once across `static_head` and `dynamic_head`. To reproduce the supplied allocation instead, skip profiling and set `forcingkv.offline_head_file` in `kv.yaml` to the absolute path of `configs_head/forcingkv_heads_selfforcing.json`. Record which allocation was used.

## 3. Inference

Run both methods with identical prompts, seed, resolution, frame count and batch size. Start with one prompt per batch on memory-constrained GPUs.

```bash
for method in base kv; do
  python inference_batch.py --config_path "$RUN/$method.yaml" \
    --prompts "$RUN/prompts.txt" --batch_size 2 || break
done
```

Check both output directories for one playable MP4 per non-empty prompt and sample. With the defaults, expect `000000-0.mp4` and `000001-0.mp4` in each. For speed comparisons, use the same GPU and warm-up policy. The pipeline logs diffusion FPS in `efficiency/fps.jsonl`. Measure total completed frames over elapsed wall time separately for end-to-end throughput.

## 4. Evaluation

For VBench, use [the benchmark workflow](evaluation/VBench/readme.md). Its sampler preserves the prompt-based filenames required by VBench. Keep the numbered smoke-test videos separate.

1. Install [VBench](https://github.com/Vchitect/VBench) and its dependencies in a separate `vbench` environment. Check that both `prompts/vbench/all_dimension*.txt` files are present and aligned.
2. Copy `configs/self-forcing/self_forcing_vbench.yaml` and `configs/forcing-kv/forcingkv_self_forcing_vbench.yaml` into the run directory. Set absolute model and checkpoint paths, distinct absolute output folders and the chosen head JSON for Forcing-KV. Preserve the benchmark prompt paths and sample count. The legacy `sample_vbench.py` also uses hard-coded defaults in `utils/wan_wrapper.py`. Replace the old `/ycji/code/Forcing-KV` prefix with the checkout path in a disposable copy if needed.
3. Prepare one local copy of `evaluation/VBench/vbench.sh` per method. Set the Conda initialization path, GPU, absolute sampler and VBench paths, `config_path`, `videos_path` matching the YAML output folder, and a unique nonempty `result_name`. Point the final scoring command at `$ROOT/evaluation/VBench/scripts/cal_final_score.py`.
4. Start each script from the repository root with the inference environment active using `bash -e "$RUN/vbench-base.sh"` and `bash -e "$RUN/vbench-kv.sh"`. Verify all 16 dimensions completed and inspect each `vbench/result.json` before comparing scores.

Report the run directory, GPU, revision, head config, batch size, video counts, measured timings and available scores. Identify skipped or failed steps explicitly. For other metrics, see [VBench-Long](evaluation/VBench/vbenchlong.sh), [Helios](evaluation/Helios/README.md) and [RAFT](evaluation/Raft/README.md).

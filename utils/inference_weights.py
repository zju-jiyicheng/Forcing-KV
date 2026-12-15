# Adopted from https://github.com/guandeh17/Self-Forcing
# SPDX-License-Identifier: Apache-2.0
import torch


def load_inference_weights(pipeline, config, local_rank=0):
    # Load generator checkpoint
    if config.generator_ckpt:
        checkpoint_path = str(config.generator_ckpt)
        if checkpoint_path.endswith(".safetensors"):
            from safetensors.torch import load_file as load_safetensors
            state_dict = load_safetensors(checkpoint_path, device="cpu")
        else:
            state_dict = torch.load(checkpoint_path, map_location="cpu")
        if "generator" in state_dict or "generator_ema" in state_dict:
            raw_gen_state_dict = state_dict["generator_ema" if config.use_ema else "generator"]
        elif "model" in state_dict:
            raw_gen_state_dict = state_dict["model"]
        else:
            raw_gen_state_dict = state_dict
        if config.use_ema:
            def _clean_key(name: str) -> str:
                """Remove FSDP / checkpoint wrapper prefixes from parameter names."""
                name = name.replace("_fsdp_wrapped_module.", "")
                return name

            cleaned_state_dict = { _clean_key(k): v for k, v in raw_gen_state_dict.items() }
            missing, unexpected = pipeline.generator.load_state_dict(cleaned_state_dict, strict=False)
            if local_rank == 0:
                if len(missing) > 0:
                    print(f"[Warning] {len(missing)} parameters are missing when loading checkpoint: {missing[:8]} ...")
                if len(unexpected) > 0:
                    print(f"[Warning] {len(unexpected)} unexpected parameters encountered when loading checkpoint: {unexpected[:8]} ...")
        else:
            pipeline.generator.load_state_dict(raw_gen_state_dict)

    # --------------------------- LoRA support (optional) ---------------------------
    if config.lora_ckpt:
        from utils.lora_utils import configure_lora_for_model
        import peft

        pipeline.is_lora_enabled = False
        if getattr(config, "adapter", None) and configure_lora_for_model is not None:
            if local_rank == 0:
                print(f"LoRA enabled with config: {config.adapter}")
                print("Applying LoRA to generator (inference)...")
            pipeline.generator.model = configure_lora_for_model(
                pipeline.generator.model,
                model_name="generator",
                lora_config=config.adapter,
                is_main_process=(local_rank == 0),
            )

            lora_ckpt_path = getattr(config, "lora_ckpt", None)
            if lora_ckpt_path:
                if local_rank == 0:
                    print(f"Loading LoRA checkpoint from {lora_ckpt_path}")
                lora_checkpoint = torch.load(lora_ckpt_path, map_location="cpu")
                if isinstance(lora_checkpoint, dict) and "generator_lora" in lora_checkpoint:
                    peft.set_peft_model_state_dict(pipeline.generator.model, lora_checkpoint["generator_lora"])  # type: ignore
                else:
                    peft.set_peft_model_state_dict(pipeline.generator.model, lora_checkpoint)  # type: ignore
                if local_rank == 0:
                    print("LoRA weights loaded for generator")
            else:
                if local_rank == 0:
                    print("No LoRA checkpoint specified; using base weights with LoRA adapters initialized")
            pipeline.generator.model = pipeline.generator.model.merge_and_unload()
            pipeline.is_lora_enabled = True

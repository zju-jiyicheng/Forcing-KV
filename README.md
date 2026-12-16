<div align="center">

<img src="assets/institutions.svg" width="468" alt="Zhejiang University · Video Rebirth · The Hong Kong University of Science and Technology · Beijing Jiaotong University">

<h1><img src="assets/forcing-kv-logo.png" width="44" height="44" align="absmiddle" alt="">&nbsp;Forcing-KV: Hybrid KV Cache Compression for Efficient Autoregressive Video Diffusion Models</h1>



<p>
<a href="https://zju-jiyicheng.github.io/"><strong>Yicheng Ji</strong></a><sup>1,2</sup>&emsp;
<strong>Zhizhou Zhong</strong><sup>2,3</sup>&emsp;
<strong>Jun Zhang</strong><sup>1</sup>&emsp;
<strong>Qin Yang</strong><sup>2</sup>&emsp;
<strong>Xitai Jin</strong><sup>2</sup><br>
<strong>Ying Qin</strong><sup>4</sup>&emsp;
<strong>Wenhan Luo</strong><sup>3</sup>&emsp;
<strong>Shuiyang Mao</strong><sup>2</sup>&emsp;
<strong>Wei Liu</strong><sup>2</sup>&emsp;
<strong>Huan Li</strong><sup>1</sup>
</p>

<p>
<sup>1</sup><strong>ZJU</strong>&emsp;
<sup>2</sup><strong>Video Rebirth</strong>&emsp;
<sup>3</sup><strong>HKUST</strong>&emsp;
<sup>4</sup><strong>BJTU</strong>
</p>


[![arXiv](https://img.shields.io/badge/arXiv-2605.09681-b31b1b.svg)](https://arxiv.org/abs/2605.09681)
[![Hugging Face](https://img.shields.io/badge/🤗-Paper%20In%20HF-yellow.svg)](https://huggingface.co/papers/2605.09681)
[![project](https://img.shields.io/badge/project-page-green)](https://zju-jiyicheng.github.io/Forcing-KV-Page/)
[![GitHub](https://img.shields.io/badge/GitHub-Forcing--KV-black?logo=github)](https://github.com/zju-jiyicheng/Forcing-KV)


</div>



## ✨ Highlights

1. **KV Compression Method**: [Forcing-KV](https://github.com/zju-jiyicheng/Forcing-KV) is a hybrid KV cache compression method for autoregressive video diffusion models that accelerates inference, reduces cache memory,  and even improves quality.
2. **Inference Toolkit**: This repository is an inference-side toolkit providing inference scripts for multiple models ([Self-Forcing](https://github.com/guandeh17/Self-Forcing), [LongLive](https://github.com/NVlabs/LongLive), [Causal Forcing](https://github.com/thu-ml/Causal-Forcing),[Krea-realtime-14B](https://github.com/krea-ai/realtime-video), [Raven](https://github.com/mvp-ai-lab/RAVEN), [Rolling-Forcing](https://github.com/TencentARC/RollingForcing)) and various acceleration techniques ([Forcing-KV](https://github.com/zju-jiyicheng/Forcing-KV), [Dummy Forcing](https://github.com/csguoh/DummyForcing), [TeaCache](https://github.com/ali-vilab/TeaCache), [FP8 Quantization](https://github.com/thu-ml/SageAttention)), facilitating research and comparative studies. Forcing-KV can also be seamlessly integrated into other codebases, including [Self Gradient Forcing](https://github.com/zhuang2002/Self_Gradient_Forcing) and [Causal-rCM](https://github.com/NVlabs/rcm).
3. **Easy Evaluation**:We also provide evaluation scripts for conveniently assessing [VBench](https://github.com/Vchitect/VBench), [VBench-Long](https://github.com/Vchitect/VBench/tree/master/vbench2_beta_long), [Helios-Bench](https://github.com/PKU-YuanGroup/Helios), and the [Chunk Discontinuity Metric](evaluation/Raft/README.md).




<div align="center">

<img src="assets/teaser.png" style="border-radius: 15px">

</div>


> Over 29 FPS with 30% cache memory reduction, up to 1.35× and 1.50× speedups on LongLive and Self Forcing at 480P resolution, and 2.82× at 1080P resolution.
<br>


## 💡 TL;DR

We find that local video continuity and long-range context utilization are distinct behaviors of attention heads in AR video generation models. A transition anchor frame in the KV cache is essential for smooth continuation, while dynamics and consistency are conveyed through region-wise inter-frame attention. Therefore, we can explore the heterogeneous redundancy of these heads and apply hybrid compression to them.

## 📣 Latest News!!

- **2026-12-15:** We now provide a [skill for automated reproduction](skill.md) covering environment setup, attention head classification, inference, and evaluation!
- **2026-12-15:** We now support [Batch Serving](#batch-serving) on a single GPU. Thanks to a reduced compute bottleneck, Forcing-KV delivers larger speedups as batch size increases, reaching **up to 1.84× on Self Forcing at batch size 8**!
- **2026-12-15:** Our [attention head classification script](#attention-head-classification) computes attention scores online for one or more prompts, averages them across prompts, and saves the head configuration as JSON.
- **2026-05-17:**  We evaluate [Causal Forcing](https://github.com/thu-ml/Causal-Forcing) and [Causal Forcing + Forcing-KV](https://arxiv.org/abs/2605.09681) on VBench metric (84.41 vs. 84.60) and efficiency metric (22.81 FPS vs. 27.75 FPS, ~60GB memory vs. ~30GB memory on NVIDIA H200 GPU). Our method demonstrates both improved efficiency and quality！
- **2026-05-16:**  We add our Forcing-KV on `two new base models!` (1) [Causal Forcing](https://github.com/thu-ml/Causal-Forcing) is a direct upgraded version of Self-Forcing. (2) [Raven](https://github.com/mvp-ai-lab/RAVEN) is a Self-Forcing style model trained with Consistency-model Group Relative Policy Optimization (GRPO). New [demos](assets/videos/causal_forcing_5s/) and [inference scripts](configs/causal-forcing/) are available.
- **2026-05-13:**  We provide the script of `drift` VBench metrics [here](evaluation/VBench/drift/).
- **2026-05-11:** ArXiv paper available [here](https://arxiv.org/abs/2605.09681)!
- **2026-05-10:** We open source the inference code. We support the `inference` of [Self-Forcing](https://github.com/guandeh17/Self-Forcing), [LongLive](https://github.com/NVlabs/LongLive), [Krea-realtime-14B](https://github.com/krea-ai/realtime-video) and [Rolling-Forcing](https://github.com/TencentARC/RollingForcing).
- **2026-05-10:** We support various `acceleration techniques` including [Forcing-KV](https://github.com/zju-jiyicheng/Forcing-KV), [Dummy Forcing](https://github.com/csguoh/DummyForcing), [TeaCache](https://github.com/ali-vilab/TeaCache), and [FP8 Quantization](https://github.com/thu-ml/SageAttention).
- **2026-05-10:** We provide easy `evaluation` sripts for conveniently assessing [VBench](https://github.com/Vchitect/VBench), [VBench-Long](https://github.com/Vchitect/VBench/tree/master/vbench2_beta_long), [Helios-Bench](https://github.com/PKU-YuanGroup/Helios), and the [Chunk Discontinuity Metric](evaluation/Raft/README.md) we purpose.



## 🎬 Video Demos

### Longlive

<details open>
<summary><b>Click to Open</b></summary>
<table>
<tr>
<td align="center" width="50%"><b>Longlive</b></td>
<td align="center" width="50%"><b>+Forcing-KV</b></td>
</tr>
<tr>
<td align="center" width="50%">
<a href="assets/videos/longlive_30s/case_02_baseline.mp4"><img src="assets/videos/longlive_30s/case_02_baseline.gif" width="391"></a>
</td>
<td align="center" width="50%">
<a href="assets/videos/longlive_30s/case_02_forcingkv.mp4"><img src="assets/videos/longlive_30s/case_02_forcingkv.gif" width="391"></a>
</td>
</tr>
<tr>
<td align="center" width="50%">
<a href="assets/videos/longlive_30s/case_11_baseline.mp4"><img src="assets/videos/longlive_30s/case_11_baseline.gif" width="391"></a>
</td>
<td align="center" width="50%">
<a href="assets/videos/longlive_30s/case_11_forcingkv.mp4"><img src="assets/videos/longlive_30s/case_11_forcingkv.gif" width="391"></a>
</td>
</tr>
<tr>
<td align="center" width="50%">
<a href="assets/videos/longlive_5s/case_03_baseline.mp4"><img src="assets/videos/longlive_5s/case_03_baseline.gif" width="391"></a>
</td>
<td align="center" width="50%">
<a href="assets/videos/longlive_5s/case_03_forcingkv.mp4"><img src="assets/videos/longlive_5s/case_03_forcingkv.gif" width="391"></a>
</td>
</tr>
</table>
</details>

### Causal Forcing

<details open>
<summary><b>Click to Open</b></summary>
<table>
<tr>
<td align="center" width="50%"><b>Causal Forcing</b></td>
<td align="center" width="50%"><b>+Forcing-KV</b></td>
</tr>
<tr>
<td align="center" width="50%">
<a href="assets/videos/causal_forcing_5s/baseline/a%20blue%20bird-0.mp4"><img src="assets/videos/causal_forcing_5s/baseline/a%20blue%20bird-0.gif" width="391"></a>
</td>
<td align="center" width="50%">
<a href="assets/videos/causal_forcing_5s/forcingkv/a%20blue%20bird-0.mp4"><img src="assets/videos/causal_forcing_5s/forcingkv/a%20blue%20bird-0.gif" width="391"></a>
</td>
</tr>
<tr>
<td align="center" width="50%">
<a href="assets/videos/causal_forcing_5s/baseline/a%20blue%20car-0.mp4"><img src="assets/videos/causal_forcing_5s/baseline/a%20blue%20car-0.gif" width="391"></a>
</td>
<td align="center" width="50%">
<a href="assets/videos/causal_forcing_5s/forcingkv/a%20blue%20car-0.mp4"><img src="assets/videos/causal_forcing_5s/forcingkv/a%20blue%20car-0.gif" width="391"></a>
</td>
</tr>
<tr>
<td align="center" width="50%">
<a href="assets/videos/causal_forcing_5s/baseline/a%20blue%20umbrella-0.mp4"><img src="assets/videos/causal_forcing_5s/baseline/a%20blue%20umbrella-0.gif" width="391"></a>
</td>
<td align="center" width="50%">
<a href="assets/videos/causal_forcing_5s/forcingkv/a%20blue%20umbrella-0.mp4"><img src="assets/videos/causal_forcing_5s/forcingkv/a%20blue%20umbrella-0.gif" width="391"></a>
</td>
</tr>
<tr>
<td align="center" width="50%">
<a href="assets/videos/causal_forcing_5s/baseline/a%20boat%20accelerating%20to%20gain%20speed-0.mp4"><img src="assets/videos/causal_forcing_5s/baseline/a%20boat%20accelerating%20to%20gain%20speed-0.gif" width="391"></a>
</td>
<td align="center" width="50%">
<a href="assets/videos/causal_forcing_5s/forcingkv/a%20boat%20accelerating%20to%20gain%20speed-0.mp4"><img src="assets/videos/causal_forcing_5s/forcingkv/a%20boat%20accelerating%20to%20gain%20speed-0.gif" width="391"></a>
</td>
</tr>
</table>
</details>

### Krea-realtime-14b

<details open>
<summary><b>Click to Open</b></summary>
<table>
<tr>
<td align="center" width="50%"><b>Krea-realtime-14b</b></td>
<td align="center" width="50%"><b>+Forcing-KV</b></td>
</tr>
<tr>
<td align="center" width="50%">
<a href="assets/videos/krea_5s/case_01_baseline.mp4"><img src="assets/videos/krea_5s/case_01_baseline.gif" width="391"></a>
</td>
<td align="center" width="50%">
<a href="assets/videos/krea_5s/case_01_forcingkv.mp4"><img src="assets/videos/krea_5s/case_01_forcingkv.gif" width="391"></a>
</td>
</tr>
<tr>
<td align="center" width="50%">
<a href="assets/videos/krea_5s/case_02_baseline.mp4"><img src="assets/videos/krea_5s/case_02_baseline.gif" width="391"></a>
</td>
<td align="center" width="50%">
<a href="assets/videos/krea_5s/case_02_forcingkv.mp4"><img src="assets/videos/krea_5s/case_02_forcingkv.gif" width="391"></a>
</td>
</tr>
<tr>
<td align="center" width="50%">
<a href="assets/videos/krea_5s/case_03_baseline.mp4"><img src="assets/videos/krea_5s/case_03_baseline.gif" width="391"></a>
</td>
<td align="center" width="50%">
<a href="assets/videos/krea_5s/case_03_forcingkv.mp4"><img src="assets/videos/krea_5s/case_03_forcingkv.gif" width="391"></a>
</td>
</tr>
</table>
</details>

### Raven

<details open>
<summary><b>Click to Open</b></summary>
<table>
<tr>
<td align="center" width="50%"><b>Raven</b></td>
<td align="center" width="50%"><b>+Forcing-KV</b></td>
</tr>
<tr>
<td align="center" width="50%">
<a href="assets/videos/raven/baseline/A%20beautiful%20coastal%20beach%20in%20spring,%20waves%20lapping%20on%20sand,%20featuring%20a%20steady%20and%20smooth%20perspective-0.mp4"><img src="assets/videos/raven/baseline/A%20beautiful%20coastal%20beach%20in%20spring,%20waves%20lapping%20on%20sand,%20featuring%20a%20steady%20and%20smooth%20perspective-0.gif" width="391"></a>
</td>
<td align="center" width="50%">
<a href="assets/videos/raven/forcingkv/A%20beautiful%20coastal%20beach%20in%20spring,%20waves%20lapping%20on%20sand,%20featuring%20a%20steady%20and%20smooth%20perspective-0.mp4"><img src="assets/videos/raven/forcingkv/A%20beautiful%20coastal%20beach%20in%20spring,%20waves%20lapping%20on%20sand,%20featuring%20a%20steady%20and%20smooth%20perspective-0.gif" width="391"></a>
</td>
</tr>
<tr>
<td align="center" width="50%">
<a href="assets/videos/raven/baseline/A%20beautiful%20coastal%20beach%20in%20spring,%20waves%20lapping%20on%20sand,%20in%20cyberpunk%20style-0.mp4"><img src="assets/videos/raven/baseline/A%20beautiful%20coastal%20beach%20in%20spring,%20waves%20lapping%20on%20sand,%20in%20cyberpunk%20style-0.gif" width="391"></a>
</td>
<td align="center" width="50%">
<a href="assets/videos/raven/forcingkv/A%20beautiful%20coastal%20beach%20in%20spring,%20waves%20lapping%20on%20sand,%20in%20cyberpunk%20style-0.mp4"><img src="assets/videos/raven/forcingkv/A%20beautiful%20coastal%20beach%20in%20spring,%20waves%20lapping%20on%20sand,%20in%20cyberpunk%20style-0.gif" width="391"></a>
</td>
</tr>
<tr>
<td align="center" width="50%">
<a href="assets/videos/raven/baseline/A%20cute%20happy%20Corgi%20playing%20in%20park,%20sunset,%20in%20super%20slow%20motion-0.mp4"><img src="assets/videos/raven/baseline/A%20cute%20happy%20Corgi%20playing%20in%20park,%20sunset,%20in%20super%20slow%20motion-0.gif" width="391"></a>
</td>
<td align="center" width="50%">
<a href="assets/videos/raven/forcingkv/A%20cute%20happy%20Corgi%20playing%20in%20park,%20sunset,%20in%20super%20slow%20motion-0.mp4"><img src="assets/videos/raven/forcingkv/A%20cute%20happy%20Corgi%20playing%20in%20park,%20sunset,%20in%20super%20slow%20motion-0.gif" width="391"></a>
</td>
</tr>
</table>
</details>

### Self Forcing

<details open>
<summary><b>Click to Open</b></summary>
<table>
<tr>
<td align="center" width="50%"><b>Self Forcing</b></td>
<td align="center" width="50%"><b>+Forcing-KV</b></td>
</tr>
<tr>
<td align="center" width="50%">
<a href="assets/videos/self_forcing_5s/case_01_baseline.mp4"><img src="assets/videos/self_forcing_5s/case_01_baseline.gif" width="391"></a>
</td>
<td align="center" width="50%">
<a href="assets/videos/self_forcing_5s/case_01_forcingkv.mp4"><img src="assets/videos/self_forcing_5s/case_01_forcingkv.gif" width="391"></a>
</td>
</tr>
<tr>
<td align="center" width="50%">
<a href="assets/videos/self_forcing_5s/case_02_baseline.mp4"><img src="assets/videos/self_forcing_5s/case_02_baseline.gif" width="391"></a>
</td>
<td align="center" width="50%">
<a href="assets/videos/self_forcing_5s/case_02_forcingkv.mp4"><img src="assets/videos/self_forcing_5s/case_02_forcingkv.gif" width="391"></a>
</td>
</tr>
<tr>
<td align="center" width="50%">
<a href="assets/videos/self_forcing_5s/case_03_baseline.mp4"><img src="assets/videos/self_forcing_5s/case_03_baseline.gif" width="391"></a>
</td>
<td align="center" width="50%">
<a href="assets/videos/self_forcing_5s/case_03_forcingkv.mp4"><img src="assets/videos/self_forcing_5s/case_03_forcingkv.gif" width="391"></a>
</td>
</tr>
</table>
</details>

> Click any preview to view the full MP4. All demo files are available under [here](assets/videos). More at our [demo page](https://zju-jiyicheng.github.io/Forcing-KV-Page).



## Method
<p align="center">
    <img src="assets/method.png" width="900" style="border-radius: 15px">
</p>

> We apply static structural pruning and dynamic similarity pruning to different heads, accelerating inference, reducing cache memory while improving quality.




## ⚙️ Requirements and Installation

### Installation

```
# Create Environment
git clone https://github.com/zju-jiyicheng/Forcing-KV
cd Forcing-KV
conda create -n forcingkv python=3.10 -y
conda activate forcingkv

# Install Dependencies
pip install torch torchvision torchaudio
pip install -r requirements.txt
pip install flash-attn --no-build-isolation

# Optional: FP8 quantization
git clone https://github.com/thu-ml/SageAttention.git
cd SageAttention 
python setup.py install
```

### Downloading Base Models
Downloading the base models ckpt to `pretrained`:
```
# Wan
hf download Wan-AI/Wan2.1-T2V-1.3B --local-dir pretrained/Wan2.1-T2V-1.3B

# Longlive 
hf download Efficient-Large-Model/LongLive-1.3B --local-dir pretrained/Longlive-1.3B 

# Self Forcing
hf download gdhe17/Self-Forcing --local-dir pretrained/Self-Forcing

# Causal Forcing
hf download zhuhz22/Causal-Forcing chunkwise/causal_forcing.pt --local-dir pretrained/Causal-Forcing

# Raven
hf download mvp-lab/RAVEN --local-dir pretrained/Raven # need to adapt

# Krea-realtime-14b
hf download krea/krea-realtime-video krea-realtime-video-14b.safetensors --local-dir pretrained/realtime   

# Rolling Forcing
hf download TencentARC/RollingForcing --local-dir pretrained/Rolling-Forcing
```
Also modify the absolute path in `utils/wan_wrapper.py` and the .yaml files under `configs/`.



## Attention Head Classification

Run [`inference_head_profile.sh`](inference_head_profile.sh) with a text file containing one or more prompts, one per line. The script computes attention scores online, averages them across prompts, and saves the static and dynamic head assignments as a JSON config.

## 🚀 Quick Inference

### Inference Scripts
```
# Forcing-KV
python inference.py --config_path configs/forcing-kv/forcingkv_longlive_inference.yaml
python inference.py --config_path configs/forcing-kv/forcingkv_causal_forcing_inference.yaml
python inference.py --config_path configs/forcing-kv/forcingkv_realtime_inference.yaml
python inference.py --config_path configs/forcing-kv/forcingkv_self_forcing_inference.yaml
python inference.py --config_path configs/forcing-kv/forcingkv_raven_inference.yaml
python inference.py --config_path configs/forcing-kv/forcingkv_longlive_interactive_inference.yaml ## Interacrive prompts

# Base model
python inference.py --config_path configs/longlive/longlive_inference.yaml
python inference.py --config_path configs/causal-forcing/causal_forcing_inference.yaml
python inference.py --config_path configs/self-forcing/self_forcing_inference.yaml
python inference.py --config_path configs/krea-14b/realtime_inference.yaml
python inference.py --config_path configs/raven/raven_inference.yaml
python inference.py --config_path configs/longlive/longlive_interactive_inference.yaml ## Interacrive prompts

# Dummy Forcing
python inference.py --config_path configs/dummy-forcing/dummy_longlive_inference.yaml
python inference.py --config_path configs/dummy-forcing/dummy_self_forcing_inference.yaml

```

### Batch Serving

As the compute bottleneck eases at higher concurrency, Forcing-KV achieves progressively larger speedups over baseline Self Forcing, reaching **up to 1.84× at `bs=8`**.

```bash
CUDA_VISIBLE_DEVICES=0 python inference_batch.py \
  --config_path configs/self-forcing/self_forcing_inference.yaml \
  --prompts prompts/example_prompts.txt \
  --batch_size 2
```

### Args
- **Generation Length**: Set the `num_output_frames` parameter in the config file to control generated length.
- **Resolution**: Set the `resolution` parameter to generate videos at the target resolution (480P, 720P, 1080P).
- **Custom Prompts**: Set the `data_path` parameter to the prompt file you want to use.
- **Quantization**: Set the `quantization_enabled` parameter to enable or disable quantization.


## 🚀 Evaluation
- **VBench / VBench-Long**: see the documents [here](evaluation/VBench/readme.md).
- **Helios Bench**: see the documents [here](evaluation/Helios/README.md).
- **Chunk Discontinuity Metirc**: see the documents [here](evaluation/Raft/README.md).

## 🔭 Limitations and Future Work

- **More powerful video foundation models (e.g., MiniMax H3) and streaming renderers.** We have observed similar attention patterns in the KV cache of [SolarRenderer](https://github.com/Enderfga/SolarRenderer).
- **Compact KV cache design during training.**

## <a name="cite"></a> Citation

If you find our work useful in your research, please consider to cite our paper and this framework📝:

```
@misc{ji2026forcingkvhybridkvcache,
      title={{Forcing-KV: Hybrid KV Cache Compression for Efficient Autoregressive Video Diffusion Models}}, 
      author={Yicheng Ji and Zhizhou Zhong and Jun Zhang and Qin Yang and XiTai Jin and Ying Qin and Wenhan Luo and Shuiyang Mao and Wei Liu and Huan Li},
      year={2026},
      eprint={2605.09681},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2605.09681}, 
}

```

## Acknowledgement

Our repository is built on [Self-Forcing](https://github.com/guandeh17/Self-Forcing), [LongLive](https://github.com/NVlabs/LongLive), [Dummy Forcing](https://github.com/csguoh/DummyForcing), and [Helios](https://github.com/PKU-YuanGroup/Helios). Thanks for their wonderful work.

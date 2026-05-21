<div align="center">

# CoRDS

### Coreset-based Representative and Diverse Selection for Streaming Video Understanding

<p>
  <a href="#"><img alt="Status" src="https://img.shields.io/badge/status-under%20review-orange"></a>
  <a href="#"><img alt="Models" src="https://img.shields.io/badge/models-Qwen2--VL%20%7C%20Qwen2.5--VL-blue"></a>
  <a href="#"><img alt="Benchmarks" src="https://img.shields.io/badge/benchmarks-MLVU%20%7C%20Video--MME%20%7C%20EgoSchema%20%7C%20LongVideoBench-green"></a>
  <a href="#"><img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-lightgrey"></a>
</p>

<p align="center">
  <img src="./images/teaser.png" width="820" alt="CoRDS teaser (placeholder — drop the paper figure at images/teaser.png)">
</p>

</div>

---

## Overview

**CoRDS** is a training-free KV-cache compression method for streaming video understanding with vision&ndash;language models. It selects a compact coreset of visual tokens that is simultaneously **representative** (covers the value-norm-weighted importance landscape) and **diverse** (orthogonal-bonus D&sup2; seeding spreads anchors across the residual subspace), enabling long-video inference under a tight memory budget while preserving downstream accuracy.

**Highlights**

- **Single, principled selector.** One coreset objective with an orthogonal-bonus term; no per-benchmark tuning.
- **Block-wise streaming.** Encoder and LLM are interleaved; KV is compressed between blocks, never materialising the full video cache.
- **Partial-layer compression.** Apply compression only to the bottom 25% of transformer layers (`--compression_layer_mode bottom25`), where redundancy is highest.
- **Plug-in to existing VLMs.** Works on Qwen2-VL / Qwen2.5-VL out of the box.

> ### Code release status
> This snapshot contains the inference path and the canonical CoRDS configuration used to produce the headline numbers.
> Pre-dumped pixel values, processed evaluation manifests, and full data-preparation scripts will be released **upon acceptance**.

---

## Supported models in this release

| Backbone family | Tested checkpoints |
|---|---|
| Qwen2-VL    | `Qwen/Qwen2-VL-7B-Instruct` |
| Qwen2.5-VL  | `Qwen/Qwen2.5-VL-7B-Instruct` |

> Other backbones (LLaVA-NeXT-Video, LLaVA-Video-Qwen2, &hellip;) are **not** included in this release. Extending CoRDS to those backbones is straightforward &mdash; the selector is model-agnostic &mdash; but the wiring is held back for the full release.

---

## Installation

```bash
pip install -r requirements.txt
```

Tested with `transformers==4.57.3`, `torch==2.6`, CUDA 12.4, `flash-attn==2.7.4`.

---

## Quick start &mdash; sample video

```bash
bash scripts/run_sample.sh 0   # GPU id
```

Runs Qwen2.5-VL-7B with CoRDS on the bundled sample video (`sample/video/`) and writes the result under `results/sample/`.

### Example output

**Setup.** ~220 s surveillance clip (~32K vision tokens) compressed to a ~4K budget with CoRDS.

**Question.** *Is there any abnormality in this surveillance video? If so, what type of abnormality is it?*

**Reference answer.** Robbery.

**CoRDS-4K (Qwen2.5-VL-7B).** The video shows two individuals entering a room and engaging in what appears to be a **robbery**; objects are taken and the scene is disturbed in a manner inconsistent with normal occupancy.

---

## Evaluation

```bash
# bash scripts/run_ovu.sh [GPU_ID] [MODEL_SIZE] [BLOCK_SIZE] [COMPRESS_FRAMES] [METHOD] [DATASET] [MAX_FRAMES] [DATA_PATH?]
bash scripts/run_ovu.sh 0 7 32 24 cords mlvu 768
```

### Supported benchmarks

| Benchmark   | Description |
|-------------|-------------|
| `mlvu`      | [MLVU](https://github.com/JUNJIE99/MLVU) &mdash; Multi-task Long Video Understanding |
| `videomme`  | [Video-MME](https://video-mme.github.io/) &mdash; Video Multi-Modal Evaluation |
| `lvb`       | [LongVideoBench](https://longvideobench.github.io/) &mdash; long-context interleaved video&ndash;language QA |
| `egoschema` | [EgoSchema](https://egoschema.github.io/) &mdash; egocentric video QA |

Download videos from each benchmark's official source. The pre-dumped pixel-value caches we use for faster evaluation (`--load_dumped`) and the corresponding manifest files **will be released upon acceptance**.

### Slurm (optional)

```bash
OVU_DATASET=mlvu sbatch scripts/sbatch_ovu_mlvu.sh
OVU_DATASET=videomme sbatch scripts/sbatch_ovu_eval.sh
OVU_DATASET=egoschema sbatch scripts/sbatch_ovu_eval.sh
```

---

## Configuration

| Argument                    | Description |
|-----------------------------|-------------|
| `--compression_method`      | `cords` (this work), `uniform`, `swa`. |
| `--compression_layer_mode`  | Which transformer layers apply compression. Default for the headline config: `bottom25`. |
| `--block_size`              | Number of frames processed per streaming block. Larger blocks &rarr; more parallelism, more peak memory. |
| `--compress_frame_num`      | Effective per-block frame budget after compression. With ~140 tokens/frame, `block_size=32`, `compress_frame_num=24` gives roughly a 4K-token KV budget. |
| `--max_frames_num`          | Maximum frames sampled from the input video. |
| `--load_dumped`             | Load pre-dumped pre-processed pixel values (released upon acceptance). |

### Headline configuration (CoRDS @ ~4K KV budget, Qwen2.5-VL-7B)

```bash
--compression_method cords \
--compression_layer_mode bottom25 \
--block_size 32 \
--compress_frame_num 24 \
--max_frames_num 768
```

---

## Method (very brief)

CoRDS keeps a small set of vision-token KV pairs per streaming block by jointly optimising:

1. **Representativeness** &mdash; pooled value-norm importance, weighting tokens by their contribution to attention output.
2. **Diversity** &mdash; D&sup2; seeding in the joint (K,V) feature space, with an orthogonal-bonus term that penalises candidates whose residual is already covered by previously chosen anchors.
3. **Recency protection** &mdash; the last fraction of each block is force-included (`tar_ratio`), so the most recent context is never evicted.

Compression is applied only to the bottom 25% of language-model layers, where token-level redundancy is empirically highest; the remaining layers run at full KV length.

> Method details, ablations, and theoretical analysis are in the paper. **Full reference implementation, hyperparameter sweeps, and pre-dumped evaluation artifacts will be released upon acceptance.**

---

## Repository layout

```
.
├── inference.py        # Entry point: block-wise prefill + KV compression + generate
├── kvcache_utils.py    # CoRDS selector, baselines (uniform, swa), dispatch
├── dataset_utils.py    # Benchmark loaders, answer extraction
├── scripts/
│   ├── run_sample.sh       # Single-video demo
│   ├── run_ovu.sh          # Benchmark eval driver
│   ├── sbatch_ovu_mlvu.sh  # Slurm wrapper for MLVU
│   └── sbatch_ovu_eval.sh  # Slurm wrapper for VideoMME / EgoSchema
├── sample/             # Sample video + question JSON
└── images/             # Figures for this README
```

---

## Citation

```bibtex
@misc{mahdizadeh2026cordscoresetbasedrepresentativediverse,
      title={CoRDS: Coreset-based Representative and Diverse Selection for Streaming Video Understanding}, 
      author={Ailar Mahdizadeh and Puria Azadi and Muchen Li and Xiangteng He and Leonid Sigal},
      year={2026},
      eprint={2605.14310},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2605.14310}, 
}
```

Final BibTeX and authorship will appear upon acceptance.

---

## License

Apache License 2.0 &mdash; see [LICENSE](./LICENSE).

---

## TODO &mdash; planned for the post-acceptance release

- [ ] Pre-dumped pixel-value caches and manifest files for MLVU / Video-MME / EgoSchema / LongVideoBench.
- [ ] Full ablation sweep scripts (block-size, layer-mode, &alpha;/&eta;/&lambda;).
- [ ] Reference results JSON for direct numeric comparison.
- [ ] Extension to additional video VLM backbones.

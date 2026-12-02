<div align="center">

# CoRDS

### Coreset-based Representative and Diverse Selection for Streaming Video Understanding

<p>
  <a href="#"><img alt="Venue" src="https://img.shields.io/badge/NeurIPS-2026-blue"></a>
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
> This release contains the inference path, the CoRDS selector, and the cross-layer cascade (anchor/follower) used in Table 15.
> Pre-dumped pixel values, processed evaluation manifests, and full data-preparation scripts will be released.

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

Download videos from each benchmark's official source. The pre-dumped pixel-value caches we use for faster evaluation (`--load_dumped`) and the corresponding manifest files will be released.

### Slurm (optional)

```bash
OVU_DATASET=mlvu sbatch scripts/sbatch_ovu_mlvu.sh
OVU_DATASET=videomme sbatch scripts/sbatch_ovu_eval.sh
OVU_DATASET=egoschema sbatch scripts/sbatch_ovu_eval.sh
```

### Cross-layer cascade

Anchor layers run the full CoRDS selector; follower layers reuse the anchor's selected token indices on their own K/V. A policy is a JSON file:

```json
{
  "anchor_layers": [0, 2, 4],
  "follower_map": {"1": 0, "3": 2, "5": 4, "6": 4},
  "follower_mode": "hard_reuse",
  "active_layers": [0, 1, 2, 3, 4, 5, 6]
}
```

`follower_mode` is one of `hard_reuse`, `bicriteria_only`, `cheap_rerank`, `heuristic`, `full_cache`. Layers outside `active_layers` are not compressed. `configs/cascade/` holds the policies of Table 15 (Qwen2-VL-7B, MLVU dev n=200 and Video-MME n=500; the fixed subsets are in `configs/subsets/`):

```bash
# bash scripts/run_cascade.sh [GPU_ID] [CASCADE_CONFIG] [DATASET] [DATA_PATH?]
bash scripts/run_cascade.sh 0 configs/cascade/abl3_3anchor.json mlvu
bash scripts/run_cascade.sh 0 configs/cascade/abl3_3anchor.json videomme
```

| Config | Table 15 row |
|---|---|
| `ref_orth_alllayer`, `ref_orth_bottom25`, `ref_orth_lastlayer` | Reference (no cascade) |
| `abl1_noanchor`, `abl1_anchor{0,1,3,6}` | Ablation 1a: anchor placement |
| `abl1_lastlayer_anchor{13,26,27}` | Ablation 1b: late-layer cascade |
| `abl2_followers{0..6}` | Ablation 2: cascade depth |
| `abl3_{1,2,3,4,7}anchor*` | Ablation 3: number of anchors |
| `abl4_{full_cache,bicriteria_only,heuristic,cheap_rerank,hard_reuse}` | Ablation 4: follower strategy |

---

## Configuration

| Argument                    | Description |
|-----------------------------|-------------|
| `--compression_method`      | `cords` (this work), `uniform`, `swa`. |
| `--compression_layer_mode`  | Which transformer layers apply compression. Default for the headline config: `bottom25`. |
| `--cascade_policy_json`     | Cross-layer cascade policy (`configs/cascade/`). Overrides `--compression_layer_mode`. |
| `--eval_indices_path`       | Fixed evaluation subset (`configs/subsets/`). |
| `--block_size`              | Number of frames processed per streaming block. Larger blocks &rarr; more parallelism, more peak memory. |
| `--compress_frame_num`      | Effective per-block frame budget after compression. With ~140 tokens/frame, `block_size=32`, `compress_frame_num=24` gives roughly a 4K-token KV budget. |
| `--max_frames_num`          | Maximum frames sampled from the input video. |
| `--load_dumped`             | Load pre-dumped pre-processed pixel values (to be released). |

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

> Method details, ablations, and theoretical analysis are in the paper.

---

## Repository layout

```
.
├── inference.py        # Entry point: block-wise prefill + KV compression + generate
├── kvcache_utils.py    # CoRDS selector, baselines (uniform, swa), dispatch
├── cascade.py          # Anchor/follower cascade policy
├── dataset_utils.py    # Benchmark loaders, answer extraction
├── configs/
│   ├── cascade/            # Cascade policies (Table 15)
│   └── subsets/            # Fixed evaluation subsets
├── scripts/
│   ├── run_sample.sh       # Single-video demo
│   ├── run_ovu.sh          # Benchmark eval driver
│   ├── run_cascade.sh      # Cascade eval driver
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

---

## License

Apache License 2.0 &mdash; see [LICENSE](./LICENSE).

---

## TODO

- [ ] Pre-dumped pixel-value caches and manifest files for MLVU / Video-MME / EgoSchema / LongVideoBench.
- [ ] Full ablation sweep scripts (block-size, layer-mode, &alpha;/&eta;/&lambda;).
- [ ] Reference results JSON for direct numeric comparison.
- [ ] Extension to additional video VLM backbones.

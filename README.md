<div align="center">

# IAAN: Identifying and Amplifying Acoustic Neurons

**Enhancing How Large Audio-Language Models Hear: Identifying and Amplifying Acoustic Neurons in the Audio Encoder**

**IEEE Spoken Language Technology Workshop (SLT), 2026**

Yu-Han Huang, Chih-Kai Yang, Ke-Han Lu, An-Yu Cheng, Hung-yi Lee

[![arXiv](https://img.shields.io/badge/arXiv-2607.11801-b31b1b.svg?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2607.11801)
[![Project Page](https://img.shields.io/badge/Project-Page-db2777.svg?logo=googlechrome&logoColor=white)](https://estherhan1.github.io/IAAN/)
[![Poster](https://img.shields.io/badge/Poster-PDF-2ea44f.svg?logo=adobeacrobatreader&logoColor=white)](docs/static/pdfs/IAAN_SLT2026_poster.pdf)

<img src="docs/static/images/fig1_overview.png" alt="Overview of IAAN" width="85%">

</div>

**TL;DR** IAAN scores each feed-forward neuron in the audio encoder by how much more it fires on real audio than on a noise reference, then amplifies the top-K at inference. It is training-free and label-free, and raises average accuracy on VoxParadox by 25.7 points on Audio-Flamingo-3, 21.4 on Qwen2.5-Omni, and 9.7 on Kimi-Audio.

## Environment setup

Python 3.10 or newer and a CUDA-enabled GPU with sufficient VRAM for the chosen model. Install PyTorch for your CUDA version, then the dependencies for each model. If package versions conflict, create **separate environments** and point the launcher to each Python interpreter.

```bash
# Basic CLI / evaluation dependencies
python -m pip install huggingface_hub numpy tqdm

# Qwen2.5-Omni environment
python -m pip install torch transformers accelerate qwen-omni-utils librosa soundfile numpy tqdm

# Audio-Flamingo-3 environment (separate env recommended)
python -m pip install torch transformers accelerate librosa soundfile numpy tqdm

# Kimi-Audio environment (separate env recommended)
python -m pip install torch numpy librosa soundfile tqdm
python -m pip install git+https://github.com/MoonshotAI/Kimi-Audio.git
```

If you use separate environments, set their Python executables once:

```bash
export IAAN_AF3_PYTHON=/path/to/af3-env/bin/python
export IAAN_QWEN_PYTHON=/path/to/qwen-env/bin/python
export IAAN_KIMI_PYTHON=/path/to/kimi-env/bin/python
```

The launcher itself can run from any Python with `huggingface_hub` installed. Each inference subprocess uses its model-specific interpreter.

## Dataset

By default, the first run downloads the **VoxParadox** dataset from the [IHP-Lab Hugging Face repository](https://huggingface.co/datasets/IHP-Lab/VoxParadox), including `voxparadox.json`, the `audio/` files, and the official `eval.py`.

If the dataset is already available locally, avoid downloading it again:

```bash
bash reproduce_main_table.sh --data /path/to/voxparadox.json --audio-base /path/to/dataset-root
```

`--audio-base` is the root against which each item's `audio_path` is resolved. The official scorer is downloaded separately if `eval.py` is not present beside the dataset; alternatively supply `--eval-script /path/to/eval.py`.

## Usage

```bash
# Paper defaults: all 3 models, all 10 tasks
bash reproduce_main_table.sh

# Select model / tasks
bash reproduce_main_table.sh --model qwen --tasks gender,emotion
bash reproduce_main_table.sh --model af3,kimi --tasks pitch,speed,volume

# Override K / gain for the chosen models
bash reproduce_main_table.sh --model kimi --tasks all --k 100 --gain 8

# Review CLI selection without downloading the dataset or loading a model
bash reproduce_main_table.sh --model qwen --tasks emotion --dry-run

# Optional checkpoint override (one model at a time)
bash reproduce_main_table.sh --model qwen --checkpoint Qwen/Qwen2.5-Omni-7B

# Show all flags
bash reproduce_main_table.sh --help
```

Model aliases are `af3`, `qwen`, `kimi`; task aliases are
`age`, `gender`, `emotion`, `pitch`, `volume`, `speed`, `range`,
`intonation`, `speaker_id`, `speaker_count`. `all` is the default.

Paper-selected defaults (Table II), overridable with `--k` and `--gain`:

| Model | K | Gain |
|---|---:|---:|
| Audio-Flamingo-3 | 50 | 16 |
| Qwen2.5-Omni | 50 | 12 |
| Kimi-Audio | 200 | 12 |

## Output

```text
outputs/main_table/
  selected_dataset.json
  af3/
    baseline_predictions.jsonl
    iaan_predictions.jsonl
    baseline_report.json
    iaan_report.json
  qwen/
    ... (same structure)
  kimi/
    ... (same structure)
  Main_Table.md
```

Each `predictions.jsonl` row has the original VoxParadox `id` and a raw model `response` string. The official `eval.py` computes accuracy and adversarial-label agreement (ALA), per task and overall.

## Tests

```bash
cd paper_reproduction
python -m unittest discover -s tests -v
```

## Citation

```bibtex
@inproceedings{huang2026iaan,
  title={Enhancing How Large Audio-Language Models Hear: Identifying and Amplifying Acoustic Neurons in the Audio Encoder},
  author={Huang, Yu-Han and Yang, Chih-Kai and Lu, Ke-Han and Cheng, An-Yu and Lee, Hung-yi},
  booktitle={Proceedings of the IEEE Spoken Language Technology Workshop (SLT)},
  year={2026}
}
```

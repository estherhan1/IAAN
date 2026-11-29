<div align="center">

# IAAN: Identifying and Amplifying Acoustic Neurons

**Enhancing How Large Audio-Language Models Hear: Identifying and Amplifying Acoustic Neurons in the Audio Encoder**

**IEEE Spoken Language Technology Workshop (SLT), 2026**

Yu-Han Huang · Chih-Kai Yang · Ke-Han Lu · An-Yu Cheng · Hung-yi Lee

[**Paper**](https://arxiv.org/abs/2607.11801) · [**Project Page**](https://estherhan1.github.io/IAAN/) · [**Page Source**](docs/index.html) · [**VoxParadox**](https://huggingface.co/datasets/IHP-Lab/VoxParadox)

</div>

## Quick start

Install the model-specific dependencies described in [Reproduction setup](paper_reproduction/README.md) and use a CUDA GPU. The launcher can fetch the VoxParadox dataset and its official evaluator from Hugging Face.

```bash
# All three models, all 10 tasks; paper-selected parameters
bash reproduce_main_table.sh

# One model, two tasks
bash reproduce_main_table.sh --model qwen --tasks emotion,gender

# Custom parameter sweep point
bash reproduce_main_table.sh --model af3,kimi --tasks pitch,speed --k 100 --gain 8
```

Paper-selected defaults (Table II):

| Model | K | Gain |
|---|---:|---:|
| Audio-Flamingo-3 | 50 | 16 |
| Qwen2.5-Omni | 50 | 12 |
| Kimi-Audio | 200 | 12 |

## Installation, data and outputs

Full instructions and model-specific setup: **[paper_reproduction/README.md](paper_reproduction/README.md)**.

The runner writes `outputs/main_table/<model>/baseline_predictions.jsonl`,
`iaan_predictions.jsonl`, and corresponding official `*_report.json` files,
then aggregates selected tasks into `outputs/main_table/Main_Table.md`.

## Citation

```bibtex
@inproceedings{huang2026iaan,
  title={Enhancing How Large Audio-Language Models Hear: Identifying and Amplifying Acoustic Neurons in the Audio Encoder},
  author={Huang, Yu-Han and Yang, Chih-Kai and Lu, Ke-Han and Cheng, An-Yu and Lee, Hung-yi},
  booktitle={Proceedings of the IEEE Spoken Language Technology Workshop (SLT)},
  year={2026}
}
```

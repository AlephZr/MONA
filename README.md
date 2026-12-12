# MONA

**Model-Oriented iNstruction Data Curation via Latent Capability Analysis** · AAAI 2027

[**Paper (arXiv)**](https://arxiv.org/abs/2510.00040) · [**Model weights**](https://huggingface.co/DF1024/mona-smolvlm-256m-mix665k-5pct) · [**Training data**](https://huggingface.co/datasets/DF1024/mona-mix665k-5pct) · [**Reproduction guide**](PIPELINE.md)

MONA discovers capabilities from how a vision-language model learns target tasks.
It uses those capabilities to select visual instructions and organize them into a curriculum.

![MONA pipeline: capability discovery, sample selection, and curriculum scheduling](assets/pipeline.png)

| Stage | What it does |
| --- | --- |
| Discover | Group target subtasks with similar optimizer update trajectories. |
| Select | Attribute candidate examples to capability pools and allocate the selection budget. |
| Schedule | Order the selected pools into a curriculum with replay. |

## Quick start

Install the SmolVLM dependencies in a Python 3.11 environment:

```bash
pip install -r environment/requirements-smolvlm.txt
bash commands/run_mona.sh show-config
```

To use the published selection, download the JSONL from Hugging Face and
prepare the referenced images under a local image root:

```bash
export FINAL_TRAIN_JSONL=/path/to/mona_mix665k_5pct.jsonl
export IMAGE_ROOT=/path/to/images
export PREPARED_TRAIN_FILE=/path/to/prepared.jsonl
bash commands/run_mona.sh prepare
```

The [pipeline guide](PIPELINE.md) covers reference training, feature extraction,
capability discovery, scoring, selection, and final training.

## License

MONA source code is released under the [MIT License](LICENSE).
See [third-party notices](THIRD_PARTY_NOTICES.md) for upstream components.

# MONA

Implementation of **MONA: Model-Oriented iNstruction Data Curation via Latent
Capability Analysis** (AAAI 2027). MONA uses optimizer-space trajectories to
discover capability groups, select training examples, and organize a curriculum.

- [Model adapter](https://huggingface.co/DF1024/mona-smolvlm-256m-mix665k-5pct)
- [Training data](https://huggingface.co/datasets/DF1024/mona-mix665k-5pct)
- [Pipeline and reproduction commands](PIPELINE.md)
- [Reported SmolVLM-256M configuration](FINAL_RUN.md)
- [Paper-to-code map](PAPER_CODE_MAP.md)
- [Aggregate evaluation results](results/aggregate/)

## Installation

The main SmolVLM setup uses Python 3.11.11. Install the recorded dependencies
in a separate environment.

```bash
pip install -r environment/requirements-smolvlm.txt
```

See `environment/` for the evaluation and LLaVA dependencies.

## Data preparation

Download the ordered training stream from Hugging Face. Obtain the referenced
images from their source datasets and set `IMAGE_ROOT` to the directory
containing the `coco`, `gqa`, `ocr_vqa`, and `vg` image subdirectories.

```bash
mkdir -p ../mona-data
curl -fL 'https://huggingface.co/datasets/DF1024/mona-mix665k-5pct/resolve/9153f6ade90b31f62aabc76239666aba9aafe7ae/final_mona_train.jsonl' -o ../mona-data/final_mona_train.jsonl
export FINAL_TRAIN_JSONL=../mona-data/final_mona_train.jsonl
export IMAGE_ROOT=/path/to/images
export PREPARED_TRAIN_FILE=../mona-data/final_mona_train_local.jsonl
export REQUIRE_IMAGES=1
bash reproduce.sh data-check "$FINAL_TRAIN_JSONL"
bash commands/final_mona_smolvlm.sh prepare
```

The JSONL contains 42,643 ordered records covering 33,266 selected examples.
See [DATA.md](DATA.md) for source versions and selection metadata.

## Run the pipeline

```bash
bash commands/final_mona_smolvlm.sh show-config
bash reproduce.sh smoke
bash reproduce.sh evidence-check
bash reproduce.sh config-check
bash reproduce.sh flow-check
```

[PIPELINE.md](PIPELINE.md) documents reference training, trajectory extraction,
capability discovery, scoring, selection, final training, and evaluation.

## License and citation

The MONA source code and derived selection metadata use the [MIT license](LICENSE).
See [third-party notices](THIRD_PARTY_NOTICES.md) for upstream components.

When citing this work, use *MONA: Model-Oriented iNstruction Data Curation via
Latent Capability Analysis*, AAAI 2027.

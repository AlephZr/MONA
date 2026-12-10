# Third-Party Notices

## LLaVA v1.5 Mix665K annotations

The ordered training JSONL is derived from the LLaVA team's
[Mix665K annotations](https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K/blob/011f884/llava_v1_5_mix665k.json),
distributed in `liuhaotian/LLaVA-Instruct-150K` under the upstream
[CC BY 4.0 declaration](https://creativecommons.org/licenses/by/4.0/).
See the [LLaVA dataset card](https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K)
and [training data documentation](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/docs/Finetune_Custom_Data.md).

MONA selected a subset of the processed candidate pool, formatted the
annotations as ordered user and assistant messages, organized the stream by
capability, retained repeated entries and replay, and converted image paths
to paths relative to an image root. The [training JSONL on Hugging Face](https://huggingface.co/datasets/DF1024/mona-mix665k-5pct) retains the original training
order. It references images from COCO, Visual Genome, GQA, and OCR-VQA.
Download images from their official distributors under their own terms. The
annotation repository's license declaration does not replace terms that apply
to its constituent sources.

## LLaVA code patch

`patches/llava.patch` modifies LLaVA's training entry point and adds trainer code
for LoRA optimizer-state export and order-preserving training. The patch was
checked against [LLaVA commit c121f0432da27facab705978f83c4ada465e46fd](https://github.com/haotian-liu/LLaVA/tree/c121f0432da27facab705978f83c4ada465e46fd).
See [the bundled Apache-2.0 license](patches/LLaVA-LICENSE.txt).

## Models and benchmarks

The [MONA adapter card](https://huggingface.co/DF1024/mona-smolvlm-256m-mix665k-5pct) records
the base model and revision. Pretrained models, tokenizers, benchmark annotations,
and benchmark images keep their own upstream terms.

The root MIT license covers original MONA code and derived selection metadata.
See the corresponding upstream terms for third-party components.

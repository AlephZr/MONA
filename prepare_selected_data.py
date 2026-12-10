#!/usr/bin/env python3
"""Resolve image paths in the MONA training JSONL."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import tempfile


LEGACY_PREFIX = PurePosixPath(
    "/path/to/datasets/TinyLLaVA_train/dataset"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--require-images",
        action="store_true",
        help="Fail if any rewritten image path does not exist",
    )
    return parser.parse_args()


def rewrite_image_path(value: str, image_root: Path) -> Path:
    path = PurePosixPath(value)
    if path.is_relative_to(LEGACY_PREFIX):
        path = path.relative_to(LEGACY_PREFIX)
    if not path.parts or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Invalid image path: {value}")
    return image_root.joinpath(*path.parts)


def main() -> None:
    args = parse_args()
    if not args.input.is_file():
        raise SystemExit(f"Input JSONL does not exist: {args.input}")
    if args.output.resolve() == args.input.resolve():
        raise SystemExit("--output must differ from --input")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=args.output.name + ".",
        suffix=".tmp",
        dir=args.output.parent,
        delete=False,
    )
    temporary = Path(temporary_handle.name)
    record_count = 0
    image_count = 0
    try:
        with args.input.open(encoding="utf-8") as input_handle, temporary_handle:
            for line_number, line in enumerate(input_handle, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSON at line {line_number}: {error}"
                    ) from error

                images = record.get("images", [])
                messages = record.get("messages")
                if not isinstance(images, list) or not all(
                    isinstance(item, str) for item in images
                ):
                    raise ValueError(f"Invalid images field at line {line_number}")
                if not isinstance(messages, list):
                    raise ValueError(f"Invalid messages field at line {line_number}")

                rewritten = []
                for image in images:
                    local_path = rewrite_image_path(image, args.image_root)
                    if args.require_images and not local_path.is_file():
                        raise FileNotFoundError(
                            f"Missing image referenced at line {line_number}: "
                            f"{local_path}"
                        )
                    rewritten.append(str(local_path))
                    image_count += 1
                if "images" in record:
                    record["images"] = rewritten
                temporary_handle.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )
                record_count += 1
        os.replace(temporary, args.output)
    finally:
        if temporary.exists():
            temporary.unlink()

    print(
        f"Wrote {record_count} records with {image_count} image references "
        f"to {args.output}"
    )


if __name__ == "__main__":
    main()

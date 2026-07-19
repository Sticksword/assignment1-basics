from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from src.tokenizer import BPETokenizer

UINT16_MAX = np.iinfo(np.uint16).max
LOGGER = logging.getLogger("run_bpe_tokenizer")
"""
usage:
python run_bpe_tokenizer.py --input-path data/TinyStoriesV2-GPT4-train.txt --ids-output-path TinyStories-train-tokens.npy --no-roundtrip --log-every-seconds 10
"""


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "unknown"

    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    if hours:
        return f"{hours}h {minutes}m {seconds}s"
    if minutes:
        return f"{minutes}m {seconds}s"
    return f"{seconds}s"


class ProgressReporter:
    def __init__(
        self,
        *,
        total_bytes: int | None,
        log_every_seconds: float,
    ) -> None:
        self.total_bytes = total_bytes
        self.log_every_seconds = log_every_seconds
        self.started_at = time.monotonic()
        self.last_log_at = self.started_at

        self.chunks = 0
        self.input_chars = 0
        self.input_bytes = 0
        self.tokens = 0

    def observe_chunk(self, chunk: str) -> None:
        self.chunks += 1
        self.input_chars += len(chunk)
        self.input_bytes += len(chunk.encode("utf-8"))
        self.maybe_log()

    def observe_token(self) -> None:
        self.tokens += 1

        if self.tokens % 10_000 == 0:
            self.maybe_log()

    def maybe_log(self, *, force: bool = False) -> None:
        if self.log_every_seconds <= 0 and not force:
            return

        now = time.monotonic()
        if not force and now - self.last_log_at < self.log_every_seconds:
            return

        elapsed = now - self.started_at
        chars_per_sec = self.input_chars / elapsed if elapsed > 0 else 0
        tokens_per_sec = self.tokens / elapsed if elapsed > 0 else 0

        total_msg = "total_bytes=unknown eta=unknown"
        if self.total_bytes:
            pct = min(100.0, 100 * self.input_bytes / self.total_bytes)
            bytes_per_sec = self.input_bytes / elapsed if elapsed > 0 else 0
            eta = None
            if bytes_per_sec > 0 and self.input_bytes < self.total_bytes:
                eta = (self.total_bytes - self.input_bytes) / bytes_per_sec
            total_msg = f"input={pct:.2f}% eta={format_duration(eta)}"

        LOGGER.info(
            "progress elapsed=%s chunks=%d chars=%d bytes=%d tokens=%d chars/s=%.1f tokens/s=%.1f %s",
            format_duration(elapsed),
            self.chunks,
            self.input_chars,
            self.input_bytes,
            self.tokens,
            chars_per_sec,
            tokens_per_sec,
            total_msg,
        )
        self.last_log_at = now


def configure_logging(log_level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, log_level),
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )


def load_tokenizer(
    tokenizer_path: Path,
    special_tokens: list[str] | None,
) -> BPETokenizer:
    """Load the hex-serialized vocab and merges written by train_bpe.py."""
    LOGGER.info("loading tokenizer from %s", tokenizer_path)
    with tokenizer_path.open() as f:
        data = json.load(f)

    vocab = {int(token_id): bytes.fromhex(token_hex) for token_id, token_hex in data["vocab"].items()}
    merges = [(bytes.fromhex(left_hex), bytes.fromhex(right_hex)) for left_hex, right_hex in data["merges"]]
    LOGGER.info(
        "loaded tokenizer vocab_size=%d merges=%d special_tokens=%s",
        len(vocab),
        len(merges),
        special_tokens,
    )
    return BPETokenizer(vocab=vocab, merges=merges, special_tokens=special_tokens)


def validated_uint16_ids(
    ids: Iterable[int],
    progress: ProgressReporter | None = None,
) -> Iterable[int]:
    """Yield token IDs after checking that uint16 can represent them."""
    for token_id in ids:
        if token_id < 0 or token_id > UINT16_MAX:
            raise ValueError(f"Token ID {token_id} cannot be represented as uint16.")
        if progress is not None:
            progress.observe_token()
        yield token_id


def save_uint16_ids(
    ids: Iterable[int],
    output_path: Path,
    progress: ProgressReporter | None = None,
) -> int:
    """Serialize token IDs as a NumPy .npy array with dtype uint16."""
    token_array = np.fromiter(validated_uint16_ids(ids, progress), dtype=np.uint16)
    LOGGER.info("writing %d uint16 token IDs to %s", token_array.size, output_path)
    np.save(output_path, token_array)
    return int(token_array.size)


def encode_text(
    tokenizer: BPETokenizer,
    text: str,
    output_path: Path | None,
    show_roundtrip: bool,
) -> None:
    """Encode a small in-memory text string and optionally show its decode."""
    ids = tokenizer.encode(text)
    print(f"num_tokens: {len(ids)}")

    if output_path is None:
        print("ids:")
        print(ids)
    else:
        save_uint16_ids(ids, output_path)
        print(f"saved_ids: {output_path}")

    if show_roundtrip:
        decoded = tokenizer.decode(ids)
        print("decoded:")
        print(decoded)
        print(f"roundtrip_ok: {decoded == text}")


def encode_stream(
    tokenizer: BPETokenizer,
    iterable: Iterable[str],
    output_path: Path,
    *,
    total_bytes: int | None,
    log_every_seconds: float,
) -> None:
    """Encode text chunks lazily with encode_iterable."""
    progress = ProgressReporter(total_bytes=total_bytes, log_every_seconds=log_every_seconds)

    def tracked_iterable() -> Iterable[str]:
        for chunk in iterable:
            progress.observe_chunk(chunk)
            yield chunk

    LOGGER.info("starting streaming encode")
    count = save_uint16_ids(
        tokenizer.encode_iterable(tracked_iterable()),
        output_path,
        progress,
    )
    progress.maybe_log(force=True)
    print(f"saved_ids: {output_path}", file=sys.stderr)
    print(f"num_tokens: {count}", file=sys.stderr)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Encode text with the BPE tokenizer output from train_bpe.py.",
    )
    parser.add_argument(
        "--tokenizer-json",
        type=Path,
        default=Path("bpe_output.json"),
        help="Path to the JSON file written by train_bpe.py.",
    )
    parser.add_argument(
        "--text",
        help="Text to encode. If omitted, use --input-path or stdin.",
    )
    parser.add_argument(
        "--input-path",
        type=Path,
        help="Path to a UTF-8 text file to encode.",
    )
    parser.add_argument(
        "--ids-output-path",
        type=Path,
        help="Optional path for token IDs serialized as a uint16 NumPy .npy array.",
    )
    parser.add_argument(
        "--special-token",
        action="append",
        dest="special_tokens",
        help="Special token to preserve atomically. Repeat for multiple tokens.",
    )
    parser.add_argument(
        "--no-roundtrip",
        action="store_true",
        help="Only print token IDs; skip decode preview.",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Command-line logging level. Use WARNING to hide progress logs.",
    )
    parser.add_argument(
        "--log-every-seconds",
        type=float,
        default=30.0,
        help="Progress logging interval for streaming input. Use 0 to disable periodic progress logs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)
    special_tokens = args.special_tokens or ["<|endoftext|>"]
    tokenizer = load_tokenizer(args.tokenizer_json, special_tokens)

    if args.text is not None:
        encode_text(
            tokenizer,
            args.text,
            output_path=args.ids_output_path,
            show_roundtrip=not args.no_roundtrip,
        )
        return

    if args.ids_output_path is None:
        raise SystemExit("Streaming input requires --ids-output-path for .npy output.")

    if args.input_path is not None:
        total_bytes = args.input_path.stat().st_size
        LOGGER.info("input_path=%s total_bytes=%d", args.input_path, total_bytes)
        with args.input_path.open(encoding="utf-8") as f:
            encode_stream(
                tokenizer,
                f,
                args.ids_output_path,
                total_bytes=total_bytes,
                log_every_seconds=args.log_every_seconds,
            )
        if not args.no_roundtrip:
            print("roundtrip skipped for streaming input", file=sys.stderr)
        return

    encode_stream(
        tokenizer,
        sys.stdin,
        args.ids_output_path,
        total_bytes=None,
        log_every_seconds=args.log_every_seconds,
    )
    if not args.no_roundtrip:
        print("roundtrip skipped for streaming input", file=sys.stderr)


if __name__ == "__main__":
    main()

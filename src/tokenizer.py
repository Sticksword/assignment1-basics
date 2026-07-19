from __future__ import annotations

import json
from collections.abc import Iterable

import regex as re


class BPETokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] = None,
    ):
        """Construct a tokenizer from a given vocabulary, list of merges, and (optionally) a list of special tokens."""
        self.vocab_idx_2_bytes = vocab
        self.merges = merges
        self.special_tokens = special_tokens

        self.vocab_bytes_2_idx = {value: key for key, value in vocab.items()}

    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: list[str] = None):
        """Class method
        that constructs and returns a Tokenizer from a serialized vocabulary and list of merges (in the
        same format that your BPE training code output) and (optionally) a list of special tokens.
        """
        with open(vocab_filepath) as f:
            data = json.load(f)

        vocab = {int(token_id): bytes.fromhex(token_hex) for token_id, token_hex in data["vocab"].items()}

        merges = [(bytes.fromhex(left_hex), bytes.fromhex(right_hex)) for left_hex, right_hex in data["merges"]]
        return cls(vocab, merges, special_tokens)

    @staticmethod
    def _apply_merge(
        tokens: list[bytes],
        merge_left: bytes,
        merge_right: bytes,
    ) -> list[bytes]:
        merged_tokens: list[bytes] = []
        i = 0

        while i < len(tokens):
            if i + 1 < len(tokens) and tokens[i] == merge_left and tokens[i + 1] == merge_right:
                merged_tokens.append(merge_left + merge_right)
                i += 2
            else:
                merged_tokens.append(tokens[i])
                i += 1

        return merged_tokens

    def encode(self, text: str) -> list[int]:
        """Encode an input text into a sequence of token IDs."""
        special_tokens = self.special_tokens or []

        if special_tokens:
            sorted_special_tokens = sorted(special_tokens, key=len, reverse=True)
            regex_pattern = "(" + "|".join(map(re.escape, sorted_special_tokens)) + ")"
            docs = re.split(regex_pattern, text)
        else:
            docs = [text]

        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

        pretoken_sequences = []
        # iterate over list of text split out by delimiters
        for doc in docs:
            if not doc:
                continue

            if self.special_tokens is not None and doc in self.special_tokens:
                # handle special token atomically
                # e.g. append its ID, or append a marker saying "special"
                pretoken_sequences.append(doc)
                continue

            pretoken_sequences.append(re.findall(PAT, doc))

        # run BPE merging
        processed_pretoken_sequences = []
        for pretoken_sequence in pretoken_sequences:
            if (
                isinstance(pretoken_sequence, str)
                and self.special_tokens is not None
                and pretoken_sequence in self.special_tokens
            ):
                processed_pretoken_sequences.append(self.vocab_bytes_2_idx[pretoken_sequence.encode("utf-8")])
            else:  # it's a list of pretokens
                for pretoken in pretoken_sequence:  # eg. ['today', 'is', 'great.']
                    # start with all bytes eg. [b't', b'o', b'd', b'a', b'y']
                    pretoken_bytes = [bytes([x]) for x in pretoken.encode("utf-8")]

                    for merge_left, merge_right in self.merges:
                        pretoken_bytes = self._apply_merge(pretoken_bytes, merge_left, merge_right)

                    # now it's become something like [b'to', b'day']
                    for byte in pretoken_bytes:
                        processed_pretoken_sequences.append(self.vocab_bytes_2_idx[byte])
        return processed_pretoken_sequences

    def encode_iterable(self, iterable: Iterable[str]) -> Iterable[int]:
        """Given an iterable of
        strings (e.g., a Python file handle), return a generator that lazily yields token IDs. This is
        required for memory-efficient tokenization of large files that we cannot directly load into
        memory."""
        for chunk in iterable:
            ids = self.encode(chunk)
            yield from ids
        # num_chunks = 100
        # boundaries = find_chunk_boundaries(iterable, num_chunks, b"<|endoftext|>")
        # print(f"{boundaries=}")

        # idx = 0
        # while idx < len(boundaries):
        #     start, end = boundaries[idx], boundaries[idx + 1]
        #     raw = iterable.read(end - start)
        #     chunk = raw.decode("utf-8", errors="ignore")

        #     yield self.encode(chunk)
        #     idx += 1

    def decode(self, ids: list[int]) -> str:
        """Decode a sequence of token IDs into text."""
        bytes = []
        for id in ids:
            bytes.append(self.vocab_idx_2_bytes[id])

        # convert to bytes and then decode all at once, because some unicode is more than 1 byte, so let the unicode decoder handle the bytes all at once
        return b"".join(bytes).decode("utf-8", errors="replace")

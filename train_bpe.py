from tests.adapters import run_train_bpe
import json

"""
1. main process profiling
python -m cProfile -o profile.out train_bpe.py
python -m pstats profile.out

sort cumtime
stats 20

sort tottime
stats 20

2. sub process profiling
uv tool install py-spy
sudo py-spy record --subprocesses -o profile.svg -- ./.venv/bin/python train_bpe.py
"""


if __name__ == "__main__":
    # tuple[dict[int, bytes], list[tuple[bytes, bytes]]]
    vocab, merges = run_train_bpe(
        input_path="data/TinyStoriesV2-GPT4-train.txt",
        vocab_size=10000,
        special_tokens=["<|endoftext|>"],
    )

    serializable_vocab = {
        str(token_id): token_bytes.hex() for token_id, token_bytes in vocab.items()
    }

    serializable_merges = [[left.hex(), right.hex()] for left, right in merges]

    with open("bpe_output.json", "w") as f:
        json.dump(
            {"vocab": serializable_vocab, "merges": serializable_merges},
            f,
            indent=2,
        )
    
    token_id, token_bytes = max(vocab.items(), key=lambda item: len(item[1]))

    print("token_id:", token_id)
    print("byte_length:", len(token_bytes))
    print("bytes_repr:", repr(token_bytes))
    print("hex:", token_bytes.hex())
    print("utf8:", token_bytes.decode("utf-8", errors="replace"))

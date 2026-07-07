import os
from typing import BinaryIO
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import regex as re
from collections import defaultdict
from collections import Counter
import heapq


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


def process_chunk(args):
    file_path, start, end = args

    with open(file_path, "rb") as f:
        f.seek(start)
        raw = f.read(end - start)

    chunk = raw.decode("utf-8", errors="ignore")

    special_token = "<|endoftext|>"
    docs = chunk.split(special_token)
    # print(chunk)
    # Run pre-tokenization on your chunk and store the counts for each pre-token
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    pretoken_counts = defaultdict(int)
    for doc in docs:
        pretokens = re.findall(PAT, doc)
        for token in pretokens:
            pretoken_counts[tuple(token.encode("utf-8"))] += 1

    # print(len(pretokens))
    # print(pretokens[0:10])
    # pretoken step is to process everything into a large pretoken dict
    # then you run BPE later on the pretokens

    return Counter(pretoken_counts)


if __name__ == "__main__":
    ### part 1: parallel pretokenization

    file_path = Path("data/TinyStoriesV2-GPT4-valid.txt")

    num_processes = os.cpu_count()
    with open(file_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

    # send each start/end pair to a set of processes.
    jobs = [
        (file_path, start, end)
        for start, end in zip(boundaries[:-1], boundaries[1:])
    ]

    total_counts = Counter() # byte sequence : count

    with ProcessPoolExecutor(max_workers=num_processes) as executor:
        for partial_counts in executor.map(process_chunk, jobs):
            total_counts.update(partial_counts)

    # print(f"{total_counts=}")

    ### part 2: efficient BPE merging

    # seq_count[sid]        # frequency of this pretoken sequence

    # token[sid][i]         # current token id at node i
    # alive[sid][i]         # whether node i is still alive
    # prev[sid][i]          # previous live node index
    # next[sid][i]          # next live node index

    # bytes tuple: count
    pair_counts: dict[(int, int), int] = defaultdict(int)

    # bytes tuple: list of seq_id, idx
    pair_occurrences: dict[(int, int), list[(int, int)]] = defaultdict(list)

    # byte seq ID: count
    seq_counts = dict()

    token_dict: dict[int, list] = dict()
    alive_state = dict()
    prev = dict()
    next = dict()

    for seq_idx, (byte_sequence, count) in enumerate(total_counts.items()):
        seq_counts[seq_idx] = count
        token_dict[seq_idx] = list(byte_sequence)
        alive_state[seq_idx] = [True for _ in range(len(byte_sequence))]
        prev[seq_idx] = [None for _ in range(len(byte_sequence))]
        next[seq_idx] = [None for _ in range(len(byte_sequence))]

        for start in range(len(byte_sequence) - 1):
            tup = (byte_sequence[start], byte_sequence[start + 1])

            # this tuple has occurred 1 x count times
            pair_counts[tup] += count

            # this pair occurred for seq_idx at index start
            pair_occurrences[tup].append((seq_idx, start))

            prev[seq_idx][start + 1] = start
            next[seq_idx][start] = start + 1

    # setup heap
    max_heap = [(-count, tup) for tup, count in pair_counts.items()]
    # print(max_heap)
    heapq.heapify(max_heap)
    # print(token_dict)

    # example: run 10 merges
    merge_rules = []
    curr_token_id = 256
    merge_count = 0
    while merge_count < 10 and max_heap:
        neg_count, pair = heapq.heappop(max_heap)
        if -neg_count != pair_counts[pair] or -neg_count < 0:
            continue

        # merge update
        should_merge = False
        for sid, i in pair_occurrences[pair]:
            j = next[sid][i]
            if j is None:
                continue

            if alive_state[sid][i] and alive_state[sid][j] and token_dict[sid][i] == pair[0] and token_dict[sid][j] == pair[1]:
                should_merge = True
                w = seq_counts[sid]
                left = prev[sid][i]
                right = next[sid][j]
                affected_pairs = set()

                if left is not None:
                    old_left_pair = (token_dict[sid][left], pair[0])
                    pair_counts[old_left_pair] -= w
                    new_left_pair = (token_dict[sid][left], curr_token_id)
                    pair_counts[new_left_pair] += w
                    pair_occurrences[new_left_pair].append((sid, left))

                    affected_pairs.add(old_left_pair)
                    affected_pairs.add(new_left_pair)
                
                pair_counts[pair] -= w
                affected_pairs.add(pair)
                token_dict[sid][i] = curr_token_id
                alive_state[sid][j] = False
                next[sid][i] = right # changed from j to right (collapsed one)

                if right is not None:
                    old_right_pair = (pair[1], token_dict[sid][right])
                    pair_counts[old_right_pair] -= w
                    new_right_pair = (curr_token_id, token_dict[sid][right])
                    pair_counts[new_right_pair] += w
                    pair_occurrences[new_right_pair].append((sid, i))

                    affected_pairs.add(old_right_pair)
                    affected_pairs.add(new_right_pair)

                    prev[sid][right] = i # right now points to curr i token

                
                # lazy heap update
                for updated_pair in affected_pairs:
                    count = pair_counts[updated_pair]
                    if count > 0:
                        heapq.heappush(max_heap, (-count, updated_pair))
        
        if should_merge:
            merge_rules.append(pair)
            merge_count += 1
            # after all the merges of this pair, update for the next merge update
            curr_token_id += 1
                    

    vocab = {i: bytes([i]) for i in range(256)}

    for merge_idx, (a, b) in enumerate(merge_rules):
        new_id = 256 + merge_idx
        vocab[new_id] = vocab[a] + vocab[b]


    print(vocab)



    print(merge_rules)










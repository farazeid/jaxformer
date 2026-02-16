import argparse
import multiprocessing as mp
import os
import shutil
import time

import numpy as np
import ray
import tiktoken
from datasets import load_dataset
from tqdm import tqdm


def run_tutorial_benchmark(max_docs=1000, shard_size=int(1e7)):
    # Local setup
    local_dir = "data/tutorial_bench_out"
    checkpoint_dir = "data/tutorial_bench_checkpoints"
    os.makedirs(local_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Initialize Ray locally for benchmarking if not already initialized
    if not ray.is_initialized():
        ray.init()

    # constants
    TEST_SPLIT = 10
    BATCH_SIZE = 512
    remote_name = "sample-10BT"  # Using same as current impl for fairness

    fw = load_dataset("HuggingFaceFW/fineweb-edu", name=remote_name, split="train", streaming=True)
    enc = tiktoken.encoding_for_model("gpt-4")
    eot = enc._special_tokens["<|endoftext|>"]

    @ray.remote
    def tokenize(doc):
        tokens = [eot]
        tokens.extend(enc.encode_ordinary(doc["text"]))
        tokens_np = np.array(tokens, dtype=np.uint32)
        return tokens_np, doc["id"]

    def write_datafile(filename, tokens_np):
        np.save(filename, tokens_np)

    shard_index = 0
    all_tokens_np = np.empty((shard_size,), dtype=np.uint32)
    token_count = 0
    doc_iter = iter(fw)
    docs_processed = 0

    start_time = time.perf_counter()

    progress_bar = tqdm(total=max_docs, desc="Tutorial Implementation") if max_docs else None

    try:
        while True:
            if max_docs and docs_processed >= max_docs:
                break

            batch = []
            try:
                current_batch_size = min(BATCH_SIZE, max_docs - docs_processed) if max_docs else BATCH_SIZE
                for _ in range(current_batch_size):
                    batch.append(next(doc_iter))
            except StopIteration:
                pass

            if not batch:
                break

            futures = [tokenize.remote(doc) for doc in batch]
            results = ray.get(futures)

            for tokens, doc_id in results:
                docs_processed += 1
                if progress_bar:
                    progress_bar.update(1)

                if token_count + len(tokens) < shard_size:
                    all_tokens_np[token_count : token_count + len(tokens)] = tokens
                    token_count += len(tokens)
                else:
                    remainder = shard_size - token_count
                    all_tokens_np[token_count:shard_size] = tokens[:remainder]

                    split = "test/" if shard_index < TEST_SPLIT else "train/"
                    shard_num = shard_index if shard_index < TEST_SPLIT else shard_index - TEST_SPLIT
                    filename = os.path.join(local_dir, f"{split[:-1]}_{shard_num:04d}.npy")
                    os.makedirs(os.path.dirname(filename), exist_ok=True)
                    write_datafile(filename, all_tokens_np)

                    shard_index += 1
                    all_tokens_np[0 : len(tokens) - remainder] = tokens[remainder:]
                    token_count = len(tokens) - remainder

            if max_docs and docs_processed >= max_docs:
                break

    finally:
        if token_count > 0:
            split = "test/" if shard_index < TEST_SPLIT else "train/"
            shard_num = shard_index if shard_index < TEST_SPLIT else shard_index - TEST_SPLIT
            filename = os.path.join(local_dir, f"{split[:-1]}_{shard_num:04d}.npy")
            os.makedirs(os.path.dirname(filename), exist_ok=True)
            write_datafile(filename, all_tokens_np[:token_count])

        if progress_bar:
            progress_bar.close()

    end_time = time.perf_counter()
    duration = end_time - start_time

    # Cleanup
    shutil.rmtree(local_dir)
    shutil.rmtree(checkpoint_dir)

    return duration


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_docs", type=int, default=1000)
    args = parser.parse_args()

    duration = run_tutorial_benchmark(max_docs=args.max_docs)
    print(f"Tutorial implementation took {duration:.2f} seconds for {args.max_docs} docs.")

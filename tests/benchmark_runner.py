import os
import shutil
import subprocess
import sys
import time

from etils.epath import Path

# Add src to path so we can import the scripts
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.hf_dataset_to_ar import Args as IngestionArgs
from src.hf_dataset_to_ar import main as ingestion_main
from src.tokenise import Args as TokeniseArgs
from src.tokenise import main as tokenise_main
from tests.tutorial_benchmark import run_tutorial_benchmark


def main():
    MAX_DOCS = 2000  # Enough to see a difference but not too slow

    print(f"Starting Multi-Stage vs Single-Stage Benchmark ({MAX_DOCS} documents)")

    # Run Current Implementation (Multi-Stage)
    ingest_time, tokenise_time = run_current_impl_benchmark(max_docs=MAX_DOCS)
    total_current = ingest_time + tokenise_time

    # Run Tutorial Implementation (Single-Stage)
    print(f"\n--- Running Tutorial Implementation (Single-Stage) ---")
    tutorial_time = run_tutorial_benchmark(max_docs=MAX_DOCS, shard_size=int(1e7))

    print("\n" + "=" * 40)
    print("BENCHMARK RESULTS")
    print("=" * 40)
    print(f"Current Implementation (Total):    {total_current:.2f}s")
    print(f"  - Ingestion Phase:               {ingest_time:.2f}s")
    print(f"  - Tokenization Phase:            {tokenise_time:.2f}s")
    print("-" * 40)
    print(f"Tutorial Implementation:           {tutorial_time:.2f}s")
    print("=" * 40)

    speed_diff = (total_current - tutorial_time) / tutorial_time * 100
    if speed_diff > 0:
        print(f"Current implementation is {abs(speed_diff):.1f}% SLOWER than tutorial.")
    else:
        print(f"Current implementation is {abs(speed_diff):.1f}% FASTER than tutorial.")


def run_current_impl_benchmark(max_docs=1000):
    # Setup paths
    base_dir = Path("data/benchmark_tmp")
    ingest_out = base_dir / "datasets" / "bench"
    tokenise_out = base_dir / "tokenised" / "bench"
    ckpt_dir = base_dir / "checkpoints" / "bench"

    for d in [ingest_out, tokenise_out, ckpt_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # 1. Ingestion Benchmark
    print(f"\n--- Running Ingestion (HF -> ArrayRecord) ---")
    ingest_args = IngestionArgs(
        dataset_name="sample-10BT",
        output_dir=ingest_out,
        max_docs=max_docs,
        num_processes=1,  # Use 1 for consistent local benchmarking or adjust as needed
    )

    start_ingest = time.perf_counter()
    ingestion_main(ingest_args)
    end_ingest = time.perf_counter()
    ingest_duration = end_ingest - start_ingest
    print(f"Ingestion took {ingest_duration:.2f}s")

    # 2. Tokenization Benchmark
    print(f"\n--- Running Tokenization (ArrayRecord -> Tokenised) ---")
    tokenise_args = TokeniseArgs(
        dataset_name="bench",
        input_dir=ingest_out,
        output_dir=tokenise_out,
        checkpoint_dir=ckpt_dir,
        max_docs=max_docs,
        num_processes=1,
        shard_size=int(1e7),  # Match tutorial shard size for fairness
    )

    start_tokenise = time.perf_counter()
    tokenise_main(tokenise_args)
    end_tokenise = time.perf_counter()
    tokenise_duration = end_tokenise - start_tokenise
    print(f"Tokenization took {tokenise_duration:.2f}s")

    # Cleanup
    shutil.rmtree(base_dir)

    return ingest_duration, tokenise_duration


if __name__ == "__main__":
    main()

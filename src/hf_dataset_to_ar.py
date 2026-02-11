import json
import sys
import time

import datasets
import ray
import ray.train
import tyro
from array_record.python import array_record_module
from etils.epath import Path
from flax import struct
from ray.train import ScalingConfig
from ray.train.v2.jax import JaxTrainer
from tqdm import tqdm


@struct.dataclass
class Args:
    dataset: str = "HuggingFaceFW/fineweb-edu"
    dataset_name: str = "sample-10BT"
    dataset_split: str = "train"

    parent_dir: Path = Path() / "data" / "datasets"
    output_dir: Path = parent_dir / f"{dataset.replace('/', '--')}--{dataset_name}--{dataset_split}"

    docs_per_shard: int = 50000  # Smaller shards for better Grain parallelization

    num_processes: int = 16

    max_docs: int | None = None  # For testing


def orchestrate() -> None:
    args = tyro.cli(Args)
    args = Args(**{k: v.resolve() if isinstance(v, Path) else v for k, v in args.__dict__.items()})
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.num_processes == 1:
        start_time = time.perf_counter()

        main(args)

        duration = time.perf_counter() - start_time
        print(f"Orchestrator: Finished in {duration:.2f}s.")

    else:  # Use Ray JaxTrainer to orchestrate processes

        def ray_worker() -> None:
            context = ray.train.get_context()

            process_idx = context.get_world_rank()
            process_count = context.get_world_size()

            main(args, process_idx, process_count)

        trainer = JaxTrainer(
            train_loop_per_worker=ray_worker,
            scaling_config=ScalingConfig(num_workers=args.num_processes),
        )
        print(f"Ray: Launching {args.num_processes} parallel workers...")
        start_time = time.perf_counter()
        trainer.fit()
        duration = time.perf_counter() - start_time
        print(f"Orchestrator: Finished in {duration:.2f}s.")


def main(
    args: Args,
    process_idx: int = 0,
    process_count: int = 1,
) -> None:
    dataset = datasets.load_dataset(
        args.dataset,
        name=args.dataset_name,
        split=args.dataset_split,
        streaming=True,
    )

    # Check available shards
    available_shards = getattr(dataset, "n_shards", None)
    if available_shards is None:
        # Fallback for older datasets versions or different iterable types
        try:
            available_shards = len(list(dataset._ex_iterable.generate_setup_kwargs()))
        except Exception:
            available_shards = 0

    if available_shards > 0 and process_count > available_shards:
        if process_idx == 0:
            print(f"Warning: Dataset only has {available_shards} shards. Capping active workers.")
        if process_idx >= available_shards:
            print(f"P{process_idx}: Idle (no shards assigned).")
            sys.stdout.flush()
            sys.stderr.flush()
            return
        # Re-calc for sharding
        dataset = dataset.shard(num_shards=available_shards, index=process_idx)
    elif process_count > 1:
        dataset = dataset.shard(num_shards=process_count, index=process_idx)

    progress_bar = tqdm(total=args.max_docs, desc=f"P{process_idx} Ingesting")

    writer = None
    shard_in_process_idx = 0
    docs_in_current_shard = 0

    try:
        for i, doc in enumerate(dataset):
            if writer is None or docs_in_current_shard >= args.docs_per_shard:
                if writer:
                    writer.close()

                output_path = args.output_dir / f"p{process_idx:04d}_s{shard_in_process_idx:04d}.array_record"
                writer = array_record_module.ArrayRecordWriter(str(output_path), options="zstd,group_size:1")
                shard_in_process_idx += 1
                docs_in_current_shard = 0

            binary_data = json.dumps(doc).encode("utf-8")
            writer.write(binary_data)

            docs_in_current_shard += 1
            progress_bar.update(1)

            if args.max_docs and i + 1 >= args.max_docs:
                break

    except (KeyboardInterrupt, SystemExit):
        pass

    finally:
        if writer:
            writer.close()
        if "dataset" in locals():  # Explicitly delete objects that might hold onto thread states
            del dataset
        progress_bar.close()
        print(f"P{process_idx}: Finished. Produced {shard_in_process_idx} shards.")
        sys.stdout.flush()
        sys.stderr.flush()


if __name__ == "__main__":
    orchestrate()

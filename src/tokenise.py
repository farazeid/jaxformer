import json
import logging
import sys
import time
from typing import Any

import grain.checkpoint as grain_checkpoint
import grain.python as grain
import numpy as np
import orbax.checkpoint as ocp
import ray
import ray.train
import tiktoken
import tyro
from array_record.python import array_record_module
from etils.epath import Path
from flax import struct
from ray.train import ScalingConfig
from ray.train.v2.jax import JaxTrainer
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(module)s:%(funcName)s:%(lineno)d] %(message)s",
)
logger = logging.getLogger(__name__)


@struct.dataclass
class Args:
    test_split: int = 350
    batch_size: int = 512
    shard_size: int = int(1e8)  # Target tokens per shard
    max_seq_len: int = 1024  # Tokens per ArrayRecord entry
    encoding_model: str = "gpt-4"
    EOT: str = "<|endoftext|>"

    data_dir: Path = Path() / "data"
    dataset_name: str = "HuggingFaceFW--fineweb-edu--sample-10BT--train"
    input_dir: Path = data_dir / "datasets" / dataset_name
    output_dir: Path = data_dir / "tokenised" / dataset_name
    checkpoint_dir: Path = data_dir / "checkpoints" / dataset_name

    num_processes: int = 4
    num_workers_per_process: int = 4

    resume: bool = False
    max_docs: int | None = None  # For benchmarking


def orchestrate() -> None:
    args = tyro.cli(Args)
    args = Args(**{k: v.resolve() if isinstance(v, Path) else v for k, v in args.__dict__.items()})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if args.num_processes == 1:
        start_time = time.perf_counter()

        main(args)

        duration = time.perf_counter() - start_time
        logger.info(f"Orchestrator: Finished in {duration:.2f}s.")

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
        logger.info(f"Ray: Launching {args.num_processes} parallel workers...")
        start_time = time.perf_counter()
        trainer.fit()
        duration = time.perf_counter() - start_time
        logger.info(f"Orchestrator: Finished in {duration:.2f}s.")


class TokeniseTransform(grain.MapTransform):
    def __init__(
        self,
        encoding_model: str,
        eot_key: str,
    ):
        self.encoder = tiktoken.encoding_for_model(encoding_model)
        self.eot_token = self.encoder._special_tokens[eot_key]

    def map(self, record_bytes: bytes) -> dict[str, Any]:
        doc = json.loads(record_bytes)
        tokens = [self.eot_token] + self.encoder.encode_ordinary(doc["text"])
        return {"tokens": np.array(tokens, dtype=np.uint32)}


def main(
    args: Args,
    #
    process_idx: int = 0,
    process_count: int = 1,
) -> None:
    documents = sorted([str(f) for f in args.input_dir.glob("*.array_record")])

    assert documents, f"No .array_record files found in {args.input_dir}. Did you run the ingestion script?"

    source = grain.ArrayRecordDataSource(documents)
    dataset = (
        grain.MapDataset.source(source)
        .slice(slice(process_idx, None, process_count))
        .to_iter_dataset()
        .map(TokeniseTransform(args.encoding_model, args.EOT))
        .prefetch(grain.MultiprocessingOptions(num_workers=args.num_workers_per_process))
    )

    ckpt_mngr = ocp.CheckpointManager(
        args.checkpoint_dir / f"process_{process_idx}",
        options=ocp.CheckpointManagerOptions(max_to_keep=3, create=True),
    )

    shard_idx = 0
    shard_token_count = 0

    token_buffer = np.empty((max(args.shard_size, 1e6) + args.max_seq_len,), dtype=np.uint32)
    buffer_ptr = 0

    if args.resume:
        latest_ckpt = ckpt_mngr.latest_ckpt()

        if latest_ckpt is None:
            logger.info(f"P{process_idx}: No checkpoint found. Starting from scratch.")

        else:
            restore_args = ocp.args.Composite(
                grain_it=grain_checkpoint.CheckpointRestore(dataset),
                metadata=ocp.args.JsonRestore(),
            )
            restored = ckpt_mngr.restore(latest_ckpt, args=restore_args)

            shard_idx = restored["metadata"]["shard_idx"]
            shard_token_count = restored["metadata"].get("shard_token_count", 0)

            logger.info(f"P{process_idx}: Resumed at step {latest_ckpt} (shard {shard_idx})")

    if shard_token_count > 0:
        logger.info(f"P{process_idx}: WARNING: Resuming mid-shard. Partial progress might be lost.")

    def get_shard_path(s_idx):
        global_shard_idx = s_idx * process_count + process_idx
        split = "test" if global_shard_idx < args.test_split else "train"
        shard_num = global_shard_idx if split == "test" else global_shard_idx - args.test_split
        return args.output_dir / f"{split}_shard_{shard_num:06d}.array_record"

    writer = array_record_module.ArrayRecordWriter(
        str(get_shard_path(shard_idx)),
        options="zstd,group_size:1",
    )

    try:
        for idx, doc in enumerate(
            pbar := tqdm(
                dataset,
                total=args.max_docs,
                desc=f"P{process_idx} Shard {shard_idx}",
                unit="doc",
                disable=process_idx != 0,
            )
        ):
            if args.max_docs and idx + 1 >= args.max_docs:
                break

            doc_tokens = doc["tokens"]
            num_tokens = doc_tokens.shape[0]

            token_buffer[buffer_ptr : buffer_ptr + num_tokens] = doc_tokens
            buffer_ptr += num_tokens

            while buffer_ptr >= args.max_seq_len:
                seq = token_buffer[: args.max_seq_len]
                writer.write(seq.tobytes())

                token_buffer[: buffer_ptr - args.max_seq_len] = token_buffer[args.max_seq_len : buffer_ptr]
                buffer_ptr -= args.max_seq_len
                shard_token_count += args.max_seq_len

                if shard_token_count >= args.shard_size:
                    writer.close()
                    shard_idx += 1
                    shard_token_count = 0

                    save_args = ocp.args.Composite(
                        grain_it=grain_checkpoint.CheckpointSave(dataset),
                        metadata=ocp.args.JsonSave({"shard_idx": shard_idx, "shard_token_count": 0}),
                    )
                    ckpt_mngr.save(shard_idx, args=save_args)
                    ckpt_mngr.wait_until_finished()

                    writer = array_record_module.ArrayRecordWriter(
                        str(get_shard_path(shard_idx)), options="zstd,group_size:1"
                    )
                    pbar.set_description(f"P{process_idx} Shard {shard_idx}")

        # Flush remaining tokens
        if buffer_ptr > 0:
            seq = token_buffer[:buffer_ptr]
            writer.write(seq.tobytes())
            shard_token_count += buffer_ptr
            logger.info(f"P{process_idx}: Flushed final {buffer_ptr} tokens to shard {shard_idx}")

    except (KeyboardInterrupt, SystemExit):
        save_args = ocp.args.Composite(
            grain_it=grain_checkpoint.CheckpointSave(dataset),
            metadata=ocp.args.JsonSave({"shard_idx": shard_idx, "shard_token_count": shard_token_count}),
        )
        try:
            ckpt_mngr.save(shard_idx, args=save_args, force=True)
            ckpt_mngr.wait_until_finished()
        except ocp.checkpoint_manager.StepAlreadyExistsError:
            pass
        except Exception as e:
            logger.info(f"P{process_idx}: Error during emergency save: {e}")
        raise

    finally:
        writer.close()
        if "dataset" in locals():  # Explicitly cleanup to avoid GIL issues in threads
            del dataset
        sys.stdout.flush()
        sys.stderr.flush()


if __name__ == "__main__":
    orchestrate()

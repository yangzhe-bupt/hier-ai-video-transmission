"""Run Step58 training and evaluation on official REDS archives or subsets."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
import zipfile

import torch
from torch.utils.data import ConcatDataset

from experiment_paths import HERE, OUTPUTS, PROJECT, checkpoint_path, output_directory
import spatial32_codec


class TrainingMix(ConcatDataset):
    def __init__(self, datasets):
        super().__init__(datasets)
        names = [name for dataset in datasets for name in dataset.sequence_names]
        if len(names) != len(set(names)):
            raise ValueError("Training subsets share source sequences")

    @property
    def current_epoch(self):
        return self.datasets[0].current_epoch

    @current_epoch.setter
    def current_epoch(self, epoch):
        for dataset in self.datasets:
            dataset.current_epoch = epoch

    def description(self):
        subsets = [dataset.description() for dataset in self.datasets]
        return {"sequences": sum(part["sequences"] for part in subsets),
                "gops": len(self), "subsets": subsets}


def open_full_archive(dataset_type, archive_path, split, *, full_frame=False, sequence_limit=0, gops_per_sequence=25):
    if not 1 <= gops_per_sequence <= 25:
        raise ValueError("Choose 1 to 25 GOPs per official REDS sequence")
    if not archive_path.is_file():
        raise FileNotFoundError(f"Missing completed REDS archive: {archive_path}")
    if full_frame:
        dataset_type = importlib.import_module("reds_full_frame_dataset").full_frame_dataset_type(dataset_type)
    dataset = dataset_type(archive_path, split, sequence_limit=sequence_limit)
    if gops_per_sequence < 25:
        slots = {12} if gops_per_sequence == 1 else {i * 24 // (gops_per_sequence - 1) for i in range(gops_per_sequence)}
        dataset.rows = [row for row in dataset.rows if row["start"] // 4 in slots]
        dataset.manifest_sha256 = hashlib.sha256(json.dumps(dataset.rows, sort_keys=True).encode()).hexdigest()
    return dataset


def open_subset(dataset_type, archive_path, manifest_path, split, *, texture_crops=False, full_frame=False):
    if texture_crops and full_frame:
        raise ValueError("Texture crop selection requires cropped inputs")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("split", "val") != split:
        raise ValueError(f"{manifest_path} must be from the official {split} split")
    entries = {item["name"]: item["crc32"] for item in manifest["frames"]}
    rows = []
    with zipfile.ZipFile(archive_path) as archive:
        for sequence, starts in sorted(manifest["gops"].items()):
            for start in ([starts] if isinstance(starts, int) else starts):
                names = [f"{split}/{split}_sharp/{sequence}/{n:08d}.png" for n in range(start, start + 4)]
                for name in names:
                    if f"{archive.getinfo(name).CRC:08x}" != entries[name]:
                        raise ValueError(f"Frame CRC differs from the recorded source: {name}")
                rows.append({"sequence": f"{split}/{sequence}", "start": start, "members": names})
    if not rows:
        raise ValueError("Empty subset")
    # For the second crop, call the original ZIP loader under a separate RNG
    # seed. The deterministic wrapper would otherwise repeat the first crop.
    original_dataset = importlib.import_module("27_reds_dataset").REDSZipDataset

    def spatial_detail(sample):
        video = sample["video"]
        horizontal = (video[..., 1:] - video[..., :-1]).square().mean()
        vertical = (video[..., 1:, :] - video[..., :-1, :]).square().mean()
        return (horizontal + vertical).item()

    # The standard loader's constructor expects the full official archive.
    # Populate its documented index fields, then reuse lazy reading and crop logic.
    if full_frame:
        dataset_type = importlib.import_module("reds_full_frame_dataset").full_frame_dataset_type(dataset_type)

    class SubsetDataset(dataset_type):
        def __init__(self):
            self.archive = archive_path.resolve()
            self.split = split
            self.crop_size = 256
            self.sequence_limit = len(manifest["gops"])
            self._zip = None
            self.rows = rows
            self.sequence_names = [f"{split}/{name}" for name in sorted(manifest["gops"])]
            self.manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

        def __getitem__(self, index):
            first = super().__getitem__(index)
            if not texture_crops or (self.current_epoch + index) % 2:
                return first
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(
                    self.crop_seed + 1_000_003 * self.current_epoch + index + 1_000_000_007
                )
                second = original_dataset.__getitem__(self, index)
            return max((first, second), key=spatial_detail)

        def description(self):
            result = super().description()
            if texture_crops:
                result["crop"] = "shared random RGB; half the GOPs select the higher spatial gradient energy of two crops"
            return result

    return SubsetDataset()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("mode", choices=("train", "evaluate"))
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--train-subset", type=Path, action="append",
                        help="Repeat to combine separate training subsets")
    parser.add_argument("--evaluation-subset", type=Path)
    parser.add_argument("--full-reds-root", type=Path, help="Directory containing completed train_sharp.zip and val_sharp.zip")
    parser.add_argument("--warm-start", type=Path, help="Initialize weights from Step58 (including c32 to c64 expansion); start a new Adam")
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--checkpoint", type=Path, action="append", default=[])
    parser.add_argument("--output-root", type=Path, default=OUTPUTS / "step58_individual_bottleneck")
    parser.add_argument("--variant")
    parser.add_argument("--texture-crops", action="store_true",
                        help="On half the training GOPs choose the more textured of two shared random crops")
    parser.add_argument("--full-frame", action="store_true",
                        help="Resize entire frames with aspect ratio preserved; exclude padding from loss and PSNR")
    args, step_args = parser.parse_known_args()
    if args.texture_crops and args.mode != "train":
        parser.error("--texture-crops is only available for training")
    if args.texture_crops and args.full_frame:
        parser.error("--texture-crops cannot be combined with --full-frame")
    if args.full_reds_root and (args.train_subset or args.evaluation_subset or args.texture_crops):
        parser.error("--full-reds-root cannot be combined with subset or texture-crop options")
    if args.warm_start:
        if args.mode != "train" or not args.variant or args.variant == "all":
            parser.error("--warm-start requires train with a single --variant")
        if args.init_checkpoint:
            parser.error("--warm-start and --init-checkpoint are mutually exclusive")
    root = args.project.resolve()
    sys.path[:0] = [str(root / "tools"), str(root / "step")]
    runner = importlib.import_module("stage1_codec")
    runner.VARIANTS["spatial72"] = (72, 8)
    importlib.import_module("grid16_codec").register(runner)
    spatial32_codec.register(runner)
    if args.warm_start:
        def initialize_weights(model, checkpoint):
            if checkpoint.get("format") != "individual_bottleneck_v1":
                raise ValueError("--warm-start requires a Step58 checkpoint")
            source = checkpoint.get("variant")
            state = checkpoint["model"]
            if (source, args.variant) == (spatial32_codec.NAME, spatial32_codec.WIDE_NAME):
                state = spatial32_codec.expand_c32_weights(model, state)
            elif source != args.variant:
                raise ValueError("--warm-start variants must match or expand spatial32c32 to spatial32c64")
            model.load_state_dict(state, strict=True)

        runner.initialize_trunk = initialize_weights
        step_args += ["--init-checkpoint", str(checkpoint_path(args.warm_start))]
    elif args.init_checkpoint:
        step_args += ["--init-checkpoint", str(checkpoint_path(args.init_checkpoint))]
    for checkpoint in args.checkpoint:
        step_args += ["--checkpoint", str(checkpoint_path(checkpoint))]
    step_args += ["--output-root", str(output_directory(args.output_root))]
    if args.variant:
        step_args += ["--variant", args.variant]
    dataset_type = importlib.import_module("46_reds_multivideo_ablation").DeterministicCropDataset

    def datasets(options):
        if args.full_reds_root:
            train = None
            if args.mode == "train":
                train = open_full_archive(dataset_type, args.full_reds_root / "train_sharp.zip", "train",
                                          full_frame=args.full_frame, sequence_limit=options.train_sequences,
                                          gops_per_sequence=options.train_gops_per_sequence)
                train.crop_seed = options.seed
            val = open_full_archive(dataset_type, args.full_reds_root / "val_sharp.zip", "val",
                                    full_frame=args.full_frame, sequence_limit=options.val_sequences)
            return train, val, {
                "protocol": "Official REDS Sharp train/validation source split",
                "full_frame": args.full_frame,
                "train": train.description() if train is not None else None,
                "validation": val.description(),
            }
        if options.train_gops_per_sequence != 25:
            parser.error("--train-gops-per-sequence requires --full-reds-root in this wrapper")
        train = None
        if args.mode == "train":
            sources = args.train_subset or [HERE / "train_24x8"]
            datasets = [open_subset(dataset_type, source / "sharp_subset.zip", source / "manifest.json",
                                    "train", texture_crops=args.texture_crops,
                                    full_frame=args.full_frame) for source in sources]
            for index, dataset in enumerate(datasets):
                dataset.crop_seed = options.seed + 100_003 * index
            train = datasets[0] if len(datasets) == 1 else TrainingMix(datasets)
        if args.evaluation_subset:
            val_archive = args.evaluation_subset / "sharp_subset.zip"
            val_manifest = args.evaluation_subset / "manifest.json"
        else:
            val_archive = HERE / "val_sharp_subset.zip"
            val_manifest = HERE / "subset_manifest.json"
        val = open_subset(dataset_type, val_archive, val_manifest, "val", full_frame=args.full_frame)
        return train, val, {
            "protocol": "CRC-verified REDS Sharp subsets, official disjoint train/val source sequences",
            "full_frame": args.full_frame,
            "train": train.description() if train is not None else None,
            "validation": val.description(),
        }

    runner.get_datasets = datasets
    sys.argv = [str(root / "tools/stage1_codec.py"), args.mode, "--project-root", str(root),
                "--reds-root", str(args.full_reds_root or HERE), *step_args]
    runner.main()


if __name__ == "__main__":
    main()

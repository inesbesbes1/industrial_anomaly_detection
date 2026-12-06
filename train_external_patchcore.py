
from pathlib import Path

from anomalib.data import Folder
from anomalib.engine import Engine
from anomalib.models import Patchcore

ROOT = Path("external_dataset")
OUTPUT = Path("external_models")

CATEGORIES = ["bottle", "cable", "transistor", "leather"]

OUTPUT.mkdir(parents=True, exist_ok=True)

for category in CATEGORIES:

    print(f"\n{'=' * 55}")
    print(f"TRAINING PATCHCORE: {category.upper()}")
    print(f"{'=' * 55}")

    datamodule = Folder(
        name=f"external_{category}",
        root=ROOT / category,
        normal_dir="train/good",
        abnormal_dir="test/anomaly",
        normal_test_dir="test/good",
        normal_split_ratio=0,
        test_split_mode="from_dir",
        val_split_mode="same_as_test",
        val_split_ratio=0.5,
        extensions=[".jpg", ".jpeg", ".png", ".webp"],
        train_batch_size=4,
        eval_batch_size=4,
        num_workers=0,
        seed=42,
    )

    model = Patchcore(
        backbone="wide_resnet50_2",
        layers=["layer2", "layer3"],
        pre_trained=True,
        coreset_sampling_ratio=0.1,
        num_neighbors=9,
    )

    run_dir = OUTPUT / category
    run_dir.mkdir(parents=True, exist_ok=True)

    engine = Engine(
        default_root_dir=str(run_dir),
    )

    engine.train(
        datamodule=datamodule,
        model=model,
    )

    checkpoint_path = run_dir / f"patchcore_{category}.ckpt"

    engine.trainer.save_checkpoint(str(checkpoint_path))

    print(f"Saved checkpoint: {checkpoint_path}")

print("\nALL FOUR PATCHCORE MODELS TRAINED SUCCESSFULLY.")

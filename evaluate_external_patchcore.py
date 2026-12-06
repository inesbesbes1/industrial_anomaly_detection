
from pathlib import Path
import csv

from anomalib.data import Folder
from anomalib.engine import Engine
from anomalib.models import Patchcore

ROOT = Path("external_dataset")
MODEL_ROOT = Path("external_models")
REPORT_DIR = Path("external_evaluation")

CATEGORIES = ["bottle", "cable", "transistor", "leather"]

REPORT_DIR.mkdir(parents=True, exist_ok=True)

results = []

for category in CATEGORIES:

    print(f"\n{'=' * 55}")
    print(f"EVALUATING: {category.upper()}")
    print(f"{'=' * 55}")

    checkpoint = (
        MODEL_ROOT / category / f"patchcore_{category}.ckpt"
    )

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

    engine = Engine(
        default_root_dir=str(REPORT_DIR / category)
    )

    metrics = engine.test(
        model=model,
        datamodule=datamodule,
        ckpt_path=str(checkpoint),
    )

    for metric_group in metrics:
        for metric_name, metric_value in metric_group.items():
            results.append({
                "Category": category,
                "Metric": metric_name,
                "Value": float(metric_value),
            })
            print(f"{metric_name}: {metric_value}")

    print(f"\nFinished: {category}")

csv_path = REPORT_DIR / "external_metrics.csv"

with csv_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["Category", "Metric", "Value"],
    )
    writer.writeheader()
    writer.writerows(results)

print("\nALL CATEGORIES EVALUATED.")
print(f"Metrics report saved to: {csv_path}")

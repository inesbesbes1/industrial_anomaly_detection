
from pathlib import Path
from detection.predict import predict

ROOT = Path("external_dataset/transistor/test")

for label in ("good", "anomaly"):
    folder = ROOT / label
    print(f"\n{'=' * 15} {label.upper()} {'=' * 15}")

    for image_path in sorted(folder.iterdir()):
        if image_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            continue

        result = predict(
            str(image_path),
            category="transistor",
            model_source="external"
        )

        print(
            f"{image_path.name} | "
            f"score={result['raw_score']:.4f} | "
            f"threshold={result['raw_threshold']:.4f} | "
            f"status={result['status']} | "
            f"in_domain={result['in_domain']}"
        )

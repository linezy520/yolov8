"""Train v26 with the revalidation training settings (YAML initialization)."""
import argparse
from pathlib import Path

from ultralytics import YOLO
from source_model import SourceV26Trainer

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Dataset YAML with an absolute path to the extracted dataset.")
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", type=Path, default=Path("runs"))
    parser.add_argument("--name", default="v26")
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"Missing data YAML: {args.data}")
    model = YOLO(str(ROOT / "yolov8s-wavelet.yaml"))
    model.train(
        trainer=SourceV26Trainer, data=str(args.data.resolve()),
        epochs=200, batch=16, imgsz=768, optimizer="AdamW", cos_lr=True,
        lr0=0.001, lrf=0.01, weight_decay=0.01, warmup_epochs=5.0,
        pretrained=True, mosaic=1.0, close_mosaic=50, mixup=0.0,
        scale=0.3, translate=0.05, erasing=0.2,
        hsv_h=0.005, hsv_s=0.3, hsv_v=0.2,
        degrees=0.0, shear=0.0, perspective=0.0, fliplr=0.5, flipud=0.0,
        project=str(args.project.resolve()), name=args.name,
        exist_ok=False, device=args.device, workers=4, amp=True, seed=42,
        deterministic=True, val=True, plots=False, save=True, save_period=20,
    )


if __name__ == "__main__":
    main()

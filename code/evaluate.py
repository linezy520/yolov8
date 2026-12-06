"""Evaluate the released v26 checkpoint on the test split of a specified dataset."""
import argparse
from pathlib import Path

from ultralytics import YOLO
from source_model import SourceV26Model
from Next_Stage_Sprint.dwt_filter import DWTFilterStem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    if not args.weights.is_file() or not args.data.is_file():
        parser.error("Supply existing local weights and data YAML.")
    model = YOLO(str(args.weights.resolve()))
    if not isinstance(model.model, SourceV26Model) or not isinstance(model.model.model[0], DWTFilterStem):
        raise ValueError("The supplied checkpoint is not a v26 detector with the wavelet stem.")
    result = model.val(data=str(args.data.resolve()), split="test", imgsz=768, batch=16,
                       device=args.device, conf=0.001, iou=0.7, max_det=300,
                       half=False, augment=False, plots=False)
    print(f"mAP50={result.box.map50:.6f}  mAP50-95={result.box.map:.6f}")


if __name__ == "__main__":
    main()

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

from .models import CHARACTER_READER, REPOSITORY_ROOT

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, help="Use a local model file")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPOSITORY_ROOT / "plate-char-reader" / "outputs" / "character_predictions.jpg",
    )
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    if not args.image.is_file():
        raise FileNotFoundError(f"Image not found: {args.image}")
    model = YOLO(CHARACTER_READER.resolve(args.model), task="detect")
    result = model.predict(args.image, conf=args.conf, verbose=False)[0]
    annotated = result.plot()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), annotated):
        raise OSError(f"Could not save output image: {args.output}")

    print(f"Annotated prediction saved to: {args.output}")
    if args.show:
        cv2.imshow("Detected plate characters", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

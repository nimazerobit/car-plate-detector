from dataclasses import dataclass
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ModelFiles:
    run_name: str
    inference_file: str

    @property
    def weights_dir(self) -> Path:
        return REPOSITORY_ROOT / "runs" / "detect" / self.run_name / "weights"

    def resolve(self, override: Path | None) -> Path:
        model = override if override is not None else self.weights_dir / self.inference_file
        if not model.is_file():
            raise FileNotFoundError(
                f"Model not found: {model}. Use the weights included in the "
                "repository or pass a local model file with --model."
            )
        return model


PLATE_DETECTOR = ModelFiles("license_plate_yolo", "best.onnx")
CHARACTER_READER = ModelFiles("plate_character_yolo", "best.pt")

from dataclasses import dataclass
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
HUB_REPO_ID = "nimazerobit/iranian-license-plate-yolo26"


@dataclass(frozen=True)
class ModelFiles:
    run_name: str
    hub_directory: str
    inference_file: str

    @property
    def weights_dir(self) -> Path:
        return REPOSITORY_ROOT / "runs" / "detect" / self.run_name / "weights"

    def resolve(self, override: Path | None) -> Path:
        if override is not None:
            if not override.is_file():
                raise FileNotFoundError(f"Model not found: {override}")
            return override

        local_file = self.weights_dir / self.inference_file
        if local_file.is_file():
            return local_file

        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

        hub_file = f"{self.hub_directory}/{self.inference_file}"
        try:
            return Path(hf_hub_download(repo_id=HUB_REPO_ID, filename=hub_file))
        except (HfHubHTTPError, LocalEntryNotFoundError) as exc:
            raise FileNotFoundError(
                f"Could not load {hub_file} from {HUB_REPO_ID}. "
                f"Check Hub availability, place the weights at {local_file}, "
                "or pass a local checkpoint with --model."
            ) from exc


PLATE_DETECTOR = ModelFiles("license_plate_yolo", "plate_detector", "best.onnx")
CHARACTER_READER = ModelFiles("plate_character_yolo", "plate_character_yolo", "best.pt")

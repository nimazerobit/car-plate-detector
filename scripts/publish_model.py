from plate_recognition.models import CHARACTER_READER, HUB_REPO_ID, PLATE_DETECTOR, REPOSITORY_ROOT


def main() -> None:
    files = {
        f"{model.hub_directory}/{name}": model.weights_dir / name
        for model in (PLATE_DETECTOR, CHARACTER_READER)
        for name in ("best.pt", "best.onnx")
    }
    files["README.md"] = REPOSITORY_ROOT / "hf-model" / "README.md"
    for path in files.values():
        if not path.is_file():
            raise SystemExit(
                f"Missing file: {path}. See the project README for training and export steps."
            )

    from huggingface_hub import CommitOperationAdd, HfApi

    commit = HfApi().create_commit(
        repo_id=HUB_REPO_ID,
        repo_type="model",
        operations=[
            CommitOperationAdd(path_or_fileobj=path, path_in_repo=hub_path)
            for hub_path, path in files.items()
        ],
        commit_message="Publish Iranian license plate models and model card",
    )
    print(f"Published model files: {commit.commit_url}")


if __name__ == "__main__":
    main()

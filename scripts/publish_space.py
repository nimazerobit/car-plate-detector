from plate_recognition.models import CHARACTER_READER, HUB_REPO_ID, REPOSITORY_ROOT


def main() -> None:
    from dotenv import dotenv_values
    from huggingface_hub import HfApi

    api = HfApi(token=dotenv_values(REPOSITORY_ROOT / ".env").get("HF_API_KEY"))
    char_model = f"{CHARACTER_READER.hub_directory}/best.onnx"
    if not api.file_exists(repo_id=HUB_REPO_ID, filename=char_model, repo_type="model"):
        raise SystemExit("Publish the model weights first with python -m scripts.publish_model.")

    commit = api.upload_folder(
        folder_path=REPOSITORY_ROOT / "hf-space",
        repo_id="nimazerobit/iranian-license-plate-webassembly",
        repo_type="space",
        commit_message="Update the browser demo",
    )
    print(f"Published browser demo: {commit.commit_url}")


if __name__ == "__main__":
    main()

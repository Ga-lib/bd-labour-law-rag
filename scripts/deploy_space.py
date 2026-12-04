"""Deploy the demo to a Hugging Face Space (run by .github/workflows/deploy-space.yml).

Creates the Space if needed, stores the Groq key as a Space secret (never in the files),
and uploads only what the Docker build needs, with space/README.md as the Space's card.

Env: HF_TOKEN (write access), GROQ_API_KEY. Optional: SPACE_NAME (default bd-labour-law-rag).
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
FILES = ["pyproject.toml", "uv.lock", "data/README.md", "LICENSE"]
DIRS = ["src", "scripts"]


def stage(dest: Path) -> None:
    for f in FILES:
        (dest / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, dest / f)
    for d in DIRS:
        shutil.copytree(ROOT / d, dest / d, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(ROOT / "space/Dockerfile", dest / "Dockerfile")
    shutil.copy2(ROOT / "space/README.md", dest / "README.md")


def main() -> None:
    api = HfApi(token=os.environ["HF_TOKEN"])
    user = api.whoami()["name"]
    repo_id = f"{user}/{os.environ.get('SPACE_NAME', 'bd-labour-law-rag')}"
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)
    api.add_space_secret(repo_id, "GROQ_API_KEY", os.environ["GROQ_API_KEY"])
    with tempfile.TemporaryDirectory() as tmp:
        stage(Path(tmp))
        api.upload_folder(folder_path=tmp, repo_id=repo_id, repo_type="space",
                          commit_message=f"Deploy {os.environ.get('GITHUB_SHA', 'local')[:7]}",
                          delete_patterns=["*"])  # fmt: skip
    subdomain = repo_id.replace("/", "-").replace("_", "-").lower()
    print(f"SPACE_URL=https://huggingface.co/spaces/{repo_id}")
    print(f"APP_URL=https://{subdomain}.hf.space")
    if out := os.environ.get("GITHUB_OUTPUT"):
        with open(out, "a") as f:
            f.write(f"space_url=https://huggingface.co/spaces/{repo_id}\n")
            f.write(f"app_url=https://{subdomain}.hf.space\n")


if __name__ == "__main__":
    main()

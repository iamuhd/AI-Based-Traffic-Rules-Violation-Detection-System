"""Set up the Kaggle API for Task 3 (Windows / Linux / Mac / Colab).

One-time manual step (only you can do this): log in to kaggle.com,
open Settings -> API -> Create New Token. A file named kaggle.json
downloads to your computer. Then run:

    python -m scripts.setup_kaggle_api              # find + install token, test API
    python -m scripts.setup_kaggle_api --download   # also download BDD100K (YOLO)

This script finds kaggle.json (Downloads folder, current folder, or
--token path), checks it, copies it to ~/.kaggle/kaggle.json, and
tests the Kaggle API. The secret key inside kaggle.json is NEVER
printed. Never send kaggle.json to anyone, never put it in chat,
and never commit it to GitHub -- it is like your password.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_DATASET = "ahmedsa321/bd100k-yolo-conveted"  # BDD100K, YOLO format
DEFAULT_SEARCH = "bdd100k"


class KaggleSetupError(Exception):
    """Setup problem with a clear message for the user (no secrets)."""


def candidate_token_paths(home: Path, cwd: Path) -> list[Path]:
    """Places kaggle.json usually is, in the order we check them."""
    return [
        home / "Downloads" / "kaggle.json",
        cwd / "kaggle.json",
        Path("/content/kaggle.json"),  # Google Colab upload folder
        home / ".kaggle" / "kaggle.json",  # already installed
    ]


def find_token(
    explicit: str | Path | None = None,
    home: Path | None = None,
    cwd: Path | None = None,
) -> Path:
    """Find kaggle.json or raise KaggleSetupError with exact next steps."""
    home = Path(home) if home is not None else Path.home()
    cwd = Path(cwd) if cwd is not None else Path.cwd()
    if explicit:
        path = Path(explicit).expanduser()
        if path.is_file():
            return path
        raise KaggleSetupError(
            f"Token file nahi mili: {path}\n"
            "Sahi path do, maslan: python -m scripts.setup_kaggle_api --token "
            "C:\\Users\\YourName\\Downloads\\kaggle.json"
        )
    for path in candidate_token_paths(home, cwd):
        if path.is_file():
            return path
    raise KaggleSetupError(
        "kaggle.json nahi mili. Pehle ye manual step karo (sirf tum kar sakte ho):\n"
        "  1. kaggle.com par login karo\n"
        "  2. Profile picture -> Settings -> API -> Create New Token\n"
        "  3. kaggle.json file download ho jayegi (Downloads folder mein)\n"
        "  4. Phir dobara chalao: python -m scripts.setup_kaggle_api\n"
        "Note: kaggle.json password jaisi hai. Kisi ko mat bhejna, "
        "chat mein mat dalna, GitHub par mat charhana."
    )


def validate_token_file(path: Path) -> str:
    """Check kaggle.json has username+key. Returns username only.

    The key value is never returned, printed, or put in an error message.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise KaggleSetupError(
            f"{path} sahi JSON file nahi hai. Kaggle se naya token download "
            "karke dobara try karo (Settings -> API -> Create New Token)."
        ) from None
    if not isinstance(data, dict):
        raise KaggleSetupError(
            f"{path} ka format ghalat hai. Kaggle se naya token download karo."
        )
    username = data.get("username")
    key = data.get("key")
    if not (isinstance(username, str) and username.strip()):
        raise KaggleSetupError(
            f"{path} mein 'username' missing hai. Ye file Kaggle ki asal "
            "kaggle.json nahi lagti -- naya token download karo."
        )
    if not (isinstance(key, str) and key.strip()):
        raise KaggleSetupError(
            f"{path} mein 'key' missing hai. Ye file Kaggle ki asal "
            "kaggle.json nahi lagti -- naya token download karo."
        )
    return username.strip()


def install_token(src: Path, home: Path | None = None) -> Path:
    """Copy kaggle.json to ~/.kaggle/kaggle.json (chmod 600 on Unix)."""
    home = Path(home) if home is not None else Path.home()
    dest_dir = home / ".kaggle"
    dest = dest_dir / "kaggle.json"
    dest_dir.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        try:
            dest_dir.chmod(0o700)
        except OSError:
            pass
    if Path(src).resolve() != dest.resolve():
        shutil.copyfile(src, dest)
    if os.name != "nt":
        try:
            dest.chmod(0o600)
        except OSError:
            pass
    return dest


def kaggle_cli() -> str | None:
    """Path of the kaggle CLI, or None if the package is not installed."""
    return shutil.which("kaggle")


def _run(command: list[str], runner) -> subprocess.CompletedProcess:
    return runner(command, capture_output=True, text=True)


def _auth_hint(output: str) -> str:
    low = output.lower()
    if any(s in low for s in ("401", "403", "unauthorized", "forbidden")):
        return (
            "\nLagta hai token ghalat ya expire ho gaya hai. Kaggle -> "
            "Settings -> API -> Create New Token se naya kaggle.json "
            "download karke dobara chalao."
        )
    return ""


def test_api(search: str = DEFAULT_SEARCH, runner=subprocess.run) -> bool:
    """Verify the API works by listing datasets. Prints result, no secrets."""
    cli = kaggle_cli()
    if cli is None:
        raise KaggleSetupError(
            "kaggle package install nahi hai. Pehle ye chalao:\n"
            "  pip install -r requirements.txt\n"
            "Phir dobara: python -m scripts.setup_kaggle_api"
        )
    result = _run([cli, "datasets", "list", "-s", search], runner)
    if result.returncode != 0:
        output = (result.stdout or "") + (result.stderr or "")
        raise KaggleSetupError(
            "Kaggle API test fail ho gaya. Internet check karo aur token "
            "dobara verify karo." + _auth_hint(output)
        )
    print(f"Kaggle API chal rahi hai. '{search}' datasets mil gaye:")
    lines = [ln for ln in (result.stdout or "").splitlines() if ln.strip()]
    for line in lines[:6]:
        print("  " + line)
    return True


def build_download_command(
    cli: str, dataset: str, path: str | Path
) -> list[str]:
    return [cli, "datasets", "download", "-d", dataset,
            "-p", str(path), "--unzip"]


def download_dataset(
    dataset: str = DEFAULT_DATASET,
    path: str | Path = "datasets",
    runner=subprocess.run,
) -> Path:
    """Download + unzip a Kaggle dataset (default: BDD100K YOLO, ~6 GB)."""
    cli = kaggle_cli()
    if cli is None:
        raise KaggleSetupError(
            "kaggle package install nahi hai. Pehle ye chalao:\n"
            "  pip install -r requirements.txt"
        )
    dest = Path(path)
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Dataset download ho raha hai: {dataset} -> {dest} "
          "(bara dataset hai, time lagega)")
    result = _run(build_download_command(cli, dataset, dest), runner)
    if result.returncode != 0:
        output = (result.stdout or "") + (result.stderr or "")
        raise KaggleSetupError(
            f"Dataset download fail ho gaya ({dataset}). Dataset ka naam "
            "check karo: owner/dataset-name format hona chahiye."
            + _auth_hint(output)
        )
    print(f"Dataset download ho gaya: {dest}")
    return dest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kaggle API setup for Task 3: token install + test "
                    "(+ optional BDD100K download)."
    )
    parser.add_argument(
        "--token", default=None,
        help="Path to kaggle.json (default: auto-find in Downloads / "
             "current folder / ~/.kaggle).",
    )
    parser.add_argument(
        "--skip-test", action="store_true",
        help="Only install the token, do not test the API.",
    )
    parser.add_argument(
        "--download", action="store_true",
        help="Also download the dataset from Kaggle (~6 GB for BDD100K).",
    )
    parser.add_argument(
        "--dataset", default=DEFAULT_DATASET,
        help=f"Kaggle dataset owner/name (default: {DEFAULT_DATASET}).",
    )
    parser.add_argument(
        "--path", default="datasets",
        help="Folder to download the dataset into (default: datasets).",
    )
    parser.add_argument(
        "--search", default=DEFAULT_SEARCH,
        help=f"Search word for the API test (default: {DEFAULT_SEARCH}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        src = find_token(args.token)
        username = validate_token_file(src)
        dest = install_token(src)
        print(f"Token mil gaya (username: {username}) aur set ho gaya: {dest}")
        if kaggle_cli() is None:
            print("Note: kaggle package abhi install nahi hai. Ye chalao:")
            print("  pip install -r requirements.txt")
            if not args.skip_test or args.download:
                print("Phir dobara: python -m scripts.setup_kaggle_api")
                return 1
            return 0
        if not args.skip_test:
            test_api(args.search)
        if args.download:
            download_dataset(args.dataset, args.path)
    except KaggleSetupError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print("Kaggle API setup mukammal hai.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

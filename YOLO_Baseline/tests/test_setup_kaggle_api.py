"""Tests for scripts.setup_kaggle_api (fake token only, never a real secret)."""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import setup_kaggle_api as kaggle_setup
from scripts.setup_kaggle_api import (
    DEFAULT_DATASET,
    KaggleSetupError,
    build_download_command,
    download_dataset,
    find_token,
    install_token,
    main,
    test_api,
    validate_token_file,
)

FAKE_KEY = "FAKE-SECRET-KEY-DO-NOT-PRINT-12345"


def write_token(path: Path, username="fake_user", key=FAKE_KEY) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"username": username, "key": key}),
                    encoding="utf-8")
    return path


class FakeResult:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


class TestFindToken(unittest.TestCase):
    def test_finds_in_downloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            home, cwd = Path(tmp) / "home", Path(tmp) / "work"
            cwd.mkdir(parents=True)
            token = write_token(home / "Downloads" / "kaggle.json")
            self.assertEqual(find_token(home=home, cwd=cwd), token)

    def test_finds_in_cwd_and_already_installed(self):
        with tempfile.TemporaryDirectory() as tmp:
            home, cwd = Path(tmp) / "home", Path(tmp) / "work"
            home.mkdir(parents=True)
            token = write_token(cwd / "kaggle.json")
            self.assertEqual(find_token(home=home, cwd=cwd), token)
            token.unlink()
            installed = write_token(home / ".kaggle" / "kaggle.json")
            self.assertEqual(find_token(home=home, cwd=cwd), installed)

    def test_explicit_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            token = write_token(Path(tmp) / "my" / "kaggle.json")
            self.assertEqual(find_token(str(token)), token)
            with self.assertRaises(KaggleSetupError):
                find_token(str(Path(tmp) / "missing.json"))

    def test_not_found_gives_exact_steps_without_secret(self):
        with tempfile.TemporaryDirectory() as tmp:
            home, cwd = Path(tmp) / "home", Path(tmp) / "work"
            home.mkdir(parents=True)
            cwd.mkdir(parents=True)
            with self.assertRaises(KaggleSetupError) as ctx:
                find_token(home=home, cwd=cwd)
            msg = str(ctx.exception)
            self.assertIn("Settings", msg)
            self.assertIn("Create New Token", msg)
            self.assertNotIn(FAKE_KEY, msg)


class TestValidateToken(unittest.TestCase):
    def test_valid_returns_username_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            token = write_token(Path(tmp) / "kaggle.json")
            self.assertEqual(validate_token_file(token), "fake_user")

    def test_missing_key_or_username_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "kaggle.json"
            bad.write_text(json.dumps({"username": "fake_user"}),
                           encoding="utf-8")
            with self.assertRaises(KaggleSetupError) as ctx:
                validate_token_file(bad)
            self.assertNotIn(FAKE_KEY, str(ctx.exception))
            bad.write_text(json.dumps({"key": FAKE_KEY}), encoding="utf-8")
            with self.assertRaises(KaggleSetupError) as ctx:
                validate_token_file(bad)
            self.assertNotIn(FAKE_KEY, str(ctx.exception))

    def test_invalid_json_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "kaggle.json"
            bad.write_text("not json " + FAKE_KEY, encoding="utf-8")
            with self.assertRaises(KaggleSetupError) as ctx:
                validate_token_file(bad)
            self.assertNotIn(FAKE_KEY, str(ctx.exception))


class TestInstallToken(unittest.TestCase):
    def test_copies_to_dot_kaggle_with_600_on_unix(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            src = write_token(home / "Downloads" / "kaggle.json")
            dest = install_token(src, home=home)
            self.assertEqual(dest, home / ".kaggle" / "kaggle.json")
            self.assertEqual(json.loads(dest.read_text())["username"],
                             "fake_user")
            if os.name != "nt":
                self.assertEqual(dest.stat().st_mode & 0o777, 0o600)

    def test_already_installed_is_left_in_place(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            src = write_token(home / ".kaggle" / "kaggle.json")
            self.assertEqual(install_token(src, home=home), src)


class TestApiAndDownload(unittest.TestCase):
    def test_test_api_success_prints_no_secret(self):
        calls = []

        def runner(cmd, capture_output, text):
            calls.append(cmd)
            return FakeResult(0, stdout="ref title\nowner/bdd100k BDD100K\n")

        out = io.StringIO()
        with mock.patch.object(kaggle_setup, "kaggle_cli",
                               return_value="kaggle"):
            with redirect_stdout(out):
                self.assertTrue(test_api(runner=runner))
        self.assertEqual(calls[0][1:], ["datasets", "list", "-s", "bdd100k"])
        self.assertNotIn(FAKE_KEY, out.getvalue())

    def test_test_api_auth_error_hint(self):
        def runner(cmd, capture_output, text):
            return FakeResult(1, stderr="401 Unauthorized")

        with mock.patch.object(kaggle_setup, "kaggle_cli",
                               return_value="kaggle"):
            with self.assertRaises(KaggleSetupError) as ctx:
                test_api(runner=runner)
        self.assertIn("Create New Token", str(ctx.exception))
        self.assertNotIn(FAKE_KEY, str(ctx.exception))

    def test_missing_cli_message(self):
        with mock.patch.object(kaggle_setup, "kaggle_cli", return_value=None):
            with self.assertRaises(KaggleSetupError) as ctx:
                test_api(runner=lambda *a, **k: FakeResult())
        self.assertIn("pip install -r requirements.txt", str(ctx.exception))

    def test_download_command_and_no_real_download(self):
        cmd = build_download_command("kaggle", DEFAULT_DATASET, "datasets")
        self.assertEqual(
            cmd,
            ["kaggle", "datasets", "download", "-d", DEFAULT_DATASET,
             "-p", "datasets", "--unzip"],
        )
        calls = []

        def runner(cmd, capture_output, text):
            calls.append(cmd)  # fake runner: nothing is downloaded
            return FakeResult(0)

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(kaggle_setup, "kaggle_cli",
                                   return_value="kaggle"):
                with redirect_stdout(io.StringIO()):
                    dest = download_dataset(path=Path(tmp) / "datasets",
                                            runner=runner)
            self.assertTrue(dest.is_dir())
        self.assertEqual(calls[0][3], "-d")
        self.assertEqual(calls[0][4], DEFAULT_DATASET)


class TestMain(unittest.TestCase):
    def test_main_skip_test_never_prints_secret(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            token = write_token(home / "Downloads" / "kaggle.json")
            out, err = io.StringIO(), io.StringIO()
            with mock.patch.object(Path, "home", return_value=home), \
                    mock.patch.object(kaggle_setup, "kaggle_cli",
                                      return_value="kaggle"):
                with redirect_stdout(out), redirect_stderr(err):
                    code = main(["--token", str(token), "--skip-test"])
            self.assertEqual(code, 0)
            self.assertTrue((home / ".kaggle" / "kaggle.json").is_file())
            self.assertNotIn(FAKE_KEY, out.getvalue() + err.getvalue())
            self.assertIn("fake_user", out.getvalue())


if __name__ == "__main__":
    unittest.main()

"""Tests for reprojob.fetch (configurable Git data refs and stale-file cleanup)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from reprojob import fetch as fetch_mod
from reprojob import run as run_mod
from reprojob.config import ConfigError
from tests._helpers import as_lock_match, git, make_repo, toy_job


class FetchDataTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        patcher = as_lock_match(True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _remote_with_data(self, branch: str = "sample-data") -> tuple[Path, str]:
        remote = self.tmp / f"remote-{branch}"
        remote.mkdir()
        git(remote, "init", "-q")
        (remote / "data").mkdir()
        (remote / "data" / "x.csv").write_text("1,2\n", encoding="utf-8")
        git(remote, "add", "-A")
        git(remote, "commit", "-q", "-m", "initial data")
        git(remote, "branch", "-M", branch)
        return remote, git(remote, "rev-parse", "HEAD").strip()

    def test_only_configured_branches_are_accepted(self) -> None:
        cfg_toml = '[data]\nallowed_branches = ["sample-data"]\n'
        root = make_repo(
            self.tmp,
            {
                "bad": toy_job(data_branches=["main"]),
                "ok": toy_job(data_branches=["sample-data"]),
            },
            config_toml=cfg_toml,
        )
        cfg = run_mod.load_config(root)
        with self.assertRaises(run_mod.JobError):
            run_mod.load_job("bad", root / "jobs", config=cfg)
        spec, _ = run_mod.load_job("ok", root / "jobs", config=cfg)
        self.assertEqual(spec["data_branches"], ["sample-data"])
        with self.assertRaises(run_mod.JobError):  # never fetched: run refuses
            run_mod.run("ok", root, self.tmp / "out")

    def test_fetch_mount_and_manifest(self) -> None:
        script = (
            'import pathlib; print(pathlib.Path("../../data-in/sample-data/data/x.csv")'
            ".read_text())"
        )
        job = toy_job(data_branches=["sample-data"], command=["{python}", "-c", script])
        del job["expect_stdout"]
        cfg_toml = '[data]\nallowed_branches = ["sample-data"]\n'
        root = make_repo(self.tmp, {"d": job}, config_toml=cfg_toml)
        remote, commit = self._remote_with_data("sample-data")
        git(root, "remote", "add", "origin", str(remote))

        got = fetch_mod.fetch("d", root)
        self.assertEqual(got, {"sample-data": commit})
        out = self.tmp / "out"
        self.assertEqual(run_mod.run("d", root, out), 0)
        m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(m["data_branches"], {"sample-data": commit})
        self.assertEqual((out / "stdout.txt").read_text(encoding="utf-8").strip(), "1,2")
        self.assertEqual(m["results"], [])

    def test_fetch_removes_stale_files_on_refetch(self) -> None:
        """Re-fetching a data branch removes deleted and renamed files."""
        job = toy_job(data_branches=["sample-data"])
        del job["expect_stdout"]
        cfg_toml = '[data]\nallowed_branches = ["sample-data"]\n'
        root = make_repo(self.tmp, {"d": job}, config_toml=cfg_toml)

        remote = self.tmp / "remote-stale"
        remote.mkdir()
        git(remote, "init", "-q")
        (remote / "old.csv").write_text("old\n", encoding="utf-8")
        git(remote, "add", "-A")
        git(remote, "commit", "-q", "-m", "v1 with old.csv")
        git(remote, "branch", "-M", "sample-data")
        git(root, "remote", "add", "origin", str(remote))

        fetch_mod.fetch("d", root)
        dst = root / "data-in" / "sample-data"
        self.assertEqual(sorted(p.name for p in dst.iterdir()), [".reprojob-commit", "old.csv"])

        # Delete old.csv and add new.csv on the remote data branch
        (remote / "old.csv").unlink()
        (remote / "new.csv").write_text("new\n", encoding="utf-8")
        git(remote, "add", "-A")
        git(remote, "commit", "-q", "-m", "v2 replace old.csv with new.csv")
        commit_v2 = git(remote, "rev-parse", "HEAD").strip()

        got = fetch_mod.fetch("d", root)
        self.assertEqual(got, {"sample-data": commit_v2})
        self.assertEqual(sorted(p.name for p in dst.iterdir()), [".reprojob-commit", "new.csv"])
        self.assertFalse((dst / "old.csv").exists())

    def test_fetch_configurable_refs_and_ref_prefix(self) -> None:
        """Verify custom remote ref mapping (e.g. tags) and custom local ref_prefix."""
        job = toy_job(data_branches=["release-v1"])
        del job["expect_stdout"]
        cfg_toml = (
            "[data]\n"
            'ref_prefix = "refs/custom-data"\n'
            'remote = "upstream"\n'
            "[data.refs]\n"
            'release-v1 = "refs/tags/data-v1"\n'
        )
        root = make_repo(self.tmp, {"d": job}, config_toml=cfg_toml)
        remote, commit = self._remote_with_data("main")
        git(remote, "tag", "data-v1")
        git(root, "remote", "add", "upstream", str(remote))

        got = fetch_mod.fetch("d", root)
        self.assertEqual(got, {"release-v1": commit})
        resolved = git(root, "rev-parse", "refs/custom-data/release-v1").strip()
        self.assertEqual(resolved, commit)
        self.assertTrue((root / "data-in" / "release-v1" / "data" / "x.csv").is_file())

    def test_remote_option_injection_rejected(self) -> None:
        """Leading '-' in remote is rejected in config and fetch CLI."""
        job = toy_job(data_branches=["b1"])
        del job["expect_stdout"]
        cfg_toml = '[data]\nallowed_branches = ["b1"]\n'
        root = make_repo(self.tmp, {"d": job}, config_toml=cfg_toml)
        marker = self.tmp / "pwned"
        rc = fetch_mod.main(
            ["d", "--root", str(root), f"--remote=--upload-pack=touch {marker}"]
        )
        self.assertEqual(rc, 2)
        self.assertFalse(marker.exists())

        (root / "reprojob.toml").write_text(
            f'[data]\nallowed_branches = ["b1"]\nremote = "--upload-pack=touch {marker}"\n',
            encoding="utf-8",
        )
        with self.assertRaises(ConfigError):
            run_mod.load_config(root)
        self.assertEqual(fetch_mod.main(["d", "--root", str(root)]), 2)
        self.assertFalse(marker.exists())

    def test_fetch_rejects_external_symlink_cleanly(self) -> None:
        """External symlink in data branch fails with JobError / exit 2."""
        job = toy_job(data_branches=["b1"])
        del job["expect_stdout"]
        cfg_toml = '[data]\nallowed_branches = ["b1"]\n'
        root = make_repo(self.tmp, {"d": job}, config_toml=cfg_toml)

        remote = self.tmp / "remote-sym"
        remote.mkdir()
        git(remote, "init", "-q")
        (remote / "leak").symlink_to("/etc/passwd")
        git(remote, "add", "-A")
        git(remote, "commit", "-q", "-m", "symlink")
        git(remote, "branch", "-M", "b1")
        git(root, "remote", "add", "origin", str(remote))

        with self.assertRaises(run_mod.JobError):
            fetch_mod.fetch("d", root)
        res = subprocess.run(
            [sys.executable, "-m", "reprojob", "fetch", "d", "--root", str(root)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 2)
        self.assertNotIn("Traceback", res.stderr)

    def test_git_env_preserves_existing_git_config(self) -> None:
        """_git_env appends token config instead of overwriting GIT_CONFIG_*."""
        with mock.patch.dict(
            os.environ,
            {
                "GIT_CONFIG_COUNT": "1",
                "GIT_CONFIG_KEY_0": "safe.directory",
                "GIT_CONFIG_VALUE_0": "*",
            },
            clear=False,
        ):
            env = fetch_mod._git_env("tok123")
        self.assertEqual(env["GIT_CONFIG_COUNT"], "2")
        self.assertEqual(env["GIT_CONFIG_KEY_0"], "safe.directory")
        self.assertEqual(env["GIT_CONFIG_VALUE_0"], "*")
        self.assertEqual(env["GIT_CONFIG_KEY_1"], "http.https://github.com/.extraheader")
        self.assertIn("AUTHORIZATION: basic ", env["GIT_CONFIG_VALUE_1"])

    def test_fetch_archives_resolved_commit_sha_not_ref(self) -> None:
        """Fetch passes the resolved 40-hex commit SHA to git archive and writes inventory."""
        job = toy_job(data_branches=["sample-data"])
        del job["expect_stdout"]
        cfg_toml = '[data]\nallowed_branches = ["sample-data"]\n'
        root = make_repo(self.tmp, {"d": job}, config_toml=cfg_toml)
        remote, commit = self._remote_with_data("sample-data")
        git(root, "remote", "add", "origin", str(remote))

        archive_cmds: list[list[str]] = []
        real_popen = subprocess.Popen

        def spy_popen(cmd: list[str], *args: object, **kwargs: object) -> subprocess.Popen[bytes]:
            if "archive" in cmd:
                archive_cmds.append(list(cmd))
            return real_popen(cmd, *args, **kwargs)  # type: ignore[arg-type]

        with mock.patch("reprojob.fetch.subprocess.Popen", side_effect=spy_popen):
            got = fetch_mod.fetch("d", root)

        self.assertEqual(got, {"sample-data": commit})
        self.assertEqual(len(archive_cmds), 1)
        self.assertEqual(archive_cmds[0][-1], commit)
        inv_path = run_mod.data_inventory_path(root / "data-in", "sample-data")
        self.assertTrue(inv_path.is_file())
        inv = json.loads(inv_path.read_text(encoding="utf-8"))
        self.assertEqual(inv["commit"], commit)
        self.assertIn("data/x.csv", inv["files"])


    def test_fetch_reports_git_stderr(self) -> None:
        root = make_repo(
            self.tmp,
            {"d": toy_job(data_branches=["b1"])},
            config_toml='[data]\nallowed_branches = ["b1"]\n',
        )
        with mock.patch(
            "reprojob.fetch.subprocess.run",
            side_effect=subprocess.CalledProcessError(
                128, ["git", "fetch"], stderr="fatal: remote unavailable"
            ),
        ):
            with self.assertRaisesRegex(run_mod.JobError, "remote unavailable"):
                fetch_mod.fetch("d", root)

    def test_fetch_reports_git_timeout(self) -> None:
        root = make_repo(
            self.tmp,
            {"d": toy_job(data_branches=["b1"])},
            config_toml='[data]\nallowed_branches = ["b1"]\n',
        )
        with mock.patch(
            "reprojob.fetch.subprocess.run",
            side_effect=subprocess.TimeoutExpired(["git", "fetch"], 1),
        ):
            with self.assertRaisesRegex(run_mod.JobError, "git fetch timed out"):
                fetch_mod.fetch("d", root)

    def test_rev_parse_reports_git_timeout(self) -> None:
        root = make_repo(
            self.tmp,
            {"d": toy_job(data_branches=["b1"])},
            config_toml='[data]\nallowed_branches = ["b1"]\n',
        )
        with mock.patch(
            "reprojob.fetch.subprocess.run",
            side_effect=[
                subprocess.CompletedProcess(["git", "fetch"], 0, stdout="", stderr=""),
                subprocess.TimeoutExpired(["git", "rev-parse"], 1),
            ],
        ):
            with self.assertRaisesRegex(run_mod.JobError, "git rev-parse timed out"):
                fetch_mod.fetch("d", root)

    def test_archive_timeout_cleans_staging(self) -> None:
        data_root = self.tmp / "data-in"
        dst = data_root / "b1"
        real_popen = subprocess.Popen

        def stalled_archive(cmd: list[str], *args: object, **kwargs: object) -> subprocess.Popen[bytes]:
            return real_popen(
                [sys.executable, "-c", "import time; time.sleep(10)"],
                *args, **kwargs,
            )  # type: ignore[arg-type]

        with (
            mock.patch("reprojob.fetch.subprocess.Popen", side_effect=stalled_archive),
            mock.patch.object(fetch_mod, "_GIT_TIMEOUT_SECONDS", 0.1),
            self.assertRaisesRegex(run_mod.JobError, "git archive timed out"),
        ):
            fetch_mod._extract_archive_atomically(self.tmp, data_root, "b1", "a" * 40, dst)
        self.assertFalse(dst.exists())
        self.assertEqual(list(data_root.glob(".b1-tmp-*")), [])

    def test_inventory_failure_rolls_back_fetch(self) -> None:
        """Restore the previous snapshot, or leave the first fetch uninstalled."""
        real_replace = os.replace
        for first_fetch in (True, False):
            with self.subTest(first_fetch=first_fetch):
                work = self.tmp / str(first_fetch)
                branch = f"sample-{int(first_fetch)}"
                root = make_repo(
                    work, {"d": toy_job(data_branches=[branch])},
                    config_toml=f'[data]\nallowed_branches = ["{branch}"]\n',
                )
                remote, old_sha = self._remote_with_data(branch)
                git(root, "remote", "add", "origin", str(remote))
                data_root = root / "data-in"
                dst = data_root / branch
                inv = run_mod.data_inventory_path(data_root, branch)
                old_inv = None
                if not first_fetch:
                    fetch_mod.fetch("d", root)
                    old_inv = inv.read_bytes()
                    (remote / "data" / "x.csv").write_text("3,4\n", encoding="utf-8")
                    git(remote, "commit", "-qam", "next snapshot")

                def fail_inventory(src: Path, dest: Path, inventory: Path = inv) -> None:
                    if dest == inventory:
                        raise PermissionError("injected inventory failure")
                    real_replace(src, dest)

                with (
                    mock.patch.object(fetch_mod.os, "replace", side_effect=fail_inventory),
                    self.assertRaisesRegex(PermissionError, "injected inventory failure"),
                ):
                    fetch_mod.fetch("d", root)

                self.assertEqual(list(data_root.glob(f".{branch}-*")), [])
                if first_fetch:
                    self.assertFalse(dst.exists())
                    self.assertFalse(inv.exists())
                else:
                    self.assertEqual((dst / "data" / "x.csv").read_text(encoding="utf-8"), "1,2\n")
                    self.assertEqual(inv.read_bytes(), old_inv)
                    run_mod.verify_data_inventory(data_root, branch, old_sha)


if __name__ == "__main__":
    unittest.main()

"""Fetch a compute job's read-only Git data branches or refs into ``<data_dir>/<branch>/``.

Each fetched directory is populated by streaming ``git archive`` into a sibling temporary
directory and atomically swapping it into place, ensuring stale files from previous fetches
never survive. The resolved commit SHA is recorded in ``<data_dir>/<branch>/.reprojob-commit``.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from reprojob.config import ConfigError, ReprojobConfig, load_config
from reprojob.run import (
    COMMIT_MARKER,
    GIT_SAFE_OPTIONS,
    JobError,
    compute_data_inventory,
    data_inventory_path,
    git_env,
    load_job,
    resolve_jobs_dir,
    safe_relpath,
    validate_branch_name,
)

_COMMIT_HEX = re.compile(r"^[0-9a-f]{40}$")
_GIT_TIMEOUT_SECONDS = 300


def _git_env(token: str | None) -> dict[str, str]:
    env = git_env()
    if token:
        raw_count = env.get("GIT_CONFIG_COUNT", "0").strip()
        try:
            count = int(raw_count) if raw_count else 0
        except ValueError as exc:
            raise JobError(f"invalid GIT_CONFIG_COUNT {raw_count!r}") from exc
        if count < 0:
            raise JobError(f"invalid GIT_CONFIG_COUNT {raw_count!r}")
        cred = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        env["GIT_CONFIG_COUNT"] = str(count + 1)
        env[f"GIT_CONFIG_KEY_{count}"] = "http.https://github.com/.extraheader"
        env[f"GIT_CONFIG_VALUE_{count}"] = f"AUTHORIZATION: basic {cred}"
    return env


@contextmanager
def _fetch_lock(data_root: Path) -> Iterator[None]:
    """Hold the data root's exclusive update lock until the descriptor closes."""
    data_root.mkdir(parents=True, exist_ok=True)
    path = data_root / ".reprojob-fetch.lock"
    if path.is_symlink():
        raise JobError(f"unsafe symlink at fetch lock {path}")
    fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "r+b") as lock:
        if os.name == "nt":  # pragma: no cover - Windows
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _extract_archive_atomically(
    root: Path,
    data_root: Path,
    branch: str,
    commit: str,
    dst: Path,
) -> None:
    """Stream ``git archive`` for ``commit`` into staging, write inventory, and swap into ``dst``."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{dst.name}-tmp-", dir=dst.parent))
    tmp_inv: Path | None = None
    try:
        # Keep streaming stdout, but use a temporary file for stderr so a
        # full error pipe cannot block git while stdout is being extracted.
        with tempfile.TemporaryFile() as stderr_file, subprocess.Popen(
            ["git", *GIT_SAFE_OPTIONS, "-C", str(root), "archive", "--format=tar", commit],
            stdout=subprocess.PIPE,
            stderr=stderr_file,
            env=git_env(),
        ) as proc:
            assert proc.stdout is not None
            timed_out = threading.Event()

            def kill_on_timeout() -> None:
                if proc.poll() is None:
                    timed_out.set()
                    proc.kill()

            timer = threading.Timer(_GIT_TIMEOUT_SECONDS, kill_on_timeout)
            timer.start()
            tar_err: BaseException | None = None
            try:
                try:
                    with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
                        tf.extractall(staging, filter="data")
                except (tarfile.TarError, OSError) as exc:
                    tar_err = exc
                    proc.kill()
                finally:
                    proc.stdout.close()
                rc = proc.wait()
            finally:
                timer.cancel()
                timer.join()
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
            stderr_file.seek(0)
            stderr_bytes = stderr_file.read()
            if timed_out.is_set():
                raise JobError(f"git archive timed out after {_GIT_TIMEOUT_SECONDS} seconds")
        if tar_err is not None:
            if rc != 0 and stderr_bytes:
                raise JobError(
                    f"git archive failed (exit {rc}): {stderr_bytes.decode(errors='replace').strip()}"
                ) from tar_err
            raise JobError(
                f"unsafe or invalid data archive for {commit}: {tar_err}"
            ) from tar_err
        if rc != 0:
            raise JobError(
                f"git archive failed (exit {rc}): {stderr_bytes.decode(errors='replace').strip()}"
            )
        (staging / COMMIT_MARKER).write_text(commit + "\n", encoding="utf-8")
        inv = compute_data_inventory(staging, branch, commit)
        inv_path = data_inventory_path(data_root, branch)
        if inv_path.parent.is_symlink() or inv_path.is_symlink():
            raise JobError(f"unsafe symlink at data inventory path for {branch!r}")
        inv_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_inv_name = tempfile.mkstemp(prefix=f".{inv_path.stem}-", dir=inv_path.parent)
        tmp_inv = Path(tmp_inv_name)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(inv, indent=1, sort_keys=True) + "\n")

        backup: Path | None = None
        if dst.exists() or dst.is_symlink():
            backup = Path(tempfile.mkdtemp(prefix=f".{dst.name}-old-", dir=dst.parent))
            backup.rmdir()
            dst.rename(backup)
        try:
            staging.rename(dst)
            try:
                os.replace(tmp_inv, inv_path)
            except OSError:
                # A failed atomic replacement leaves the old inventory in place.
                dst.rename(staging)
                raise
            tmp_inv = None
        except OSError:
            if backup is not None:
                backup.rename(dst)
            raise
        if backup is not None:
            if backup.is_dir() and not backup.is_symlink():
                shutil.rmtree(backup, ignore_errors=True)
            else:
                backup.unlink()
    except BaseException:
        if tmp_inv is not None:
            tmp_inv.unlink(missing_ok=True)
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _run_git(args: list[str], action: str, env: dict[str, str]) -> str:
    """Run a bounded Git operation and retain diagnostics on failure."""
    try:
        return subprocess.run(
            args,
            check=True,
            capture_output=True,
            text=True,
            errors="replace",
            env=env,
            timeout=_GIT_TIMEOUT_SECONDS,
        ).stdout
    except subprocess.TimeoutExpired as exc:
        raise JobError(f"git {action} timed out after {_GIT_TIMEOUT_SECONDS} seconds") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or "").strip()
        raise JobError(f"git {action} failed (exit {exc.returncode}): {detail}") from exc


def fetch(
    job: str,
    root: Path,
    *,
    remote: str | None = None,
    config: ReprojobConfig | None = None,
    jobs_dir: Path | None = None,
) -> dict[str, str]:
    """Fetch all data branches declared by ``job`` into ``<root>/<data_dir>/<branch>/``.

    Returns a mapping of ``{branch: commit_sha}``. A job without ``data_branches`` does nothing
    and returns ``{}``.
    """
    cfg = config or load_config(root)
    directory = resolve_jobs_dir(root, cfg, jobs_dir)
    spec, _ = load_job(job, directory, config=cfg)
    if not spec["data_branches"]:
        return {}

    effective_remote = cfg.data.remote if remote is None else remote
    if (
        not isinstance(effective_remote, str)
        or not effective_remote.strip()
        or effective_remote.startswith("-")
    ):
        raise JobError(f"invalid git remote {effective_remote!r}")
    data_dir = safe_relpath(cfg.data.dir, "data.dir")
    data_root = root / data_dir
    ref_prefix = cfg.data.ref_prefix.rstrip("/")
    if not ref_prefix.startswith("refs/"):
        raise JobError(f"data.ref_prefix must start with 'refs/': {cfg.data.ref_prefix!r}")
    token = os.environ.get("REPROJOB_GIT_TOKEN") or os.environ.get("GH_TOKEN")
    env = _git_env(token)

    out: dict[str, str] = {}
    with _fetch_lock(data_root):
        for branch in spec["data_branches"]:
            validate_branch_name(branch, "data_branches")
            remote_ref = cfg.data.refs.get(branch, f"refs/heads/{branch}")
            local_ref = f"{ref_prefix}/{branch}"
            _run_git(
                [
                    "git",
                    *GIT_SAFE_OPTIONS,
                    "-C",
                    str(root),
                    "fetch",
                    "--quiet",
                    "--no-write-fetch-head",
                    "--depth",
                    "1",
                    "--",
                    effective_remote,
                    f"+{remote_ref}:{local_ref}",
                ],
                "fetch",
                env,
            )
            commit = _run_git(
                ["git", *GIT_SAFE_OPTIONS, "-C", str(root), "rev-parse", f"{local_ref}^{{commit}}"],
                "rev-parse",
                env,
            ).strip()
            if not _COMMIT_HEX.fullmatch(commit):
                raise JobError(f"resolved ref {local_ref!r} is not a 40-hex commit SHA: {commit!r}")
            dst = data_root / branch
            _extract_archive_atomically(root, data_root, branch, commit, dst)
            out[branch] = commit
            print(f"{branch}: {commit}")
    return out


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for fetching a job's configured Git data branches."""
    ap = argparse.ArgumentParser(
        prog="reprojob fetch",
        description="Fetch a job's configured read-only Git data branches.",
    )
    ap.add_argument("job", help="job name (<jobs_dir>/<job>.json)")
    ap.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="repository root (default: current directory)",
    )
    ap.add_argument("--jobs-dir", type=Path, help="override jobs directory")
    ap.add_argument("--config", type=Path, help="path to reprojob config file")
    ap.add_argument("--remote", help="override git remote name (default from config: origin)")
    args = ap.parse_args(argv)

    root = args.root.resolve()
    try:
        cfg = load_config(root, args.config)
        fetch(args.job, root, remote=args.remote, config=cfg, jobs_dir=args.jobs_dir)
        return 0
    except (JobError, ConfigError, subprocess.CalledProcessError, OSError) as exc:
        print(f"reprojob fetch: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

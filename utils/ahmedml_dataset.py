from __future__ import annotations

import argparse
import shutil
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable, List, Optional

try:
    import certifi  # type: ignore
except ImportError:
    certifi = None

from config.config import DATASET_FILE_PATTERNS, DEFAULT_DEST_ROOT, HF_BASE_URL, RUN_DIR_TEMPLATE


def _run_dir_name(run: int) -> str:
    return RUN_DIR_TEMPLATE.format(run=run)


def _local_run_dir(dest_root: Path, run: int) -> Path:
    return dest_root / RUN_DIR_TEMPLATE.format(run=run)


def _format_file_name(run: int, file_name: str) -> str:
    return file_name.format(run=run, i=run)


def _remote_file_url(run: int, file_name: str) -> str:
    formatted_name = _format_file_name(run, file_name)
    return f"{HF_BASE_URL}/{_run_dir_name(run)}/{formatted_name}"


def _download_url_to_path(
    url: str,
    dest_path: Path,
    timeout: int = 60,
    retries: int = 3,
    overwrite: bool = False,
) -> Path:
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    if dest_path.exists() and not overwrite:
        return dest_path

    ssl_context = ssl.create_default_context()
    if certifi is not None:
        ssl_context.load_verify_locations(certifi.where())

    last_error: Optional[BaseException] = None
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout, context=ssl_context) as response:
                if response.status != 200:
                    raise urllib.error.HTTPError(
                        url,
                        response.status,
                        response.reason,
                        response.headers,
                        None,
                    )
                with dest_path.open("wb") as out_file:
                    shutil.copyfileobj(response, out_file)
            return dest_path
        except urllib.error.HTTPError as exc:
            last_error = exc
            if 400 <= exc.code < 500:
                break
            time.sleep(2 ** attempt)
        except urllib.error.URLError as exc:
            last_error = exc
            time.sleep(2 ** attempt)

    raise RuntimeError(
        f"Failed to download {url} to {dest_path}: {last_error}"
    ) from last_error


def download_ahmedml_file(
    run: int,
    file_name: str,
    dest_root: Path | str = DEFAULT_DEST_ROOT,
    overwrite: bool = False,
    timeout: int = 60,
    retries: int = 3,
) -> Path:
    """Download a single AhmedML file for one run."""
    dest_root = Path(dest_root)
    local_dir = _local_run_dir(dest_root, run)
    dest_path = local_dir / _format_file_name(run, file_name)
    return _download_url_to_path(
        _remote_file_url(run, file_name),
        dest_path,
        timeout=timeout,
        retries=retries,
        overwrite=overwrite,
    )


def download_ahmedml_files(
    run: int,
    file_names: Iterable[str],
    dest_root: Path | str = DEFAULT_DEST_ROOT,
    overwrite: bool = False,
    timeout: int = 60,
    retries: int = 3,
) -> List[Path]:
    """Download a list of AhmedML files for one run."""
    return [
        download_ahmedml_file(
            run,
            file_name,
            dest_root=dest_root,
            overwrite=overwrite,
            timeout=timeout,
            retries=retries,
        )
        for file_name in file_names
    ]


def download_ahmedml_runs(
    runs: Iterable[int],
    file_names: Iterable[str],
    dest_root: Path | str = DEFAULT_DEST_ROOT,
    overwrite: bool = False,
    timeout: int = 60,
    retries: int = 3,
) -> dict[int, List[Path]]:
    """Download files for multiple AhmedML runs."""
    results: dict[int, List[Path]] = {}
    for run in runs:
        try:
            results[run] = download_ahmedml_files(
                run,
                file_names,
                dest_root=dest_root,
                overwrite=overwrite,
                timeout=timeout,
                retries=retries,
            )
        except Exception as exc:
            print(f"[ahmedml_dataset] failed to download run {run}: {exc}")
            results[run] = []
    return results


def download_ahmedml_boundary_runs(
    n_runs: int,
    dest_root: Path | str = DEFAULT_DEST_ROOT,
    overwrite: bool = False,
    timeout: int = 60,
    retries: int = 3,
) -> List[Optional[Path]]:
    """Download boundary files for AhmedML runs 1..n_runs."""
    results: List[Optional[Path]] = []
    for run in range(1, n_runs + 1):
        try:
            [downloaded_path] = download_ahmedml_files(
                run,
                DATASET_FILE_PATTERNS["boundary"],
                dest_root=dest_root,
                overwrite=overwrite,
                timeout=timeout,
                retries=retries,
            )
            results.append(downloaded_path)
        except Exception as exc:
            results.append(None)
            print(f"[ahmedml_dataset] failed to download run {run}: {exc}")
    return results


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download AhmedML dataset files from Hugging Face into datasets/ahmedml/run_{run}."
    )
    parser.add_argument("--start", type=int, default=1, help="First run to download.")
    parser.add_argument("--end", type=int, default=1, help="Last run to download.")
    parser.add_argument(
        "--group",
        choices=sorted(DATASET_FILE_PATTERNS),
        default="boundary",
        help="Download one of the preset file groups.",
    )
    parser.add_argument(
        "--files",
        nargs="*",
        help="Custom file patterns to download, e.g. boundary_{run}.vtp.",
    )
    parser.add_argument(
        "--dest-root",
        default=str(DEFAULT_DEST_ROOT),
        help="Local destination root directory.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Re-download files even if they already exist.")
    parser.add_argument("--timeout", type=int, default=60, help="HTTP timeout in seconds.")
    parser.add_argument("--retries", type=int, default=3, help="Download retry count.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    patterns = args.files if args.files else DATASET_FILE_PATTERNS[args.group]
    runs = list(range(args.start, args.end + 1))
    downloaded = download_ahmedml_runs(
        runs,
        patterns,
        dest_root=args.dest_root,
        overwrite=args.overwrite,
        timeout=args.timeout,
        retries=args.retries,
    )
    total_files = sum(len(paths) for paths in downloaded.values())
    print(f"Downloaded {total_files} files for runs {runs[0]}..{runs[-1]}.")

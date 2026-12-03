#!/usr/bin/env python
"""Download the external datasets from their repositories, with resume and checksum checks.

Files are discovered through each repository's public API, so nothing here depends on file ids:
    geom         Harvard Dataverse doi:10.7910/DVN/JNGTDF   rdkit_folder.tar.gz (kept packed; convert_geom.py streams it)
    confsolv     Zenodo record 8292520                      full_dataset.zip -> the *.pkl / *.pkl.gz tables are extracted
    hessian_qm9  Figshare article 26363959                  all files; archives are extracted

Layout: <dest>/<dataset>/<file>, extracted content next to it, a `.done` marker per finished file.
Interrupted downloads resume from the partial file (HTTP Range). Re-running skips finished files.
Standard library only.

Usage (LUMI login node, inside tmux or with nohup; downloads can take hours):
    python fetch.py --datasets geom confsolv hessian_qm9 --dest /scratch/<id>/hidra/external_raw
    python fetch.py --datasets geom --list      # show files and sizes, download nothing
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import sys
import tarfile
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from collections.abc import Callable

USER_AGENT = "hidra-fetch/1.0 (research data download)"
CHUNK_BYTES = 8 * 1024 * 1024


@dataclass
class RemoteFile:
    name: str
    url: str
    size: int | None
    md5: str | None


def _get_json(url: str) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def dataverse_files(payload: dict, server: str = "https://dataverse.harvard.edu") -> list[RemoteFile]:
    """Files of a Dataverse dataset API response (`/api/datasets/:persistentId/?persistentId=...`)."""
    files = []
    for entry in payload["data"]["latestVersion"]["files"]:
        data_file = entry["dataFile"]
        checksum = data_file.get("checksum", {})
        md5 = data_file.get("md5") or (checksum.get("value") if checksum.get("type") == "MD5" else None)
        files.append(
            RemoteFile(
                data_file.get("filename") or entry.get("label"),
                f"{server}/api/access/datafile/{data_file['id']}",
                data_file.get("filesize"),
                md5,
            )
        )
    return files


def zenodo_files(payload: dict) -> list[RemoteFile]:
    """Files of a Zenodo record API response (`/api/records/<id>`)."""
    files = []
    for entry in payload["files"]:
        checksum = entry.get("checksum", "")
        md5 = checksum.split(":", 1)[1] if checksum.startswith("md5:") else None
        files.append(RemoteFile(entry["key"], entry["links"]["self"], entry.get("size"), md5))
    return files


def figshare_files(payload: dict) -> list[RemoteFile]:
    """Files of a Figshare article API response (`/v2/articles/<id>`)."""
    return [
        RemoteFile(f["name"], f["download_url"], f.get("size"), f.get("computed_md5") or f.get("supplied_md5") or None)
        for f in payload["files"]
    ]


@dataclass
class Source:
    api_url: str
    parse: Callable[[dict], list[RemoteFile]]
    wanted: list[str] | None  # file names to fetch (None = all)
    extract: Callable[[str, str], None]  # (downloaded file, dataset folder)


def extract_none(path: str, folder: str) -> None:
    """Keep the file packed."""


def extract_tables_from_zip(path: str, folder: str) -> None:
    """Extract only the pandas pickles (ConfSolv tables) from a zip archive."""
    with zipfile.ZipFile(path) as archive:
        members = [m for m in archive.namelist() if m.endswith((".pkl", ".pkl.gz", ".pickle"))]
        if not members:
            raise ValueError(f"{path}: no pickle tables found; members: {archive.namelist()[:20]}")
        for member in members:
            archive.extract(member, folder)
            print(f"    extracted {member}", flush=True)


def extract_any_archive(path: str, folder: str) -> None:
    """Extract zip / tar(.gz) archives completely; leave other files as they are.

    NumPy `.npz` files are zip containers but data, not archives: they stay packed.
    """
    if path.endswith(".npz"):
        return
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            archive.extractall(folder)
    elif tarfile.is_tarfile(path):
        with tarfile.open(path) as archive:
            archive.extractall(folder, filter="data")  # rejects absolute paths, '..' and device files


SOURCES: dict[str, Source] = {
    "geom": Source(
        "https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId=doi:10.7910/DVN/JNGTDF",
        dataverse_files,
        ["rdkit_folder.tar.gz"],
        extract_none,
    ),
    "confsolv": Source("https://zenodo.org/api/records/8292520", zenodo_files, ["full_dataset.zip"], extract_tables_from_zip),
    "hessian_qm9": Source("https://api.figshare.com/v2/articles/26363959", figshare_files, None, extract_any_archive),
}


def md5_of(path: str) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_and_finish(remote: RemoteFile, partial: str, path: str) -> None:
    if remote.size is not None and os.path.getsize(partial) != remote.size:
        raise OSError(f"size {os.path.getsize(partial)} != expected {remote.size}")
    if remote.md5 and md5_of(partial) != remote.md5:
        os.remove(partial)  # corrupt: the next attempt starts from scratch
        raise OSError("MD5 mismatch")
    os.replace(partial, path)


def download(remote: RemoteFile, path: str, retries: int = 5) -> None:
    """Download `remote` to `path`, resuming a partial `path.part`; verify size and MD5 when known.

    Raises:
        IOError: size or checksum mismatch, or the transfer keeps failing, after all retries.
    """
    partial = path + ".part"
    for attempt in range(1, retries + 1):
        try:
            have = os.path.getsize(partial) if os.path.exists(partial) else 0
            if remote.size is not None and have > remote.size:  # stale partial of a different file: restart
                os.remove(partial)
                have = 0
            if remote.size is not None and have == remote.size:
                _verify_and_finish(remote, partial, path)
                return
            headers = {"User-Agent": USER_AGENT}
            if have and remote.url.startswith("http"):
                headers["Range"] = f"bytes={have}-"
            with urllib.request.urlopen(urllib.request.Request(remote.url, headers=headers), timeout=300) as response:
                resumed = getattr(response, "status", 200) == 206  # server honoured the range request
                written = have if resumed else 0
                next_report, start = written + 10**9, time.time()
                with open(partial, "ab" if resumed else "wb") as out:
                    for block in iter(lambda: response.read(CHUNK_BYTES), b""):
                        out.write(block)
                        written += len(block)
                        if written >= next_report:
                            rate = (written - (have if resumed else 0)) / max(time.time() - start, 1e-9) / 1e6
                            print(f"    {written / 1e9:.1f} GB ({rate:.0f} MB/s)", flush=True)
                            next_report += 10**9
            _verify_and_finish(remote, partial, path)
            return
        except (OSError, http.client.HTTPException) as exc:
            print(f"    attempt {attempt}/{retries} failed: {exc}", flush=True)
            if attempt == retries:
                raise OSError(f"{remote.name}: {exc}") from exc
            time.sleep(min(60, 5 * attempt))


def fetch(dataset: str, destination: str, list_only: bool) -> list[RemoteFile]:
    """Discover, download and unpack one dataset; returns its remote file list."""
    source = SOURCES[dataset]
    files = source.parse(_get_json(source.api_url))
    if source.wanted is not None:
        missing = set(source.wanted) - {f.name for f in files}
        if missing:
            raise FileNotFoundError(f"{dataset}: {sorted(missing)} not in {[f.name for f in files]}")
        files = [f for f in files if f.name in source.wanted]
    folder = os.path.join(destination, dataset)
    for remote in files:
        size = f"{remote.size / 1e9:.2f} GB" if remote.size else "size unknown"
        print(f"{dataset}: {remote.name} ({size}, md5 {remote.md5 or 'n/a'})", flush=True)
        if list_only:
            continue
        os.makedirs(folder, exist_ok=True)
        path, marker = os.path.join(folder, remote.name), os.path.join(folder, remote.name + ".done")
        if os.path.exists(marker):
            print("    already done", flush=True)
            continue
        download(remote, path)
        source.extract(path, folder)
        open(marker, "w").close()
    return files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", choices=sorted(SOURCES), default=sorted(SOURCES))
    parser.add_argument("--dest", default=None, help="download root (default $HIDRA_EXTERNAL_RAW)")
    parser.add_argument("--list", action="store_true", help="list files and sizes only")
    args = parser.parse_args(argv)
    destination = args.dest or os.environ.get("HIDRA_EXTERNAL_RAW")
    if not destination and not args.list:
        parser.error("--dest or $HIDRA_EXTERNAL_RAW is required")
    failed = []
    for dataset in args.datasets:
        try:
            fetch(dataset, destination or ".", args.list)
        except Exception as exc:  # noqa: BLE001 - report and continue with the next dataset
            print(f"{dataset}: FAILED: {exc}", flush=True)
            failed.append(dataset)
    if failed:
        sys.exit(f"failed: {failed}")


if __name__ == "__main__":
    main()

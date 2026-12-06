#!/usr/bin/env python3
"""
http_cache.py
===========================================================================
Disk cache shared by every HTTP download of the pipeline (UniProt, EBI Proteins API,
PDBe, RCSB, AlphaFold DB). The same structure used to be downloaded up to 4 times
(create_dataset.py stage 2, compute_feature_graph.py, compute_protein_graph.py,
foldx_features.py) and the same UniProt entry up to 4 times per protein; with the
cache each URL is downloaded once and then read from disk by every script, run and
dataset.

Cache directory: the SENSEBERT_CACHE environment variable, default
~/.cache/sensebert. SENSEBERT_CACHE=off disables the cache (plain downloads).
One gzip file per request, grouped by host. Deleting the directory (or a host
subfolder, e.g. rest.uniprot.org/) forces a fresh download.

What is cached: answers with a status in CACHEABLE_STATUS -- 200 and the definitive
"does not exist" answers (400/404, e.g. no AlphaFold model, no PDB structure, no
variation entry), so those are not asked again on every run either. Transient
failures (network errors, timeouts, 429, 5xx) are never cached: they are retried the
next time, exactly as without the cache.

The cache is a snapshot: a cached UniProt entry is not refreshed when UniProt
changes, which also keeps re-runs and different datasets consistent.

Connections are reused through one requests.Session per thread (keep-alive), so the
ThreadPoolExecutor workers of the scripts do not open a new TLS connection per request.
"""

import gzip
import hashlib
import json
import os
import tempfile
import threading
from pathlib import Path
from urllib.parse import urlsplit

import requests

CACHE_ENV = "SENSEBERT_CACHE"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "sensebert"
CACHEABLE_STATUS = {200, 400, 404}

_local = threading.local()
_stats_lock = threading.Lock()
_stats = {"hits": 0, "downloads": 0}


def cache_dir():
    """Cache directory, or None when SENSEBERT_CACHE disables it."""
    value = os.environ.get(CACHE_ENV, "").strip()
    if value.lower() in {"0", "off", "false", "none", "no"}:
        return None
    return Path(value).expanduser() if value else DEFAULT_CACHE_DIR


def _session():
    session = getattr(_local, "session", None)
    if session is None:
        session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=8, pool_maxsize=8)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        _local.session = session
    return session


class CachedResponse:
    """The subset of requests.Response the pipeline uses, rebuilt from the cache."""

    def __init__(self, status_code, content, url, encoding):
        self.status_code = status_code
        self.content = content
        self.url = url
        self.encoding = encoding or "utf-8"
        self.from_cache = True

    @property
    def ok(self):
        return 200 <= self.status_code < 400

    @property
    def text(self):
        return self.content.decode(self.encoding, errors="replace")

    def json(self):
        return json.loads(self.content)


def _cache_path(root, url, params, headers):
    # Accept is the only header that changes the answer of these APIs (JSON vs other)
    accept = next((v for k, v in (headers or {}).items() if k.lower() == "accept"), None)
    key = json.dumps([url, sorted((params or {}).items()), accept], sort_keys=True, default=str)
    digest = hashlib.sha256(key.encode()).hexdigest()
    host = urlsplit(url).netloc or "other"
    return root / host / digest[:2] / f"{digest}.gz"


def _read(path):
    try:
        with gzip.open(path, "rb") as fh:
            header, _, content = fh.read().partition(b"\n")
        meta = json.loads(header)
        return CachedResponse(meta["status"], content, meta["url"], meta.get("encoding"))
    except (OSError, EOFError, ValueError, KeyError):
        return None  # truncated / corrupt entry: downloaded again and overwritten


def _write(path, response):
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"status": response.status_code, "url": response.url, "encoding": response.encoding}
    # Written to a temporary file and renamed: atomic, so concurrent workers (threads or
    # processes) never read a half-written entry
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb") as fh:
            fh.write(json.dumps(meta).encode() + b"\n" + response.content)
        os.replace(tmp, path)
    except OSError:
        if os.path.exists(tmp):
            os.remove(tmp)


def get(url, params=None, headers=None, timeout=30, **kwargs):
    """Drop-in replacement for requests.get: same arguments and exceptions; the answer
    comes from the cache when there is one (a CachedResponse), else from the network
    (the requests.Response itself), and is stored if its status is cacheable."""
    root = cache_dir()
    path = _cache_path(root, url, params, headers) if root is not None else None
    if path is not None and path.exists():
        cached = _read(path)
        if cached is not None:
            with _stats_lock:
                _stats["hits"] += 1
            return cached

    response = _session().get(url, params=params, headers=headers, timeout=timeout, **kwargs)
    with _stats_lock:
        _stats["downloads"] += 1
    if path is not None and response.status_code in CACHEABLE_STATUS:
        _write(path, response)
    return response


def cache_stats():
    """{'hits': answers read from the cache, 'downloads': answers fetched} in this process."""
    with _stats_lock:
        return dict(_stats)

"""Obtain the frozen CPU verification archive from a GitHub release."""

import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


REPOSITORY = "jchoquelu-tech/rkhs-cnn-paper-audit"
RELEASE_TAG = "v0.1.0"
EVIDENCE_NAME = "Suplemento_Reproducibilidad_RKHS_CNN.zip"
EVIDENCE_SHA256 = "6b6385b3755f5e4ef3b0400e9163bb9084a619a33f63b924d805bc8870dd6846"
EVIDENCE_BYTES = 43_221_099
SECRET_NAME = "GITHUB_TOKEN"
API_ROOT = "https://api.github.com/repos"
RELEASE_DOWNLOAD_HOSTS = frozenset({
    "release-assets.githubusercontent.com",
    "objects.githubusercontent.com",
    "github-releases.githubusercontent.com",
    "github-production-release-asset-2e65be.s3.amazonaws.com",
})


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, new_url):
        return None


def github_token():
    """Get the repository's read-only token from Colab Secrets or the environment."""
    try:
        from google.colab import userdata
    except ImportError:
        token = os.environ.get(SECRET_NAME)
        if token and token.strip():
            return token.strip()
        raise RuntimeError(f"Set {SECRET_NAME} in the local environment or provide the evidence ZIP.") from None

    try:
        token = userdata.get(SECRET_NAME)
    except (userdata.NotebookAccessError, userdata.SecretNotFoundError, userdata.TimeoutException):
        raise RuntimeError(f"Grant this Colab notebook access to the {SECRET_NAME} secret.") from None
    if not token or not token.strip():
        raise RuntimeError(f"The {SECRET_NAME} Colab secret is empty.")
    return token.strip()


def _api_base(repository):
    slug = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?/[A-Za-z0-9_.-]{1,100}"
    if (not isinstance(repository, str) or not re.fullmatch(slug, repository)
            or repository.rsplit("/", 1)[1] in (".", "..")):
        raise ValueError("Use a GitHub repository slug in the form owner/repository.")
    return f"{API_ROOT}/{repository}"


def _response(opener, url, *, api_accept=None, token=None):
    headers = {"User-Agent": "rkhs-cnn-reproducibility"}
    if api_accept is not None:
        headers["X-GitHub-Api-Version"] = "2026-03-10"
        headers["Accept"] = api_accept
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
    try:
        return opener.open(Request(url, headers=headers), timeout=90)
    except HTTPError as error:
        if error.code in (301, 302, 303, 307, 308):
            return error
        code = error.code
        error.close()
        if code in (401, 403, 404):
            hint = ("Check repository access, token permissions, and release availability." if token is not None
                    else "Check public release availability or provide the verified evidence ZIP.")
            raise RuntimeError(f"GitHub returned HTTP {code}. {hint}") from None
        raise RuntimeError(f"GitHub returned HTTP {code} while downloading the evidence.") from None
    except (URLError, OSError, HTTPException):
        raise RuntimeError("The connection to GitHub failed while downloading the evidence.") from None


def _asset_id(opener, api, token):
    url = f"{api}/releases/tags/{quote(RELEASE_TAG, safe='')}"
    with _response(opener, url, api_accept="application/vnd.github+json", token=token) as response:
        if response.status != 200:
            raise RuntimeError("GitHub did not return the registered release metadata.")
        try:
            release = json.load(response)
        except (ValueError, OSError, HTTPException):
            raise RuntimeError("GitHub returned unreadable release metadata.") from None
    if not isinstance(release, dict) or release.get("tag_name") != RELEASE_TAG:
        raise ValueError("The release metadata does not match the registered tag.")
    assets = [
        asset for asset in release.get("assets", [])
        if asset.get("name") == EVIDENCE_NAME and asset.get("state") == "uploaded"
    ]
    if len(assets) != 1:
        raise FileNotFoundError(f"The registered release must contain one asset named {EVIDENCE_NAME}.")
    asset = assets[0]
    if (type(asset.get("id")) is not int or asset["id"] <= 0
            or asset.get("size") != EVIDENCE_BYTES
            or asset.get("digest") not in (None, f"sha256:{EVIDENCE_SHA256}")):
        raise ValueError("The release asset metadata does not match the archived evidence.")
    return asset["id"]


def _write_payload(response, destination):
    if response.status != 200:
        raise RuntimeError("GitHub did not return the evidence archive.")
    digest = hashlib.sha256()
    byte_count = 0
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, prefix=f".{destination.name}.", suffix=".part", delete=False,
        ) as output:
            temp_path = Path(output.name)
            try:
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    byte_count += len(block)
                    if byte_count > EVIDENCE_BYTES:
                        raise ValueError("The downloaded archive exceeds the registered size.")
                    digest.update(block)
                    output.write(block)
            except (OSError, HTTPException):
                raise RuntimeError("The evidence transfer failed before the archive was verified.") from None
        if byte_count != EVIDENCE_BYTES or digest.hexdigest() != EVIDENCE_SHA256:
            raise ValueError("The downloaded evidence does not match the registered SHA-256 and size.")
        temp_path.replace(destination)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _verified_existing(destination):
    if not destination.is_file() or destination.stat().st_size != EVIDENCE_BYTES:
        return False
    with destination.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == EVIDENCE_SHA256


def fetch_evidence(destination, *, token=None, repository=REPOSITORY):
    """Return an absolute path to the verified asset, fetching it anonymously by default."""
    api = _api_base(repository)
    destination = Path(destination).expanduser().resolve()
    if _verified_existing(destination):
        return destination
    if token is not None:
        if not isinstance(token, str) or not re.fullmatch(r"\S+", token.strip()):
            raise ValueError("Provide a nonempty GitHub token without whitespace.")
        token = token.strip()
    destination.parent.mkdir(parents=True, exist_ok=True)
    opener = build_opener(_NoRedirect())
    asset_id = _asset_id(opener, api, token)
    url = f"{api}/releases/assets/{asset_id}"
    with _response(opener, url, api_accept="application/octet-stream", token=token) as response:
        if response.status == 200:
            _write_payload(response, destination)
            return destination
        redirect = response.headers.get("Location", "")

    try:
        parsed = urlsplit(redirect)
        valid_destination = (
            parsed.scheme == "https" and parsed.hostname in RELEASE_DOWNLOAD_HOSTS
            and parsed.port in (None, 443) and parsed.username is None and parsed.password is None
        )
    except ValueError:
        valid_destination = False
    if not valid_destination:
        raise RuntimeError("GitHub returned an unexpected evidence download redirect.")
    with _response(opener, redirect) as response:
        _write_payload(response, destination)
    return destination

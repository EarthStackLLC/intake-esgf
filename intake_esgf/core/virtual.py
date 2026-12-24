"""Virtual dataset assets (icechunk, kerchunk) on ESGF STAC items."""

import warnings
from typing import Any
from urllib.parse import urlparse

import xarray as xr

# Field names: icechunk STAC extension draft and the ESGF aggregated_assets convention
VIRTUAL_ROLE = "virtual"
FILE_TYPE_MARKER = "netcdf"
ROLE_FIELDS = ("roles", "role")
ICECHUNK_TYPE = "application/vnd.icechunk"
ICECHUNK_TYPES = ("application/vnd.icechunk", "application/vnd.zarr+icechunk")
ZARR_TYPES = ("application/vnd.zarr", "application/vnd+zarr")
STORAGE = "icechunk:storage"
SNAPSHOT_ID = "icechunk:snapshot_id"
CONTAINERS = "icechunk:virtual_chunk_containers"
REQUIREMENTS = "icechunk:reader_requirements"
URL_PREFIX = "url_prefix"
ZARR_CONFIG = "zarr_config"
KERCHUNK_TYPES = ("application/vnd.zarr+kerchunk", "application/kerchunk")
KERCHUNK_PROTOCOL = "kerchunk"
# Demo marker of cmip7-internal, not an extension field: native partial chunks
RECTILINEAR = "cmip7virt:rectilinear_chunks"

# Stream links are plain strings, so the asset behind a link ("<href>#<item id>")
# is kept here for the life of the process.
ICECHUNK_ASSETS: dict[str, dict[str, Any]] = {}
# Tests set this to read file:// stores and containers; item data never can.
ALLOW_FILE = False


def _roles(asset: dict[str, Any]) -> list[str]:
    return [r for f in ROLE_FIELDS for r in asset.get(f) or []]


def is_virtual(asset: dict[str, Any]) -> bool:
    return VIRTUAL_ROLE in _roles(asset)


def media_type(asset: dict[str, Any]) -> str:
    """The type without parameters ("; version=3"), lower case."""
    return (asset.get("type") or "").split(";")[0].strip().lower()


def is_icechunk(asset: dict[str, Any]) -> bool:
    """An Icechunk type, or a Zarr type with a snapshot pin."""
    t = media_type(asset)
    return t in ICECHUNK_TYPES or (t in ZARR_TYPES and SNAPSHOT_ID in asset)


def is_kerchunk(asset: dict[str, Any]) -> bool:
    return not is_icechunk(asset) and (
        asset.get("type") in KERCHUNK_TYPES
        or asset.get("protocol") == KERCHUNK_PROTOCOL
    )


def with_alternates(assets: dict[str, Any]) -> list[dict[str, Any]]:
    """Alternates inherit the parent's fields; STAC alternates often carry only href."""
    out = []
    for asset in assets.values():
        parent = {k: v for k, v in asset.items() if k != "alternate"}
        out += [parent, *(parent | alt for alt in asset.get("alternate", {}).values())]
    return out


def is_dataset_level(asset: dict[str, Any]) -> bool:
    return is_virtual(asset) or is_kerchunk(asset) or is_icechunk(asset)


def data_files(assets: list[dict[str, Any]]) -> list[str]:
    return [
        a["href"]
        for a in assets
        if "href" in a
        and "data" in _roles(a)
        and not is_dataset_level(a)
        and FILE_TYPE_MARKER in (a.get("type") or "")
    ]


def register_icechunk(item: dict[str, Any]) -> list[str]:
    """Remember the item's icechunk assets and return their stream links."""
    assets = with_alternates(item["assets"])
    files = data_files(assets)
    links = []
    for asset in filter(is_icechunk, assets):
        link = f"{asset['href']}#{item['id']}"
        ICECHUNK_ASSETS[link] = {"asset": asset, "files": files}
        links.append(link)
    return links


def _https_host(url: str) -> str | None:
    p = urlparse(url)
    if p.scheme != "https" or not p.hostname or p.username or p.password:
        return None
    return f"{p.hostname}:{p.port or 443}"


def _allowed(prefix: str, files: list[str]) -> bool:
    """An https prefix on a host of a data file, or (tests only) a local dir of one."""
    if not prefix.endswith("/"):
        return False
    host = _https_host(prefix)
    if host is not None:
        return host in {_https_host(f) for f in files}
    path = urlparse(prefix).path
    return (
        ALLOW_FILE
        and urlparse(prefix).scheme == "file"
        and len(path.rstrip("/")) > 0
        and any(f.startswith(prefix) for f in files)
    )


def authorized_prefixes(asset: dict[str, Any], files: list[str]) -> list[str]:
    """Listed containers on a host of the item's data files."""
    listed = [c[URL_PREFIX] for c in asset.get(CONTAINERS, [])]
    kept = [p for p in listed if _allowed(p, files)]
    for p in sorted(set(listed) - set(kept)):
        warnings.warn(f"not authorizing {p}: not on a host of the item's data files")
    return kept


def _s3_storage(ic: Any, asset: dict[str, Any]) -> Any:
    """Anonymous S3 over https only, as icechunk:storage describes it."""
    opts = asset.get(STORAGE, {})
    endpoint = opts.get("endpoint_url")
    if not opts.get("anonymous") or (endpoint and _https_host(endpoint) is None):
        raise PermissionError(f"{asset['href']}: only anonymous s3 over https is read")
    bucket, _, prefix = asset["href"].removeprefix("s3://").partition("/")
    return ic.s3_storage(
        bucket=bucket,
        prefix=prefix.rstrip("/"),
        region=opts.get("region"),
        endpoint_url=endpoint,
        force_path_style=opts.get("force_path_style", False),
        anonymous=True,
    )


def open_icechunk(link: str) -> xr.Dataset:
    try:
        import icechunk as ic  # type: ignore[import-not-found]
        import zarr
    except ImportError as ex:
        raise ImportError("Install icechunk to stream Icechunk assets") from ex
    entry = ICECHUNK_ASSETS[link]
    asset = entry["asset"]
    snapshot = asset.get(SNAPSHOT_ID)
    href = urlparse(asset["href"])
    if href.scheme == "https":
        storage = ic.http_storage(asset["href"].rstrip("/"))
    elif href.scheme == "s3":
        storage = _s3_storage(ic, asset)
    elif href.scheme == "file" and ALLOW_FILE:
        storage = ic.local_filesystem_storage(href.path)
    else:
        raise PermissionError(f"{asset['href']}: only https is read")
    if CONTAINERS not in asset:
        # ESGF aggregated_assets v1.0.0 has no container list: take the
        # repository's own, then authorize only those on a data file host
        own = ic.Repository.open(storage).config.virtual_chunk_containers or {}
        asset = {**asset, CONTAINERS: [{URL_PREFIX: c.url_prefix} for c in own.values()]}
    config = ic.RepositoryConfig.default()
    access = {}
    for prefix in authorized_prefixes(asset, entry["files"]):
        if urlparse(prefix).scheme == "file":
            store = ic.local_filesystem_store(urlparse(prefix).path)
            access[prefix] = ic.credentials.LocalFileSystemAccess
        else:
            store = ic.http_store()
            access[prefix] = ic.credentials.HttpAccess
        config.set_virtual_chunk_container(ic.VirtualChunkContainer(prefix, store))
    repo = ic.Repository.open(
        storage, config=config, authorize_virtual_chunk_access=access
    )
    if snapshot:
        session = repo.readonly_session(snapshot_id=snapshot)
    else:
        # the ESGF aggregated_assets format has no pin
        warnings.warn(f"{asset['href']}: no {SNAPSHOT_ID}; reading branch main")
        session = repo.readonly_session(branch="main")
    zarr_config = dict(asset.get(REQUIREMENTS, {}).get(ZARR_CONFIG, {}))
    if asset.get(RECTILINEAR):
        zarr_config["array.rectilinear_chunks"] = True
    # zarr reads the config when it parses array metadata, so later lazy reads work
    with zarr.config.set(zarr_config):
        ds = xr.open_zarr(session.store, consolidated=False, zarr_format=3)
    ds.encoding["icechunk_snapshot_id"] = session.snapshot_id
    return ds

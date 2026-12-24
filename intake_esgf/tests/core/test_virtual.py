import copy
import json
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from intake_esgf.catalog import _init_dataset, _simplify_stream_links
from intake_esgf.core import STACESGFIndex, virtual

DATA = Path(__file__).parent / "data"
ICECHUNK_ITEM = json.loads((DATA / "cmip7_icechunk_item.json").read_text())
KERCHUNK_ITEM = json.loads((DATA / "cmip6_ornl_kerchunk_item.json").read_text())
LINK = ICECHUNK_ITEM["assets"]["icechunk"]["href"] + "#" + ICECHUNK_ITEM["id"]


@pytest.fixture(autouse=True)
def clear_registry():
    yield
    virtual.ICECHUNK_ASSETS.clear()


def _file_info(item: dict, project: str) -> list[dict]:
    index = STACESGFIndex("example.org")
    index.cache[item["id"]] = copy.deepcopy(item)
    index.last_project = project
    return index.get_file_info([item["id"]])


def test_icechunk_asset_is_not_a_file():
    infos = _file_info(ICECHUNK_ITEM, "CMIP7")
    href = ICECHUNK_ITEM["assets"]["icechunk"]["href"]
    assert len(infos) == 2
    assert all(href not in info["HTTPServer"] for info in infos)
    assert all(info["Icechunk"] == [LINK] for info in infos)


def test_published_kerchunk_asset_is_not_a_file():
    infos = _file_info(KERCHUNK_ITEM, "CMIP6")
    href = KERCHUNK_ITEM["assets"]["reference_file"]["href"]
    assert len(infos) == 1
    assert infos[0]["Kerchunk"] == [href]
    assert href not in infos[0]["HTTPServer"]


def test_convention_kerchunk_asset_with_https_protocol_is_not_a_file():
    item = copy.deepcopy(KERCHUNK_ITEM)
    ref = item["assets"].pop("reference_file")
    ref.update(
        type="application/vnd.zarr+kerchunk",
        protocol="https",
        roles=["data", "virtual"],
    )
    del ref["role"]
    item["assets"]["kerchunk"] = ref
    infos = _file_info(item, "CMIP6")
    assert len(infos) == 1
    assert infos[0]["Kerchunk"] == [ref["href"]]


def test_icechunk_asset_under_alternate_is_registered():
    item = copy.deepcopy(ICECHUNK_ITEM)
    ours = item["assets"].pop("icechunk")
    item["assets"]["icechunk"] = dict(ours, href="https://other.org/x")
    item["assets"]["icechunk"]["alternate"] = {"osn": ours}
    infos = _file_info(item, "CMIP7")
    links = [f"https://other.org/x#{item['id']}", LINK]
    assert infos[0]["Icechunk"] == links


def test_icechunk_link_wins_stream_simplification(monkeypatch):
    import intake_esgf.catalog as catalog_module

    monkeypatch.setattr(catalog_module, "sort_by_transer_speed", sorted)
    infos = _file_info(ICECHUNK_ITEM, "CMIP7")
    infos[0]["key"] = "k"
    kerchunk = KERCHUNK_ITEM["assets"]["reference_file"]["href"]
    dsd = _simplify_stream_links(infos[:1], {"k": [kerchunk, LINK]})
    assert dsd["k"] == [LINK]


def test_container_without_a_file_of_the_item_is_not_authorized():
    asset = dict(ICECHUNK_ITEM["assets"]["icechunk"])
    asset[virtual.CONTAINERS] = asset[virtual.CONTAINERS] + [
        {"url_prefix": "https://elsewhere.org/"}
    ]
    files = virtual.data_files(list(ICECHUNK_ITEM["assets"].values()))
    with pytest.warns(UserWarning, match="elsewhere"):
        kept = virtual.authorized_prefixes(asset, files)
    assert kept == ["https://bscesgfng01.bsc.es/"]


@pytest.fixture
def local_store(tmp_path):
    """A virtual icechunk store over a raw file, with two snapshots."""
    ic = pytest.importorskip("icechunk")
    zarr = pytest.importorskip("zarr")
    raw = tmp_path / "files" / "tas.bin"
    raw.parent.mkdir()
    raw.write_bytes(np.arange(4, dtype="<f4").tobytes())
    prefix = raw.parent.as_uri() + "/"
    config = ic.RepositoryConfig.default()
    config.set_virtual_chunk_container(
        ic.VirtualChunkContainer(prefix, ic.local_filesystem_store(str(raw.parent)))
    )
    repo = ic.Repository.create(
        ic.local_filesystem_storage(str(tmp_path / "store")), config=config
    )
    snapshots = []
    for scale in (1, 2):
        session = repo.writable_session("main")
        group = zarr.open_group(session.store, mode="a")
        arr = group.create_array(
            "tas",
            shape=(4,),
            chunks=(4,),
            dtype="f4",
            compressors=None,
            dimension_names=["time"],
            overwrite=True,
        )
        arr.attrs["scale"] = scale
        session.store.set_virtual_ref(
            "tas/c/0", raw.as_uri(), offset=0, length=raw.stat().st_size
        )
        snapshots.append(session.commit(f"scale {scale}"))
    item = {
        "id": "i",
        "assets": {
            "tas.bin": {
                "href": raw.as_uri(),
                "roles": ["data"],
                "type": "application/netcdf",
            },
            "icechunk": {
                "href": (tmp_path / "store").as_uri(),
                "type": virtual.ICECHUNK_TYPE,
                "roles": ["data", "virtual"],
                "protocol": "https",
                virtual.SNAPSHOT_ID: snapshots[0],
                virtual.CONTAINERS: [{"url_prefix": prefix}],
                virtual.REQUIREMENTS: {virtual.ZARR_CONFIG: {"async.concurrency": 3}},
            },
        },
    }
    virtual.ALLOW_FILE = True
    yield item
    virtual.ALLOW_FILE = False


def test_init_dataset_opens_the_pinned_icechunk_snapshot(local_store):
    import zarr

    (href,) = virtual.register_icechunk(local_store)
    with zarr.config.set({"async.concurrency": 10}):
        ds = _init_dataset([href])
        assert zarr.config.get("async.concurrency") == 10
    assert isinstance(ds, xr.Dataset)
    assert ds.tas.attrs["scale"] == 1
    np.testing.assert_array_equal(ds.tas.values, np.arange(4, dtype="f4"))
    assert ds.attrs["streaming_link"] == href


def test_esgf_format_asset_opens_main_with_the_repo_containers(local_store):
    """ESGF aggregated_assets v1.0.0: no pin, no container list."""
    item = copy.deepcopy(local_store)
    item["id"] = "esgf-format"
    asset = item["assets"]["icechunk"]
    for key in (virtual.SNAPSHOT_ID, virtual.CONTAINERS, virtual.REQUIREMENTS):
        del asset[key]
    asset.update(
        roles=["virtual"],
        description="Transactional tensor storage engine for cloud-native dataset.",
    )
    (href,) = virtual.register_icechunk(item)
    with pytest.warns(UserWarning, match="reading branch main"):
        ds = _init_dataset([href])
    assert ds.tas.attrs["scale"] == 2
    np.testing.assert_array_equal(ds.tas.values, np.arange(4, dtype="f4"))


def test_esgf_format_repo_container_off_the_data_hosts_is_refused(local_store):
    item = copy.deepcopy(local_store)
    item["id"] = "esgf-format-elsewhere"
    asset = item["assets"]["icechunk"]
    for key in (virtual.SNAPSHOT_ID, virtual.CONTAINERS):
        del asset[key]
    item["assets"]["tas.bin"]["href"] = "https://elsewhere.example.org/tas.bin"
    (href,) = virtual.register_icechunk(item)
    with pytest.warns(UserWarning, match="not authorizing"):
        ds = _init_dataset([href])
    with pytest.raises(Exception, match="(?i)authoriz"):
        ds.tas.values


def test_rectilinear_marker_sets_the_zarr_flag(local_store, monkeypatch):
    import zarr

    seen = {}
    real = xr.open_zarr

    def spy(*args, **kwargs):
        seen["flag"] = zarr.config.get("array.rectilinear_chunks", False)
        return real(*args, **kwargs)

    monkeypatch.setattr(virtual.xr, "open_zarr", spy)
    item = copy.deepcopy(local_store)
    item["id"] = "rectilinear"
    item["assets"]["icechunk"][virtual.RECTILINEAR] = True
    (href,) = virtual.register_icechunk(item)
    virtual.open_icechunk(href)
    assert seen["flag"] is True
    assert not zarr.config.get("array.rectilinear_chunks", False)


def test_same_href_in_two_items_keeps_both_snapshots():
    other = copy.deepcopy(ICECHUNK_ITEM)
    other["id"] = "other"
    other["assets"]["icechunk"][virtual.SNAPSHOT_ID] = "0" * 20
    (a,) = virtual.register_icechunk(ICECHUNK_ITEM)
    (b,) = virtual.register_icechunk(other)
    assert a != b
    assert virtual.ICECHUNK_ASSETS[b]["asset"][virtual.SNAPSHOT_ID] == "0" * 20


DATA_FILES = ["https://files.example/data/a.nc"]


@pytest.mark.parametrize(
    "prefix",
    [
        "https://",
        "https:///",
        "file:///",
        "file:///etc/",
        "https://files.ex/",
        "https://files.example.evil.org/",
        "https://user@files.example/",
        "http://files.example/",
        "https://files.example:8443/",
        "https://files.example",
    ],
)
def test_container_attacks_are_not_authorized(prefix):
    asset = {virtual.CONTAINERS: [{"url_prefix": prefix}]}
    with pytest.warns(UserWarning, match="not authorizing"):
        assert virtual.authorized_prefixes(asset, DATA_FILES) == []


def test_roleless_alternate_of_the_icechunk_asset_is_not_a_file():
    item = copy.deepcopy(ICECHUNK_ITEM)
    store = item["assets"]["icechunk"]
    store["alternate"] = {"mirror": {"href": "https://store.example/repo2"}}
    store[virtual.CONTAINERS].append({"url_prefix": "https://store.example/"})
    (link, _) = virtual.register_icechunk(item)
    entry = virtual.ICECHUNK_ASSETS[link]
    assert "https://store.example/repo2" not in entry["files"]
    with pytest.warns(UserWarning, match="store.example"):
        kept = virtual.authorized_prefixes(entry["asset"], entry["files"])
    assert kept == ["https://bscesgfng01.bsc.es/"]


def test_file_store_is_refused_without_allow_file(local_store):
    virtual.ALLOW_FILE = False
    (link,) = virtual.register_icechunk(local_store)
    with pytest.raises(PermissionError):
        virtual.open_icechunk(link)


# Media types and keys of the icechunk extension versions (cmip7-internal stac-versions/)
VERSIONS = {
    "v1": ("icechunk", "application/vnd.icechunk", "https"),
    "v2": ("icechunk", "application/vnd.zarr+icechunk", "https"),
    "v3": ("icechunk", "application/vnd.zarr; version=3", "https"),
    "v4": ("reference_file", "application/vnd.zarr+icechunk", "https"),
    "v5": ("icechunk", "application/vnd.zarr+icechunk", "s3"),
    "v6": ("icechunk", "application/vnd.icechunk", "s3"),
}


def _versioned(key: str, media_type: str, protocol: str) -> dict:
    item = copy.deepcopy(ICECHUNK_ITEM)
    asset = item["assets"].pop("icechunk")
    asset["type"], asset["protocol"] = media_type, protocol
    item["assets"][key] = asset
    return item


@pytest.mark.parametrize("version", VERSIONS)
def test_every_extension_version_is_icechunk_and_not_a_file(version):
    key, media_type, protocol = VERSIONS[version]
    item = _versioned(key, media_type, protocol)
    infos = _file_info(item, "CMIP7")
    href = item["assets"][key]["href"]
    assert len(infos) == 2
    assert all(href not in info["HTTPServer"] for info in infos)
    assert all(info["Icechunk"] == [href + "#" + item["id"]] for info in infos)
    assert all("Kerchunk" not in info for info in infos)


def test_zarr_type_without_a_snapshot_pin_is_not_icechunk():
    asset = {"type": "application/vnd.zarr; version=3", "roles": ["data"]}
    assert not virtual.is_icechunk(asset)


def test_legacy_type_is_not_icechunk_but_not_a_file_either():
    item = _versioned("reference_file", "application/icechunk", "https")
    infos = _file_info(item, "CMIP7")
    assert len(infos) == 2 and all("Icechunk" not in i for i in infos)


@pytest.mark.parametrize(
    "storage, ok",
    [
        ({"endpoint_url": "https://osn.example.org", "anonymous": True}, True),
        ({"endpoint_url": "http://osn.example.org", "anonymous": True}, False),
        ({"endpoint_url": "https://osn.example.org"}, False),
    ],
)
def test_s3_store_is_read_only_anonymously_over_https(monkeypatch, storage, ok):
    ic = pytest.importorskip("icechunk")
    seen = {}
    monkeypatch.setattr(ic, "s3_storage", lambda **kw: seen.update(kw) or "storage")
    asset = {"href": "s3://bucket/a/b/", virtual.STORAGE: storage}
    if not ok:
        with pytest.raises(PermissionError):
            virtual._s3_storage(ic, asset)
        return
    assert virtual._s3_storage(ic, asset) == "storage"
    assert seen["bucket"] == "bucket" and seen["prefix"] == "a/b"
    assert seen["anonymous"] is True

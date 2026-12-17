"""Unit tests for ``MC2DClient``.

Uses ``httpx.MockTransport`` against the checked-in fixtures in
``tests/fixtures/mc2d/`` — no live HTTP. See that directory's ``README.md``
for what each fixture represents. The transport the client inherits (retry,
redirect refusal, size cap) is covered by ``test_mc3d.py``.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import httpx
import pytest

from adam_identification.database.crystal_provider import CrystalCandidate, CrystalProvider
from adam_identification.database.mc2d import MC2DClient
from adam_identification.exceptions import (
    DatabaseAPIError,
    DatabaseHTTPError,
    MaterialNotFoundError,
)
from adam_identification.models import (
    CrystalStructure,
    Material,
    MaterialSource,
    MC2DProperties,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "mc2d"

_MOS2_UUID = "d25962ea-3c39-4e86-9333-2baf8f31a1a8"
_WSE2_UUID = "5b7e042f-5fb3-45de-906b-5e5acb538a8d"
_BN_UUID = "04b28fdc-d42b-4904-95b1-efb3627236f7"

_SEARCH_FIXTURES = {
    'chemical_formula_reduced="Se2W"': "formula_search_wse2.json",
    'chemical_formula_reduced="BN"': "formula_search_bn.json",
}


def _load(name: str) -> Any:
    return json.loads((FIXTURES_DIR / name).read_text())


@pytest.fixture(autouse=True)
def _disable_retry_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Avoid real backoff delays when transient-retry paths are exercised."""
    monkeypatch.setattr("adam_identification.database.retry.time.sleep", lambda _seconds: None)


class _RecordingHandler:
    """A ``httpx.MockTransport`` handler that records every request it serves."""

    def __init__(self, responder: Callable[[httpx.Request], httpx.Response]) -> None:
        self._responder = responder
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self._responder(request)

    @property
    def paths(self) -> list[str]:
        return [r.url.path for r in self.requests]

    def count(self, path_part: str) -> int:
        return sum(path_part in path for path in self.paths)


def _recorded(request: httpx.Request) -> httpx.Response:
    """Answer a request from the recorded fixtures, as the live service did."""
    path = request.url.path
    if request.url.host == "mcxd-api.materialscloud.org":
        if path.endswith("/structure-uuids"):
            return httpx.Response(200, json=_load("structure_uuids.json"))
        fixture = FIXTURES_DIR / f"core_base_{path.rsplit('/', 1)[-1]}.json"
        if "/core_base/" in path and fixture.exists():
            return httpx.Response(200, json=json.loads(fixture.read_text()))
        return httpx.Response(404, json=_load("core_base_404_body.json"))
    if path.endswith("/structures"):
        name = _SEARCH_FIXTURES.get(
            request.url.params.get("filter", ""), "formula_search_no_results.json"
        )
        return httpx.Response(200, json=_load(name))
    if path.endswith(f"/structures/{_MOS2_UUID}"):
        return httpx.Response(200, json=_load("hydrate_mc2d-204.json"))
    return httpx.Response(200, json=_load("hydrate_unknown_uuid.json"))


def _client(
    responder: Callable[[httpx.Request], httpx.Response] = _recorded, **kwargs: Any
) -> tuple[MC2DClient, _RecordingHandler]:
    handler = _RecordingHandler(responder)
    http_client = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False)
    return MC2DClient(client=http_client, **kwargs), handler


def _with_structure(edit: Callable[[dict[str, Any]], None]) -> Callable[..., httpx.Response]:
    """Responder serving the MoS2 structure with its attributes changed by ``edit``."""
    payload = copy.deepcopy(_load("hydrate_mc2d-204.json"))
    edit(payload["data"]["attributes"])

    def _responder(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(f"/structures/{_MOS2_UUID}"):
            return httpx.Response(200, json=payload)
        return _recorded(request)

    return _responder


def _properties(material: Material) -> MC2DProperties:
    return cast(MC2DProperties, material.get_properties(MaterialSource.MC2D))


class TestGetById:
    def test_returns_mos2_monolayer(self) -> None:
        client, _ = _client()

        material = client.get_by_id("mc2d-204")

        assert material.chemical_formula == "MoS2"
        assert material.source == MaterialSource.MC2D
        assert material.mc2d_id == "mc2d-204"
        assert material.primary_id == "mc2d-204"
        structure = material.structure
        assert isinstance(structure, CrystalStructure)
        assert structure.nsites == 3
        assert [site.element for site in structure.atomic_positions] == ["Mo", "S", "S"]
        assert structure.space_group == "P-6m2"
        assert structure.crystal_system == "Hexagonal"
        assert structure.lattice_parameters["c"] == pytest.approx(23.15, abs=0.01)

    def test_properties_keep_dimension_types_and_band_gap(self) -> None:
        client, _ = _client()

        properties = _properties(client.get_by_id("mc2d-204"))

        assert properties.method == "pbe-v1"
        assert properties.structure_uuid == _MOS2_UUID
        assert properties.dimension_types == [1, 1, 0]
        assert properties.band_gap == pytest.approx(1.62, abs=0.01)

    def test_band_gap_is_none_when_the_entry_has_none(self) -> None:
        client, _ = _client(_with_structure(lambda a: a.update({"_mcloud_band_gap": None})))

        assert _properties(client.get_by_id("mc2d-204")).band_gap is None

    def test_resolves_the_id_to_the_structure_uuid_first(self) -> None:
        client, handler = _client()

        client.get_by_id("mc2d-204")

        assert handler.paths == [
            "/mc2d/pbe-v1/core_base/mc2d-204",
            f"/main/mc2d/v1/structures/{_MOS2_UUID}",
        ]

    def test_second_call_is_served_from_the_cache(self) -> None:
        client, handler = _client()

        first = client.get_by_id("mc2d-204")
        second = client.get_by_id("mc2d-204")

        assert second is first
        assert len(handler.requests) == 2

    def test_material_survives_a_serialization_round_trip(self) -> None:
        client, _ = _client()
        material = client.get_by_id("mc2d-204")

        restored = Material.model_validate(material.model_dump())

        assert restored == material
        assert isinstance(restored.properties[0], MC2DProperties)

    def test_missing_entry_raises_material_not_found_without_retry(self) -> None:
        client, handler = _client()

        with pytest.raises(MaterialNotFoundError, match="mc2d-99999999"):
            client.get_by_id("mc2d-99999999")
        assert len(handler.requests) == 1

    def test_entry_without_published_structure_raises_material_not_found(self) -> None:
        """The service answers an unknown structure UUID with 200 and ``data: null``."""

        def responder(request: httpx.Request) -> httpx.Response:
            if "/structures/" in request.url.path:
                return httpx.Response(200, json=_load("hydrate_unknown_uuid.json"))
            return _recorded(request)

        client, _ = _client(responder)

        with pytest.raises(MaterialNotFoundError, match="no published structure"):
            client.get_by_id("mc2d-204")

    def test_empty_id_raises_without_request(self) -> None:
        client, handler = _client()

        with pytest.raises(MaterialNotFoundError):
            client.get_by_id("   ")
        assert handler.requests == []

    def test_structure_without_a_space_group_raises(self) -> None:
        """Two atoms on one site: spglib assigns nothing, and nothing is substituted."""

        def overlap(attributes: dict[str, Any]) -> None:
            positions = attributes["cartesian_site_positions"]
            positions[2] = positions[1]

        client, _ = _client(_with_structure(overlap))

        with pytest.raises(DatabaseAPIError, match="'mc2d-204'.*space group"):
            client.get_by_id("mc2d-204")

    def test_disordered_structure_is_rejected(self) -> None:
        client, _ = _client(
            _with_structure(lambda a: a.update({"structure_features": ["disorder"]}))
        )

        with pytest.raises(DatabaseAPIError, match="structure_features"):
            client.get_by_id("mc2d-204")

    def test_site_count_mismatch_is_rejected(self) -> None:
        client, _ = _client(_with_structure(lambda a: a.update({"nsites": 4})))

        with pytest.raises(DatabaseAPIError, match="site-count mismatch"):
            client.get_by_id("mc2d-204")

    def test_http_errors_are_labelled_mc2d(self) -> None:
        client, _ = _client(lambda r: httpx.Response(503, json={"detail": "unavailable"}))

        with pytest.raises(DatabaseHTTPError) as exc_info:
            client.get_by_id("mc2d-204")
        assert exc_info.value.provider == "MC2D"
        assert exc_info.value.status_code == 503


class TestSearchCandidates:
    def test_wse2_finds_mc2d_247(self) -> None:
        client, _ = _client()

        result = client.search_candidates("WSe2", max_results=20)

        assert [c.source_id for c in result.candidates] == ["mc2d-247"]
        candidate = result.candidates[0]
        assert candidate.source == MaterialSource.MC2D
        assert candidate.structure_ref == _WSE2_UUID
        assert candidate.formula == "WSe2"
        assert candidate.method == "pbe-v1"
        assert candidate.space_group == "P-6m2"
        assert candidate.space_group_number == 187
        assert candidate.crystal_system == "Hexagonal"
        assert candidate.nsites == 3
        assert result.total_matches == 1
        assert result.truncated is False

    def test_bn_finds_mc2d_16(self) -> None:
        client, _ = _client()

        result = client.search_candidates("BN", max_results=20)

        assert [c.source_id for c in result.candidates] == ["mc2d-16"]
        assert result.candidates[0].structure_ref == _BN_UUID

    def test_sends_reduced_formula_and_bounded_page_limit(self) -> None:
        client, handler = _client()

        client.search_candidates("WSe2", max_results=7)

        search = handler.requests[0]
        assert search.url.path == "/main/mc2d/v1/structures"
        assert search.url.params["filter"] == 'chemical_formula_reduced="Se2W"'
        assert search.url.params["page_limit"] == "7"
        assert "lattice_vectors" in search.url.params["response_fields"]

    def test_request_budget_is_one_search_one_index_one_record_per_row(self) -> None:
        client, handler = _client()

        client.search_candidates("WSe2", max_results=20)

        assert handler.paths == [
            "/main/mc2d/v1/structures",
            "/mc2d/pbe-v1/structure-uuids",
            "/mc2d/pbe-v1/core_base/mc2d-247",
        ]

    def test_hydrate_after_search_makes_no_request(self) -> None:
        client, handler = _client()
        candidate = client.search_candidates("WSe2", max_results=20).candidates[0]
        requests_after_search = len(handler.requests)

        material = client.hydrate(candidate)

        assert len(handler.requests) == requests_after_search
        assert material.mc2d_id == "mc2d-247"
        assert material.chemical_formula == "WSe2"
        assert isinstance(material.structure, CrystalStructure)
        assert material.structure.space_group == candidate.space_group

    def test_index_is_read_once_per_client(self) -> None:
        client, handler = _client()

        client.search_candidates("WSe2", max_results=20)
        client.search_candidates("BN", max_results=20)

        assert handler.count("/structure-uuids") == 1

    def test_no_results_returns_empty_result_without_reading_the_index(self) -> None:
        client, handler = _client()

        result = client.search_candidates("ArHe", max_results=20)

        assert result.candidates == []
        assert result.total_matches == 0
        assert result.truncated is False
        assert handler.count("/structure-uuids") == 0

    def test_non_positive_max_results_makes_no_request(self) -> None:
        client, handler = _client()

        assert client.search_candidates("WSe2", max_results=0).candidates == []
        assert handler.requests == []

    def test_row_missing_from_the_index_is_discarded(self) -> None:
        def responder(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/structure-uuids"):
                return httpx.Response(200, json={"mc2d-204": _MOS2_UUID})
            return _recorded(request)

        client, _ = _client(responder)

        result = client.search_candidates("WSe2", max_results=20)

        assert result.candidates == []
        assert result.total_matches == 1
        assert result.truncated is True

    def test_malformed_index_raises(self) -> None:
        def responder(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/structure-uuids"):
                return httpx.Response(200, json=["mc2d-247"])
            return _recorded(request)

        client, _ = _client(responder)

        with pytest.raises(DatabaseAPIError, match="structure-uuids"):
            client.search_candidates("WSe2", max_results=20)


class TestHydrate:
    def test_rejects_foreign_provider_candidate(self) -> None:
        client, handler = _client()
        foreign = CrystalCandidate(
            source=MaterialSource.MC3D,
            source_id="mc3d-19249",
            structure_ref="38e42253-a0b6-499e-adea-2a17e81866b9",
            formula="TiO2",
        )

        with pytest.raises(DatabaseAPIError, match="Cannot hydrate"):
            client.hydrate(foreign)
        assert handler.requests == []


class TestConstruction:
    def test_is_a_crystal_provider(self) -> None:
        client, _ = _client()

        assert isinstance(client, CrystalProvider)
        assert client.source == MaterialSource.MC2D

    def test_non_positive_cache_size_raises(self) -> None:
        with pytest.raises(ValueError, match="max_core_cache_entries"):
            MC2DClient(max_core_cache_entries=0)

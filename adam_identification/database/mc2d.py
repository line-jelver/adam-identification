"""MC2D (Materials Cloud Two-Dimensional Structure Database) API client for ADaM.

Implements :class:`~adam_identification.database.crystal_provider.CrystalProvider` against
MC2D's public, unauthenticated OPTIMADE and MCXD-metadata HTTP APIs. No API
key required. MC2D publishes one dataset, ``pbe-v1``.

An ``mc2d-<n>`` ID is resolved to its OPTIMADE structure UUID through the
entry's MCXD ``core_base`` record, because the OPTIMADE service addresses
structures by UUID only. MC2D's OPTIMADE records carry no space group, so the
space group of every structure is computed with spglib at 0.001 Å.

Request budget (never exceeded per call):
    - :meth:`MC2DClient.search_candidates` — one OPTIMADE search request that
      also returns each row's geometry, plus up to ``max_results`` MCXD
      ``core_base`` requests (one per returned row; cached). The first search
      that returns a row also reads the MCXD ``structure-uuids`` index once
      (about 140 kB), because an OPTIMADE row does not name its ``mc2d-<n>``
      ID; the index is kept for the lifetime of the client.
    - :meth:`MC2DClient.hydrate` — no request for a candidate this client
      returned from a search; its structure is already held.
    - :meth:`MC2DClient.get_by_id` — one ``core_base`` request and one OPTIMADE
      single-structure request, each skipped when already cached.
    - Never calls the ``/overview`` endpoint.

Cross-references:
    - ``adam_identification.database.crystal_provider`` — ``CrystalCandidate``, ``CrystalProvider``.
    - ``adam_identification.database.mc2d_models`` — private wire models.
    - ``adam_identification.database.mc3d_models`` — pure OPTIMADE mapping helpers.
    - ``adam_identification.database.materials_cloud`` — ``MaterialsCloudClient``,
      the HTTP transport this client inherits.
    - ``adam_identification.database.crystal_structure_checks`` — shared, database-neutral
      structure-validation helpers, including the spglib space-group lookup.
    - ``adam_identification.database.crystal_retrieval`` — builds this client for
      ``--crystal-source mc2d`` and for an explicit ``mc2d-<n>`` ID.
"""

from __future__ import annotations

import logging
from collections import OrderedDict

import httpx
from pydantic import ValidationError

from adam_identification.database.crystal_provider import CrystalCandidate, CrystalSearchResult
from adam_identification.database.crystal_structure_checks import (
    crystal_system_from_space_group_number,
    space_group_from_cell,
)
from adam_identification.database.materials_cloud import MaterialsCloudClient
from adam_identification.database.mc2d_models import (
    MC2DCoreRecord,
    MC2DHydrateResponse,
    MC2DSearchResponse,
    MC2DStructureResource,
)
from adam_identification.database.mc3d_models import (
    cartesian_to_fractional,
    lattice_parameters,
    to_optimade_reduced_formula,
    validate_species_at_sites,
)
from adam_identification.exceptions import DatabaseAPIError, MaterialNotFoundError
from adam_identification.models import (
    AtomicPosition,
    CrystalStructure,
    Material,
    MaterialSource,
    MC2DProperties,
)

logger = logging.getLogger(__name__)

_METHOD = "pbe-v1"
_OPTIMADE_BASE = "https://optimade.materialscloud.org/main/mc2d/v1"
_MCXD_BASE = f"https://mcxd-api.materialscloud.org/mc2d/{_METHOD}"
_AIIDA_NODES = "https://aiida.materialscloud.org/mc2d/api/v4/nodes"

#: Requested for a search and for a single-structure lookup alike, so a search
#: row can be mapped to a full structure without a second request.
_RESPONSE_FIELDS = (
    "chemical_formula_reduced,lattice_vectors,cartesian_site_positions,species,"
    "species_at_sites,nsites,structure_features,dimension_types,_mcloud_band_gap"
)

#: spglib distance tolerance (Å) for the space group of an MC2D structure.
_SPACE_GROUP_SYMPREC_ANG = 1e-3


class MC2DClient(MaterialsCloudClient):
    """Client for Materials Cloud's MC2D database of two-dimensional crystals.

    Implements :class:`~adam_identification.database.crystal_provider.CrystalProvider`
    against MC2D's public OPTIMADE and MCXD-metadata REST APIs. The HTTP
    transport is inherited from
    :class:`~adam_identification.database.materials_cloud.MaterialsCloudClient`.

    Args:
        client: Optional pre-built ``httpx.Client`` (e.g. for tests with a
            mocked transport). If omitted, this instance creates and owns
            one, with redirects disabled.
        timeout_s: Total read/write/pool timeout in seconds. The connect
            timeout is fixed at 5 seconds regardless of this value.
        max_core_cache_entries: Bounded LRU size for both the ``core_base``
            record cache and the mapped-``Material`` cache. The caches are
            per-instance and do not persist beyond this object's lifetime.

    Usage::

        with MC2DClient() as client:
            molybdenum_disulfide = client.get_by_id("mc2d-204")
            result = client.search_candidates("WSe2", max_results=20)
            material = client.hydrate(result.candidates[0])
    """

    source: MaterialSource = MaterialSource.MC2D
    provider_name = "MC2D"
    method = _METHOD
    """The one dataset MC2D publishes; recorded on every candidate and material."""

    def __init__(
        self,
        *,
        client: httpx.Client | None = None,
        timeout_s: float = 20.0,
        max_core_cache_entries: int = 100,
    ) -> None:
        super().__init__(
            client=client, timeout_s=timeout_s, max_core_cache_entries=max_core_cache_entries
        )
        self._core_cache: OrderedDict[str, MC2DCoreRecord] = OrderedDict()
        self._material_cache: OrderedDict[str, Material] = OrderedDict()
        self._id_by_uuid: dict[str, str] | None = None

    # ── CrystalProvider interface ───────────────────────────────────────────

    def search_candidates(self, formula: str, max_results: int) -> CrystalSearchResult:
        """Return up to ``max_results`` candidates for ``formula``.

        Sends exactly one bounded OPTIMADE search request, which also returns
        each row's geometry, then fetches one ``core_base`` record per
        returned row. Each row is mapped to its full structure here, so a
        candidate reports the same spglib space group its hydrated
        ``Material`` has, and :meth:`hydrate` needs no further request.

        Args:
            formula: Chemical formula in any common notation, e.g. ``"WSe2"``.
            max_results: Maximum number of candidates to request and return.

        Returns:
            Bounded :class:`~adam_identification.database.crystal_provider.CrystalSearchResult`.
            A row that has no ``mc2d-<n>`` ID in the index, or whose
            ``core_base`` record is missing or malformed, is discarded
            (logged at WARNING), not raised as a whole-search failure.

        Raises:
            DatabaseAPIError: On a malformed formula, a transport/schema
                failure for the OPTIMADE search or the ID index, or a returned
                structure that fails validation or has no spglib space group.
        """
        if max_results <= 0:
            return CrystalSearchResult(candidates=[])

        reduced_formula = to_optimade_reduced_formula(formula)
        search_response = self._optimade_search(reduced_formula, max_results)

        candidates: list[CrystalCandidate] = []
        for row in search_response.data:
            mc2d_id = self._id_for_structure_uuid(row.id)
            if mc2d_id is None:
                logger.warning(
                    "MC2D search row %s has no mc2d ID in the index; discarding.", row.id
                )
                continue
            try:
                core = self._get_core_record(mc2d_id)
            except (DatabaseAPIError, MaterialNotFoundError) as error:
                logger.warning("Discarding MC2D candidate %s: %s", mc2d_id, error)
                continue
            structure, space_group_number = self._map_structure(mc2d_id, core, row)
            material = self._material(mc2d_id, core, row, structure)
            self._cache_put(self._material_cache, row.id, material)
            candidates.append(
                CrystalCandidate(
                    source=MaterialSource.MC2D,
                    source_id=mc2d_id,
                    structure_ref=row.id,
                    formula=material.chemical_formula,
                    method=self.method,
                    space_group=structure.space_group,
                    space_group_number=space_group_number,
                    crystal_system=structure.crystal_system,
                    nsites=structure.nsites,
                )
            )

        return CrystalSearchResult(
            candidates=candidates,
            total_matches=search_response.meta.data_returned,
            truncated=search_response.meta.data_returned > len(candidates),
        )

    def get_by_id(self, source_id: str) -> Material:
        """Fetch one MC2D material directly by its ``mc2d-*`` ID.

        Used by the explicit-ID fast path (e.g. a query is exactly
        ``"mc2d-204"``), bypassing formula search and LLM phase selection
        entirely.

        Args:
            source_id: MC2D ID, e.g. ``"mc2d-204"``.

        Returns:
            A mapped ``Material`` instance.

        Raises:
            MaterialNotFoundError: If ``source_id`` does not exist in MC2D, or
                the entry has no published structure.
            DatabaseAPIError: On transport or malformed-response failures, or
                when spglib cannot assign a space group to the structure.
        """
        normalized = source_id.strip()
        if not normalized:
            raise MaterialNotFoundError("Empty MC2D ID was provided.")
        core = self._get_core_record(normalized)
        return self._hydrate_by_core_record(normalized, core)

    def hydrate(self, candidate: CrystalCandidate) -> Material:
        """Return the full ``Material`` for a previously-searched candidate.

        Makes no request for a candidate this instance returned from
        :meth:`search_candidates`: its structure was mapped during the search.

        Args:
            candidate: A candidate previously returned by
                :meth:`search_candidates`.

        Returns:
            The hydrated ``Material``.

        Raises:
            DatabaseAPIError: If ``candidate`` was not sourced from MC2D, or
                the structure fails a consistency/validation check.
            MaterialNotFoundError: If the candidate's record no longer exists.
        """
        if candidate.source != self.source:
            raise DatabaseAPIError(
                f"Cannot hydrate a {candidate.source!r} candidate with MC2DClient "
                f"(source={self.source!r})."
            )
        core = self._get_core_record(candidate.source_id)
        return self._hydrate_by_core_record(candidate.source_id, core)

    # ── OPTIMADE search ─────────────────────────────────────────────────────

    def _optimade_search(self, reduced_formula: str, max_results: int) -> MC2DSearchResponse:
        params = {
            "filter": f'chemical_formula_reduced="{reduced_formula}"',
            "page_limit": str(max_results),
            "response_fields": _RESPONSE_FIELDS,
        }
        payload = self.get_json(
            f"{_OPTIMADE_BASE}/structures",
            params=params,
            operation="search_candidates",
        )
        try:
            return MC2DSearchResponse.model_validate(payload)
        except ValidationError as error:
            raise DatabaseAPIError(
                f"Malformed MC2D OPTIMADE search response for formula {reduced_formula!r}: {error}"
            ) from error

    # ── Structure UUID -> mc2d ID index (read once) ─────────────────────────

    def _id_for_structure_uuid(self, structure_uuid: str) -> str | None:
        """Return the ``mc2d-<n>`` ID of an OPTIMADE structure UUID, if any."""
        if self._id_by_uuid is None:
            payload = self.get_json(f"{_MCXD_BASE}/structure-uuids", operation="structure_uuids")
            if not isinstance(payload, dict) or not all(
                isinstance(key, str) and isinstance(value, str) for key, value in payload.items()
            ):
                raise DatabaseAPIError("Malformed MC2D structure-uuids index.")
            self._id_by_uuid = {uuid: mc2d_id for mc2d_id, uuid in payload.items()}
        return self._id_by_uuid.get(structure_uuid)

    # ── core_base metadata (cached) ─────────────────────────────────────────

    def _get_core_record(self, mc2d_id: str) -> MC2DCoreRecord:
        cached = self._core_cache.get(mc2d_id)
        if cached is not None:
            self._core_cache.move_to_end(mc2d_id)
            return cached

        payload = self.get_json(
            f"{_MCXD_BASE}/core_base/{mc2d_id}",
            operation="core_base",
            not_found_message=f"MC2D entry {mc2d_id!r} was not found.",
        )
        try:
            record = MC2DCoreRecord.model_validate(payload)
        except ValidationError as error:
            raise DatabaseAPIError(
                f"Malformed MC2D core_base record for {mc2d_id!r}: {error}"
            ) from error
        if record.id != mc2d_id:
            raise DatabaseAPIError(
                f"MC2D core_base id mismatch: requested {mc2d_id!r}, got {record.id!r}."
            )

        self._cache_put(self._core_cache, mc2d_id, record)
        return record

    # ── Selected-structure hydration (cached) ───────────────────────────────

    def _hydrate_by_core_record(self, mc2d_id: str, core: MC2DCoreRecord) -> Material:
        structure_uuid = core.general.structure_relaxed_uuid
        cached = self._material_cache.get(structure_uuid)
        if cached is not None:
            self._material_cache.move_to_end(structure_uuid)
            return cached

        payload = self.get_json(
            f"{_OPTIMADE_BASE}/structures/{structure_uuid}",
            params={"response_fields": _RESPONSE_FIELDS},
            operation="hydrate",
            not_found_message=f"MC2D structure {structure_uuid!r} was not found.",
        )
        try:
            response = MC2DHydrateResponse.model_validate(payload)
        except ValidationError as error:
            raise DatabaseAPIError(
                f"Malformed MC2D hydration response for {mc2d_id!r}: {error}"
            ) from error
        if response.data is None:
            raise MaterialNotFoundError(
                f"MC2D entry {mc2d_id!r} has no published structure {structure_uuid!r}."
            )

        structure, _ = self._map_structure(mc2d_id, core, response.data)
        material = self._material(mc2d_id, core, response.data, structure)
        self._cache_put(self._material_cache, structure_uuid, material)
        return material

    def _map_structure(
        self,
        mc2d_id: str,
        core: MC2DCoreRecord,
        resource: MC2DStructureResource,
    ) -> tuple[CrystalStructure, int]:
        """Validate one OPTIMADE resource and map it into a ``CrystalStructure``.

        Runs every consistency check below before constructing the structure,
        so a malformed or inconsistent response never reaches downstream code.

        Returns:
            The structure and its International Tables space-group number.
        """
        attrs = resource.attributes
        structure_uuid = core.general.structure_relaxed_uuid

        # The OPTIMADE id equals the core record's relaxed-structure UUID.
        if resource.id != structure_uuid:
            raise DatabaseAPIError(
                f"MC2D structure id mismatch for {mc2d_id!r}: expected structure_uuid "
                f"{structure_uuid!r}, got {resource.id!r}."
            )
        # Reject disorder/assemblies/implicit atoms/site attachments.
        if attrs.structure_features:
            raise DatabaseAPIError(
                f"MC2D structure {mc2d_id!r} has unsupported structure_features "
                f"{attrs.structure_features}; disordered/assembled structures are "
                "not supported."
            )
        if attrs.lattice_vectors is None or attrs.cartesian_site_positions is None:
            raise DatabaseAPIError(f"MC2D structure {mc2d_id!r} is missing geometry fields.")

        nsites = attrs.nsites
        species_at_sites = attrs.species_at_sites or []
        species = attrs.species or []
        # Site-count agreement.
        if nsites is None or not (
            len(attrs.cartesian_site_positions) == len(species_at_sites) == nsites
        ):
            raise DatabaseAPIError(
                f"MC2D structure {mc2d_id!r} site-count mismatch: nsites={nsites}, "
                f"positions={len(attrs.cartesian_site_positions)}, "
                f"species_at_sites={len(species_at_sites)}."
            )
        # Every site name resolves to exactly one ordered species.
        name_to_element = validate_species_at_sites(species_at_sites, species)

        # A finite, non-singular lattice is enforced inside this call.
        fractional_positions = cartesian_to_fractional(
            attrs.cartesian_site_positions, attrs.lattice_vectors
        )
        elements = [name_to_element[name] for name in species_at_sites]

        try:
            space_group, space_group_number = space_group_from_cell(
                attrs.lattice_vectors,
                fractional_positions,
                elements,
                symprec=_SPACE_GROUP_SYMPREC_ANG,
            )
        except DatabaseAPIError as error:
            raise DatabaseAPIError(f"MC2D structure {mc2d_id!r}: {error}") from error

        structure = CrystalStructure(
            unit_cell=[[float(v) for v in row] for row in attrs.lattice_vectors],
            lattice_parameters=lattice_parameters(attrs.lattice_vectors),
            atomic_positions=[
                AtomicPosition(element=element, position=position)
                for element, position in zip(elements, fractional_positions, strict=True)
            ],
            crystal_system=crystal_system_from_space_group_number(space_group_number),
            space_group=space_group,
            nelements=len(species),
            nsites=nsites,
        )
        return structure, space_group_number

    def _material(
        self,
        mc2d_id: str,
        core: MC2DCoreRecord,
        resource: MC2DStructureResource,
        structure: CrystalStructure,
    ) -> Material:
        attrs = resource.attributes
        if attrs.dimension_types is None:
            raise DatabaseAPIError(f"MC2D structure {mc2d_id!r} is missing dimension_types.")
        formula = core.general.formula or attrs.chemical_formula_reduced or mc2d_id
        return Material(
            name=formula,
            chemical_formula=formula,
            source=MaterialSource.MC2D,
            mc2d_id=mc2d_id,
            structure=structure,
            properties=[
                MC2DProperties(
                    method=self.method,
                    structure_uuid=resource.id,
                    dimension_types=attrs.dimension_types,
                    band_gap=attrs.mcloud_band_gap,
                )
            ],
        )

    def aiida_node_url(self, node_uuid: str) -> str:
        """Return the REST URL of an AiiDA node of MC2D."""
        return f"{_AIIDA_NODES}/{node_uuid}"


__all__ = ["MC2DClient"]

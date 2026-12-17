"""Private wire models for the MC2D API client.

These Pydantic models validate raw JSON from MC2D's OPTIMADE and MCXD-metadata
HTTP APIs before :class:`~adam_identification.database.mc2d.MC2DClient` maps
them into :class:`~adam_identification.database.crystal_provider.CrystalCandidate` or
:class:`~adam_identification.models.Material`.

MC2D differs from MC3D on the wire in three ways these models capture: an
OPTIMADE structure carries ``dimension_types`` and ``_mcloud_band_gap`` but no
database ID, a single-structure lookup of an unknown UUID answers with
``"data": null``, and a ``core_base`` record names its structure under
``general.structure_relaxed_uuid``.

Cross-references:
    - ``adam_identification.database.mc2d`` — the client that consumes this module.
    - ``adam_identification.database.mc3d_models`` — the OPTIMADE attribute
      and ``meta`` models extended here, and the pure mapping helpers the
      client reuses.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from adam_identification.database.mc3d_models import (
    OptimadeMeta,
    OptimadeStructureAttributes,
)

# ── OPTIMADE wire models ────────────────────────────────────────────────────


class MC2DStructureAttributes(OptimadeStructureAttributes):
    """``attributes`` block of one MC2D OPTIMADE ``structures`` resource.

    Adds the two fields MC2D reports beyond the shared OPTIMADE set. Both are
    optional at the wire level; ``_mcloud_band_gap`` is ``null`` for entries
    without a computed gap.
    """

    dimension_types: list[int] | None = None
    mcloud_band_gap: float | None = Field(default=None, alias="_mcloud_band_gap")


class MC2DStructureResource(BaseModel):
    """One entry of an MC2D OPTIMADE ``structures`` response's ``data``.

    ``id`` is the OPTIMADE structure UUID, never an ``mc2d-<n>`` ID.
    """

    model_config = ConfigDict(extra="ignore")

    id: str
    attributes: MC2DStructureAttributes


class MC2DSearchResponse(BaseModel):
    """Wire model for a bounded, filtered MC2D OPTIMADE ``structures`` search."""

    model_config = ConfigDict(extra="ignore")

    data: list[MC2DStructureResource]
    meta: OptimadeMeta


class MC2DHydrateResponse(BaseModel):
    """Wire model for a single-structure MC2D OPTIMADE lookup by UUID.

    ``data`` is ``None`` when the service has no structure for the UUID; it
    answers that case with HTTP 200 rather than 404.
    """

    model_config = ConfigDict(extra="ignore")

    data: MC2DStructureResource | None


# ── MCXD wire models ────────────────────────────────────────────────────────


class MC2DCoreGeneral(BaseModel):
    """``general`` block of an MC2D ``core_base`` record."""

    model_config = ConfigDict(extra="ignore")

    formula: str | None = None
    structure_relaxed_uuid: str


class MC2DCoreRecord(BaseModel):
    """Wire model for one MC2D ``core_base`` metadata record."""

    model_config = ConfigDict(extra="ignore")

    id: str
    general: MC2DCoreGeneral


__all__ = [
    "MC2DCoreGeneral",
    "MC2DCoreRecord",
    "MC2DHydrateResponse",
    "MC2DSearchResponse",
    "MC2DStructureAttributes",
    "MC2DStructureResource",
]

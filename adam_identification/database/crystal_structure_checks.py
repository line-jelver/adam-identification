"""Provider-neutral crystal-structure validation helpers for ADaM.

Pure, network-free structure checks that do not depend on any single
database's wire format, so every crystal database client can hold its
mapped structures to the same standard rather than each reimplementing its
own version of the same rule.

Cross-references:
    - ``adam_identification.database.mc3d`` — uses these to map MC3D's raw API
      responses into ``Material``.
    - ``adam_identification.database.mc2d`` — same for MC2D, which also
      computes each structure's space group with :func:`space_group_from_cell`
      because the database's OPTIMADE records carry none.
    - ``adam_identification.database.materials_project`` — Materials Project's summary
      API already reports the crystal system directly, and its underlying
      pymatgen ``Structure`` objects already refuse to expose a single
      chemical symbol for a disordered site, so it does not currently need
      to call these explicitly.
"""

from __future__ import annotations

from collections.abc import Sequence

import spglib

from adam_identification.exceptions import DatabaseAPIError

_SPACE_GROUP_CRYSTAL_SYSTEMS: tuple[tuple[int, int, str], ...] = (
    (1, 2, "Triclinic"),
    (3, 15, "Monoclinic"),
    (16, 74, "Orthorhombic"),
    (75, 142, "Tetragonal"),
    (143, 167, "Trigonal"),
    (168, 194, "Hexagonal"),
    (195, 230, "Cubic"),
)


def crystal_system_from_space_group_number(space_group_number: int) -> str:
    """Map an International space-group number (1-230) to a crystal system.

    Derived deterministically from the standard space-group number ranges —
    never from an LLM.

    Args:
        space_group_number: International Tables space-group number.

    Returns:
        One of ``"Triclinic"``, ``"Monoclinic"``, ``"Orthorhombic"``,
        ``"Tetragonal"``, ``"Trigonal"``, ``"Hexagonal"``, ``"Cubic"``.

    Raises:
        DatabaseAPIError: If ``space_group_number`` is outside ``[1, 230]``.
    """
    for low, high, name in _SPACE_GROUP_CRYSTAL_SYSTEMS:
        if low <= space_group_number <= high:
            return name
    raise DatabaseAPIError(
        f"Space group number {space_group_number} is outside the valid [1, 230] range."
    )


def assert_ordered_site(
    chemical_symbols: Sequence[str],
    concentration: Sequence[float],
    *,
    site_label: str,
) -> str:
    """Return the single chemical symbol occupying a fully-ordered site.

    Rejects disorder, mixed occupancy, and vacancies — exactly one chemical
    symbol at concentration 1.0 is required. Intended to be called by every
    crystal database client so structures mapped from different databases
    are held to the same standard.

    Args:
        chemical_symbols: Chemical symbol(s) occupying the site.
        concentration: Occupancy fraction per symbol, same length and order
            as ``chemical_symbols``.
        site_label: Human-readable site identifier used in the error
            message (e.g. an OPTIMADE species name or a site index).

    Returns:
        The single chemical symbol occupying the site.

    Raises:
        DatabaseAPIError: If the site is disordered, has mixed occupancy, or
            is not fully occupied by exactly one symbol.
    """
    if len(chemical_symbols) != 1 or len(concentration) != 1 or concentration[0] != 1.0:
        raise DatabaseAPIError(f"Site {site_label!r} is disordered/mixed-occupancy; not supported.")
    return chemical_symbols[0]


def space_group_from_cell(
    lattice_vectors: Sequence[Sequence[float]],
    fractional_positions: Sequence[Sequence[float]],
    elements: Sequence[str],
    *,
    symprec: float,
) -> tuple[str, int]:
    """Return the space group spglib finds for a periodic cell.

    Args:
        lattice_vectors: 3x3 matrix; rows are the lattice basis vectors in Å.
        fractional_positions: One fractional ``(x, y, z)`` per site.
        elements: Chemical symbol of each site, same order as
            ``fractional_positions``.
        symprec: Distance tolerance in Å within which two sites count as
            symmetry-equivalent.

    Returns:
        ``(symbol, number)``: the Hermann-Mauguin symbol (e.g. ``"P-6m2"``)
        and the International Tables number (e.g. ``187``).

    Raises:
        DatabaseAPIError: If spglib cannot assign a space group to the cell.
    """
    labels = {element: index for index, element in enumerate(sorted(set(elements)))}
    cell = (
        [[float(value) for value in row] for row in lattice_vectors],
        [[float(value) for value in row] for row in fractional_positions],
        [labels[element] for element in elements],
    )
    try:
        dataset = spglib.get_symmetry_dataset(cell, symprec=symprec)
    except spglib.SpglibError as error:
        raise DatabaseAPIError(
            f"spglib could not assign a space group at symprec={symprec} Å: {error}"
        ) from error
    if dataset is None:
        raise DatabaseAPIError(f"spglib could not assign a space group at symprec={symprec} Å.")
    return str(dataset.international), int(dataset.number)


__all__ = [
    "assert_ordered_site",
    "crystal_system_from_space_group_number",
    "space_group_from_cell",
]

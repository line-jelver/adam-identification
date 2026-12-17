"""Unit tests for provider-neutral crystal-structure validation helpers."""

from __future__ import annotations

import pytest

from adam_identification.database.crystal_structure_checks import (
    assert_ordered_site,
    crystal_system_from_space_group_number,
    space_group_from_cell,
)
from adam_identification.exceptions import DatabaseAPIError


class TestCrystalSystemFromSpaceGroupNumber:
    @pytest.mark.parametrize(
        ("number", "expected"),
        [
            (1, "Triclinic"),
            (2, "Triclinic"),
            (3, "Monoclinic"),
            (15, "Monoclinic"),
            (16, "Orthorhombic"),
            (74, "Orthorhombic"),
            (75, "Tetragonal"),
            (142, "Tetragonal"),
            (143, "Trigonal"),
            (167, "Trigonal"),
            (168, "Hexagonal"),
            (194, "Hexagonal"),
            (195, "Cubic"),
            (225, "Cubic"),
            (230, "Cubic"),
        ],
    )
    def test_boundaries(self, number: int, expected: str) -> None:
        assert crystal_system_from_space_group_number(number) == expected

    @pytest.mark.parametrize("number", [0, -1, 231, 1000])
    def test_out_of_range_raises(self, number: int) -> None:
        with pytest.raises(DatabaseAPIError):
            crystal_system_from_space_group_number(number)


class TestAssertOrderedSite:
    def test_ordered_site_returns_its_symbol(self) -> None:
        assert assert_ordered_site(["Ti"], [1.0], site_label="Ti") == "Ti"

    def test_mixed_occupancy_raises(self) -> None:
        with pytest.raises(DatabaseAPIError, match="disordered"):
            assert_ordered_site(["Ti", "O"], [0.5, 0.5], site_label="Ti/O")

    def test_partial_occupancy_raises(self) -> None:
        with pytest.raises(DatabaseAPIError, match="disordered"):
            assert_ordered_site(["Ti"], [0.8], site_label="Ti")

    def test_empty_site_raises(self) -> None:
        with pytest.raises(DatabaseAPIError, match="disordered"):
            assert_ordered_site([], [], site_label="empty")

    def test_error_message_includes_site_label(self) -> None:
        with pytest.raises(DatabaseAPIError, match="'my-site'"):
            assert_ordered_site([], [], site_label="my-site")


class TestSpaceGroupFromCell:
    # 1H-MoS2 monolayer in a hexagonal cell with 23.15 Å along the vacuum axis.
    _LATTICE = [[3.18818, 0.0, 0.0], [-1.59409, 2.761044, 0.0], [0.0, 0.0, 23.1547]]
    _POSITIONS = [
        (1 / 3, 2 / 3, 0.5),
        (2 / 3, 1 / 3, 0.432691),
        (2 / 3, 1 / 3, 0.567309),
    ]

    def test_returns_symbol_and_number(self) -> None:
        result = space_group_from_cell(
            self._LATTICE, self._POSITIONS, ["Mo", "S", "S"], symprec=1e-3
        )
        assert result == ("P-6m2", 187)

    def test_distinguishes_species(self) -> None:
        """Two sites of one element form bcc; of two elements, the CsCl structure."""
        cubic = [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]]
        sites = [(0.0, 0.0, 0.0), (0.5, 0.5, 0.5)]
        assert space_group_from_cell(cubic, sites, ["Fe", "Fe"], symprec=1e-3) == ("Im-3m", 229)
        assert space_group_from_cell(cubic, sites, ["Cs", "Cl"], symprec=1e-3) == ("Pm-3m", 221)

    def test_cell_spglib_rejects_raises(self) -> None:
        overlapping = [self._POSITIONS[0], self._POSITIONS[1], self._POSITIONS[1]]
        with pytest.raises(DatabaseAPIError, match="space group"):
            space_group_from_cell(self._LATTICE, overlapping, ["Mo", "S", "S"], symprec=1e-3)

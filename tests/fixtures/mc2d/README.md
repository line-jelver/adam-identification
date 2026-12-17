# MC2D API fixtures

Recorded JSON responses for offline, network-free unit tests of
`adam_identification.database.mc2d.MC2DClient` (see `tests/test_mc2d.py`).

No production code reads this directory at runtime. No test in this
repository contacts the live MC2D APIs.

## Live-captured fixtures

Captured **2026-11-10** against the public, unauthenticated MC2D endpoints.
`<fields>` is `chemical_formula_reduced,lattice_vectors,cartesian_site_positions,species,species_at_sites,nsites,structure_features,dimension_types,_mcloud_band_gap`.

| File | Captured from | Purpose |
|---|---|---|
| `core_base_mc2d-204.json` | `GET https://mcxd-api.materialscloud.org/mc2d/pbe-v1/core_base/mc2d-204` | Metadata record of MoS2. Maps the ID to its OPTIMADE structure UUID (`general.structure_relaxed_uuid`) and gives the formula in conventional element order. |
| `core_base_mc2d-247.json` | `GET .../core_base/mc2d-247` | Metadata record of WSe2 (`general.formula` is `WSe2`; OPTIMADE stores `Se2W`). |
| `core_base_mc2d-16.json` | `GET .../core_base/mc2d-16` | Metadata record of BN. |
| `core_base_404_body.json` | `GET .../core_base/mc2d-99999999` (HTTP 404) | Body of the 404 for an ID that does not exist. |
| `hydrate_mc2d-204.json` | `GET https://optimade.materialscloud.org/main/mc2d/v1/structures/d25962ea-3c39-4e86-9333-2baf8f31a1a8?response_fields=<fields>` | Single-structure lookup of MoS2: 3 sites, a 23.15 Å cell height, `dimension_types` `[1, 1, 0]`, a PBE band gap, and no space-group fields. |
| `hydrate_unknown_uuid.json` | `GET .../structures/ba8bbdd9-defc-4292-af7d-ed3eb73f778e?response_fields=<fields>` (HTTP 200) | The UUID that `mc2d-1`'s metadata record names has no published OPTIMADE structure. The service answers HTTP 200 with `"data": null`, not 404. |
| `formula_search_wse2.json` | `GET .../structures?filter=chemical_formula_reduced="Se2W"&page_limit=20&response_fields=<fields>` | Formula search for WSe2. The row is identified by its UUID only; it carries no `mc2d-<n>` ID. |
| `formula_search_bn.json` | `GET .../structures?filter=chemical_formula_reduced="BN"&page_limit=20&response_fields=<fields>` | Formula search for BN. |
| `formula_search_no_results.json` | `GET .../structures?filter=chemical_formula_reduced="ArHe"&page_limit=20&response_fields=<fields>` | Empty-result search (`data: []`, `data_returned: 0`). |

## Cut-down fixture

| File | Captured from | Purpose |
|---|---|---|
| `structure_uuids.json` | `GET https://mcxd-api.materialscloud.org/mc2d/pbe-v1/structure-uuids` | The ID-to-UUID index the client reads to label a search row. The live response lists all 2702 entries (about 140 kB); this file keeps the four entries the tests use, unchanged. |

## Permitted assertions

Tests may assert on stable schema shape and on the identity of the three
recorded materials (ID, UUID, formula, site count, space group, cell height).
They must not assert on the live database size or on exact band-gap digits.

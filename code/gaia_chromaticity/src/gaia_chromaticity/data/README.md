# Bundled Frozen Calibration Artifacts (`data/`)

This directory holds the seven verbatim frozen calibration files required by `gaia_chromaticity` (`v1.0.0`), verified against `DATA_MANIFEST.json` and `PACKAGE_LOCK.sha256`. Do not modify or re-save these frozen files.

## Frozen `Blue_allsky_extreme` (`C_bl_allsky_balanced`) Files

| Filename | Expected SHA-256 |
|---|---|
| `C_bl_allsky_balanced.npz` | `8f60adcdda8d84accbdd646023166752390e6b9cf00239f1785984dc61681b61` |
| `C_bl_allsky_balanced_tau_bounds.json` | `c9241a685e65088926b416993b7cc9173aeb1c1dd21254f75d4a1e2ead1fa2e5` |
| `C_bl_allsky_balanced_metadata.json` | `ee31e3d59e97071d28333fc47f232f2ae0ff6c51e7c9b3389c448445d0275ea9` |
| `agis_intervals.csv` | `1687bded33af627471f6fa45b18f3db995ccf7f8fda25823904681de7c9036f6` |

Verify with:

```bash
python3 -m gaia_chromaticity verify --module blue
```

## Frozen `M_dwarf` (`C_md_allsky_weighted_b3`) Files

| Filename | Expected SHA-256 |
|---|---|
| `C_md_allsky_weighted_b3.npz` | `acde6b510202110e6bb3f49545b0fc92836621f0d79330ccb0e0ee9a8b637132` |
| `granule_boundaries_b3.json` | `13a30d98c4c825c36355bb1ccd2c8c7ad4fe14f741a0999097cfce358b6c5fb3` |
| `C_md_allsky_weighted_b3_metadata.json` | `f16696ff0b99e6458ce0d94d3134f9910a28c9e3884ba709374649a87775533b` |

Verify with:

```bash
python3 -m gaia_chromaticity verify --module m_dwarf
```

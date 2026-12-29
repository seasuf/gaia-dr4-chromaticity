"""Unit and CLI integration tests for the frozen M-dwarf chromaticity module."""
from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

PKG_ROOT = Path(__file__).resolve().parent.parent
SRC = PKG_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gaia_chromaticity import (  # noqa: E402
    EXPECTED_MD_SHA256,
    FAILURE_BINARY_REQUIRES_PER_EPOCH_NU_EFF,
    FAILURE_CATALOG_RISK_FLAGGED,
    FAILURE_G_OUT_OF_DOMAIN,
    FAILURE_IPD_NONZERO,
    FAILURE_IPD_NULL_OR_NAN,
    FAILURE_MG_OR_PARALLAX_OUT_OF_DOMAIN,
    FAILURE_NU_OUT_OF_DOMAIN,
    FAILURE_WC0_WARNING,
    MDwarfChromaticityCorrector,
    verify_bundled_artifacts,
)
from gaia_chromaticity.cli import main as cli_main  # noqa: E402
from gaia_chromaticity.core import J2015_NS, NS_PER_DAY, OBMT_REF_REV  # noqa: E402


class TestMDwarfCorrector(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.c = MDwarfChromaticityCorrector()
        cls.ob = np.linspace(2195.35 + 0.1, 2322.17 - 0.1, 8)
        cls.tcb = (
            int(J2015_NS)
            + np.rint((cls.ob - OBMT_REF_REV) / 4.0 * NS_PER_DAY).astype(np.int64)
        ).astype(np.int64)
        cls.tid = np.array(
            [
                ((100_000_000_000 + i * 1337) << 16)
                | ((i % 2) << 15)
                | (3 << 12)
                | i
                for i in range(8)
            ],
            dtype=np.int64,
        )
        cls.al = np.zeros(8, dtype=np.float64)

    def kwargs(self) -> dict[str, object]:
        return dict(
            al_mas=self.al,
            transit_id=self.tid,
            nu_eff_used_in_astrometry=np.full(8, 1.30),
            g_mag=14.0,
            m_g=10.0,
            parallax_mas=2.0,
            ipd_frac_multi_peak=0,
            obs_time_tcb=self.tcb,
        )

    def test_artifacts_and_apply_formula(self) -> None:
        report = verify_bundled_artifacts("m_dwarf")
        self.assertTrue(report["ok"])
        for fname, expected in EXPECTED_MD_SHA256.items():
            self.assertEqual(report["files"][fname]["actual_sha256"], expected)
        self.assertEqual(
            self.c.metadata.get("granule_source"),
            "red-release redigitized Gaia DR4 Fig. B.3 granule_boundaries_b3.json",
        )
        r = self.c.correct(**self.kwargs())
        self.assertEqual(r.mode, "apply")
        self.assertFalse(r.recommend_keep_raw)
        self.assertEqual(r.n_g02_g32, 8)
        self.assertEqual(r.tau_clip_frac, 0.0)
        self.assertFalse(np.any(r.tau_was_clipped))
        active = (r.granule >= 2) & (r.granule <= 32)
        j = r.granule[active] - 1
        f = r.fov[active]
        expected = (
            self.c.coef[j, f, 0]
            + self.c.coef[j, f, 1] * r.tau_raw[active]
            + self.c.coef[j, f, 2] * (1.30 - self.c.nu_ref)
        )
        np.testing.assert_allclose(r.template_mas[active], expected, rtol=0, atol=1e-14)
        np.testing.assert_allclose(r.al_corrected_mas, r.al_uncorrected_mas - r.template_mas)

    def test_wc0_warning_still_applies(self) -> None:
        r = self.c.correct(**{**self.kwargs(), "g_mag": 10.0})
        self.assertEqual(r.mode, "apply_warning")
        self.assertFalse(r.recommend_keep_raw)
        self.assertIn("WC0_OUTSIDE_CORE", r.failure_codes)

    def test_ipd_null_rejects_and_keeps_raw(self) -> None:
        r = self.c.correct(**{**self.kwargs(), "ipd_frac_multi_peak": None})
        self.assertEqual(r.mode, "rejected")
        self.assertTrue(r.recommend_keep_raw)
        np.testing.assert_array_equal(r.al_corrected_mas, r.al_uncorrected_mas)

    def test_binary_scalar_nu_rejects(self) -> None:
        r = self.c.correct(
            **{**self.kwargs(), "nu_eff_used_in_astrometry": 1.30, "is_binary": True}
        )
        self.assertEqual(r.mode, "rejected")
        self.assertIn("BINARY_REQUIRES_PER_EPOCH_NU_EFF", r.failure_codes)

    def test_mg_and_parallax_are_both_required(self) -> None:
        r = self.c.correct(**{**self.kwargs(), "m_g": 10.0, "parallax_mas": None})
        self.assertTrue(r.recommend_keep_raw)
        self.assertIn("MG_OR_PARALLAX_MISSING", r.failure_codes)

    def test_mg_can_be_derived_but_red_giant_is_rejected(self) -> None:
        r = self.c.correct(**{**self.kwargs(), "m_g": None, "g_mag": 15.5, "parallax_mas": 3.0})
        self.assertEqual(r.mode, "apply")
        r_giant = self.c.correct(
            **{**self.kwargs(), "m_g": None, "g_mag": 10.0, "parallax_mas": 2.0}
        )
        self.assertTrue(r_giant.recommend_keep_raw)
        self.assertIn("MG_OR_PARALLAX_OUT_OF_DOMAIN", r_giant.failure_codes)

    def test_nonfinite_epoch_inputs_keep_raw(self) -> None:
        al = self.al.copy()
        al[0] = np.nan
        r = self.c.correct(**{**self.kwargs(), "al_mas": al})
        self.assertTrue(r.recommend_keep_raw)
        self.assertIn("NON_FINITE_INPUT", r.failure_codes)
        self.assertTrue(
            np.all(
                (r.al_corrected_mas == r.al_uncorrected_mas)
                | (np.isnan(r.al_corrected_mas) & np.isnan(r.al_uncorrected_mas))
            )
        )
        nu = np.full(8, 1.30)
        nu[0] = np.nan
        r_nu = self.c.correct(**{**self.kwargs(), "nu_eff_used_in_astrometry": nu})
        self.assertTrue(r_nu.recommend_keep_raw)
        self.assertIn("NON_FINITE_INPUT", r_nu.failure_codes)

    def test_nu_out_of_domain_keeps_raw(self) -> None:
        r = self.c.correct(**{**self.kwargs(), "nu_eff_used_in_astrometry": np.full(8, 1.38)})
        self.assertEqual(r.mode, "diagnostic_only")
        self.assertTrue(r.recommend_keep_raw)
        self.assertIn(FAILURE_NU_OUT_OF_DOMAIN, r.failure_codes)
        np.testing.assert_array_equal(r.al_corrected_mas, r.al_uncorrected_mas)

    def test_g_out_of_domain_keeps_raw(self) -> None:
        for g_bad in (9.0, 16.2):
            r = self.c.correct(**{**self.kwargs(), "g_mag": g_bad})
            self.assertEqual(r.mode, "diagnostic_only")
            self.assertTrue(r.recommend_keep_raw)
            self.assertIn(FAILURE_G_OUT_OF_DOMAIN, r.failure_codes)
            np.testing.assert_array_equal(r.al_corrected_mas, r.al_uncorrected_mas)


class TestMDwarfCLI(unittest.TestCase):
    """End-to-end CLI tests for the `m_dwarf` subcommand, `verify`, `info`, and examples."""

    def setUp(self) -> None:
        self.ex_csv = PKG_ROOT / "examples" / "example_m_dwarf_binary.csv"

    def test_cli_m_dwarf_valid_apply_and_exact_int64_output(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_csv = Path(td) / "md_out.csv"
            sum_json = Path(td) / "md_sum.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "m_dwarf",
                        "--input",
                        str(self.ex_csv),
                        "--output",
                        str(out_csv),
                        "--summary-json",
                        str(sum_json),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(out_csv.is_file())
            summary = json.loads(sum_json.read_text(encoding="utf-8"))
            self.assertEqual(summary["module_name"], "M_dwarf")
            self.assertEqual(summary["template_name"], "C_md_allsky_weighted_b3")
            self.assertEqual(summary["n_sources"], 1)
            self.assertEqual(summary["n_rows"], 10)
            s = summary["sources"][0]
            self.assertEqual(s["mode"], "apply")
            self.assertFalse(s["recommend_keep_raw"])
            self.assertEqual(s["n_g02_g32"], 10)
            self.assertEqual(s["n_g05"], 3)
            self.assertEqual(s["failure_codes"], [])

            with self.ex_csv.open("r", encoding="utf-8", newline="") as fin:
                in_rows = list(csv.DictReader(fin))
            with out_csv.open("r", encoding="utf-8", newline="") as fout:
                out_rows = list(csv.DictReader(fout))
            self.assertEqual(len(out_rows), len(in_rows))
            for r_in, r_out in zip(in_rows, out_rows):
                self.assertEqual(r_out["source_id"], r_in["source_id"])
                self.assertEqual(r_out["transit_id"], r_in["transit_id"])
                self.assertEqual(r_out["obs_time_tcb"], r_in["obs_time_tcb"])
                al_raw = float(r_out["al_uncorrected_mas"])
                tp = float(r_out["template_mas"])
                al_corr = float(r_out["al_corrected_mas"])
                self.assertAlmostEqual(al_corr, al_raw - tp, places=8)
                self.assertNotEqual(tp, 0.0)

    def test_cli_m_dwarf_wc0_apply_warning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_csv = Path(td) / "md_wc0.csv"
            sum_json = Path(td) / "md_wc0.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "m_dwarf",
                        "-i",
                        str(self.ex_csv),
                        "-o",
                        str(out_csv),
                        "--summary-json",
                        str(sum_json),
                        "--g-mag",
                        "11.5",
                        "--m-g",
                        "8.2",
                        "--parallax-mas",
                        "22.0",
                    ]
                )
            self.assertEqual(rc, 0)
            s = json.loads(sum_json.read_text(encoding="utf-8"))["sources"][0]
            self.assertEqual(s["mode"], "apply_warning")
            self.assertFalse(s["recommend_keep_raw"])
            self.assertIn(FAILURE_WC0_WARNING, s["failure_codes"])
            with out_csv.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    self.assertAlmostEqual(
                        float(row["al_corrected_mas"]),
                        float(row["al_uncorrected_mas"]) - float(row["template_mas"]),
                        places=8,
                    )

    def test_cli_m_dwarf_red_giant_diagnostic_only_keeps_raw(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_csv = Path(td) / "md_rg.csv"
            sum_json = Path(td) / "md_rg.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "m_dwarf",
                        "-i",
                        str(self.ex_csv),
                        "-o",
                        str(out_csv),
                        "--summary-json",
                        str(sum_json),
                        "--g-mag",
                        "13.5",
                        "--m-g",
                        "1.2",
                        "--parallax-mas",
                        "0.35",
                    ]
                )
            self.assertEqual(rc, 0)
            s = json.loads(sum_json.read_text(encoding="utf-8"))["sources"][0]
            self.assertEqual(s["mode"], "diagnostic_only")
            self.assertTrue(s["recommend_keep_raw"])
            self.assertIn(FAILURE_MG_OR_PARALLAX_OUT_OF_DOMAIN, s["failure_codes"])
            with out_csv.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    self.assertEqual(
                        float(row["al_corrected_mas"]), float(row["al_uncorrected_mas"])
                    )
                    self.assertAlmostEqual(
                        float(row["al_if_subtracted_mas"]),
                        float(row["al_uncorrected_mas"]) - float(row["template_mas"]),
                        places=8,
                    )

    def test_cli_m_dwarf_binary_scalar_nu_eff_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_csv = Path(td) / "md_bin_scalar.csv"
            sum_json = Path(td) / "md_bin_scalar.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "m_dwarf",
                        "-i",
                        str(self.ex_csv),
                        "-o",
                        str(out_csv),
                        "--summary-json",
                        str(sum_json),
                        "--is-binary",
                        "--nu-eff",
                        "1.30",
                    ]
                )
            self.assertEqual(rc, 0)
            s = json.loads(sum_json.read_text(encoding="utf-8"))["sources"][0]
            self.assertEqual(s["mode"], "rejected")
            self.assertTrue(s["recommend_keep_raw"])
            self.assertIn(FAILURE_BINARY_REQUIRES_PER_EPOCH_NU_EFF, s["failure_codes"])
            with out_csv.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    self.assertEqual(
                        float(row["al_corrected_mas"]), float(row["al_uncorrected_mas"])
                    )

    def test_cli_m_dwarf_ipd_nonzero_and_null_rejected_and_catalog_risk(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Nonzero IPD via CLI override
            out_csv = Path(td) / "md_ipd1.csv"
            sum_json = Path(td) / "md_ipd1.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "m_dwarf",
                        "-i",
                        str(self.ex_csv),
                        "-o",
                        str(out_csv),
                        "--summary-json",
                        str(sum_json),
                        "--ipd",
                        "2",
                    ]
                )
            self.assertEqual(rc, 0)
            s = json.loads(sum_json.read_text(encoding="utf-8"))["sources"][0]
            self.assertEqual(s["mode"], "rejected")
            self.assertTrue(s["recommend_keep_raw"])
            self.assertIn(FAILURE_IPD_NONZERO, s["failure_codes"])
            with out_csv.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    self.assertEqual(
                        float(row["al_corrected_mas"]), float(row["al_uncorrected_mas"])
                    )

            # NULL IPD via CLI override
            out_null = Path(td) / "md_ipd_null.csv"
            sum_null = Path(td) / "md_ipd_null.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "m_dwarf",
                        "-i",
                        str(self.ex_csv),
                        "-o",
                        str(out_null),
                        "--summary-json",
                        str(sum_null),
                        "--ipd",
                        "NULL",
                    ]
                )
            self.assertEqual(rc, 0)
            sn = json.loads(sum_null.read_text(encoding="utf-8"))["sources"][0]
            self.assertEqual(sn["mode"], "rejected")
            self.assertIn(FAILURE_IPD_NULL_OR_NAN, sn["failure_codes"])

            # --catalog-risk diagnostic-only fallback
            out_risk = Path(td) / "md_risk.csv"
            sum_risk = Path(td) / "md_risk.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "m_dwarf",
                        "-i",
                        str(self.ex_csv),
                        "-o",
                        str(out_risk),
                        "--summary-json",
                        str(sum_risk),
                        "--catalog-risk",
                    ]
                )
            self.assertEqual(rc, 0)
            sr = json.loads(sum_risk.read_text(encoding="utf-8"))["sources"][0]
            self.assertEqual(sr["mode"], "diagnostic_only")
            self.assertTrue(sr["recommend_keep_raw"])
            self.assertIn(FAILURE_CATALOG_RISK_FLAGGED, sr["failure_codes"])

    def test_cli_m_dwarf_rejects_float_transit_id_and_obs_time_tcb(self) -> None:
        raw_lines = self.ex_csv.read_text(encoding="utf-8").splitlines()
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for col_idx, tag in ((1, "transit_id"), (2, "obs_time_tcb")):
                bad_csv = d / f"float_{tag}.csv"
                mod = [raw_lines[0]]
                for line in raw_lines[1:]:
                    parts = line.split(",")
                    parts[col_idx] = f"{float(parts[col_idx]):.1f}"
                    mod.append(",".join(parts))
                bad_csv.write_text("\n".join(mod) + "\n", encoding="utf-8")
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "gaia_chromaticity",
                        "m_dwarf",
                        "-i",
                        str(bad_csv),
                        "-o",
                        str(d / f"out_{tag}.csv"),
                    ],
                    env={"PYTHONPATH": str(SRC), "PYTHONDONTWRITEBYTECODE": "1"},
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("exact int64", proc.stderr)

    def test_cli_verify_all_info_and_run_example(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["verify", "--json"])
        self.assertEqual(rc, 0)
        ver_doc = json.loads(buf.getvalue())
        self.assertTrue(ver_doc["ok"])
        self.assertTrue(ver_doc["modules"]["m_dwarf"]["ok"])
        self.assertTrue(ver_doc["modules"]["blue"]["ok"])

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["info", "--json"])
        self.assertEqual(rc, 0)
        info_doc = json.loads(buf.getvalue())
        self.assertEqual(info_doc["modules"]["m_dwarf"]["template_name"], "C_md_allsky_weighted_b3")
        self.assertTrue(info_doc["modules"]["m_dwarf"]["bundled_artifacts_verified"])
        self.assertEqual(
            info_doc["modules"]["m_dwarf"]["expected_sha256"]["C_md_allsky_weighted_b3_metadata.json"],
            EXPECTED_MD_SHA256["C_md_allsky_weighted_b3_metadata.json"],
        )

        ver_proc = subprocess.run(
            [sys.executable, "-m", "gaia_chromaticity", "--version"],
            env={"PYTHONPATH": str(SRC), "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(ver_proc.returncode, 0, msg=ver_proc.stderr)
        self.assertIn("1.0.1", ver_proc.stdout)

        ex_script = PKG_ROOT / "examples" / "run_example.py"
        proc = subprocess.run(
            [sys.executable, str(ex_script)],
            env={"PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("C_md_allsky_weighted_b3", proc.stdout)
        self.assertIn("C_bl_allsky_balanced", proc.stdout)
        self.assertEqual(proc.stdout.count('"mode": "apply"'), 2)


if __name__ == "__main__":
    unittest.main()

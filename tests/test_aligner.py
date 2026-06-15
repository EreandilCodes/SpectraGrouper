"""Tests for the aligner module."""

import numpy as np
import pandas as pd
import pytest

from src.aligner import (
    AlignmentError,
    _try_align_to_reference,
    align_spectra,
    build_output_dataframe,
)


class TestTryAlignToReference:
    """Tests for the _try_align_to_reference helper."""

    def test_identical_grids(self) -> None:
        ref = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        other = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        trimmed, trim_count, rms, max_diff = _try_align_to_reference(ref, other, tolerance=1e-3)
        np.testing.assert_array_equal(trimmed, other)
        assert trim_count == 0
        assert rms == pytest.approx(0.0, abs=1e-10)

    def test_one_point_leading_shift(self) -> None:
        # other has one extra leading point
        ref = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        other = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        trimmed, trim_count, rms, max_diff = _try_align_to_reference(ref, other, tolerance=1e-3)
        # Trim one from START → [1,2,3,4,5]
        np.testing.assert_array_equal(trimmed, np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
        assert rms == pytest.approx(0.0, abs=1e-10)

    def test_one_point_trailing_shift(self) -> None:
        # other has one extra trailing point
        ref = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        other = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        trimmed, trim_count, rms, max_diff = _try_align_to_reference(ref, other, tolerance=1e-3)
        # Trim one from END → [1,2,3,4,5]
        np.testing.assert_array_equal(trimmed, np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
        assert rms == pytest.approx(0.0, abs=1e-10)

    def test_two_point_shift_accepted(self) -> None:
        ref = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        other = np.array([-1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        trimmed, trim_count, rms, max_diff = _try_align_to_reference(ref, other, tolerance=1e-3)
        # Trimming from START or END — both give perfect match,
        # but trimming from END gives [1,2,3,4,5] which matches exactly
        assert rms == pytest.approx(0.0, abs=1e-10)

    def test_genuinely_incompatible_grids(self) -> None:
        # Completely different grids
        ref = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        other = np.array([100.0, 200.0, 300.0, 400.0, 500.0])
        trimmed, trim_count, rms, max_diff = _try_align_to_reference(ref, other, tolerance=1e3)
        # Even best match is bad
        assert max_diff > 90


class TestAlignSpectraWithShiftedGrids:
    """Tests for align_spectra with non-identical but compatible grids."""

    def test_identical_grids(self) -> None:
        spectra = {
            "a.csv": pd.DataFrame({"x": [1, 2, 3], "y": [10, 20, 30]}),
            "b.csv": pd.DataFrame({"x": [1, 2, 3], "y": [40, 50, 60]}),
        }
        common_x, aligned = align_spectra(spectra)
        np.testing.assert_array_equal(common_x, np.array([1, 2, 3]))
        np.testing.assert_array_equal(aligned["a.csv"], np.array([10, 20, 30]))
        np.testing.assert_array_equal(aligned["b.csv"], np.array([40, 50, 60]))

    def test_one_extra_leading_point(self) -> None:
        # File b has one extra point at the beginning (shifted grid)
        spectra = {
            "ref.csv": pd.DataFrame({"x": [1, 2, 3], "y": [10, 20, 30]}),
            "shifted.csv": pd.DataFrame({"x": [0, 1, 2, 3], "y": [99, 40, 50, 60]}),
        }
        common_x, aligned = align_spectra(spectra, tolerance=1e-3)
        np.testing.assert_array_equal(common_x, np.array([1, 2, 3]))
        np.testing.assert_array_equal(aligned["ref.csv"], np.array([10, 20, 30]))
        # shifted.csv: extra leading point (x=0) should be ignored
        np.testing.assert_array_equal(aligned["shifted.csv"], np.array([40, 50, 60]))

    def test_one_extra_trailing_point(self) -> None:
        # File b has one extra point at the end (shifted grid)
        spectra = {
            "ref.csv": pd.DataFrame({"x": [1, 2, 3], "y": [10, 20, 30]}),
            "shifted.csv": pd.DataFrame({"x": [1, 2, 3, 4], "y": [40, 50, 60, 99]}),
        }
        common_x, aligned = align_spectra(spectra, tolerance=1e-3)
        np.testing.assert_array_equal(common_x, np.array([1, 2, 3]))
        np.testing.assert_array_equal(aligned["ref.csv"], np.array([10, 20, 30]))
        # shifted.csv: extra trailing point (x=4) should be ignored
        np.testing.assert_array_equal(aligned["shifted.csv"], np.array([40, 50, 60]))

    def test_different_length_same_spacing_realistic(self) -> None:
        # Simulate the real spectrometer case.
        # The offset after trimming is ~0.0065 nm, so tolerance must be
        # at least that (~0.01) for the alignment to succeed.
        delta = 0.4821
        ref_x = np.array([400.1569 + i * delta for i in range(7468)])
        other_x = np.array([399.6813 + i * delta for i in range(7469)])
        spectra = {
            "ref.csv": pd.DataFrame({"x": ref_x, "y": np.ones_like(ref_x)}),
            "other.csv": pd.DataFrame({"x": other_x, "y": np.ones_like(other_x)}),
        }
        common_x, aligned = align_spectra(spectra, tolerance=0.01)
        # common_x should be the reference x-axis
        np.testing.assert_array_equal(common_x, ref_x)
        # other should be trimmed to match reference length
        assert len(aligned["other.csv"]) == len(ref_x)

    def test_too_large_shift_still_fails(self) -> None:
        # A 4-point shift exceeds the _MAX_OFFSET_SEARCH of 3
        spectra = {
            "ref.csv": pd.DataFrame({"x": [1, 2, 3], "y": [10, 20, 30]}),
            "shifted.csv": pd.DataFrame(
                {"x": [-3, -2, -1, 0, 1, 2, 3], "y": [91, 92, 93, 94, 40, 50, 60]}
            ),
        }
        with pytest.raises(AlignmentError) as exc_info:
            align_spectra(spectra, tolerance=1e-3)
        assert "mismatch" in str(exc_info.value).lower()


class TestBuildOutputDataframe:
    def test_basic(self) -> None:
        common_x = np.array([1, 2, 3])
        aligned = {
            "a.csv": np.array([10, 20, 30]),
            "b.csv": np.array([40, 50, 60]),
        }
        df = build_output_dataframe(common_x, aligned)
        assert list(df.columns) == ["Wavenumber", "a.csv", "b.csv"]
        np.testing.assert_array_equal(df["Wavenumber"].to_numpy(), np.array([1, 2, 3]))
        np.testing.assert_array_equal(df["a.csv"].to_numpy(), np.array([10, 20, 30]))
        np.testing.assert_array_equal(df["b.csv"].to_numpy(), np.array([40, 50, 60]))

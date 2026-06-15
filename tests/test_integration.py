"""Integration tests for the full processing pipeline."""

import numpy as np
import pandas as pd
import pytest

from src.aligner import AlignmentError
from src.core import process_uploaded_files, process_uploaded_files_with_individual_errors
from src.parser import ParseError


class TestProcessUploadedFiles:
    def test_successful_merge(self) -> None:
        contents = [
            b"100.0,123\n101.0,130\n102.0,125\n",
            b"100.0,124\n101.0,131\n102.0,126\n",
            b"100.0,122\n101.0,129\n102.0,124\n",
        ]
        filenames = ["s1.csv", "s2.csv", "s3.txt"]
        merged, messages = process_uploaded_files(contents, filenames)

        assert len(merged.columns) == 4
        assert merged.columns[0] == "Wavenumber"
        assert list(merged.columns[1:]) == filenames
        assert len(merged) == 3

        # Verify intensities
        np.testing.assert_array_equal(merged["s1.csv"].to_numpy(), np.array([123, 130, 125]))

    def test_mismatched_x_raises(self) -> None:
        contents = [
            b"100.0,123\n101.0,130\n102.0,125\n",
            b"1000.0,124\n1010.0,131\n1020.0,126\n",
        ]
        filenames = ["a.csv", "b.csv"]
        with pytest.raises(AlignmentError) as exc_info:  # noqa: PT012
            process_uploaded_files(contents, filenames)
        assert "mismatch" in str(exc_info.value)

    def test_parse_error(self) -> None:
        contents = [b"100.0,123,999\n101.0,130,999\n"]
        filenames = ["bad.csv"]
        with pytest.raises(ParseError) as exc_info:
            process_uploaded_files(contents, filenames)
        assert "3 columns" in str(exc_info.value)

    def test_rounding_tolerance(self) -> None:
        contents = [
            b"100.0001,120\n101.0001,121\n102.0001,122\n",
            b"100.0,130\n101.0,131\n102.0,132\n",
        ]
        filenames = ["a.csv", "b.csv"]
        merged, messages = process_uploaded_files(contents, filenames, tolerance=1e-2)
        assert len(merged.columns) == 3
        assert len(merged) == 3

    def test_order_preserved(self) -> None:
        contents = [
            b"100.0,123\n101.0,130\n102.0,125\n",
            b"100.0,124\n101.0,131\n102.0,126\n",
            b"100.0,122\n101.0,129\n102.0,124\n",
        ]
        filenames = ["z.csv", "a.csv", "m.csv"]
        merged, messages = process_uploaded_files(contents, filenames)
        assert list(merged.columns[1:]) == filenames

    def test_header_in_file(self) -> None:
        contents = [
            b"Wavelength,Intensity\n100.0,123\n101.0,130\n",
            b"Wavelength Intensity\n100.0 124\n101.0 131\n",
        ]
        filenames = ["h.csv", "w.txt"]
        merged, messages = process_uploaded_files(contents, filenames)
        assert len(merged) == 2
        assert merged.columns[0] == "Wavenumber"

    def test_empty_file(self) -> None:
        contents = [b"\n\n\n", b"100.0,123\n101.0,130\n"]
        filenames = ["empty.csv", "valid.csv"]
        with pytest.raises(ParseError):
            process_uploaded_files(contents, filenames)

    def test_single_file(self) -> None:
        contents = [b"100.0,123\n101.0,130\n102.0,125\n"]
        filenames = ["only.csv"]
        merged, messages = process_uploaded_files(contents, filenames)
        assert len(merged.columns) == 2
        assert list(merged.columns) == ["Wavenumber", "only.csv"]
        assert len(merged) == 3


class TestProcessUploadedFilesWithIndividualErrors:
    """Tests for the per-file error handling pipeline."""

    def test_all_files_successful(self) -> None:
        contents = [
            b"100.0,123\n101.0,130\n102.0,125\n",
            b"100.0,124\n101.0,131\n102.0,126\n",
        ]
        filenames = ["a.csv", "b.csv"]
        merged, success_msgs, failure_msgs = process_uploaded_files_with_individual_errors(
            contents, filenames
        )
        assert merged is not None
        assert len(success_msgs) == 2
        assert len(failure_msgs) == 0

    def test_partial_success(self) -> None:
        contents = [
            b"100.0,123\n101.0,130\n102.0,125\n",
            b"100.0,123,999\n101.0,130,999\n",
        ]
        filenames = ["good.csv", "bad.csv"]
        merged, success_msgs, failure_msgs = process_uploaded_files_with_individual_errors(
            contents, filenames
        )
        assert merged is not None
        assert len(success_msgs) == 1
        assert len(failure_msgs) == 1
        assert "good.csv" in success_msgs[0]
        assert "bad.csv" in failure_msgs[0]
        assert "3 columns" in failure_msgs[0]

    def test_all_files_fail(self) -> None:
        contents = [
            b"100.0,123,999\n",
            b"\n\n\n",
        ]
        filenames = ["bad1.csv", "bad2.csv"]
        merged, success_msgs, failure_msgs = process_uploaded_files_with_individual_errors(
            contents, filenames
        )
        assert merged is None
        assert len(success_msgs) == 0
        assert len(failure_msgs) == 2

    def test_european_format_tab(self) -> None:
        contents = [b"4,00E+02\t0,00E+00\n4,00E+02\t2,38E-01\n"]
        filenames = ["euro.csv"]
        merged, success_msgs, failure_msgs = process_uploaded_files_with_individual_errors(
            contents, filenames
        )
        assert merged is not None
        assert len(success_msgs) == 1
        assert len(failure_msgs) == 0
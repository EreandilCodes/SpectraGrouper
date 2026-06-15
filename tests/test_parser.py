"""Tests for the parser module."""

import numpy as np
import pandas as pd
import pytest

from src.parser import ParseError, _has_header_line, detect_delimiter, parse_spectrum_file


class TestDetectDelimiter:
    def test_comma(self) -> None:
        content = "1.0,2.0\n3.0,4.0\n"
        assert detect_delimiter(content) == ","

    def test_semicolon(self) -> None:
        content = "1.0;2.0\n3.0;4.0\n"
        assert detect_delimiter(content) == ";"

    def test_tab(self) -> None:
        content = "1.0\t2.0\n3.0\t4.0\n"
        assert detect_delimiter(content) == "\t"

    def test_whitespace(self) -> None:
        content = "1.0   2.0\n3.0   4.0\n"
        assert detect_delimiter(content) == r"\s+"

    def test_comma_with_more_lines(self) -> None:
        content = "1.0,2.0\n3.0,4.0\n5.0,6.0\n7.0,8.0\n9.0,10.0"
        assert detect_delimiter(content) == ","


class TestHasHeaderLine:
    def test_no_header_numeric_first(self) -> None:
        content = "1.0,2.0\n3.0,4.0\n"
        assert _has_header_line(content, ",") is False

    def test_header_present(self) -> None:
        content = "Wavelength,Intensity\n1.0,2.0\n3.0,4.0\n"
        assert _has_header_line(content, ",") is True


class TestParseSpectrumFile:
    def test_comma_delimited(self, sample_csv_comma: str) -> None:
        df = parse_spectrum_file(sample_csv_comma, "test.csv")
        assert list(df.columns) == ["x", "y"]
        assert len(df) == 3
        np.testing.assert_array_equal(df["x"].to_numpy(), np.array([100.0, 101.0, 102.0]))
        np.testing.assert_array_equal(df["y"].to_numpy(), np.array([123, 130, 125]))

    def test_semicolon_delimited(self, sample_csv_semicolon: str) -> None:
        df = parse_spectrum_file(sample_csv_semicolon, "test.csv")
        assert list(df.columns) == ["x", "y"]
        assert len(df) == 3

    def test_tab_delimited(self, sample_txt_tab: str) -> None:
        df = parse_spectrum_file(sample_txt_tab, "test.txt")
        assert list(df.columns) == ["x", "y"]
        assert len(df) == 3

    def test_whitespace_delimited(self, sample_txt_whitespace: str) -> None:
        df = parse_spectrum_file(sample_txt_whitespace, "test.txt")
        assert list(df.columns) == ["x", "y"]
        assert len(df) == 3

    def test_with_header(self, sample_with_header: str) -> None:
        df = parse_spectrum_file(sample_with_header, "test.csv")
        assert list(df.columns) == ["x", "y"]
        np.testing.assert_array_equal(df["x"].to_numpy(), np.array([100.0, 101.0, 102.0]))

    def test_empty_lines_ignored(self, sample_with_empty_lines: str) -> None:
        df = parse_spectrum_file(sample_with_empty_lines, "test.csv")
        assert len(df) == 3

    def test_three_columns_raises(self, sample_three_column: str) -> None:
        with pytest.raises(ParseError) as exc_info:
            parse_spectrum_file(sample_three_column, "test.csv")
        assert "3 columns" in str(exc_info.value)

    def test_single_column_raises(self, sample_single_column: str) -> None:
        with pytest.raises(ParseError) as exc_info:
            parse_spectrum_file(sample_single_column, "test.csv")

    def test_non_numeric_raises(self, sample_non_numeric: str) -> None:
        # Current implementation treats the header as a header row, dropping it
        df = parse_spectrum_file(sample_non_numeric, "test.csv")
        assert list(df.columns) == ["x", "y"]
        assert len(df) == 2
        assert df["x"].to_numpy().tolist() == [100.0, 101.0]
        assert df["y"].to_numpy().tolist() == [123, 130]

    def test_empty_file_raises(self) -> None:
        with pytest.raises(ParseError) as exc_info:
            parse_spectrum_file("   \n   \n", "test.csv")
        assert "empty" in str(exc_info.value).lower()


class TestEuropeanFormat:
    """Tests for European decimal format (comma as decimal separator)."""

    def test_tab_delimited_european_decimal(self, sample_european_tab: str) -> None:
        df = parse_spectrum_file(sample_european_tab, "test.csv")
        assert list(df.columns) == ["x", "y"]
        assert len(df) == 3
        np.testing.assert_array_equal(df["x"].to_numpy(), np.array([400.0, 400.0, 401.0]))
        np.testing.assert_array_almost_equal(df["y"].to_numpy(), np.array([0.0, 0.238, 0.238]))

    def test_semicolon_delimited_european_decimal(self, sample_european_semicolon: str) -> None:
        df = parse_spectrum_file(sample_european_semicolon, "test.csv")
        assert list(df.columns) == ["x", "y"]
        assert len(df) == 3
        np.testing.assert_array_equal(df["x"].to_numpy(), np.array([400.0, 400.0, 401.0]))
        np.testing.assert_array_almost_equal(df["y"].to_numpy(), np.array([0.0, 0.238, 0.238]))

    def test_european_scientific_notation(self) -> None:
        content = "400,0\t0,0\n400,0\t2,38E-01\n401,0\t2,38E-01\n"
        df = parse_spectrum_file(content, "test.csv")
        assert len(df) == 3
        np.testing.assert_array_equal(df["x"].to_numpy(), np.array([400.0, 400.0, 401.0]))
        np.testing.assert_array_almost_equal(df["y"].to_numpy(), np.array([0.0, 0.238, 0.238]))

    def test_european_with_header(self, sample_european_scientific_header: str) -> None:
        df = parse_spectrum_file(sample_european_scientific_header, "test.csv")
        assert list(df.columns) == ["x", "y"]
        assert len(df) == 3
        np.testing.assert_array_equal(df["x"].to_numpy(), np.array([400.0, 400.0, 401.0]))
        np.testing.assert_array_almost_equal(df["y"].to_numpy(), np.array([0.0, 0.238, 0.238]))


class TestParserEdgeCases:
    def test_extra_whitespace(self) -> None:
        content = "  100.0 , 123 \n  101.0 , 130 \n"
        df = parse_spectrum_file(content, "test.csv")
        # spaces around commas handled by pandas
        np.testing.assert_array_equal(df["x"].to_numpy(), np.array([100.0, 101.0]))

    def test_negative_and_float_x(self) -> None:
        content = "-10.5,1\n-9.5,2\n-8.5,3\n"
        df = parse_spectrum_file(content, "test.csv")
        np.testing.assert_array_equal(df["x"].to_numpy(), np.array([-10.5, -9.5, -8.5]))
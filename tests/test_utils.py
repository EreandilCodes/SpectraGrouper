"""Unit tests for utility functions."""

import pytest

from src.utils import SpectraError, ValidationError, decode_content, sanitize_filename


class TestDecodeContent:
    def test_str_input(self) -> None:
        assert decode_content("hello") == "hello"

    def test_bytes_utf8(self) -> None:
        assert decode_content(b"hello") == "hello"

    def test_bytes_latin1(self) -> None:
        # Latin-1 bytes that are invalid in UTF-8
        assert decode_content(b"\xe4\xf6\xfc") == "äöü"

    def test_invalid_type(self) -> None:
        with pytest.raises(TypeError):
            decode_content(123)


class TestSanitizeFilename:
    def test_removes_invalid_chars(self) -> None:
        assert sanitize_filename("hello world.txt") == "hello_world.txt"

    def test_limits_length(self) -> None:
        long_name = "a" * 200
        assert len(sanitize_filename(long_name)) == 128

    def test_preserves_common_chars(self) -> None:
        assert sanitize_filename("test-file_v1.csv") == "test-file_v1.csv"


class TestSpectraError:
    def test_exception_message(self) -> None:
        exc = SpectraError("Something went wrong")
        assert str(exc) == "Something went wrong"

    def test_validation_error_inheritance(self) -> None:
        exc = ValidationError("Validation failed")
        assert isinstance(exc, SpectraError)
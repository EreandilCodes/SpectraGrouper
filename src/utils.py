"""Utility functions and exceptions for the spectral data merger application."""

import re
from typing import Any


class SpectraError(Exception):
    """Base exception for spectral data processing errors."""

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


class ParseError(SpectraError):
    """Raised when a file cannot be parsed."""
    pass


class ValidationError(SpectraError):
    """Raised when data fails validation."""
    pass


class AlignmentError(SpectraError):
    """Raised when spectra cannot be aligned."""
    pass


def sanitize_filename(name: str) -> str:
    """Remove invalid characters and limit length for safe filename usage.

    Args:
        name: The original filename or string to sanitize.

    Returns:
        A sanitized string suitable for filenames or IDs.
    """
    sanitized = re.sub(r"[^\w\-.]", "_", name.strip())
    return sanitized[:128]


def decode_content(content: Any) -> str:
    """Decode uploaded file content to a string.

    Handles both bytes and string inputs. Tries UTF-8 first,
    falls back to latin-1 if needed.

    Args:
        content: Raw content, typically bytes from a Dash Upload component
            or a string.

    Returns:
        Decoded string content.

    Raises:
        TypeError: If content is not str or bytes.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, bytes):
        try:
            return content.decode("utf-8")
        except UnicodeDecodeError:
            return content.decode("latin-1")
    raise TypeError(f"Expected str or bytes, got {type(content)}")
"""File parsing logic for spectral data files.

Supports comma, semicolon, tab, and whitespace delimiters.
Handles optional headers, empty lines, and numeric-only columns.
Also handles European number formatting where comma is used as a
decimal separator (e.g. "4,00E+02" instead of "4.00E+02").
"""

import io
import re
from typing import Optional

import numpy as np
import pandas as pd

from src.utils import ParseError


# Supported delimiters in order of preference
_DELIMITERS = [",", ";", "\t", r"\s+"]


def detect_delimiter(content: str) -> str:
    """Detect the most likely delimiter from the first few non-empty lines.

    Tests comma, semicolon, tab, and whitespace. Returns the delimiter
    that produces the most consistent result of exactly 2 columns.
    If no delimiter produces 2 columns, falls back to comma.

    Args:
        content: Raw text content of the file.

    Returns:
        String representing the detected delimiter.
    """
    lines = [line for line in content.strip().splitlines() if line.strip()]
    if not lines:
        return ","

    # Test first few lines (up to 20 for header detection)
    sample_lines = lines[: min(20, len(lines))]

    best_delimiter = ","
    best_score = -1

    for delim in _DELIMITERS:
        if delim == r"\s+":
            # For whitespace, split on one or more whitespace characters
            counts = [len(re.split(r"\s+", line.strip())) for line in sample_lines]
        else:
            counts = [len(line.split(delim)) for line in sample_lines]

        # Score: how many lines split into exactly 2 columns
        score = counts.count(2)

        if score > best_score:
            best_score = score
            best_delimiter = delim

    return best_delimiter


def _has_header_line(content: str, delimiter: str) -> bool:
    """Heuristic to detect whether the first line is a header.

    If the first line's first token contains only numeric characters
    (and optional sign/decimal), it is not a header. Otherwise, we
    assume it is a header. This is intentionally conservative;
    a header is one that does NOT look like a number in one of its
    fields.

    Args:
        content: Raw text content of the file.
        delimiter: The detected delimiter.

    Returns:
        True if the first line appears to be a header, False otherwise.
    """
    lines = [line for line in content.strip().splitlines() if line.strip()]
    if not lines:
        return False

    first_line = lines[0].strip()
    if delimiter == r"\s+":
        parts = re.split(r"\s+", first_line)
    else:
        parts = first_line.split(delimiter)

    if len(parts) < 2:
        return False

    # Check if the first column looks like a number
    first_token = parts[0].strip()
    # Use _is_numeric_token which normalizes European decimal comma before trying float
    return not _is_numeric_token(first_token)


def _convert_european_numbers(series: pd.Series) -> pd.Series:
    """Convert a series of strings with European decimal format to floats.

    European format uses comma as decimal separator (e.g. "4,00E+02").
    This function replaces the comma with a dot and converts to float.

    Args:
        series: A pandas Series containing string values.

    Returns:
        A pandas Series with float values.
    """
    return pd.to_numeric(series.astype(str).str.replace(",", ".", regex=False), errors="coerce")


def _is_numeric_token(token: str) -> bool:
    """Check if a token is plausibly a numeric value, including European format.

    Normalizes comma to dot before attempting float conversion.

    Args:
        token: A string token to check.

    Returns:
        True if the token can be parsed as a float, False otherwise.
    """
    try:
        float(token.replace(",", "."))
        return True
    except ValueError:
        return False


def parse_spectrum_file(
    content: str,
    filename: str,
    provided_delimiter: Optional[str] = None,
) -> pd.DataFrame:
    """Parse a raw spectral data file into a tidy DataFrame.

    Expects two columns; the first is x-axis and the second is y-axis.
    The function detects the delimiter, determines whether there is a
    header row, strips away blank lines, and validates that every row
    has exactly two numeric columns.

    Args:
        content: Raw text content of the file.
        filename: Name of the file (used for error messages).
        provided_delimiter: If specified, overrides auto-detection.

    Returns:
        DataFrame with two columns named 'x' and 'y'.

    Raises:
        ParseError: If the file cannot be parsed into exactly two
            numeric columns.
    """
    if not content or not content.strip():
        raise ParseError(f"'{filename}' is empty.")

    # Clean up line endings and empty lines
    raw_lines = [line.strip() for line in content.splitlines() if line.strip()]
    cleaned_content = "\n".join(raw_lines)

    if not cleaned_content:
        raise ParseError(f"'{filename}' contains no data after cleaning.")

    # Detect or use provided delimiter
    if provided_delimiter is None:
        delimiter = detect_delimiter(cleaned_content)
    else:
        delimiter = provided_delimiter

    # Detect header
    header = 0 if _has_header_line(cleaned_content, delimiter) else None

    # Read via io.StringIO so pandas can handle the delimiter correctly
    try:
        if delimiter == r"\s+":
            df = pd.read_csv(
                io.StringIO(cleaned_content),
                sep=r"\s+",
                header=header,
                engine="python",
            )
        else:
            df = pd.read_csv(
                io.StringIO(cleaned_content),
                sep=delimiter,
                header=header,
                engine="python",
            )
    except Exception as exc:
        raise ParseError(
            f"'{filename}' could not be parsed. "
            f"Please ensure it has two columns separated by a known delimiter."
        ) from exc

    # Validate: expect exactly 2 columns
    if len(df.columns) != 2:
        raise ParseError(
            f"'{filename}' has {len(df.columns)} columns; exactly 2 are required."
        )

    # Convert European decimal format (comma as decimal separator) to standard format
    for col in df.columns:
        df[col] = _convert_european_numbers(df[col])

    # Drop rows that fail to coerce
    df = df.dropna()

    if df.empty:
        raise ParseError(
            f"'{filename}' contains no valid numeric data after cleaning."
        )

    # Reassign clean column names
    df.columns = ["x", "y"]

    # Sort by x for stable downstream alignment
    df = df.sort_values(by="x").reset_index(drop=True)

    # Validate no infinities
    if not np.isfinite(df["x"]).all() or not np.isfinite(df["y"]).all():
        raise ParseError(f"'{filename}' contains infinite or NaN values after parsing.")

    return df
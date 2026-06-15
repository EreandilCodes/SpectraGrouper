"""Core data processing functions used by the Dash app.

Isolates the data-processing pipeline from the UI layer so that it can be
tested and reused independently.
"""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.aligner import align_spectra, build_output_dataframe
from src.parser import ParseError, parse_spectrum_file
from src.utils import decode_content


def process_uploaded_files(
    file_contents: List[bytes],
    file_names: List[str],
    tolerance: float = 1e-3,
    interpolate: bool = False,
) -> Tuple[pd.DataFrame, List[str]]:
    """Process a batch of uploaded spectral files into a merged DataFrame.

    Args:
        file_contents: List of raw file contents (bytes).
        file_names: List of original file names, parallel to file_contents.
        tolerance: Tolerance for x-axis alignment.

    Returns:
        Tuple of (merged_dataframe, list_of_messages).

    Raises:
        ValueError: If the number of contents and names don't match.
        Exception subclasses from parser or aligner on failure.
    """
    if len(file_contents) != len(file_names):
        raise ValueError("file_contents and file_names must have the same length.")

    messages: List[str] = []
    spectra: Dict[str, pd.DataFrame] = {}

    for content, name in zip(file_contents, file_names):
        text = decode_content(content)
        df = parse_spectrum_file(text, name)
        spectra[name] = df
        messages.append(f"Parsed '{name}': {len(df)} rows.")

    common_x, aligned_y = align_spectra(spectra, tolerance=tolerance, interpolate=interpolate)
    merged = build_output_dataframe(common_x, aligned_y)

    return merged, messages


class FileProcessingResult:
    """Result of processing a batch of uploaded files, with per-file success/error tracking."""

    def __init__(self):
        self.successes: List[str] = []
        self.failures: List[str] = []
        self.messages: List[str] = []
        self.spectra: Dict[str, pd.DataFrame] = {}


def process_uploaded_files_with_individual_errors(
    file_contents: List[bytes],
    file_names: List[str],
    tolerance: float = 1e-3,
    interpolate: bool = False,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Process a batch of uploaded spectral files with per-file error handling.

    Each file is parsed individually. Files that fail to parse are recorded
    in the failures list, and processing continues with the rest.

    Args:
        file_contents: List of raw file contents (bytes).
        file_names: List of original file names, parallel to file_contents.
        tolerance: Tolerance for x-axis alignment.
        interpolate: If True, interpolate onto the first file's x-grid
            when grids are not identical.

    Returns:
        Tuple of (merged_dataframe, success_messages, failure_messages).
        merged_dataframe is None if not enough valid spectra were found.

    Raises:
        ValueError: If the number of contents and names don't match.
    """
    if len(file_contents) != len(file_names):
        raise ValueError("file_contents and file_names must have the same length.")

    success_messages: List[str] = []
    failure_messages: List[str] = []
    spectra: Dict[str, pd.DataFrame] = {}

    for content, name in zip(file_contents, file_names):
        try:
            text = decode_content(content)
            df = parse_spectrum_file(text, name)
            spectra[name] = df
            success_messages.append(f"Parsed '{name}': {len(df)} rows.")
        except ParseError as exc:
            failure_messages.append(f"Failed to parse '{name}': {exc}")
        except Exception as exc:
            failure_messages.append(f"Failed to parse '{name}': {exc}")

    if not spectra:
        return None, success_messages, failure_messages  # type: ignore[return-value]

    if len(spectra) < 1:
        return None, success_messages, failure_messages  # type: ignore[return-value]

    common_x, aligned_y = align_spectra(spectra, tolerance=tolerance, interpolate=interpolate)
    merged = build_output_dataframe(common_x, aligned_y)

    return merged, success_messages, failure_messages

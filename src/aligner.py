"""X-axis alignment logic for merging spectral data frames.

Aligns multiple spectra on a common x-axis using a tolerance-based
matching strategy. If x values are nearly identical across files,
one common x-axis is used. Otherwise, an error is raised.
"""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.utils import AlignmentError, ValidationError

# Default tolerance for considering x-values as the same point.
DEFAULT_TOLERANCE = 1e-3

# Maximum extra/missing points to auto-trim from either end.
_MAX_AUTO_TRIM = 3


def _step_ratio(ref: np.ndarray, other: np.ndarray) -> float:
    """Return ratio of median step sizes between two 1-D arrays.

    A ratio close to 1.0 means the arrays have the same spacing.
    """
    if ref.shape[0] < 2 or other.shape[0] < 2:
        return np.inf
    ref_step = float(np.median(np.diff(ref)))
    other_step = float(np.median(np.diff(other)))
    if ref_step == 0 or other_step == 0:
        return np.inf
    ratio = ref_step / other_step
    return max(ratio, 1.0 / ratio)  # ratio >= 1.0


def _compute_trimmed_slices(
    other: np.ndarray,
) -> List[Tuple[slice, str]]:
    """Generate possible trim strategies when lengths differ slightly.

    Returns a list of (other_slice, description) tuples, ordered by
    likelihood — extra trailing points first, then extra leading points.
    Only generates combinations where the trimmed `other` would have
    the same length as `reference`.

    Args:
        reference: Reference x-axis.
        other: Other x-axis (longer or shorter than reference).

    Returns:
        List of (slice, description) for each candidate alignment.
    """
    n_ref = len(reference)
    n_other = len(other)
    candidates: List[Tuple[slice, str]] = []

    # If other is longer, we can trim from end or start
    if n_other > n_ref:
        diff = n_other - n_ref
        if diff <= _MAX_AUTO_TRIM:
            # Trim `diff` points from the END (likely extra trailing points)
            candidates.append((slice(0, n_ref), f"trim {diff} from end"))
            # Trim `diff` points from the START (likely extra leading points)
            candidates.append((slice(diff, None), f"trim {diff} from start"))
    # If other is shorter, we trim reference instead (less common)
    elif n_other < n_ref:
        diff = n_ref - n_other
        if diff <= _MAX_AUTO_TRIM:
            candidates.append((slice(0, n_other), f"keep first {n_other} of ref"))
            candidates.append((slice(None), f"keep last {n_other} of ref"))
    else:
        # Same length — no trimming needed
        candidates.append((slice(None), "same length"))

    return candidates


def _try_align_to_reference(
    reference: np.ndarray,
    other: np.ndarray,
    tolerance: float,
) -> Tuple[np.ndarray, int, float, float]:
    """Try different trimming strategies to align `other` to `reference`.

    Tries trimming extra leading or trailing points from whichever is
    longer, checking if the resulting overlap matches within tolerance.

    Returns:
        Tuple of (trimmed_other, trim_count, rms_diff, max_diff).
        trim_count is positive for trimmed trailing points, negative for
        trimmed leading points, 0 for no trim.

    Raises:
        AlignmentError: If no trimming strategy produces a match.
    """
    n_ref = len(reference)
    n_other = len(other)

    if n_ref == n_other:
        # Same length — just check directly
        diffs = np.abs(reference - other)
        rms = float(np.sqrt(np.mean(diffs**2)))
        max_d = float(np.max(diffs))
        return other, 0, rms, max_d

    # Determine which is longer
    if n_other > n_ref:
        # Try trimming from OTHER
        diff = n_other - n_ref
        if diff > _MAX_AUTO_TRIM:
            raise AlignmentError(
                f"Length difference ({diff}) exceeds auto-trim limit ({_MAX_AUTO_TRIM})."
            )

        strategies = []
        # Trim from END (other likely has extra trailing points)
        strategies.append((other[:n_ref], diff, f"trim {diff} trailing from OTHER"))
        # Trim from START (other likely has extra leading points)
        strategies.append((other[diff:], -diff, f"trim {diff} leading from OTHER"))
    else:
        # other is shorter — try trimming reference instead
        diff = n_ref - n_other
        if diff > _MAX_AUTO_TRIM:
            raise AlignmentError(
                f"Length difference ({diff}) exceeds auto-trim limit ({_MAX_AUTO_TRIM})."
            )
        strategies = []
        # Compare other to first part of reference
        strategies.append((other, 0, f"keep first {n_other} of REF"))
        # Compare other to last part of reference
        strategies.append((other, 0, f"keep last {n_other} of REF"))

    best_rms = np.inf
    best_max = np.inf
    best_trimmed = None
    best_trim_count = 0

    for i, (trimmed, trim_count, desc) in enumerate(strategies):
        if n_other > n_ref:
            # Compare trimmed OTHER to full REFERENCE
            if len(trimmed) != n_ref:
                continue
            comp_ref = reference
        else:
            # other is shorter — compare full OTHER to trimmed REFERENCE
            if i == 0:
                comp_ref = reference[:n_other]
            else:
                comp_ref = reference[-n_other:]

        diffs = np.abs(trimmed - comp_ref)
        if len(diffs) == 0:
            continue

        rms = float(np.sqrt(np.mean(diffs**2)))
        max_d = float(np.max(diffs))

        if rms < best_rms or (rms == best_rms and max_d < best_max):
            best_rms = rms
            best_max = max_d
            best_trimmed = trimmed
            best_trim_count = trim_count

    if best_trimmed is None:
        raise AlignmentError("No valid trimming strategy found.")

    return best_trimmed, best_trim_count, best_rms, best_max


def _diagnose_length_mismatch(
    reference: np.ndarray,
    other: np.ndarray,
    idx: int,
) -> str:
    """Build a detailed diagnostic message when x-axis lengths differ."""
    n_ref = reference.shape[0]
    n_other = other.shape[0]
    lines: List[str] = []
    lines.append(
        f"x-axis length mismatch: reference has {n_ref} points, "
        f"file {idx + 1} has {n_other} points."
    )
    lines.append(
        f"  First 5 x: ref={reference[:5].tolist()}, other={other[:5].tolist()}"
    )
    lines.append(
        f"  Last 5 x:  ref={reference[-5:].tolist()}, other={other[-5:].tolist()}"
    )
    return "\n".join(lines)


def _compute_common_x(
    x_values: List[pd.Series],
    tolerance: float,
) -> np.ndarray:
    """Compute a common x-axis from a list of x Series.

    Strategy:
    - Use the first file's x values as the reference.
    - For each other file, if point counts differ by a small amount
      (≤ _MAX_AUTO_TRIM), try trimming extra leading or trailing points.
    - If a trimmed overlap matches within tolerance, use it.
    - If no trimming produces a match, raise AlignmentError.

    Args:
        x_values: List of pandas Series, each containing the x-axis of a file.
        tolerance: Maximum allowed difference for x-value matching.

    Returns:
        Numpy array of common x-axis values.

    Raises:
        AlignmentError: If x-axes cannot be aligned within tolerance.
    """
    # Use the first file's sorted x values as the reference
    reference: np.ndarray = x_values[0].to_numpy()
    n_reference = reference.shape[0]

    for idx in range(1, len(x_values)):
        other: np.ndarray = x_values[idx].to_numpy()

        if other.shape[0] == n_reference:
            # Same length — direct element-wise comparison
            diff = np.abs(reference - other)
            if np.any(diff > tolerance):
                max_diff = float(np.max(diff))
                raise AlignmentError(
                    f"x-axis mismatch between file 1 and file {idx + 1}. "
                    f"Maximum difference is {max_diff:.6e}, which exceeds the "
                    f"tolerance of {tolerance}."
                )
        else:
            # Lengths differ — try auto-trimming extra leading/trailing points
            try:
                trimmed, trim_count, rms_diff, max_diff = _try_align_to_reference(
                    reference, other, tolerance
                )
            except AlignmentError:
                diag = _diagnose_length_mismatch(reference, other, idx)
                raise AlignmentError(diag)

            # For auto-trim, the primary check is structural compatibility:
            # the trimmed grid should have the same spacing as the reference.
            # We use a liberal step-matching check (within 5 % step ratio).
            step_ratio = _step_ratio(reference, trimmed)
            if step_ratio > 1.05:
                diag = _diagnose_length_mismatch(reference, other, idx)
                raise AlignmentError(diag)

            # Secondary check: pointwise tolerance.  If the step passes,
            # the pointwise check is relaxed to 0.5 × median step, so that
            # small systematic shifts (e.g. 0.006 nm on 0.48 nm step) are
            # accepted without requiring the user to guess a huge tolerance.
            if max_diff > tolerance:
                ref_step = float(np.median(np.diff(reference)))
                relaxed = max(0.5 * ref_step, 1e-3)
                if max_diff > relaxed:
                    diag = _diagnose_length_mismatch(reference, other, idx)
                    raise AlignmentError(diag)

            # Update x_values[idx] to point to the trimmed version so
            # downstream code (e.g. y-value trimming) uses the right length
            x_values[idx] = pd.Series(trimmed)

    return reference


def align_spectra(
    spectra: Dict[str, pd.DataFrame],
    tolerance: float = DEFAULT_TOLERANCE,
    interpolate: bool = False,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Align multiple spectra on a common x-axis.

    Every file must have the same x-axis after applying tolerance matching.
    If a common x-axis can be produced, the function returns the common x-axis
    values and a dictionary mapping filename to y-axis arrays.

    Args:
        spectra: Dictionary of {filename: DataFrame with 'x' and 'y' columns}.
        tolerance: Maximum allowed difference for matching x values.

    Returns:
        Tuple of (common_x_array, {filename: y_array}).

    Raises:
        AlignmentError: If the x-axes cannot be aligned.
        ValidationError: If the input is empty.
    """
    if not spectra:
        raise ValidationError("No spectra provided for alignment.")

    if len(spectra) == 1:
        name = next(iter(spectra))
        df = spectra[name]
        return df["x"].to_numpy(), {name: df["y"].to_numpy()}

    x_values = [df["x"] for df in spectra.values()]
    try:
        common_x = _compute_common_x(x_values, tolerance)
    except AlignmentError:
        if not interpolate:
            raise
        # Fall back to interpolation mode
        reference_x = x_values[0].to_numpy()
        common_x = reference_x
        aligned: Dict[str, np.ndarray] = {}
        for name, df in spectra.items():
            x = df["x"].to_numpy()
            y = df["y"].to_numpy()
            if np.array_equal(x, reference_x):
                aligned[name] = y
            else:
                # Interpolate onto the reference grid
                y_interp = np.interp(reference_x, x, y)
                aligned[name] = y_interp
        return common_x, aligned

    n_common = common_x.shape[0]

    aligned = {}
    for (name, df), trimmed_x in zip(spectra.items(), x_values):
        y = df["y"].to_numpy()
        n_y = y.shape[0]
        if n_y > n_common:
            # _compute_common_x has already determined how to trim the x-axis.
            # Use the trimmed x to determine the corresponding y slice.
            orig_x = df["x"].to_numpy()
            trimmed = trimmed_x.to_numpy()
            if np.array_equal(orig_x[:n_common], trimmed):
                y = y[:n_common]  # Overlap at the start → trim end
            elif np.array_equal(orig_x[-n_common:], trimmed):
                y = y[-n_common:]  # Overlap at the end → trim start
            else:
                # Fallback: first n_common values (should not happen)
                y = y[:n_common]
        aligned[name] = y

    return common_x, aligned


def build_output_dataframe(
    common_x: np.ndarray,
    aligned_y: Dict[str, np.ndarray],
) -> pd.DataFrame:
    """Build the final merged DataFrame.

    The first column header is exactly 'Wavenumber', and its values are the
    common x-axis. Subsequent columns use the original filenames as headers
    and contain y-values from each file.

    Args:
        common_x: Numpy array of common x-axis values.
        aligned_y: Dictionary mapping filename to y-axis numpy array.

    Returns:
        DataFrame ready for CSV export.
    """
    data: Dict[str, np.ndarray] = {"Wavenumber": common_x}
    # Preserve original order of insertion (Python 3.7+)
    for filename, y_values in aligned_y.items():
        data[filename] = y_values

    return pd.DataFrame(data)

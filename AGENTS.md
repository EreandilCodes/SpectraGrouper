# SpectraGrouper Agent Notes

## X-Axis Alignment Behaviour

### Overview

The alignment logic in `src/aligner.py` is designed to merge spectra that come from the same instrument configuration but may differ by a small number of leading/trailing points. This is a common artefact of spectrometer exports.

### Alignment Rules

1. **Same length**: If all spectra have the same number of points, they are compared element-by-element within tolerance.

2. **Small length difference** (≤ 3 points): The code automatically tries trimming extra leading or trailing points from the longer spectrum. If the trimmed overlap matches within tolerance, the spectra are aligned.

3. **Large length difference** (> 3 points): Treated as genuinely incompatible grids; an `AlignmentError` is raised with detailed diagnostics.

4. **Tolerance**: The `tolerance` parameter (default 1e-3) defines how much individual x-values may differ. For instruments with ~0.5 nm spacing and small shifts (~0.006 nm), a tolerance of ~0.01 may be needed.

### Supported Auto-Trim Scenarios

| Case | Longer File | Trim Strategy |
|------|------------|---------------|
| Extra trailing point | [1,2,3,4] vs [1,2,3] | Trim last point from longer |
| Extra leading point | [0,1,2,3] vs [1,2,3] | Trim first point from longer |
| Extra 2 leading | [-1,0,1,2,3] vs [1,2,3] | Trim first 2 points |
| Extra 2 trailing | [1,2,3,4,5] vs [1,2,3] | Trim last 2 points |

### Incompatible Grids

An `AlignmentError` is raised when:

- Length difference > 3 points
- Even after trimming, max x-axis difference > tolerance
- Grids have genuinely different spacing疏于 (different spacing or range)

### European Decimal Format

The parser in `src/parser.py` supports European scientific notation (e.g. `4,00E+02`) by replacing commas with dots before numeric conversion. This applies to all delimiters: comma, semicolon, tab, and whitespace.

### Tolerance Setting

Users can adjust tolerance in the web UI. Reasonable defaults:

| Instrument | Typical Spacing | Recommended Tolerance |
|-----------|-----------------|----------------------|
| UV-Vis / NIR | ~0.5 nm | 0.01 - 0.05 |
| Raman | ~1 cm⁻¹ | 0.5 - 1.0 |
| LIBS / ICP | ~0.1 nm | 0.005 - 0.01 |

## Developer Workflow

### Running Tests

```bash
cd /home/inachis/Helpers/SpectraGrouper
.venv/bin/python -m pytest tests/ -v
```

### Adding Tests

Test files live in `tests/`. Use existing fixtures in `conftest.py` or add new ones.

### Key Modules

- `src/parser.py` — File parsing, delimiter detection, European number format
- `src/aligner.py` — X-axis alignment, auto-trim, tolerance matching
- `src/core.py` — Batch processing with per-file error handling
- `app.py` — Dash web interface

# SpectraGrouper: Spectral Data Alignment Notes

## X-Axis Compatibility Rules

Spectra from the same instrument may differ slightly in:

- Number of leading/trailing points (up to ≤3 points auto-trimmed)
- Small x-axis drift (within tolerance)
- Decimal format (European vs. US)

## Alignment Logic

1. **Compare x-axis lengths**
   - Same: direct elementwise comparison
   - Diff ≤3: auto-trim leading/trailing points
   - Diff >3: raise error

2. **Trim strategies (when diff ≤3)**
   - Extra leading points → trim from start
   - Extra trailing points → trim from end
   - Choose strategy with best overlap match

3. **Tolerance check**
   - Compute max absolute difference between aligned x-values
   - Accept if ≤ user-specified tolerance
   - Reject otherwise, with diagnostic message

## Accepted Auto-Trim Cases

| Scenario | Example | Result |
|----------|---------|--------|
| Same length | [1,2,3] vs [1,2,3] | Direct match |
| +1 trailing | [1,2,3,4] vs [1,2,3] | Trim last point |
| +1 leading | [0,1,2,3] vs [1,2,3] | Trim first point |
| +2 trailing | [1,2,3,4,5] vs [1,2,3] | Trim last 2 points |
| +2 leading | [-1,0,1,2,3] vs [1,2,3] | Trim first 2 points |

## Tolerance Guidelines

| Instrument | Spacing | Tolerance |
|-----------|---------|-----------|
| UV-Vis / NIR | ~0.5 nm | 0.01–0.05 |
| Raman | ~1 cm⁻¹ | 0.5–1.0 |
| LIBS / ICP | ~0.1 nm | 0.005–0.01 |

## Developer Workflow

Run tests:

```bash
.venv/bin/python -m pytest tests/ -v
```

Key files:

- `src/parser.py` — File parsing, delimiter detection, European number format
- `src/aligner.py` — X-axis alignment, auto-trim, tolerance matching
- `src/core.py` — Batch processing with per-file error handling
- `app.py` — Dash web interface

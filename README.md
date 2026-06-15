# Spectral Merger

A production-quality [Dash](https://dash.plotly.com/) web application for merging spectral data files.

## What it does

Upload multiple single-spectrum files in CSV or TXT format. Each file must contain two columns: x-axis values and y-axis/intensity values. The app will:

- Detect common delimiters (comma, semicolon, tab, whitespace)
- Handle files with or without headers
- Align spectra by the x-axis with tolerance for minor rounding differences
- Produce a downloadable CSV with common x-axis values and each file's intensities as separate columns

## Project structure

```
.
├── app.py                  # Dash application entry point
├── pyproject.toml          # Python project configuration
├── requirements.txt        # Python dependencies
├── start.sh                # Unix startup script (venv + install + run)
├── README.md               # This file
├── data/                   # Example test data files
│   ├── spectrum_1.csv
│   ├── spectrum_2.txt
│   ├── spectrum_3.csv
│   └── spectrum_header.csv
├── src/                    # Source modules
│   ├── __init__.py
│   ├── parser.py           # File parsing logic
│   ├── aligner.py          # X-axis alignment logic
│   └── utils.py            # Utility functions
└── tests/                  # Automated tests
    ├── conftest.py
    ├── test_parser.py
    ├── test_aligner.py
    └── test_integration.py
```

## Quick start

### Prerequisites

- Python 3.9 or higher
- Unix/macOS for the provided `start.sh` script (Windows users can run the equivalent commands manually)

### Run the app

```bash
./start.sh
```

Then open [http://127.0.0.1:8050](http://127.0.0.1:8050) in your browser.

The script will:
1. Create a Python virtual environment (`.venv`) if it doesn't exist
2. Install dependencies from `requirements.txt`
3. Start the Dash app on port 8050

### Manual setup (if preferred)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

## Running tests

```bash
pytest tests/ -v
```

## Input format

- Files: `.csv` or `.txt`
- Columns: exactly two numeric columns
- Delimiters: comma, semicolon, tab, or whitespace
- Headers: optional
- Empty lines: ignored automatically

## Output format

A single CSV where:
- The first column header is exactly `Intensity`
- The first column contains the common x-axis values
- Remaining columns contain y-axis/intensity values from each uploaded file
- Column headers are the original filenames (preserved as-is)

Example:

```csv
Intensity,spectrum_1.csv,spectrum_2.txt
100.0,123,125
101.0,130,132
```

## License

MIT

"""Main Dash application for spectral data merging.

Provides a simple web interface for uploading CSV/TXT spectral files,
validating and aligning them, and downloading a merged result.
"""

import base64
import io
import os
from math import floor, log10
from typing import Dict, List, Optional, Tuple

import dash
import numpy as np
from dash import dcc, html
from dash.dependencies import Input, Output, State

from src.aligner import AlignmentError
from src.core import process_uploaded_files_with_individual_errors
from src.parser import parse_spectrum_file
from src.utils import ValidationError

# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

EXTERNAL_STYLESHEETS = [
    "https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css"
]

app = dash.Dash(__name__, external_stylesheets=EXTERNAL_STYLESHEETS)
app.title = "Spectral Data Merger"

app.layout = html.Div(
    [
        dcc.Store(id="merged-data-store"),
        html.Div(
            [
                html.H1("Spectral Data Merger", className="display-5 mb-3"),
                html.P(
                    "Upload multiple CSV or TXT spectral files. Each file should have "
                    "two columns: x-axis and y-axis (intensity).",
                    className="lead",
                ),
            ],
            className="container",
        ),
        html.Hr(),
        html.Div(
            [
                html.Div(
                    [
                        html.Label("Upload files", className="form-label fw-bold"),
                        dcc.Upload(
                            id="upload-data",
                            children=html.Div(
                                [
                                    "Drag and Drop or ",
                                    html.A("Select Files"),
                                ]
                            ),
                            style={
                                "width": "100%",
                                "height": "60px",
                                "lineHeight": "60px",
                                "borderWidth": "1px",
                                "borderStyle": "dashed",
                                "borderRadius": "5px",
                                "textAlign": "center",
                                "marginBottom": "10px",
                            },
                            multiple=True,
                            className="form-control",
                        ),
                    ],
                    className="mb-3",
                ),
                html.Div(
                    [
                        html.Label(
                            "X-axis tolerance (optional)",
                            className="form-label fw-bold",
                        ),
                        dcc.Input(
                            id="tolerance-input",
                            type="number",
                            value=0.001,
                            step=0.0001,
                            min=0,
                            max=1.0,
                            className="form-control",
                            style={"maxWidth": "200px"},
                        ),
                        html.Small(
                            "Maximum allowed difference between x-axis values. Default: 0.001",
                            className="form-text text-muted d-block",
                        ),
                    ],
                    className="mb-3",
                ),
                html.Div(
                    [
                        dcc.Checklist(
                            id="interpolate-check",
                            options=[
                                {
                                    "label": " Interpolate onto common grid",
                                    "value": "interpolate",
                                }
                            ],
                            value=[],
                            className="form-check",
                            inputClassName="form-check-input",
                            labelClassName="form-check-label",
                        ),
                        html.Small(
                            "If checked, spectra with slightly different x-axes will be "
                            "interpolated onto the first file's grid instead of raising an error.",
                            className="form-text text-muted d-block",
                        ),
                    ],
                    className="mb-3",
                ),
                html.Button(
                    "Merge Spectra",
                    id="merge-button",
                    n_clicks=0,
                    className="btn btn-primary",
                ),
            ],
            className="container",
        ),
        html.Div(id="upload-message", className="container mt-3"),
        html.Div(id="output-message", className="container mt-3"),
        html.Div(id="download-area", className="container mt-3"),
        html.Footer(
            html.Div(
                "Supports .csv and .txt files with comma, semicolon, tab, or whitespace delimiters.",
                className="text-muted text-center py-3",
            ),
            className="mt-5",
        ),
    ]
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _decode_contents(contents: List[str]) -> List[bytes]:
    """Decode Dash upload contents into raw bytes."""
    raw_bytes: List[bytes] = []
    for content in contents:
        _, content_string = content.split(",")
        raw_bytes.append(base64.b64decode(content_string))
    return raw_bytes


def _suggest_tolerance_from_contents(contents: List[str]) -> Optional[float]:
    """Parse the first uploaded file and suggest a sensible tolerance."""
    try:
        _, content_string = contents[0].split(",")
        raw_bytes = base64.b64decode(content_string)
        df, _ = parse_spectrum_file(raw_bytes)

        x = df["x"].to_numpy()
        if x.shape[0] < 2:
            return None

        diff = np.diff(x)
        if diff.shape[0] == 0:
            return None

        # Use only strictly positive steps (avoids negative/inverted axes)
        positive_diff = diff[diff > 0]
        if positive_diff.shape[0] == 0:
            return None

        median_step = float(np.median(positive_diff))
        if np.isnan(median_step) or median_step <= 0:
            return None

        # Suggest 0.5% of the median step – covers ~1/50 of one spacing
        suggested = max(median_step * 0.005, 1e-5)

        # Round to 3 significant figures for clean display
        if suggested > 0:
            order = floor(log10(abs(suggested)))
            scale = 10 ** (-order + 2)
            suggested = round(suggested * scale) / scale

        return suggested
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------


@app.callback(
    Output("upload-message", "children"),
    [Input("upload-data", "contents")],
    [State("upload-data", "filename")],
    prevent_initial_call=True,
)
def update_upload_message(
    contents: Optional[List[str]],
    filenames: Optional[List[str]],
) -> Optional[html.Div]:
    """Display a message with the names of uploaded files."""
    if not contents or not filenames:
        return None

    # Clean out None entries
    valid_filenames = [f for f in filenames if f is not None]

    if not valid_filenames:
        return None

    file_count = len(valid_filenames)
    if file_count == 1:
        heading = "1 file selected"
    else:
        heading = f"{file_count} files selected"

    # Build list of children
    children: List = [
        html.H5(heading, className="text-success"),
        html.Ul([html.Li(f) for f in valid_filenames]),
    ]

    # Suggest a tolerance based on the first file's x-axis step
    suggested = _suggest_tolerance_from_contents(contents)
    if suggested is not None:
        children.append(
            html.Div(
                html.Small(
                    f"Detected step: {suggested / 0.005:.4g}. "
                    f"Suggested tolerance: {suggested:.4g}",
                    className="text-muted",
                ),
                className="mt-2",
            )
        )

    return html.Div(children)


@app.callback(
    [Output("output-message", "children"), Output("merged-data-store", "data")],
    [Input("merge-button", "n_clicks")],
    [
        State("upload-data", "contents"),
        State("upload-data", "filename"),
        State("tolerance-input", "value"),
        State("interpolate-check", "value"),
    ],
    prevent_initial_call=True,
)
def merge_files(
    n_clicks: int,
    contents: Optional[List[str]],
    filenames: Optional[List[str]],
    tolerance_value: Optional[float],
    interpolate_value: Optional[List[str]],
) -> Tuple[html.Div, Optional[str]]:
    """Handle merge button click, parse and align spectra, store result."""
    if not contents or not filenames:
        return html.Div("Please upload at least one file.", className="text-warning"), None

    file_contents: List[bytes] = []
    for content in contents:
        _, content_string = content.split(",")
        file_contents.append(base64.b64decode(content_string))

    # Ensure we skip any None entries
    file_contents = [fc for fc in file_contents if fc is not None]
    filenames = [f for f in filenames if f is not None]

    if len(file_contents) < 1:
        return html.Div("No valid files uploaded.", className="text-warning"), None

    tolerance = tolerance_value if tolerance_value is not None else 0.001
    interpolate = "interpolate" in (interpolate_value or [])

    try:
        merged_df, success_messages, failure_messages = process_uploaded_files_with_individual_errors(
            file_contents, filenames, tolerance=tolerance, interpolate=interpolate
        )
    except AlignmentError as exc:
        return (
            html.Div(str(exc), className="text-danger"),
            None,
        )
    except ValidationError as exc:
        return (
            html.Div(str(exc), className="text-danger"),
            None,
        )
    except Exception as exc:  # noqa: BLE001
        return (
            html.Div(
                f"An unexpected error occurred: {exc}",
                className="text-danger",
            ),
            None,
        )

    # Build message children
    message_children: List = []

    if merged_df is None or merged_df.empty:
        message_children.append(html.H5("No valid data to merge.", className="text-warning"))
    else:
        message_children.append(html.H5("Successfully merged!", className="text-success"))

    if success_messages:
        message_children.append(html.H6("Successfully parsed:"))
        message_children.append(html.Ul([html.Li(msg) for msg in success_messages]))

    if failure_messages:
        message_children.append(html.H6("Failed to parse:", className="text-danger"))
        message_children.append(html.Ul([html.Li(msg) for msg in failure_messages]))

    if merged_df is None or merged_df.empty:
        return html.Div(message_children), None

    # Convert DataFrame to base64'd CSV string for storage
    csv_buffer = io.StringIO()
    merged_df.to_csv(csv_buffer, index=False)
    csv_buffer.seek(0)
    encoded = base64.b64encode(csv_buffer.getvalue().encode("utf-8")).decode("utf-8")

    return html.Div(message_children), encoded


@app.callback(
    Output("download-area", "children"),
    [Input("merged-data-store", "data")],
    prevent_initial_call=True,
)
def update_download_area(data: Optional[str]) -> html.Div:
    """Render download area when merged data is ready."""
    if data is None:
        return html.Div()

    return html.Div(
        [
            html.A(
                "Download merged CSV",
                href=f"data:text/csv;base64,{data}",
                download="merged_spectra.csv",
                className="btn btn-success",
            )
        ]
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8050))
    app.run(host="0.0.0.0", port=port, debug=False)

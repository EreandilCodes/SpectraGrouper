"""Pytest configuration and shared fixtures."""

import pytest


@pytest.fixture
def sample_csv_comma() -> str:
    return """100.0,123
101.0,130
102.0,125
"""


@pytest.fixture
def sample_csv_semicolon() -> str:
    return """100.0;124
101.0;131
102.0;126
"""


@pytest.fixture
def sample_txt_tab() -> str:
    return """100.0	122
101.0	129
102.0	124
"""


@pytest.fixture
def sample_txt_whitespace() -> str:
    return """100.0   121
101.0   128
102.0   123
"""


@pytest.fixture
def sample_with_header() -> str:
    return """Wavelength,Intensity
100.0,123
101.0,130
102.0,125
"""


@pytest.fixture
def sample_with_empty_lines() -> str:
    return """100.0,123

101.0,130

102.0,125
"""


@pytest.fixture
def sample_mismatched_x() -> str:
    return """100.0,123
200.0,130
300.0,125
"""


@pytest.fixture
def sample_three_column() -> str:
    return """100.0,123,999
101.0,130,999
102.0,125,999
"""


@pytest.fixture
def sample_single_column() -> str:
    return """100.0
101.0
102.0
"""


@pytest.fixture
def sample_non_numeric() -> str:
    """Header only is 'a,b' which looks non-numeric."""
    return """a,b
100.0,123
101.0,130
"""


@pytest.fixture
def sample_rounding_diff() -> str:
    return """100.0001,120
101.0002,121
102.0003,122
"""


@pytest.fixture
def sample_bad_delimiter() -> str:
    return """100.0:123
101.0:130
102.0:125
"""


@pytest.fixture
def sample_european_tab() -> str:
    """Tab-delimited with European decimal comma."""
    return """4,00E+02	0,00E+00
4,00E+02	2,38E-01
4,01E+02	2,38E-01
"""


@pytest.fixture
def sample_european_semicolon() -> str:
    """Semicolon-delimited with European decimal comma."""
    return """400,0;0,0
400,0;0,238
401,0;0,238
"""


@pytest.fixture
def sample_european_scientific_header() -> str:
    """Tab-delimited European format with a header row."""
    return """Wavelength	Intensity
4,00E+02	0,00E+00
4,00E+02	2,38E-01
4,01E+02	2,38E-01
"""
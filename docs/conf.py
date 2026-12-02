"""Sphinx configuration for the landusedata documentation site."""

project = "FATES land use data tool"
copyright = "NGEE-Tropics"
author = "NGEET"

extensions = [
    "myst_parser",
]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

myst_enable_extensions = [
    "colon_fence",
]

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

html_theme = "sphinx_rtd_theme"

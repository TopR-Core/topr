import importlib.metadata

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.coverage",
    "sphinx.ext.doctest",
    "sphinx.ext.extlinks",
    "sphinx.ext.ifconfig",
    "sphinx.ext.napoleon",
    "sphinx.ext.todo",
    "sphinx.ext.viewcode",
]
source_suffix = ".rst"
master_doc = "index"
project = "TopR"
year = "2025"
author = "TopR contributors"
# Attribution is deliberately explicit: TopR derives from DAVE_core, which is
# BSD 3-Clause and carries Fraunhofer IEE copyright. That notice is retained
# here and in LICENSE and the source file headers.
copyright = "2022-2024 Fraunhofer IEE, 2024-2025 DAVE_core contributors, 2025-2026 enersis suisse AG and TopR contributors"
# The package version, from the git tag it was built from (setuptools-scm)
release = importlib.metadata.version("topr_core")
version = ".".join(release.split(".")[:2])


pygments_style = "trac"
templates_path = ["."]
extlinks = {
    "issue": ("https://github.com/TopR-Core/topr/issues/%s", "#%s"),
    "pr": ("https://github.com/TopR-Core/topr/pull/%s", "PR #%s"),
}

html_theme = "sphinx_rtd_theme"
# html_theme_options = {"github_url": "https://github.com/TopR-Core/topr/"} raises a failure
html_use_smartypants = True
html_last_updated_fmt = "%b %d, %Y"
html_split_index = False
html_short_title = f"{project}-{version}"

napoleon_use_ivar = True
napoleon_use_rtype = False
napoleon_use_param = False

# coveralls.io answers automated requests to its project pages with 403
# Forbidden. The badge image on the same host resolves fine, so this is bot
# blocking rather than a dead link, and linkcheck has no way to verify it.
linkcheck_ignore = [
    r"https://coveralls\.io/.*",
]
# External hosts return transient 5xx and rate-limit responses, so retry a few
# times before reporting a link as broken. linkcheck runs weekly rather than on
# every push (see tox.ini and .github/workflows/linkcheck.yml), and it does gate
# there, so these settings matter: they keep a flaky response from being
# reported as link rot.
linkcheck_retries = 4
linkcheck_timeout = 15

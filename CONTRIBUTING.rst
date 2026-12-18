====================
Contributing to TopR
====================

Thank you for considering contributing to TopR! We welcome contributions from everyone.
Every little bit helps, and credit will always be given.

TopR is derived from `DAVE_core <https://github.com/DaveFoss/DAVE_core>`_, developed at
Fraunhofer IEE, and is published under the same BSD 3-Clause licence. See ``README.rst``
for the attribution and ``AUTHORS.rst`` for the upstream contributors.

How Can You Contribute?
-----------------------

Bug reports
===========

Before reporting a bug, please ensure that the bug was not already reported by searching on
GitHub under `Issues <https://github.com/TopR-Core/topr/issues>`_.

If you're unable to find an open issue addressing the problem, open a `new one
<https://github.com/TopR-Core/topr/issues/new>`_. When reporting a bug please include a
title and clear description with relevant information such as:

* Your operating system name and version.
* Any details about your local setup that might be helpful in troubleshooting.
* Detailed steps to reproduce the bug.

Documentation improvements
==========================

TopR could always use more documentation, whether as part of the official docs under
``docs/``, in docstrings, or in the examples. You can send feedback on what's essential
and missing, as well as suggesting a correction or a new section yourself.

Feature requests and feedback
=============================

The best way to send feedback is to file an issue at https://github.com/TopR-Core/topr/issues.

If you are proposing a feature:

* Explain clearly and in detail how it would work. You are welcome to describe any alternative solutions you have considered.
* Keep the scope as narrow as possible, to make it easier to implement.

Development
===========

To set up TopR for local development:

1. Clone the repository::

    git clone git@github.com:TopR-Core/topr.git
    cd topr

2. Create a virtual environment and install TopR in editable mode, with its test and
   development tools::

    python -m venv .venv
    source .venv/bin/activate
    pip install -e ".[dev]"
    pre-commit install

3. Create a branch for local development::

    git checkout -b name-of-your-bugfix-or-feature

   Now you can make your changes locally.

4. If you have added code that should be tested, add tests.

5. Before pushing, run the checks::

    tox -e check              # linting, formatting, packaging metadata
    tox -e typecheck          # mypy on the annotated code
    pytest -m "not local"     # the suite CI runs

   ``tox -e check`` runs three separate commands and all three must pass. Running
   ``ruff check`` alone is not sufficient: it misses formatting and packaging problems
   that will fail the build.

6. Commit your changes and push your branch::

    git add .
    git commit -m "Your detailed description of your changes."
    git push origin name-of-your-bugfix-or-feature

7. Submit a pull request through the GitHub website.

Project-specific rules
======================

* **Never commit real DSO, operator or municipality names.** Use ``DSO-A``, ``DSO-B``,
  ``DSO-C`` in examples, tests and documentation.
* **Never commit datapool ``.h5`` files.** They are a download cache, not source;
  ``postalcodesger.h5`` alone is 85 MB. The redistributed copies are the committed
  ``.parquet`` files. See ``CLAUDE.md`` for how the datapool fallback works.
* **Any new tracked file needs a ``MANIFEST.in`` rule** in the same commit, or
  ``check-manifest`` will fail the build.
* **Leave the copyright headers intact** on files derived from DAVE_core. The BSD licence
  requires them.

Releasing
=========

The version comes from the git tag (setuptools-scm); there is nothing to bump by hand. On
``main``, move the unreleased section of ``docs/about/changelog.rst`` to the new version, then::

    git tag v0.2.0
    git push origin v0.2.0

The ``release`` workflow builds the sdist and wheel, checks that they carry the tag's version,
and publishes them as a GitHub release with notes generated from the merged pull requests.

Pull Request Guideline
-----------------------

For merging, you should:

1. Include passing tests (``tox -e check``, ``tox -e typecheck`` and ``pytest -m "not local"``).
2. Update documentation when there's new API, functionality etc.
3. Add a note under the unreleased version in ``docs/about/changelog.rst``.

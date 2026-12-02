# `icemesh` developer documentation

If you're looking for user documentation, go [here](README.md).

## Development install

This package requires very specific dependency version, collected from specific locations.
Specifically, torch 2.8.0+x and torch-scatter 2.1.2+pt28x
Unfortunately, this precludes directly using one of the convenient package management systems.
For example, we cannot directly use pip or conda to install all dependencies.
Instead, we provide a bash script `install_torch.sh` to make installation more convenient.

First install Julia and Julia dependencies.

```shell
# Note that this must be done outside a conda environment.
./install_wavi.sh
```

Note that `install_torch.sh` installs the required versions of torch etc.
It should be preceded by installing python 3.10 and followed by installing any other dependencies, e.g. `pip install -e .[dev]`.


```shell
# Create a virtual environment, e.g. with
python -m venv env

# activate virtual environment
source env/bin/activate

# make sure to have a recent version of pip and setuptools
python -m pip install --upgrade pip setuptools

# install the specific torch dependencies.
./install_torch.sh cpu  #CUDA options: cu126, cu128, cu129

# (from the project root directory)
# install icemesh as an editable package
python -m pip install --no-cache-dir --editable .[pyg]
# install development dependencies
python -m pip install --no-cache-dir --editable .[pyg,dev]
# install documentation dependencies only
python -m pip install --no-cache-dir --editable .[pyg,docs]
```

Afterwards check that the install directory is present in the `PATH` environment variable.

## Running the tests

There are two ways to run tests.

The first way requires an activated virtual environment with the development tools installed:

```shell
pytest -v
```

The second is to use `tox`, which can be installed separately (e.g. with `pip install tox`), i.e. not necessarily inside the virtual environment you use for installing `icemesh`, but then builds the necessary virtual environments itself by simply running:

```shell
tox
```

Testing with `tox` allows for keeping the testing environment separate from your development environment.
The development environment will typically accumulate (old) packages during development that interfere with testing; this problem is avoided by testing with `tox`.

### Test coverage

In addition to just running the tests to see if they pass, they can be used for coverage statistics, i.e. to determine how much of the package's code is actually executed during tests.
In an activated virtual environment with the development tools installed, inside the package directory, run:

```shell
coverage run
```

This runs tests and stores the result in a `.coverage` file.
To see the results on the command line, run

```shell
coverage report
```

`coverage` can also generate output in HTML and other formats; see `coverage help` for more information.

## Linting and formatting

[Ruff](https://docs.astral.sh/ruff/) checks Python code and imports and formats Python files under `src/` and `tests/`.
GitHub Actions runs check-only linting and formatting on every branch push and on pull requests targeting `main`.

### Install the pre-commit hooks

We recommend installing the hooks before making your first contribution. From the repository root, run the following
once per clone using a Python 3.10 or newer tools environment that you intend to keep. This setup does not require
installing `icemesh`, PyTorch, Julia, or any simulation data.

```shell
python -m pip install pre-commit
pre-commit install --install-hooks
pre-commit run --all-files
```

On each commit, the hooks apply safe lint fixes and formatting to staged Python files. If a hook changes a file, review
the changes, re-stage the intended edits, and retry the commit. If Ruff reports a finding it cannot fix automatically,
address it manually before re-staging. Run `pre-commit run --all-files` at any time to check and fix all tracked Python
files in scope.

### Run Ruff directly

Ruff is included in the `dev` extra. For a lint-only setup, install just the pinned version below in a tools environment.

```shell
python -m pip install 'ruff==0.17.6'

# Check only, as in CI.
ruff check src tests
ruff format --check src tests

# Apply safe lint fixes and formatting.
ruff check --fix src tests
ruff format src tests
```

When upgrading Ruff, update the version in `pyproject.toml`, `.github/workflows/lint.yml`,
`.pre-commit-config.yaml`, and the standalone install command above together.

## Generating the API docs

```shell
cd docs
make html
```

The documentation will be in `docs/_build/html`

If you do not have `make` use

```shell
sphinx-build -b html docs docs/_build/html
```

To find undocumented Python objects run

```shell
cd docs
make coverage
cat _build/coverage/python.txt
```

To [test snippets](https://www.sphinx-doc.org/en/master/usage/extensions/doctest.html) in documentation run

```shell
cd docs
make doctest
```

## Versioning

Bumping the version across all files is done with [bump-my-version](https://github.com/callowayproject/bump-my-version), e.g.

```shell
bump-my-version bump major  # bumps from e.g. 0.3.2 to 1.0.0
bump-my-version bump minor  # bumps from e.g. 0.3.2 to 0.4.0
bump-my-version bump patch  # bumps from e.g. 0.3.2 to 0.3.3
```

## Making a release

This section describes how to make a release in 3 parts:

1. preparation
1. making a release on PyPI
1. making a release on GitHub

### (1/3) Preparation


1. Verify that the information in [`CITATION.cff`](CITATION.cff) is correct.
1. Make sure the [version has been updated](#versioning).
1. Run the unit tests with `pytest -v`

### (2/3) PyPI

In a new terminal:

```shell
# OPTIONAL: prepare a new directory with fresh git clone to ensure the release
# has the state of origin/main branch
cd $(mktemp -d icemesh.XXXXXX)
git clone git@github.com:IceGraphs/icemesh .

# make sure to have a recent version of pip and the publishing dependencies
python -m pip install --upgrade pip
python -m pip install .[publishing]

# create the source distribution and the wheel
python -m build

# upload to test pypi instance (requires credentials)
python -m twine upload --repository testpypi dist/*
```

Visit
[https://test.pypi.org/project/icemesh](https://test.pypi.org/project/icemesh)
and verify that your package was uploaded successfully. Keep the terminal open, we'll need it later.

In a new terminal, without an activated virtual environment or an env directory:

```shell
cd $(mktemp -d icemesh-test.XXXXXX)

# prepare a clean virtual environment and activate it
python -m venv env
source env/bin/activate

# make sure to have a recent version of pip and setuptools
python -m pip install --upgrade pip

# install from test pypi instance:
python -m pip -v install --no-cache-dir \
--index-url https://test.pypi.org/simple/ \
--extra-index-url https://pypi.org/simple icemesh
```

Check that the package works as it should when installed from pypitest.

Then upload to pypi.org with:

```shell
# Back to the first terminal,
# FINAL STEP: upload to PyPI (requires credentials)
python -m twine upload dist/*
```

### (3/3) GitHub

Don't forget to also make a [release on GitHub](https://github.com/IceGraphs/icemesh/releases/new).GitHub-Zenodo integration will also trigger Zenodo into making a snapshot of your repository and sticking a DOI on it.

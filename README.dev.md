# `icemesh` developer documentation

If you're looking for user documentation, go [here](README.md).

## Development install

PyTorch 2.8.0 is a runtime dependency. To select a CPU or CUDA build, install the matching wheel before installing
`icemesh`. For example, the package CI installs the CPU build with:

```shell
python -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cpu
```

For notebook workflows that also need native PyTorch Geometric extensions, `install_torch.sh` installs them from the
matching wheel index. Building the Python package itself does not require PyTorch or those extensions.

If you plan to run WAVI simulations, install Julia and its dependencies:

```shell
# Note that this must be done outside a conda environment.
./install_wavi.sh
```

Use Python 3.10 for the development environment, as in package CI:

```shell
# Create a virtual environment, e.g. with
python -m venv env

# activate virtual environment
source env/bin/activate

# make sure to have a recent version of pip and setuptools
python -m pip install --upgrade pip setuptools

# Install the CPU PyTorch wheel, or use ./install_torch.sh cu126 for CUDA and native extensions.
python -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cpu

# Install icemesh and the development tools from the project root.
python -m pip install --editable '.[dev]'
# Use '.[dev,pyg]' for the PyG notebooks or '.[dev,docs]' to build the docs.
```

Afterwards check that the install directory is present in the `PATH` environment variable.

## Running the tests

There are two ways to run tests.

The first way requires an activated virtual environment with the development tools installed. To run the same
data-independent tests as GitHub Actions:

```shell
python -m pytest -v -m "not integration"
```

The second is to use `tox`, which can be installed separately (e.g. with `pip install tox`), i.e. not necessarily inside the virtual environment you use for installing `icemesh`, but then builds the necessary virtual environments itself by simply running:

```shell
tox
```

By default, `tox` runs the data-independent tests in environments separate from your development environment.

### WAVI integration tests

The tests marked `integration` require the simulation data and reference mesh files specified in
`tests/wavi_to_mesh_config.yaml`, as well as Bash for `tests/compare.sh`. Point `mesh_subdir` at a disposable output
directory distinct from the reference directory: the tests delete and regenerate outputs there. Run the integration
suite from the repository root on a machine with access to the data:

```shell
python -m pytest -v -m integration
```

### Test coverage

In addition to just running the tests to see if they pass, they can be used for coverage statistics, i.e. to determine how much of the package's code is actually executed during tests.
In an activated virtual environment with the development tools installed, inside the package directory, run:

```shell
coverage run -m pytest -m "not integration"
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
1. Run the unit tests with `python -m pytest -v -m "not integration"`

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

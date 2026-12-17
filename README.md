# 4D Flow Tools

This a collection of Python tools written in Python that will aid in physics-based analysis of 4D Flow MRI. The most useful script is probably ``read_dicoms.py``, which reads in a 4D Flow DICOM dataset and exports it as a (.vti, .mat, .h5).

## Setup

1. Clone repository with ``git clone --recursive https://github.com/b-k-hardy/flow_tools.git``. Recursive option is necessary to ensure that the *v*WERP submodule is downloaded. If only the base repository is desired, omit the ``--recursive`` option.
2. The dependencies for this repository are managed with [uv](https://docs.astral.sh/uv/). I would recommend using uv (because it's cool!) but any Python package manager that can use a ``pyproject.toml`` will work.
3. Run ``uv sync`` from the repository root. This installs the dependencies along with ``flow_tools`` itself as an editable install, so changes under ``src/`` take effect immediately. To use it from another project, run ``uv add --editable /path/to/flow_tools`` there.
4. Set paths in ``config/code_paths.toml``. Note that these features are all optional -- I like to automate analysis in Python, but this codebase can also be used primarily for its DICOM reader + MAT file exporter for a pipeline implemented in MATLAB.

## Layout

- ``src/flow_tools/`` is the installable package, e.g. ``from flow_tools.patient4Dflow.patient_class import Patient4DFlow``.
- ``read_dicoms.py`` and ``driver_code.py`` are scripts that sit outside the package. Run them from the repository root, since ``config/`` and ``data/`` are found relative to the working directory: ``uv run read_dicoms.py``, then ``uv run driver_code.py``.

## *v*WERP

The *v*WERP repository is accessible on a [Umich EECS Gitlab instance](https://gitlab.eecs.umich.edu/david.marlevi/vwerp). There may be annoying permission errors based on how your ssh keys are set up. For reference, I included *v*WERP as a submodule to ensure that I always had a clean copy of the relative pressure estimators available. It is not required to download *v*WERP as a submodule; it is merely a convenience. Under you can write a custom path to your *v*WERP directory.

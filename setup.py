import re
from pathlib import Path

from setuptools import setup, find_packages

# Read __version__ from src/__init__.py without importing it (numpy et al.
# aren't installed yet at setup time).
version = re.search(r"__version__ = '([^']+)'",
                    Path(__file__).parent.joinpath('src', '__init__.py').read_text()).group(1)

setup(
    name="boltzmann_simulation",
    version=version,
    packages=find_packages(),
    # Everything src/ imports at run time. numba/joblib/cvxpy were previously
    # omitted, so `pip install -e .` produced a package that raised
    # ModuleNotFoundError on import of the shock driver. Versions this release
    # was developed and validated against (2026-07-16): numpy 2.2.6,
    # scipy 1.15.3, matplotlib 3.10.8, numba 0.63.1, joblib 1.5.3, cvxpy 1.7.5.
    # Not pinned here — see README/lockfile if exact reproduction matters, since
    # a numba or numpy release can move results under you.
    install_requires=[
        "numpy",
        "scipy",
        "matplotlib",
        "numba",    # @njit: collide, moments, maxent, shock_helper
        "joblib",   # per-cell parallel step in drivers/boltzmann_shock
        "cvxpy",    # dual seed in shock_helper.solve_group_cvxpy
    ],
    extras_require={"test": ["pytest"]},
    author="Anthony Chang",
    author_email="anthc23@uci.edu",
    description="Multi-Group Maximum Entropy (MGME) solver for the Boltzmann equation",
    # numpy>=2.2 and numba>=0.63 both require 3.10+; the old ">=3.6" was a
    # claim this package could not honour.
    python_requires=">=3.10",
)
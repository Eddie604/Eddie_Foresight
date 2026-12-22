import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
from .core import Rinko as Rinko
from .science import attach_science

attach_science(Rinko)

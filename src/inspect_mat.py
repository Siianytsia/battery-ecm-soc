from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat


def describe(name, value):
    if hasattr(value, "_fieldnames"):          # MATLAB struct (loadmat)
        for field in value._fieldnames:
            describe(f"{name}.{field}", getattr(value, field))
    elif isinstance(value, h5py.Group):        # MATLAB struct (v7.3)
        for key in value:
            describe(f"{name}.{key}", value[key])
    else:
        a = np.asarray(value).squeeze()
        if a.size and np.issubdtype(a.dtype, np.number):
            print(f"  {name:28s} {str(a.shape):12s} first={a.flat[0]:.5g} "
                  f"last={a.flat[-1]:.5g} min={np.nanmin(a):.5g} max={np.nanmax(a):.5g}")
        else:
            print(f"  {name:28s} {str(a.shape):12s} {a.dtype}")


if __name__ == "__main__":
    for path in sorted(Path("data").rglob("*.mat")):
        print(f"\n{path}  ({path.stat().st_size / 1e6:.1f} MB)")
        try:
            contents = loadmat(path, squeeze_me=True, struct_as_record=False)
            print("  format: loadmat")
            for key, value in contents.items():
                if not key.startswith("__"):
                    describe(key, value)
        except NotImplementedError:
            print("  format: v7.3 (h5py)")
            with h5py.File(path) as f:
                for key in f:
                    if not key.startswith("#"):
                        describe(key, f[key])

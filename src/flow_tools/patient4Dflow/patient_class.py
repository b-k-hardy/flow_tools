"""Module that defines the Patient4DFlow class."""

import logging
import subprocess
import tomllib
from pathlib import Path

import h5py
import numpy as np
import pyvista as pv
import scipy.io as sio
from scipy import ndimage
from tqdm import tqdm

import flow_tools.patient4Dflow.plot_results as pr
import flow_tools.patient4Dflow.seg_module as sm

PA_TO_MMHG = 0.00750061683
PARAVIEW_SCRIPT = Path(__file__).resolve().parents[1] / "paraview_scripts" / "paraview_trace.py"

logger = logging.getLogger(__name__)


# FIXME: I think I've done some goofy things in terms of modifying in-place or adding instance variables. May need to rethink idk
class Patient4DFlow:
    """Class to store and analyze 4D flow MRI data for a single patient.

    Specialized helper functions are contained in additional modules of the patient4Dflow library.
    """

    def __init__(self, data_id: str, data_directory: str | Path | None = None) -> None:
        """Initialize Patient4DFlow object by loading data from HDF5 files.

        Args:
            data_id (str): ID of patient. Needs to be the same as the one given in `read_dicoms.py`.
            data_directory (str | None, optional): Option to override default data directory path. Defaults to None.

        """
        self.id = data_id
        self.data_directory = Path(f"data/{data_id}") if data_directory is None else Path(data_directory)
        self.flow_data, self.dx, self.dt, self.res, self.mask = self._load_data()

        # A dynamic mask has a time axis (x, y, z, t). The geometry steps need a single 3D mask, so they use every voxel
        # that is inside the vessel at any point in the cycle.
        self.is_dynamic = self.mask.ndim == 4
        self.reference_mask = self.mask.max(axis=-1) if self.is_dynamic else self.mask

    def __str__(self) -> str:
        """Print patient ID and data directory."""
        return f"Patient ID: {self.id} @ location {self.data_directory}"

    def _load_data(self) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
        """Load flow data and segmentation from HDF5 files."""
        with h5py.File(self.data_directory / "h5" / f"{self.id}_vel.h5", "r") as f:
            flow_data = np.asarray(f["v"])
            dx = np.asarray(f["dx"])
            dt = float(np.asarray(f["dt"]))
            res = np.asarray(f["res"])

        with h5py.File(self.data_directory / "h5" / f"{self.id}_mask.h5", "r") as f:
            # collapse any segment labels to 0/1; float64 because MATLAB won't multiply int16 and double arrays
            mask = (np.asarray(f["mask"]) != 0).astype(np.float64)

        return flow_data, dx, dt, res, mask

    def add_skeleton(self) -> None:
        """Create a skeleton from the segmentation and plot it."""
        skel_image, skel_rough, skeleton, skeleton_ddx = sm.smooth_skeletonize(self.reference_mask)
        self.skeleton, self.skeleton_ddx = sm.orient_against_flow(
            skeleton, skeleton_ddx, self.flow_data, self.reference_mask, self.dx
        )
        pr.plot_seg_skeleton(self.reference_mask, skel_image, skel_rough, self.skeleton)

    def draw_planes(self) -> None:
        """Call plane drawing tool and add inlet/outlet masks.

        Both masks are 3D and fixed in time, even for a dynamic mask. Multiply by a frame of self.mask to get the part
        of the plane that is inside the vessel at that time.
        """
        self.outlet, self.inlet = sm.plane_drawer(self.reference_mask, self.skeleton, self.skeleton_ddx, self.dx)
        self.inlet = ndimage.binary_dilation(self.inlet) * self.reference_mask
        self.outlet = ndimage.binary_dilation(self.outlet) * self.reference_mask

    def export_to_mat(self, output_dir: None | str = None) -> None:
        """Export flow velocity struct and mask data to MATLAB .mat files.

        Args:
            output_dir (None | str, optional): Path to mat output directory. Defaults to None to autogenerate directory.

        """
        if output_dir is not None:
            output_dir = f"{self.data_directory}/{output_dir}"
        else:
            output_dir = f"{self.data_directory}/{self.id}_mat_files"

        # make sure output path exists, create directory if not
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        # navigate MATLAB instance to current working directory to call custom function
        logger.info("Exporting velocity structs...")

        vx = self.flow_data[0, :, :, :, :].copy()
        vy = self.flow_data[1, :, :, :, :].copy()
        vz = self.flow_data[2, :, :, :, :].copy()
        vx_dict = {"im": vx, "PixDim": self.dx, "dt": self.dt, "res": self.res}
        vy_dict = {"im": vy, "PixDim": self.dx, "dt": self.dt, "res": self.res}
        vz_dict = {"im": vz, "PixDim": self.dx, "dt": self.dt, "res": self.res}
        # this weird format is to make sure the struct is preserved for MATLAB
        vel_output = {"v": np.array([vx_dict, vy_dict, vz_dict], dtype=object).T}

        sio.savemat(output_dir + f"/{self.id}_vel.mat", vel_output)

        logger.info("Exporting masks...")
        sio.savemat(
            output_dir + f"/{self.id}_masks.mat",
            {"mask": self.mask, "inlet": self.inlet, "outlet": self.outlet},
        )

    def export_to_h5(self, output_dir: None | str = None) -> None:
        """Export flow velocity and mask data to HDF5 format.

        Args:
            output_dir (None | str, optional): Path to h5 output directory. Defaults to None to autogenerate directory.

        """
        if output_dir is not None:
            output_dir = f"{self.data_directory}/{output_dir}"
        else:
            output_dir = f"{self.data_directory}/{self.id}_h5_files"

        # make sure output path exists, create directory if not
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        logger.info("Exporting velocity to HDF5...")

        with h5py.File(f"{output_dir}/{self.id}_vel.h5", "w") as f:
            f.create_dataset("velocity", data=self.flow_data)

        with h5py.File(f"{output_dir}/{self.id}_masks.h5", "w") as f:
            f.create_dataset("mask", data=self.mask)
            f.create_dataset("inlet", data=self.inlet)
            f.create_dataset("outlet", data=self.outlet)

    def get_ste_drop(self) -> None:
        """Use matlabengine to call STE MATLAB function and estimate a pressure drop.

        It is significantly more reliable to load the .mat data in the MATLAB function than to pass it as an argument
        in this function. Make sure to export the data to .mat files with export_to_mat() before running this function.
        """
        if self.is_dynamic:
            raise NotImplementedError("vWERP's STE estimator only accepts a mask that is fixed in time.")

        output = run_matlab_function(
            load_executable_path("matlab"),
            "/Users/bkhardy/Developer/GitHub/flow_tools",
            "out.mat",
            "ste",
            f"{self.data_directory}/{self.id}_mat_files/{self.id}_vel.mat",
            f"{self.data_directory}/{self.id}_mat_files/{self.id}_masks.mat",
            "resample",
            2,
        )

        self.times = np.array(output["times"]).flatten()
        self.dp_STE = np.array(output["dP"]).flatten() * PA_TO_MMHG
        self.p_STE = np.array(output["P"]) * PA_TO_MMHG

    def export_p_field_to_vti(self, output_dir: None | str = None) -> None:
        """Export pressure field to VTK ImageData format.

        Args:
            output_dir (None | str, optional): Path to vti output directory. Defaults to None to autogenerate directory.

        """
        if output_dir is not None:
            output_dir = f"{self.data_directory}/{output_dir}"
        else:
            output_dir = f"{self.data_directory}/{self.id}_STE_vti"

        # make sure output path exists, create directory if not
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        logger.info("Exporting pressure to VTI...")
        for t in tqdm(range(self.p_STE.shape[-1])):
            # write pressure field one timestep at a time
            p = self.p_STE[:, :, :, t].copy()  # * self.mask
            out_path = f"{output_dir}/{self.id}_p_STE_{t:03d}.vti"

            frame = pv.ImageData(dimensions=np.asarray(p.shape, dtype=int) + 1, spacing=self.dx / 2)
            frame.cell_data["Pressure"] = p.flatten(order="F")
            frame.save(out_path)

            # NOTE: CURRENTLY ASSUMING RESAMPLING FACTOR of 2...

    def plot_dp(self) -> None:
        """Plot estimated pressure drop over time. Exports as a pdf file."""
        figure = pr.plot_dp(self.times, self.dp_STE, self.id)
        figure.savefig(f"{self.id}_STE_dP.pdf")

    def paraview_analysis(self) -> None:
        """Run pvbatch script for post-processing.

        This script will output a video showing the velocity and pressure fields over time. It needs the velocity .vti
        files from `read_dicoms.py` and the pressure .vti files from export_p_field_to_vti().
        """
        subprocess.run(
            [
                load_executable_path("pvbatch"),
                str(PARAVIEW_SCRIPT),
                self.id,
                str(self.data_directory),
                str(self.res[-1]),
            ],
            check=False,
        )


def load_executable_path(name: str) -> str:
    """Look up the path to an external program (pvbatch or matlab) in config/code_paths.toml.

    Like the data/ directory, config/ is looked up relative to where Python is run from.
    """
    with Path("config/code_paths.toml").open("rb") as f:
        return tomllib.load(f)["executables"][name]


def run_matlab_function(
    matlab_exe: str,
    matlab_path: str | Path,
    out_mat: str | Path,
    *args: str,
    wrapper: str = "pressure_wrapper",
    timeout_s: int = 300,
) -> dict:
    """Run MATLAB wrapper via subprocess and return loaded outputs.

    matlab_exe: path to matlab executable (or just "matlab" if on PATH)
    matlab_path: folder containing pressure_wrapper.m and dependencies
    out_mat: output .mat file path
    args: arguments forwarded to run_myfunc
    """
    matlab_path = str(Path(matlab_path).resolve())
    out_mat = str(Path(out_mat).resolve())

    # Build MATLAB command string safely.
    # Use double quotes in MATLAB strings; escape embedded quotes.
    def mstr(x: str | int | bool) -> str:
        if isinstance(x, str):
            return '"' + x.replace('"', '""') + '"'
        if isinstance(x, bool):
            return "true" if x else "false"
        if isinstance(x, int):
            return str(x)
        raise TypeError(f"Unexpected type {type(x)} for mstr")

    # Add paths and call wrapper
    matlab_cmd = (
        f"addpath(genpath({mstr(matlab_path)})); {wrapper}({mstr(out_mat) + ''.join([', ' + mstr(a) for a in args])});"
    )
    print(matlab_cmd)

    cmd = [matlab_exe, "-batch", matlab_cmd]

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )

    # If MATLAB errors, you'll often still get stderr + (maybe) out_mat with err struct.
    if proc.returncode != 0:
        extra = ""
        if Path(out_mat).exists():
            try:
                m = sio.loadmat(out_mat, simplify_cells=True)
                if "err" in m:
                    extra = f"\nMATLAB err.message: {m['err'].get('message')}"
            except Exception:
                pass
        raise RuntimeError(
            f"MATLAB failed (code {proc.returncode}).\nSTDOUT:\n{proc.stdout}\n\nSTDERR:\n{proc.stderr}{extra}",
        )

    if not Path(out_mat).exists():
        raise FileNotFoundError(f"MATLAB finished but did not create output file: {out_mat}")

    try:
        mat = {}
        with h5py.File(out_mat, "r") as f:
            for key in f:
                mat[key] = np.asarray(f[key]).T
    except OSError:
        # Fall back to scipy for older MATLAB versions that don't support HDF5 output
        mat = sio.loadmat(out_mat, simplify_cells=True)

    if "err" in mat:
        raise RuntimeError(f"MATLAB saved an error struct: {mat['err']}")

    # if "out" not in mat:
    #    raise KeyError(f"Expected variable 'out' in {out_mat}, got keys: {list(mat.keys())}")

    return mat

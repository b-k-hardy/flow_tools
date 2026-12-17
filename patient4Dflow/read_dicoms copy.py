"""Module for reading in DICOM files and converting them to numpy arrays."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import nrrd
import numpy as np
import pydicom
from pydicom.dataset import Dataset

logger = logging.getLogger(__name__)


def import_segmentation(seg_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Import segmentation from an NRRD file.

    Args:
        seg_path (str): path to the NRRD file

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: segmentation, origin, spacing

    """
    seg_data = nrrd.read(seg_path)
    segmentation = seg_data[0]
    header = seg_data[1]
    origin = np.array(header["space origin"])
    spacing = np.array(header["space directions"])

    return segmentation, origin, spacing


def _normalize(vec: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """Return a unit vector, or fallback if norm is near zero."""
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        return fallback.copy()
    return vec / norm


def _series_orientation(ds: Dataset) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract row/column/slice direction vectors from DICOM orientation metadata."""
    if hasattr(ds, "ImageOrientationPatient"):
        iop = np.asarray(ds.ImageOrientationPatient, dtype=float)
        if iop.size >= 6:
            row_cos = _normalize(iop[:3], np.array([1.0, 0.0, 0.0]))
            col_cos = _normalize(iop[3:6], np.array([0.0, 1.0, 0.0]))
            slice_cos = np.cross(row_cos, col_cos)
            slice_cos = _normalize(slice_cos, np.array([0.0, 0.0, 1.0]))
            # Re-orthogonalize to reduce numeric drift
            col_cos = _normalize(np.cross(slice_cos, row_cos), np.array([0.0, 1.0, 0.0]))
            basis = np.column_stack([row_cos, col_cos, slice_cos])
            return row_cos, col_cos, slice_cos, basis

    row_cos = np.array([1.0, 0.0, 0.0])
    col_cos = np.array([0.0, 1.0, 0.0])
    slice_cos = np.array([0.0, 0.0, 1.0])
    basis = np.column_stack([row_cos, col_cos, slice_cos])
    return row_cos, col_cos, slice_cos, basis


def _parse_acquisition_time_seconds(value: object) -> float | None:
    """Parse DICOM AcquisitionTime to seconds from midnight."""
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None

    frac = "0"
    if "." in raw:
        raw, frac = raw.split(".", maxsplit=1)

    raw = raw.zfill(6)
    try:
        hh = int(raw[:2])
        mm = int(raw[2:4])
        ss = int(raw[4:6])
        return hh * 3600 + mm * 60 + ss + float(f"0.{frac}")
    except ValueError:
        return None


def _time_key(ds: Dataset) -> tuple[float, Literal["physical", "index"]]:
    """Extract temporal sort key from DICOM metadata."""
    if hasattr(ds, "TriggerTime"):
        return float(ds.TriggerTime) * 1e-3, "physical"  # TriggerTime is typically ms

    acq_s = _parse_acquisition_time_seconds(getattr(ds, "AcquisitionTime", None))
    if acq_s is not None:
        return acq_s, "physical"

    for key in ("TemporalPositionIndex", "TemporalPositionIdentifier", "AcquisitionNumber", "InstanceNumber"):
        if hasattr(ds, key):
            return float(getattr(ds, key)), "index"

    return 0.0, "index"


def _slice_position(ds: Dataset, slice_cos: np.ndarray) -> float:
    """Compute scalar slice position for robust z sorting."""
    if hasattr(ds, "ImagePositionPatient"):
        ipp = np.asarray(ds.ImagePositionPatient, dtype=float)
        if ipp.size >= 3:
            return float(np.dot(ipp[:3], slice_cos))

    if hasattr(ds, "SliceLocation"):
        return float(ds.SliceLocation)

    if hasattr(ds, "InstanceNumber"):
        return float(ds.InstanceNumber)

    return 0.0


def _rounded_key(value: float, decimals: int) -> float:
    """Normalize floating key values for grouping."""
    return float(np.round(float(value), decimals=decimals))


def _extract_velocity_encoding_direction(ds: Dataset) -> np.ndarray | None:
    """Extract velocity encoding direction (patient coordinates) when available."""

    def _coerce_vec(value: object) -> np.ndarray | None:
        try:
            vec = np.asarray(value, dtype=float).reshape(-1)
        except Exception:
            return None
        if vec.size != 3:
            return None
        return _normalize(vec, np.array([0.0, 0.0, 1.0]))

    for key in ("VelocityEncodingDirection", "PCVelocityEncodingDirection"):
        if hasattr(ds, key):
            vec = _coerce_vec(getattr(ds, key))
            if vec is not None:
                return vec

    for seq_key in ("MRVelocityEncodingSequence", "VelocityEncodingAcquisitionSequence"):
        if hasattr(ds, seq_key):
            seq = getattr(ds, seq_key)
            if len(seq) > 0:
                vec = _extract_velocity_encoding_direction(seq[0])
                if vec is not None:
                    return vec

    for fg_key in ("SharedFunctionalGroupsSequence", "PerFrameFunctionalGroupsSequence"):
        if hasattr(ds, fg_key):
            seq = getattr(ds, fg_key)
            if len(seq) > 0:
                vec = _extract_velocity_encoding_direction(seq[0])
                if vec is not None:
                    return vec

    return None


def _hint_to_patient_direction(hint: str | None) -> np.ndarray | None:
    """Map series direction hint to patient-coordinate unit vector (LPS)."""
    if hint is None:
        return None

    key = hint.lower()
    mapping = {
        "rl": np.array([1.0, 0.0, 0.0]),
        "lr": np.array([-1.0, 0.0, 0.0]),
        "ap": np.array([0.0, 1.0, 0.0]),
        "pa": np.array([0.0, -1.0, 0.0]),
        "fh": np.array([0.0, 0.0, 1.0]),
        "hf": np.array([0.0, 0.0, -1.0]),
    }
    return mapping.get(key)


def _read_series(
    dicom_path: str,
    *,
    apply_rescale: bool,
) -> tuple[np.ndarray, np.ndarray, float, dict]:
    """Read a DICOM series as a 4D array [row, col, slice, time]."""
    logger.info("globbing %s", dicom_path)
    files = [pydicom.dcmread(fname) for fname in Path(dicom_path).glob("*") if Path(fname).is_file()]
    logger.info("file count: %d", len(files))

    slices: list[Dataset] = []
    skipcount = 0
    for ds in files:
        has_pixels = hasattr(ds, "pixel_array") or hasattr(ds, "PixelData")
        has_spatial = hasattr(ds, "ImagePositionPatient") or hasattr(ds, "SliceLocation")
        if has_pixels and has_spatial:
            slices.append(ds)
        else:
            skipcount += 1

    if skipcount > 0:
        logger.warning("skipped non-image/non-spatial files: %d", skipcount)
    if not slices:
        raise ValueError(f"No usable DICOM image slices found in {dicom_path}")

    ref = slices[0]
    row_cos, col_cos, slice_cos, image_basis = _series_orientation(ref)

    records: list[tuple[float, float, Dataset]] = []
    time_mode: Literal["physical", "index"] = "index"
    for ds in slices:
        t_key, t_mode = _time_key(ds)
        if time_mode == "index" and t_mode == "physical":
            time_mode = "physical"
        z_key = _slice_position(ds, slice_cos)
        records.append((t_key, z_key, ds))

    time_decimals = 6 if time_mode == "physical" else 3
    times_unique = sorted({_rounded_key(t, time_decimals) for t, _, _ in records})
    z_unique = sorted({_rounded_key(z, 4) for _, z, _ in records})

    nt = len(times_unique)
    nz = len(z_unique)

    first_image = records[0][2].pixel_array
    nrow, ncol = first_image.shape
    img4d = np.zeros((nrow, ncol, nz, nt), dtype=np.float64)
    filled = np.zeros((nz, nt), dtype=bool)

    t_index = {t: i for i, t in enumerate(times_unique)}
    z_index = {z: i for i, z in enumerate(z_unique)}

    for t_val, z_val, ds in records:
        ti = t_index[_rounded_key(t_val, time_decimals)]
        zi = z_index[_rounded_key(z_val, 4)]

        img2d = ds.pixel_array.astype(np.float64)
        if apply_rescale:
            slope = float(getattr(ds, "RescaleSlope", 1.0))
            intercept = float(getattr(ds, "RescaleIntercept", 0.0))
            img2d = img2d * slope + intercept

        if filled[zi, ti]:
            logger.debug("Duplicate frame encountered at (z=%d, t=%d); overwriting", zi, ti)
        img4d[:, :, zi, ti] = img2d
        filled[zi, ti] = True

    if not np.all(filled):
        missing = int(np.size(filled) - np.count_nonzero(filled))
        logger.warning("Series %s has %d missing (z,t) frames; leaving zeros.", dicom_path, missing)

    pixel_spacing = np.asarray(getattr(ref, "PixelSpacing", [1.0, 1.0]), dtype=float)
    if len(z_unique) > 1:
        z_diffs = np.diff(np.asarray(z_unique, dtype=float))
        slice_spacing_mm = float(np.median(np.abs(z_diffs)))
    else:
        slice_spacing_mm = float(getattr(ref, "SpacingBetweenSlices", getattr(ref, "SliceThickness", 1.0)))

    dx = np.array([pixel_spacing[0], pixel_spacing[1], slice_spacing_mm], dtype=float) * 1e-3

    if nt > 1 and time_mode == "physical":
        dt = float(np.median(np.diff(np.asarray(times_unique, dtype=float))))
    else:
        dt = 1.0

    meta = {
        "row_cos": row_cos,
        "col_cos": col_cos,
        "slice_cos": slice_cos,
        "image_basis": image_basis,
        "time_mode": time_mode,
        "velocity_encoding_direction": _extract_velocity_encoding_direction(ref),
    }
    return img4d, dx, dt, meta


def _plot_orthogonal(data4d: np.ndarray, check_t: int, dx: np.ndarray) -> None:
    """Plot 3 orthogonal slices for quick orientation checks."""
    check_t = int(np.clip(check_t, 0, data4d.shape[-1] - 1))
    frame = data4d[:, :, :, check_t]

    ax_aspect = dx[1] / dx[0]
    sag_aspect = dx[1] / dx[2]
    cor_aspect = dx[2] / dx[0]

    a1 = plt.subplot(2, 2, 1)
    plt.imshow(frame[:, :, frame.shape[2] // 2], cmap="gray")
    a1.set_aspect(ax_aspect)

    a2 = plt.subplot(2, 2, 2)
    plt.imshow(frame[:, frame.shape[1] // 2, :], cmap="gray")
    a2.set_aspect(sag_aspect)

    a3 = plt.subplot(2, 2, 3)
    plt.imshow(frame[frame.shape[0] // 2, :, :].T, cmap="gray")
    a3.set_aspect(cor_aspect)

    plt.show()


def import_flow(
    paths: tuple[str, str, str],
    vencs: tuple[int, int, int],
    phase_range: int = 4096,
    check: None | int = None,
    direction_hints: None | tuple[str | None, str | None, str | None] = None,
) -> tuple[np.ndarray, np.ndarray, np.floating]:
    """Import 4D flow phase data and orient velocity vectors using DICOM metadata.

    Args:
        paths (tuple[str, str, str]): DICOM directories for phase-contrast series
        vencs (tuple[int, int, int]): venc values in cm/s for each phase series
        phase_range (int, optional): phase encoding range. Defaults to 4096.
        check (None | int, optional): timestep index to preview. Defaults to None.
        direction_hints (tuple[str | None, ...] | None, optional): parsed direction hints from sequence names.

    Returns:
        tuple[np.ndarray, np.ndarray, np.floating]: velocity data [3, x, y, z, t], spacing dx [3], dt [s]

    """
    scalar_components: list[np.ndarray] = []
    encoding_dirs_patient: list[np.ndarray | None] = []

    image_basis: np.ndarray | None = None
    dx = np.array([1.0, 1.0, 1.0])
    dt = np.float64(1.0)

    for i in range(3):
        img4d, dx_i, dt_i, meta = _read_series(paths[i], apply_rescale=True)
        scalar = img4d / phase_range * vencs[i] / 100.0  # cm/s to m/s
        scalar_components.append(scalar)

        if image_basis is None:
            image_basis = np.asarray(meta["image_basis"], dtype=float)
            dx = dx_i
            dt = np.float64(dt_i)

        enc_dir = meta.get("velocity_encoding_direction")
        if enc_dir is None and direction_hints is not None:
            enc_dir = _hint_to_patient_direction(direction_hints[i])
        encoding_dirs_patient.append(enc_dir)

        if check is not None:
            _plot_orthogonal(scalar, int(check), dx_i)

    flow_scalars = np.asarray(scalar_components)

    if image_basis is None:
        return flow_scalars, dx, dt

    if any(vec is None for vec in encoding_dirs_patient):
        logger.warning(
            "Missing velocity encoding directions in metadata for one or more series. "
            "Returning velocity components in acquisition-series order.",
        )
        return flow_scalars, dx, dt

    enc_basis = np.column_stack(
        [_normalize(np.asarray(vec, dtype=float), np.array([1.0, 0.0, 0.0])) for vec in encoding_dirs_patient],
    )
    if np.linalg.matrix_rank(enc_basis) < 3:
        logger.warning(
            "Velocity encoding direction vectors are not full-rank. Returning components in acquisition-series order.",
        )
        return flow_scalars, dx, dt

    # Measurements are line integrals along encoding directions (patient coordinates).
    # Convert to image-grid component basis so vector components align with voxel axes.
    transform = image_basis.T @ enc_basis
    flow_data = np.einsum("ab,bxyzt->axyzt", transform, flow_scalars)

    logger.info("Applied metadata-based velocity transform matrix:\n%s", np.array2string(transform, precision=4))
    return flow_data, dx, dt


def import_mag(dicom_path: str, check: None | int = None) -> np.ndarray:
    """Import 4D magnitude data from DICOM files.

    Args:
        dicom_path (str): directory containing magnitude DICOM files
        check (None | int, optional): timestep index to preview. Defaults to None.

    Returns:
        np.array: 4D magnitude array [x, y, z, t]

    """
    img4d, dx, _, _ = _read_series(dicom_path, apply_rescale=False)

    if check is not None:
        _plot_orthogonal(img4d, int(check), dx)

    return img4d


def import_ssfp(dicom_path: str, check: None | int = None) -> np.ndarray:
    """Import 3D steady-state free precession (SSFP) data from DICOM files.

    Args:
        dicom_path (str): directory containing SSFP DICOM files
        check (None | int, optional): retained for API compatibility. Defaults to None.

    Returns:
        np.array: 3D SSFP array [x, y, z]

    """
    img4d, dx, _, _ = _read_series(dicom_path, apply_rescale=False)
    img3d = img4d[:, :, :, 0]

    if check is not None:
        # Wrap as 4D to reuse plotting helper
        _plot_orthogonal(img3d[:, :, :, np.newaxis], 0, dx)

    return img3d


def find_dicom_dirs(dir_path: str) -> tuple[list[dict], list[dict]]:
    """Find relevant DICOM sub-directories.

    This includes sub-directories for 4D flow phase images, 4D flow magnitude images, and SSFP images.

    Args:
        dir_path (str): Absolute path to the data directory (root where all DICOMs are stored)

    Returns:
        tuple[list[dict], list[dict]]: list of 4D flow directories, list of SSFP directories

    """
    wip_list = []
    ssfp_list = []

    for dir_name in Path(dir_path).glob("**/"):
        logger.info("Checking %s", dir_name)

        try:
            fname = os.listdir(dir_name)[0]
            check_file = pydicom.dcmread(dir_name / fname, stop_before_pixels=True)
        except (IndexError, pydicom.errors.InvalidDicomError, IsADirectoryError):
            continue

        series_description = str(getattr(check_file, "SeriesDescription", "")).lower()
        sequence_name = str(getattr(check_file, "SequenceName", ""))
        series_number = int(getattr(check_file, "SeriesNumber", 0))

        if "flow" in series_description and sequence_name:
            wip_list.append({"wip": sequence_name, "series_num": series_number, "dir": str(dir_name)})
            logger.info("Found %s!", sequence_name)
        elif "ssfp" in series_description and sequence_name and int(getattr(check_file, "SliceThickness", 0)) != 0:
            ssfp_list.append({"wip": sequence_name, "series_num": series_number, "dir": str(dir_name)})
            logger.info("Found SSFP!")

    wip_list.sort(key=lambda w: w["series_num"])
    wip_list = wip_list[-4:]

    return wip_list, ssfp_list


def _parse_wip(wip_name: str) -> tuple[str, int | None]:
    """Extract phase direction and venc from sequence name."""
    wip = wip_name.lower()

    direction = "mag"
    for suffix in ("rl", "lr", "ap", "pa", "fh", "hf", "in"):
        if wip.endswith(suffix):
            direction = suffix
            break

    match = re.search(r"(\d{2,4})(?=(?:rl|lr|ap|pa|fh|hf|in)$)", wip)
    venc = int(match.group(1)) if match else None

    return direction, venc


def import_all_dicoms(dir_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.floating]:
    """Automatically walk through DICOM directory tree and import 4D flow files.

    Args:
       dir_path (str): path to data directory

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.floating]: mag, ssfp, flow, dx, dt

    """
    wip_list, ssfp_list = find_dicom_dirs(dir_path)

    phase_entries = []
    mag_entries = []
    for item in wip_list:
        direction, venc = _parse_wip(str(item["wip"]))
        entry = {
            "dir": str(item["dir"]),
            "series_num": int(item["series_num"]),
            "direction": direction,
            "venc": venc,
            "wip": str(item["wip"]),
        }
        if direction == "mag":
            mag_entries.append(entry)
        else:
            phase_entries.append(entry)

    phase_entries.sort(key=lambda e: e["series_num"])
    phase_entries = phase_entries[-3:]

    if len(phase_entries) != 3:
        raise ValueError(f"Expected 3 phase-contrast series, found {len(phase_entries)} from {wip_list}")

    if any(entry["venc"] is None for entry in phase_entries):
        raise ValueError(f"Could not parse venc values from phase series names: {[e['wip'] for e in phase_entries]}")

    if not mag_entries:
        raise ValueError(f"Could not identify magnitude series from flow directories: {wip_list}")

    mag_entries.sort(key=lambda e: e["series_num"])
    mag_path = mag_entries[-1]["dir"]

    flow_paths = tuple(str(entry["dir"]) for entry in phase_entries)
    vencs = tuple(int(entry["venc"]) for entry in phase_entries)
    direction_hints = tuple(str(entry["direction"]) for entry in phase_entries)

    mag_data = import_mag(mag_path)

    ssfp_data: np.ndarray
    if ssfp_list:
        ssfp_data = import_ssfp(str(ssfp_list[-1]["dir"]))
    else:
        ssfp_data = np.array([])

    flow_data, dx, dt = import_flow(flow_paths, vencs, direction_hints=direction_hints)

    return mag_data, ssfp_data, flow_data, dx, dt

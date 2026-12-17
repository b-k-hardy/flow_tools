"""Driver code to run analysis of 4D flow patient data and log code execution."""

import logging
import sys

from flow_tools.patient4Dflow import patient_class

logger = logging.getLogger(__name__)


def full_run(data_id: str) -> None:
    """Run full analysis pipeline for a single patient.

    The patient's DICOMs need to have been converted with `read_dicoms.py` first. This function can also be used as
    inspiration to show how the sub-functions are generally ordered. Of note:
    1. The first step is always to initialize the Patient4DFlow object.
    2. For any analysis, a skeleton will need to be added
    3. Inlet and outlet planes are drawn from the skeleton and are required for the .mat export
    4. Exporting the data to .mat MATLAB format is required for the STE pressure drop estimation
    5. The STE pressure drop estimation is a key part of the analysis and required for the remaining steps
    6. Exporting the pressure field to VTK format is optional, but can be useful for visualization
    7. Plotting the pressure drop over time is a key part of the analysis

    Args:
        data_id (str): Patient ID. Needs to be the same as the one given in `read_dicoms.py`.

    """
    patient = patient_class.Patient4DFlow(data_id)
    patient.add_skeleton()
    patient.draw_planes()
    patient.export_to_mat()
    patient.get_ste_drop()
    patient.export_p_field_to_vti()
    patient.plot_dp()


def main() -> None:
    """Run and log analysis of 4D flow data."""
    logging.basicConfig(stream=sys.stdout, level=logging.INFO)
    full_run("CR")


if __name__ == "__main__":
    main()

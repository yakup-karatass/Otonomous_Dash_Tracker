#!/usr/bin/env python3
"""Export reproducible homography matrices and metric scales from BEV config."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'python_bridge'))
from preprocessing import BevCalibration


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('configuration')
    parser.add_argument('output')
    args=parser.parse_args()
    calibration=BevCalibration(**json.loads(Path(args.configuration).read_text()))
    matrix,inverse=calibration.matrices()
    result=asdict(calibration)
    result.update(M=matrix.tolist(),M_inv=inverse.tolist(),
                  calibration_scope='Nominal planar calibration tested on the supplied 320x180 windshield-camera scene')
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()

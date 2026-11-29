"""Forward-camera lane-change support for the isolated oval test course.

This checks the visible destination corridor only. It is not a rear-traffic
safety system and must not authorize maneuvers in an open traffic scenario.
"""
import numpy as np
from obstacle_perception import build_ego_lane_roi


def destination_polys(left, right, current_lane, target_lane, width_px):
    left,right=np.asarray(left,float),np.asarray(right,float)
    if current_lane == target_lane:
        return left,right
    shift=np.array([0.,0.,width_px])
    return (left-shift,left) if target_lane=='LEFT' else (right,right+shift)


def visible_destination_clear(frame, valid_mask, left, right, detector):
    mask,_=build_ego_lane_roi(frame.shape,left,right)
    mask[:40]=False
    mask[-60:]=False
    count=int(mask.sum())
    if count<500 or np.count_nonzero(mask & (valid_mask>0))/count<.9:
        return False
    result=detector.process(frame,left_poly=left,right_poly=right)
    return not (result.lead_vehicle_detected or result.cone_detected)

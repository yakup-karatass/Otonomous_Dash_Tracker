"""Forward-camera lane-change support for the isolated oval test course.

This checks the visible destination corridor only. It is not a rear-traffic
safety system and must not authorize maneuvers in an open traffic scenario.
"""
import numpy as np
from obstacle_perception import build_ego_lane_roi


def destination_polys(left, right, current_lane, target_lane, width_px, road_lines=None):
    """Destination-lane boundaries in BEV pixels.

    ``road_lines`` ({'-1','0','1'} polys of the tracked road model) gives the
    exact adjacent lane on bends; the horizontal-shift fallback is only valid
    on straight road.
    """
    if road_lines:
        keys=('-1','0') if target_lane=='LEFT' else ('0','1')
        if all(k in road_lines for k in keys):
            return np.asarray(road_lines[keys[0]],float),np.asarray(road_lines[keys[1]],float)
    left,right=np.asarray(left,float),np.asarray(right,float)
    if current_lane == target_lane:
        return left,right
    shift=np.array([0.,0.,width_px])
    return (left-shift,left) if target_lane=='LEFT' else (right,right+shift)


def destination_assessment(frame, valid_mask, left, right, detector, color_frame=None, camera_frame=None,
                           vehicle_exclude=None, paint=None):
    """Visible destination corridor: dict(clear, blocked, blocker).

    ``blocker`` is 'vehicle', 'cone' or None. A vehicle always wins, because a
    moving vehicle requires braking while a static cone only needs stand-off.
    """
    mask,_=build_ego_lane_roi(frame.shape,left,right)
    mask[:40]=False
    mask[-60:]=False
    count=int(mask.sum())
    if count<400 or np.count_nonzero(mask & (valid_mask>0))/count<.70:
        return dict(clear=False, blocked=False, blocker=None)
    # The known red car is ranged by the camera cue below; its stretched BEV
    # smear (vehicle_exclude) must not read as a second, generic vehicle.
    result=detector.process(frame,left_poly=left,right_poly=right,color_bgr=color_frame,
                            vehicle_exclude=vehicle_exclude,paint=paint)
    camera_blocked=False
    if camera_frame is not None:
        found,distance,_=detector.detect_camera_lead(camera_frame,frame.shape,left,right,centre_inside_m=.3)
        camera_blocked=found and distance <= frame.shape[0]*detector.ym_per_pix
    vehicle=bool(result.lead_vehicle_detected or camera_blocked)
    cone=bool(result.cone_detected)
    blocked=vehicle or cone
    return dict(clear=not blocked, blocked=blocked,
                blocker='vehicle' if vehicle else ('cone' if cone else None))


def destination_clearance(frame, valid_mask, left, right, detector, color_frame=None, camera_frame=None):
    result=destination_assessment(frame,valid_mask,left,right,detector,color_frame,camera_frame)
    return result['clear'], result['blocked']


def visible_destination_clear(frame, valid_mask, left, right, detector):
    """Compatibility wrapper for callers needing just a boolean."""
    return destination_clearance(frame,valid_mask,left,right,detector)[0]

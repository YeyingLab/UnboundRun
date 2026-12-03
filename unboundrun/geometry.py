"""Camera conventions shared by rendering and visibility memory (UE cm, Z up)."""
import math
import numpy as np


def rotation(cam):
    """Return camera forward/right/up axes as rows, matching pk.motion."""
    pitch, yaw, roll = np.radians(np.asarray(cam)[3:6])
    sp, cp, sy, cy, sr, cr = np.sin(pitch), np.cos(pitch), np.sin(yaw), np.cos(yaw), np.sin(roll), np.cos(roll)
    return np.array([[cp*cy, cp*sy, sp],
        [sr*sp*cy-cr*sy, sr*sp*sy+cr*cy, -sr*cp],
        [-(cr*sp*cy+sr*sy), cy*sr-cr*sp*sy, cr*cp]], dtype=np.float64)


def crop_camera(cam, source_size=(1280, 704), target_size=(832, 480)):
    cam = np.asarray(cam, dtype=np.float64).copy()
    sw, sh = source_size
    tw, th = target_size
    crop_width = min(sw, sh*tw/th)
    cam[6] = math.degrees(2*math.atan(math.tan(math.radians(cam[6])/2)*crop_width/sw))
    return cam


def validate_geometry(geometry, frames=4):
    """Validate unnormalized camera-forward depth and world-space normals."""
    missing = {'depth', 'ids', 'normals', 'cams'} - geometry.keys()
    if missing:
        raise ValueError(f'Missing geometry buffers: {sorted(missing)}')
    depth, ids, normals, cams = [np.asarray(geometry[k]) for k in ('depth','ids','normals','cams')]
    if depth.ndim != 3 or len(depth) != frames or ids.shape != depth.shape:
        raise ValueError(f'Expected {frames} equally sized depth and ID frames')
    if normals.shape != depth.shape+(3,) or cams.shape != (frames,7):
        raise ValueError('Normals must be [T,H,W,3]; cameras must be [T,7]')
    if not np.isfinite(cams).all() or np.any((cams[:,6]<=0)|(cams[:,6]>=180)):
        raise ValueError('Invalid camera parameters')
    return geometry

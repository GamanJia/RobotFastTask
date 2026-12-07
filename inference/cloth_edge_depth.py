"""Register the existing RGB edge picks to D435i optical-axis depth."""
import numpy as np


def correct_edges(ends, xy, labels, component, depth, eye, forward, plane_z, belt_z, gripper_boxes):
    if depth is None:
        return ends, [None, None]
    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim != 2 or not depth.size:
        return ends, [None, None]
    h, w = labels.shape
    # Choose the source sample nearest each resized RGB pixel centre (same normalized pixel grid).
    yy = np.minimum(((np.arange(h)+.5)*depth.shape[0]/h).astype(int),depth.shape[0]-1)
    xx = np.minimum(((np.arange(w)+.5)*depth.shape[1]/w).astype(int),depth.shape[1]-1)
    depth = depth[np.ix_(yy, xx)]
    inside = labels == component
    out = ends.copy()
    accepted = []
    for arm, edge in enumerate(ends):
        area = inside & (np.linalg.norm(xy-edge, axis=2)<.009)
        depths = depth[area]
        plane_pts = xy[area]
        valid = np.isfinite(depths) & (depths>0.)
        # D435i measures distance to its image plane, along its optical axis.
        ray = np.column_stack((plane_pts[valid]-eye[:2], np.full(valid.sum(), plane_z-eye[2])))
        ray /= (ray @ forward)[:,None]
        xyz = eye + ray * depths[valid,None]
        keep = (xyz[:,2]>belt_z+.002) & (xyz[:,2]<belt_z+.090)
        for rot, center, radii in gripper_boxes:
            outside = np.maximum(abs((xyz-center)@rot)-radii, 0.)
            keep &= np.linalg.norm(outside, axis=1)>.003
        if keep.sum()<5:
            accepted.append(None)
            continue
        z = xyz[keep,2]
        if np.percentile(z,75)-np.percentile(z,25)>.016:
            accepted.append(None)
            continue
        shift = np.median((xyz[:,:2]-plane_pts[valid])[keep], axis=0)
        if np.linalg.norm(shift)>.045:
            accepted.append(None)
            continue
        out[arm] += shift
        accepted.append(dict(points=int(keep.sum()), z_above_belt_mm=float(1000*(np.median(z)-belt_z)),
                             correction_xy_mm=(1000*shift).tolist()))
    return out, accepted


def depth_source(text):
    annotation = "        annot[key] = a"
    observation = '                return {"state": np.asarray(state, np.float32), **images,'
    if text.count(annotation) != 1 or text.count(observation) != 1:
        raise RuntimeError("The cloth camera observation source has changed")
    text = text.replace(annotation, annotation + '''
        if key == "main":
            main_depth_product = product
            main_depth_sensor = {}''')
    return text.replace(observation, '''                if (tick - n_settle) * DT >= float(os.environ["UR3_ASTRA_EDGE_DEPTH_START_S"]):
                    sensor = main_depth_sensor.get("reader")
                    if sensor is None:
                        sensor = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
                        sensor.attach(main_depth_product)
                        main_depth_sensor["reader"] = sensor
                    else:
                        raw_depth = np.asarray(sensor.get_data(), dtype=np.float32).squeeze()
                        if raw_depth.shape == images["main"].shape[:2]:
                            images["main_depth_m"] = np.ascontiguousarray(raw_depth)
''' + observation)

#!/usr/bin/env python3
"""The part of rebuild.py that runs in the engine's own Python: photos in, where they were taken and what is seen in them out.

python rebuild_work.py FOLDER: FOLDER/images/<camera>/*.jpg -> FOLDER/result.json. Nothing but the pictures is used: how each camera
sees is worked out, too. Prints "P <part done, 0..1> <what it does>". Test: test_rebuild.py"""
import json
import os
import shutil
import sys
import time

import numpy as np
import pycolmap

DETAILS, SIZE = 2500, 800
THREADS = int(os.environ.get("REBUILD_THREADS") or 3)


def say(part, what):
    print("P %.2f %s" % (part, what))
    sys.stdout.flush()


def main(folder):
    images, db, out = [os.path.join(folder, n) for n in ("images", "photos.db", "models")]
    if os.path.exists(db):
        os.remove(db)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    names = sorted(os.path.join(c, f) for c in os.listdir(images) for f in os.listdir(os.path.join(images, c)))
    t0 = time.time()
    say(0.02, "looks for details in %d photos" % len(names))
    find = pycolmap.SiftExtractionOptions()
    find.max_num_features, find.max_image_size, find.num_threads, find.first_octave = DETAILS, SIZE, THREADS, 0
    pycolmap.extract_features(db, images, names, pycolmap.CameraMode.PER_FOLDER, "SIMPLE_RADIAL", pycolmap.ImageReaderOptions(), find, pycolmap.Device.cpu)
    say(0.15, "compares every photo with every other")
    how = pycolmap.SiftMatchingOptions()
    how.num_threads = THREADS
    pycolmap.match_exhaustive(db, how, device=pycolmap.Device.cpu)
    say(0.60, "works out where each photo was taken")
    o = pycolmap.IncrementalPipelineOptions()
    o.num_threads, o.min_model_size, o.max_num_models, o.extract_colors = THREADS, 6, 6, False
    n = [0]

    def one():
        n[0] += 1
        say(min(0.98, 0.6 + 0.38 * n[0] / float(len(names))), "works out where each photo was taken")
    models = pycolmap.incremental_mapping(db, images, out, o, next_image_callback=one)
    got = []
    for m in models.values():
        cams = {}
        ims = dict((i, im) for i, im in m.images.items() if im.has_pose)
        for im in ims.values():
            c = m.cameras[im.camera_id]
            cams[im.name.split("/")[0]] = {"f": float(c.params[0]), "k": float(c.params[3]), "w": int(c.width), "h": int(c.height)}
        at = lambda im: im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world       # newer versions want it called
        places = dict((im.name, {"turn": np.asarray(at(im).rotation.matrix()).tolist(), "at": np.asarray(im.projection_center()).tolist(), "sees": []}) for im in ims.values())
        points = []
        for p in m.points3D.values():
            if p.error > 1.5 or p.track.length() < 3:
                continue
            for e in p.track.elements:
                im = ims.get(e.image_id)
                if im is not None:
                    places[im.name]["sees"].append(len(points))
            points.append([round(float(k), 5) for k in p.xyz])
        got.append({"cameras": cams, "photos": places, "points": points, "misfit": float(m.compute_mean_reprojection_error())})
    got.sort(key=lambda g: -len(g["photos"]))
    with open(os.path.join(folder, "result.json"), "w") as f:
        json.dump({"models": got, "photos": len(names), "seconds": round(time.time() - t0)}, f)
    say(1.0, "done")


if __name__ == "__main__":
    main(sys.argv[1])

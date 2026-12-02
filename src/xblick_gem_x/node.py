"""xblick-gem-x: people's 3D bodies from cameras with depth by GEM-X (gemx.py), an alternative to the Azure
Kinect's body tracking (xblick-azure-kinect's xblick-k4abt) that runs on any colour camera with depth.

    xblick-gem-x --camera CAMERA[:color=NAME][:depth=NAME] [--camera ...] [--node gem_x]
                     [--bodies-key KEY] [--no-depth-fit | --no-depth] [--autocast none] [--no-download]

A camera is ``<CAMERA>/<color>`` and ``<CAMERA>/<depth>`` (16UC1 mm in the colour camera's geometry), paired by stamp,
at the depth's resolution, undistorted (xblick.rgbd). Per frame: YOLOX's persons (boxes at least --min-height px
tall, score over --min-score), matched to the persons of the frames before by their boxes' overlap (tracking.py: an id
per person); GEM-X's body of each (one batch); each body moved along its ray until its visible surface lies on the
measured depth (depth.py; ``--no-depth-fit``: GEM-X's monocular distance as it is).

``--no-depth``: the colour stream alone (color.py; a camera ``CAMERA[:color=NAME]``, no depth stream subscribed to),
at the colour stream's resolution, undistorted as on the RGB-D path. The bodies are GEM-X's as they are: their size
from GEM-X's learned body shape, their distance from that size, the image and the colour camera_info's intrinsics
(an assumed field of view gives assumed distances), never fitted. The message then says so: ``"depth": "none"``,
and every body's ``depth_fit`` is null. Without the option the node needs the depth stream, as before.

Published per camera, stamped as the frame, on the key of ours ``xblick/<domain>/`` and ``--bodies-key`` (default
``<CAMERA>/<node>/bodies``; ``{camera}`` and ``{node}`` are filled in), JSON as xblick-azure-kinect's bodies
(skeleton.py: model K4ABT_BODY_32, positions in mm in the colour camera's frame; also each body's SOMA joints and its
depth fit). With ``--bodies-key {camera}/bodies`` it stands in for the Azure Kinect's tracker for its readers (Durchblick's Rerun bridge, ...): run one of the two.

Weights (weights.py; in the node's cache directory ~/.cache/xblick/gem-x, or --weights-dir): missing ones are downloaded
at the start, before the models load; --no-download ends the node instead. ``xblick-gem-x --download-only`` only
downloads and checks them (no camera, no Zenoh, no GPU), for preparation scripts.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from dataclasses import dataclass

import numpy as np
from xblick import mps, node, topics
from xblick import weights as xblick_weights
from xblick.camera import JsonPublisher, check_local
from xblick.rgbd import CameraSpec, FramePreparer, RGBDInputs
from xblick.session import add_arguments, open_from_args

from . import weights

NODE = "gem_x"
MAX_OFFSET_MS = 20.0  # --max-offset-ms: one capture's colour and depth (an Azure Kinect: up to 17 ms apart), not two


def parse_device(text: str) -> str:
    """``--device``: cuda (GPU 0) or cuda:N, as ``cuda:N``."""
    if text == "cuda":
        return "cuda:0"
    if text.startswith("cuda:") and text[5:].isdigit():
        return text
    raise argparse.ArgumentTypeError(f"{text!r}: cuda (GPU 0) or cuda:N")


@dataclass
class Camera:
    spec: CameraSpec
    inputs: RGBDInputs
    prepare: FramePreparer
    publisher: object
    tracker: object
    report: object  # xblick.node.Reporter
    last_stamp: int | None = None


# the parameters that change while the node runs (Parameters.declare_options); every other option applies at the start
LIVE = {"min_score": {"range": (0.0, 1.0, 0.01)},
        "min_height": {"range": (0, 4000, 10), "unit": "pixels"},
        "max_persons": {"range": (1, 100, 1)},
        "gate": {"range": (0.0, 1.0, 0.01), "unit": "m"}}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="xblick-gem-x", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", action="append", required=True, metavar="SPEC",
                        help="CAMERA[:color=NAME][:depth=NAME] (repeated)")
    parser.add_argument("--node", default=NODE)
    parser.add_argument("--bodies-key", default="{camera}/{node}/bodies",
                        help="where the bodies go, below xblick/<domain>/ ({camera}/bodies: in the Azure Kinect "
                             "tracker's place)")
    without = parser.add_mutually_exclusive_group()
    without.add_argument("--no-depth-fit", action="store_true", help="GEM-X's monocular distance, not fitted")
    without.add_argument("--no-depth", action="store_true",
                         help="colour only: no depth stream (a camera is CAMERA[:color=NAME]); the bodies' "
                              "distances are GEM-X's estimate from the image and the intrinsics, never fitted, and "
                              "the message says \"depth\": \"none\"")
    parser.add_argument("--autocast", choices=["bfloat16", "none"], default="bfloat16")
    parser.add_argument("--detector-device", choices=["cuda", "cpu"], default="cuda",
                        help="YOLOX on ONNX Runtime's CUDA build on --device's GPU (16 ms) or on the CPU (200-450 ms)")
    parser.add_argument("--min-score", type=float, default=0.5)
    parser.add_argument("--min-height", type=int, default=60, help="smaller persons' boxes [px] are left out")
    parser.add_argument("--max-persons", type=int, default=6, help="the largest this many per frame")
    parser.add_argument("--gate", type=float, default=0.08, help="[m] of the depth fit (depth.py)")
    parser.add_argument("--max-offset-ms", type=float, default=MAX_OFFSET_MS,
                        help="pair a colour frame with the nearest depth frame at most this far apart, else skip it "
                             "(counted); 20 covers the Azure Kinect's colour and depth of one capture (up to 17 ms "
                             "apart) and the rc_visard's (equal stamps), and pairs no neighbouring frame of a 30 or "
                             "15 Hz depth stream (default: %(default)s); 0: only equal stamps")
    parser.add_argument("--history", type=int, default=10)
    parser.add_argument("--device", type=parse_device, default="cuda:0",
                        help="the GPU of GEM-X and YOLOX: cuda (GPU 0) or cuda:N; a GPU that cannot be used is an "
                             "error (default: cuda:0)")
    xblick_weights.add_arguments(parser)  # --download-only (a mode of the command line), --no-download
    add_arguments(parser)
    # --max-hz: at most 20 colour frames/s (about 10 measured; 0: every frame)
    # --local: auto (the CUDA ring on this GPU, else shared memory), shm or cuda
    node.add_arguments(parser, max_hz=20.0, local=("auto", "shm", "cuda"))
    node.Parameters.add_arguments(parser)  # --param NAME:=VALUE, --params-file, --dump-params, --params-read-only
    args = xblick_weights.parse_args(parser, argv)  # --download-only: --camera not required
    if args.download_only:
        return weights.store_for(parser, args).download_only(
            weights.needed(), options=weights.options(args))
    if args.max_offset_ms < 0:
        parser.error("--max-offset-ms: not negative")
    mps.check()  # with CUDA_MPS_PIPE_DIRECTORY (MPS meant) its daemon has to run: else stop here
    # the options as parameters (the terminal interface shows them): read-only, but LIVE
    session = open_from_args(args)
    params = node.Parameters(session, args.node)
    params.configure(args)
    params.declare_options(parser, args, live=LIVE, leave_out=("node", "download_only"))
    params.check_overrides()
    try:
        from .color import color_only_spec  # noqa: PLC0415

        specs = [color_only_spec(c) if args.no_depth else CameraSpec.parse(c) for c in args.camera]
        for spec in specs:
            topics.check_name(spec.camera)
            if spec.segmenter is not None:
                raise ValueError(f"{spec}: a segmenter is not used here")
            topics.check_name(args.bodies_key.format(camera=spec.camera, node=args.node))
    except (ValueError, KeyError) as error:
        parser.error(str(error))
    if len({s.camera for s in specs}) != len(specs):
        parser.error("--camera: a camera given twice")

    # SOMA's skinning: torch's notes on sparse tensors (beta, invariant checks) at the first frame
    node.start("xblick-gem-x", ignore=["Sparse CSR tensor support is in beta", "Sparse invariant checks",
                                      "Validating sparse tensor invariants"], max_hz=args.max_hz, local=args.local)
    store = weights.store_for(parser, args)  # --weights-dir, also given as a parameter
    try:
        store.ensure(weights.needed(), download=not args.no_download, options=weights.options(args))
    except xblick_weights.WeightsError as error:
        params.close()
        session.close()
        return store.fail(error)

    import onnxruntime  # noqa: PLC0415
    import torch  # noqa: PLC0415
    import warp  # noqa: PLC0415

    warp.config.quiet = True  # no banner and kernel-cache lines (SOMA's skinning)
    onnxruntime.set_default_logger_severity(3)  # errors only: "no registered plugin EP device" for CUDA is a notice

    from .depth import fit_depth, moved  # noqa: PLC0415
    from .gemx import GemX, PersonDetector, square_boxes  # noqa: PLC0415
    from .skeleton import bodies_message  # noqa: PLC0415
    from .tracking import Tracker  # noqa: PLC0415

    device = torch.device(args.device)
    if device.index >= torch.cuda.device_count():  # no CUDA, or not that many GPUs: one line, never another device
        print(f"xblick-gem-x: --device {args.device}: no such GPU ({torch.cuda.device_count()} visible)",
              file=sys.stderr, flush=True)
        params.close()
        session.close()
        return 1
    torch.cuda.set_device(device)
    detector_on = args.device if args.detector_device == "cuda" else "the CPU"
    if args.no_depth:
        print(f"xblick-gem-x: loading GEM-X and YOLOX; GEM-X on {args.device}, YOLOX on {detector_on}; colour only "
              "(--no-depth): distances estimated from the image, not measured", flush=True)
    else:
        print(f"xblick-gem-x: loading GEM-X and YOLOX; GEM-X and the depth fit on {args.device}, YOLOX on "
              f"{detector_on}", flush=True)
    gemx = GemX(device, store.root, autocast=None if args.autocast == "none" else args.autocast)
    detector = PersonDetector(store.root, device=f"cuda:{device.index}" if args.detector_device == "cuda" else "cpu",
                              score=args.min_score)
    wake = threading.Event()
    cameras = []
    for spec in specs:
        key = args.bodies_key.format(camera=spec.camera, node=args.node)
        # colour limited to --max-hz, its depth the nearest within --max-offset-ms (decoded only for colour taken)
        if args.no_depth:  # the colour stream alone (color.py)
            from .color import ColorInputs, ColorPreparer  # noqa: PLC0415

            inputs, preparer = ColorInputs(session, spec, args.history, args.local, wake, max_hz=args.max_hz,
                                           device=device), ColorPreparer(device)
        else:
            inputs = RGBDInputs(session, spec, args.history, args.local, wake, max_hz=args.max_hz, device=device,
                                max_offset_ns=round(args.max_offset_ms * 1e6))
            preparer = FramePreparer(device)
        report = node.Reporter(session, spec.camera, args.node, "xblick-gem-x", log_prefix=f"{spec.camera}: ",
                               max_hz=args.max_hz)
        report.watch(inputs)
        # the attachment (seq, publish_ns) as every Durchblick sample has it: the bodies' age at send
        cameras.append(Camera(spec, inputs, preparer,
                              JsonPublisher(session, key, source="gem-x"),
                              Tracker(), report))
        print(f"xblick-gem-x: {spec}{' (colour only)' if args.no_depth else ''} -> {cameras[-1].publisher.key}",
              flush=True)

    def process(camera: Camera, frame, stamp: int):
        started = time.monotonic()
        rgb = frame.rgb.cpu().numpy()
        boxes, scores = detector.detect(rgb)
        tall = (boxes[:, 3] - boxes[:, 1]) >= args.min_height
        boxes = boxes[tall]
        if len(boxes) > args.max_persons:
            area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            boxes = boxes[np.argsort(-area)[:args.max_persons]]
        ids = camera.tracker.update(boxes)
        out = []
        if len(boxes):
            bodies = gemx.predict(rgb, square_boxes(boxes), frame.K)
            for i, person in enumerate(ids):
                joints, fit = bodies.joints[i], None
                if not (args.no_depth_fit or args.no_depth):
                    fit = fit_depth(bodies.vertices[i], frame.depth, frame.K, gate=args.gate)
                    if fit is not None:
                        joints = moved(joints, joints[0], fit.shift)
                        camera.report.counts["fitted"] += 1
                out.append({"id": person, "joints": joints.cpu().numpy(), "valid": bodies.valid[i].cpu().numpy(),
                            "depth_fit": None if fit is None else fit.as_dict()})
        latency = (time.time_ns() - stamp) / 1e6
        camera.publisher.put(bodies_message(stamp, frame.frame_id, latency, out,
                                            depth="none" if args.no_depth else None))
        camera.report.counts["frames"] += 1
        camera.report.counts["bodies"] += len(out)
        camera.report.counts["seconds"] += time.monotonic() - started

    def report(camera: Camera):
        c, seconds = camera.report.take()
        n = max(c["frames"], 1)
        fitted = ("colour only, distances from the image" if args.no_depth
                  else f"{c['fitted']} of {c['bodies']} fitted to the depth")
        level, message = node.state(f"{c['frames'] / seconds:.1f} frames/s, {c['bodies'] / n:.1f} bodies a frame "
                                    f"({fitted})",
                                    waiting=None if c["frames"] else camera.inputs.waiting())
        camera.report.publish(level, message, {"frames/s": c["frames"] / seconds, "bodies/frame": c["bodies"] / n,
                                               "ms/frame": 1e3 * c["seconds"] / n, "streams": str(camera.spec)},
                              log_extra=f", {1e3 * c['seconds'] / n:.0f} ms a frame")

    try:
        while True:
            wake.wait(timeout=0.1)
            wake.clear()
            for name in LIVE:  # the live parameters' values now, in this thread (read per frame)
                setattr(args, name, params[name])
            detector.score = args.min_score
            for camera in cameras:
                camera.inputs.check()
                stamp = camera.inputs.newest_complete()
                if stamp is None or stamp == camera.last_stamp:
                    continue
                camera.last_stamp = stamp
                frame = camera.prepare(camera.inputs, stamp)
                if frame is not None:
                    for reader in camera.inputs.readers.values():  # --local cuda without a CUDA ring: an error
                        check_local(reader.subscriber, args.local)
                    process(camera, frame, stamp)
            for camera in cameras:
                if camera.report.due():
                    report(camera)
    except KeyboardInterrupt:
        pass
    finally:
        for camera in cameras:
            camera.inputs.close()
            camera.publisher.close()
            camera.report.close()
        params.close()
        session.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

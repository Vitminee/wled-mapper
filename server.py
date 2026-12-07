"""Local web server that exposes mapping controls and conversion helpers."""

import csv
import os
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")          # suppress noisy backend probe messages
os.environ.setdefault("OPENCV_VIDEOIO_PRIORITY_OBSENSOR", "0") # disable depth-camera plugin that errors on normal indices
os.environ.setdefault("OPENCV_VIDEOIO_PRIORITY_FFMPEG", "0")   # disable FFMPEG for capture (avoid DSHOW enumeration warnings)
import cv2
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from scripts.map_leds import (
    DETECTION_BLUR_KERNEL,
    MappingConfig,
    MappingError,
    MappingResult,
    run_mapping,
)

from scripts.convert_mapping import (
    build_grid,
    load_mapping,
)


DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

MAPPING_CSV = DATA_DIR / "mapping.csv"

CAMERA_SCAN_LIMIT = 8


app = FastAPI(title="WLED Mapper Service")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/ui", StaticFiles(directory="ui", html=True), name="ui")

app.mount("/data", StaticFiles(directory="data"), name="data")

app.mount("/scripts", StaticFiles(directory="scripts"), name="scripts")


@app.get("/")
def root():

    return RedirectResponse("/ui/led_viewer.html")


class MapRequest(BaseModel):

    host: str

    led_count: int = Field(ge=1)

    camera_index: int = Field(default=0, ge=0)
    segment_index: int = Field(default=0, ge=0)
    transition_ms: int = Field(default=0, ge=0)

    prelight_delay: float = Field(default=0.3, ge=0)

    capture_delay: float = Field(default=0.6, ge=0)

    postlight_delay: float = Field(default=0.2, ge=0)

    frames_per_led: int = Field(default=5, ge=1)

    top_frame_ratio: float = Field(default=0.4, gt=0, le=1)

    min_brightness: float = Field(default=200.0, ge=0, le=255)
    skip_dim_leds: bool = False

    timeout: float = Field(default=3.0, gt=0)

    sleep_every: int = Field(default=25, ge=0)

    cooldown: float = Field(default=2.0, ge=0)

    @field_validator("host")
    @classmethod
    def _normalise_host(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        if not value:
            raise ValueError("host must not be empty")
        if "://" not in value:
            value = "http://" + value
        return value


class ConvertRequest(BaseModel):

    step: Optional[float] = 25.0

    width: Optional[int] = None

    height: Optional[int] = None

    include_meta: bool = True


class UpdateConfigRequest(BaseModel):
    frames_per_led: Optional[int] = Field(default=None, ge=1)
    transition_ms: Optional[int] = Field(default=None, ge=0)
    prelight_delay: Optional[float] = Field(default=None, ge=0)
    capture_delay: Optional[float] = Field(default=None, ge=0)
    postlight_delay: Optional[float] = Field(default=None, ge=0)
    min_brightness: Optional[float] = Field(default=None, ge=0, le=255)
    skip_dim_leds: Optional[bool] = None


class ResolveLedRequest(BaseModel):
    """Body for POST /api/resolve_led.

    Send ``skip=True`` to skip the LED, or leave skip=False and provide
    ``norm_x`` / ``norm_y`` (0-1 normalised position inside the camera preview
    image: norm_x = horizontal, norm_y = vertical).
    """

    skip: bool = False
    # LED the client is answering for; if given and it no longer matches the
    # pending LED (stale prompt), the request is rejected instead of being
    # applied to the next LED.
    led: Optional[int] = None
    norm_x: Optional[float] = Field(default=None, ge=0, le=1)  # horizontal 0-1
    norm_y: Optional[float] = Field(default=None, ge=0, le=1)  # vertical   0-1


# Live reference to the active MappingConfig so it can be patched mid-run
_ACTIVE_CONFIG: Optional[MappingConfig] = None
_ACTIVE_CONFIG_LOCK = threading.Lock()

STATE = {
    "status": "idle",
    "message": "Ready",
    "current": 0,
    "total": 0,
    "started_at": None,
    "finished_at": None,
    "points_captured": 0,
    "waiting_led": None,  # set when status == "waiting_input"
    "camera_index": None,  # camera used by the current/last run
}


STATE_LOCK = threading.Lock()

RESULT: Optional[MappingResult] = None
LIVE_POINTS: List[Dict[str, float]] = []
STOP_EVENT = threading.Event()

# Manual override machinery — used when skip_dim_leds is False and a LED is lost
_OVERRIDE_LOCK = threading.Lock()
_OVERRIDE_EVENT = threading.Event()
_OVERRIDE_PENDING: Dict[str, object] = {}  # {"active": bool, "led": int, "decision": ...}

# WLED retry machinery — used when the WLED device stops responding mid-mapping
_WLED_RETRY_EVENT = threading.Event()
_WLED_ABORT = False  # set True by stop_mapping while in wled_timeout state


def _reset_mapping_csv():

    with MAPPING_CSV.open("w", newline="", encoding="ascii") as csvfile:

        writer = csv.writer(csvfile)

        writer.writerow(["led", "x", "y", "brightness"])


def _append_mapping_entry(entry: Dict[str, float]):

    new_file = not MAPPING_CSV.exists() or MAPPING_CSV.stat().st_size == 0

    with MAPPING_CSV.open("a", newline="", encoding="ascii") as csvfile:

        writer = csv.DictWriter(csvfile, fieldnames=["led", "x", "y", "brightness"])

        if new_file:

            writer.writeheader()

        writer.writerow(entry)


def _detection_gray(frame):
    """Grayscale + blur exactly as the mapper does before measuring brightness.

    The mask preview and the Auto-brightness peak must use the same signal as
    ``collect_brightest_points`` so the threshold the user picks is the one the
    mapper actually compares against.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, DETECTION_BLUR_KERNEL, 0)


_CAMERA_OPEN_TIMEOUT = 3.0  # seconds per camera index before declaring it unavailable


class CameraBusyError(RuntimeError):
    """Raised when a different camera is requested while mapping is active."""


class CameraManager:
    """Single shared camera instance with a background frame-pump thread.

    Both the MJPEG preview stream and the mapping pipeline read from this,
    so the physical camera is opened only once regardless of how many
    consumers are active simultaneously.
    """

    def __init__(self, camera_index: int) -> None:
        self.camera_index = camera_index
        self._lock = threading.Lock()
        self._latest: Optional[object] = None
        self._stop = threading.Event()
        cap = _try_open_camera_timed(camera_index)
        if cap is None:
            raise RuntimeError(f"Camera {camera_index} could not be opened")
        self._cap = cap
        self._seq: int = 0  # incremented on every new frame
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()

    def _pump(self) -> None:
        fail_streak = 0
        while not self._stop.is_set():
            # Reopen the camera if it has been closed (e.g. by a competing probe)
            if not self._cap.isOpened():
                time.sleep(0.5)
                new_cap = _try_open_camera(self.camera_index)
                if new_cap is not None:
                    with self._lock:
                        self._cap = new_cap
                    fail_streak = 0
                else:
                    fail_streak += 1
                    if fail_streak >= 6:
                        break  # camera is genuinely gone
                continue
            try:
                ok, frame = self._cap.read()
            except Exception:  # pylint: disable=broad-except
                fail_streak += 1
                if fail_streak >= 10:
                    with self._lock:
                        self._cap.release()
                        # force reopen on next loop iteration
                        self._cap = cv2.VideoCapture()
                    fail_streak = 0
                time.sleep(0.1)
                continue
            if ok and frame is not None:
                with self._lock:
                    self._latest = frame
                    self._seq += 1
                fail_streak = 0
            else:
                fail_streak += 1
                if fail_streak >= 30:
                    with self._lock:
                        self._cap.release()
                        self._cap = cv2.VideoCapture()
                    fail_streak = 0
                time.sleep(0.005)

    def read_frame(self) -> Optional[object]:
        with self._lock:
            return self._latest

    def get_seq(self) -> int:
        with self._lock:
            return self._seq

    def read_frame_after(self, min_seq: int, timeout: float = 3.0):
        """Block until a frame with seq > min_seq arrives, then return (frame, seq)."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                if self._seq > min_seq:
                    return self._latest, self._seq
            time.sleep(0.005)
        return None, min_seq

    def get_frame_size(self) -> Optional[tuple]:
        """Return (width, height) of the latest captured frame, or None."""
        with self._lock:
            if self._latest is not None:
                h, w = self._latest.shape[:2]
                return w, h
        return None

    def is_alive(self) -> bool:
        return not self._stop.is_set() and self._cap.isOpened() and self._thread.is_alive()

    def release(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)  # wait for the pump to finish its current read
        with self._lock:
            self._cap.release()


_cam_mgr: Optional[CameraManager] = None
_cam_mgr_lock = threading.Lock()
# Camera index owned by an active mapping run (None when idle). While set, no
# other camera index may replace the shared manager, otherwise the run would
# silently lose its frame source.
_MAPPING_CAMERA: Optional[int] = None


def _get_cam_mgr(camera_index: int) -> CameraManager:
    """Return the active CameraManager, (re)creating it if needed."""
    global _cam_mgr
    with _cam_mgr_lock:
        if _MAPPING_CAMERA is not None and camera_index != _MAPPING_CAMERA:
            raise CameraBusyError(
                f"Camera {_MAPPING_CAMERA} is in use by an active mapping run"
            )
        if _cam_mgr is None or _cam_mgr.camera_index != camera_index or not _cam_mgr.is_alive():
            if _cam_mgr is not None:
                _cam_mgr.release()
            _cam_mgr = CameraManager(camera_index)
        return _cam_mgr


def _try_open_camera(camera_index: int) -> Optional[cv2.VideoCapture]:
    """Open a camera by index, trying each backend. Returns the cap or None."""

    if sys.platform.startswith("win"):

        backends = [cv2.CAP_MSMF, cv2.CAP_DSHOW]

    else:

        backends = [cv2.CAP_ANY]

    for backend in backends:

        try:

            cap = cv2.VideoCapture(camera_index, backend)

        except Exception:  # pylint: disable=broad-except

            continue

        if cap.isOpened():

            return cap

        cap.release()

    return None


def _try_open_camera_timed(camera_index: int) -> Optional[cv2.VideoCapture]:
    """Open camera with a timeout to prevent indefinite hangs.

    Returns the opened VideoCapture, or None if unavailable/absent.
    Sets the sentinel attribute ``timed_out`` on the returned None to distinguish
    a hung camera from an absent one — but since we return None either way for the
    preview endpoint, callers that need to distinguish should call
    ``_probe_camera_status`` instead.
    """

    result: list = [None]
    exc: list = [None]

    def _open():
        try:
            result[0] = _try_open_camera(camera_index)
        except Exception as e:  # pylint: disable=broad-except
            exc[0] = e

    t = threading.Thread(target=_open, daemon=True)
    t.start()
    t.join(_CAMERA_OPEN_TIMEOUT)

    if t.is_alive():
        # Thread is still blocked — camera is hanging (likely in use or stalled)
        return None

    return result[0]


def _probe_camera_status(camera_index: int) -> str:
    """Return 'available', 'unavailable', or 'absent' for a camera index.

    'available'   – opened and a frame can be read
    'unavailable' – appeared to exist but timed out or frame read failed
    'absent'      – failed to open quickly, almost certainly no hardware present

    If the CameraManager is already streaming this index we trust it rather than
    opening a competing handle, which would corrupt the active capture on Windows.
    """

    # Never compete with an active manager — opening a second handle on Windows
    # (MSMF/DSHOW) corrupts the first one and causes the stream to freeze.
    with _cam_mgr_lock:
        if (_cam_mgr is not None
                and _cam_mgr.camera_index == camera_index
                and _cam_mgr.is_alive()):
            return "available"

    result: list = [None]

    def _open():
        result[0] = _try_open_camera(camera_index)

    t = threading.Thread(target=_open, daemon=True)
    t.start()
    t.join(_CAMERA_OPEN_TIMEOUT)

    if t.is_alive():
        return "unavailable"

    cap = result[0]

    if cap is None:
        return "absent"

    ok, frame = cap.read()
    cap.release()

    if not ok or frame is None:
        return "unavailable"

    return "available"


def _list_available_cameras(max_index: int) -> list[dict]:
    """Scan camera indices and return a list of dicts with 'index' and 'available'."""

    cameras: list[dict] = []

    for idx in range(max(1, max_index)):

        status = _probe_camera_status(idx)

        if status == "absent":
            continue

        cameras.append({"index": idx, "available": status == "available"})

    return cameras


def _update_state(**kwargs):

    with STATE_LOCK:

        STATE.update(kwargs)


def _progress_hook(led_index: int, stage: str, payload):

    if stage == "captured" and payload:

        point = {
            "led": int(payload.get("led", led_index)),
            "x": float(payload.get("x", 0.0)),
            "y": float(payload.get("y", 0.0)),
            "brightness": float(payload.get("brightness", 0.0)),
        }

        with STATE_LOCK:

            LIVE_POINTS.append(point)

            STATE.update(
                {
                    "status": "running",
                    "message": "captured",
                    "current": led_index + 1,
                    "points_captured": len(LIVE_POINTS),
                }
            )

            _append_mapping_entry(point)

        return

    if stage == "skipped":

        message = "skipped"
        if payload and payload.get("reason"):
            message = payload["reason"]

        _update_state(
            status="running",
            message=message,
            current=max(0, led_index + 1),
        )

        return

    if led_index < 0:

        return

    _update_state(
        status="running",
        message=stage,
        current=led_index + (0 if stage == "highlight" else 0.5),
    )


def _manual_override_fn(led_index: int):
    """Block the mapping thread and wait for the operator to resolve a lost LED.

    Returns (x, y) if the operator clicked a position, or None to skip the LED.
    Also returns None if the stop event fires while waiting.
    """
    with _OVERRIDE_LOCK:
        _OVERRIDE_PENDING.clear()
        _OVERRIDE_PENDING.update({"active": True, "led": led_index, "decision": None})
        _OVERRIDE_EVENT.clear()

    _update_state(
        status="waiting_input",
        message=f"LED {led_index} not detected – awaiting manual input",
        current=led_index,
        waiting_led=led_index,
    )

    # Block until the operator responds or mapping is stopped
    while not _OVERRIDE_EVENT.wait(timeout=0.5):
        if STOP_EVENT.is_set():
            with _OVERRIDE_LOCK:
                _OVERRIDE_PENDING["active"] = False
            _update_state(status="running", message="Resuming...", waiting_led=None)
            return None

    with _OVERRIDE_LOCK:
        _OVERRIDE_PENDING["active"] = False
        decision = _OVERRIDE_PENDING.get("decision")

    _update_state(status="running", message="Resuming...", waiting_led=None)
    return decision  # None → skip, (x, y) → manual placement


def _wled_retry_fn(error_msg: str) -> bool:
    """Block the mapping thread when WLED becomes unresponsive.

    Returns True if the operator clicked Retry, False if Stop was pressed.
    """
    global _WLED_ABORT
    _WLED_ABORT = False
    _WLED_RETRY_EVENT.clear()

    _update_state(
        status="wled_timeout",
        message=f"WLED not responding: {error_msg}",
    )

    while not _WLED_RETRY_EVENT.wait(timeout=0.5):
        if STOP_EVENT.is_set():
            _update_state(status="running", message="Stopping...")
            return False

    _update_state(status="running", message="Retrying WLED request...")
    return not _WLED_ABORT


def _mapping_thread(config: MappingConfig, stop_event: threading.Event):

    global RESULT, _ACTIVE_CONFIG

    try:

        _update_state(
            status="running",
            message="Capturing",
            current=0,
            total=config.led_count,
            started_at=time.time(),
        )

        result = run_mapping(config, hook=_progress_hook, stop_event=stop_event)

        RESULT = result

        final = {"status": "completed", "message": "Capture finished",
                 "current": config.led_count}
        if result.stopped:
            final = {"status": "stopped", "message": "Capture stopped",
                     "current": len(result.entries)}

    except (MappingError, Exception) as exc:  # pylint: disable=broad-except

        if stop_event.is_set():
            # The operator pressed Stop (e.g. while WLED was unreachable); the
            # exception is just how the run unwound. Report it as stopped and
            # keep what was captured.
            with STATE_LOCK:
                entries = list(LIVE_POINTS)
            RESULT = MappingResult(entries=entries, stopped=True)
            final = {"status": "stopped", "message": "Capture stopped",
                     "current": len(entries)}
        else:
            RESULT = None
            final = {"status": "error", "message": str(exc)}
    finally:
        # Release run-owned globals BEFORE publishing the terminal status:
        # /api/map only accepts a new run once the status is terminal, so doing
        # it the other way round could clobber the next run's camera lock,
        # active config and stop event.
        stop_event.clear()
        with _ACTIVE_CONFIG_LOCK:
            _ACTIVE_CONFIG = None
        global _MAPPING_CAMERA
        with _cam_mgr_lock:
            _MAPPING_CAMERA = None
    _update_state(finished_at=time.time(), **final)


@app.post("/api/map")
def start_mapping(req: MapRequest):

    with STATE_LOCK:

        if STATE["status"] in {"running", "starting", "waiting_input", "wled_timeout"}:

            raise HTTPException(status_code=409, detail="Mapping already in progress")

        STATE.update(
            {
                "status": "starting",
                "message": "Launching capture...",
                "current": 0,
                "total": req.led_count,
                "camera_index": req.camera_index,
                "waiting_led": None,
                "started_at": None,
                "finished_at": None,
                "points_captured": 0,
            }
        )

        LIVE_POINTS.clear()
        _reset_mapping_csv()
        STOP_EVENT.clear()
        # Reset WLED-retry state so a stale event from a previous session
        # cannot cause _wled_retry_fn to exit immediately.
        global _WLED_ABORT
        _WLED_ABORT = False
        _WLED_RETRY_EVENT.clear()

    mapping_data = req.model_dump()
    camera_index = mapping_data["camera_index"]
    global _MAPPING_CAMERA, _ACTIVE_CONFIG
    # Claim the camera before acquiring the manager so no concurrent preview
    # request for another index can swap it out in between.
    with _cam_mgr_lock:
        _MAPPING_CAMERA = camera_index
    try:
        _launch_mapping(req, mapping_data, camera_index)
    except BaseException as exc:
        # Launch failed before the worker thread could take ownership: do not
        # leave the server stuck in "starting" with the camera locked.
        with _cam_mgr_lock:
            _MAPPING_CAMERA = None
        with _ACTIVE_CONFIG_LOCK:
            _ACTIVE_CONFIG = None
        _update_state(status="error", message=f"Failed to start: {exc}",
                      finished_at=time.time())
        raise
    return {"ok": True}


def _launch_mapping(req: MapRequest, mapping_data: dict, camera_index: int) -> None:
    """Build the MappingConfig and start the worker thread."""
    global _ACTIVE_CONFIG
    try:
        mgr = _get_cam_mgr(camera_index)
    except RuntimeError:
        # Fall back to run_mapping opening its own handle. The camera stays
        # claimed (_MAPPING_CAMERA) so previews cannot switch to another index.
        mgr = None
    if mgr is not None:
        # Stateful closure that always waits for a frame newer than the last
        # one it returned, so stale/repeated frames never reach the mapper.
        # It resolves the manager on every call, so if the pump dies (camera
        # unplugged / glitch) a fresh manager is created instead of the run
        # reading from a dead one forever.
        state = {"mgr": mgr, "seq": mgr.get_seq()}

        def _fresh_frame():
            try:
                current = _get_cam_mgr(camera_index)
            except RuntimeError as exc:
                raise MappingError(f"Camera {camera_index} unavailable: {exc}") from exc
            if current is not state["mgr"]:
                state["mgr"] = current
                state["seq"] = current.get_seq()
            frame, new_seq = current.read_frame_after(state["seq"])
            state["seq"] = new_seq
            return frame

        mapping_data["frame_source"] = _fresh_frame
    else:
        mapping_data["frame_source"] = None  # fall back to opening own camera
    # Attach the manual-override callback unless the user chose "skip dim LEDs"
    # automatically (in that case, no manual intervention is desired).
    if not req.skip_dim_leds:
        mapping_data["manual_override_fn"] = _manual_override_fn
    # Always attach the WLED retry callback so network errors pause gracefully.
    mapping_data["wled_retry_fn"] = _wled_retry_fn
    config = MappingConfig(**mapping_data)

    with _ACTIVE_CONFIG_LOCK:
        _ACTIVE_CONFIG = config

    thread = threading.Thread(
        target=_mapping_thread, args=(config, STOP_EVENT), daemon=True
    )

    thread.start()


@app.get("/api/status")
def get_status():

    with STATE_LOCK:

        data = STATE.copy()

    return data


@app.get("/api/cameras")
def get_cameras(max_index: int = CAMERA_SCAN_LIMIT):

    limit = max(1, min(max_index, 24))

    cameras = _list_available_cameras(limit)

    return {"cameras": cameras, "scanned": limit}


@app.get("/api/camera_preview/{camera_index}")
def camera_preview(camera_index: int, width: int = 640):

    # Use the shared manager: opening a second handle on a camera that is
    # already streaming corrupts the active capture on Windows (MSMF/DSHOW).
    try:
        mgr = _get_cam_mgr(camera_index)
    except CameraBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=404, detail="Camera not available") from exc

    frame = mgr.read_frame()
    if frame is None:
        frame, _ = mgr.read_frame_after(0, timeout=3.0)  # seq 0 == no frame yet
    if frame is None:

        raise HTTPException(status_code=500, detail="Failed to capture frame")

    target_width = max(160, min(width, 1280))

    height, width_px = frame.shape[:2]

    if width_px != target_width:

        scale = target_width / max(1, width_px)

        new_height = max(1, int(height * scale))

        frame = cv2.resize(frame, (target_width, new_height))

    ok, encoded = cv2.imencode(".jpg", frame)

    if not ok:

        raise HTTPException(status_code=500, detail="Failed to encode frame")

    return Response(content=encoded.tobytes(), media_type="image/jpeg")


_MJPEG_BOUNDARY = b"--mjpegframe"
_MJPEG_MAX_FPS = 30


def _apply_brightness_mask(frame, threshold: int):
    """Darken pixels whose brightness is below *threshold* and tint them red.

    Pixels at or above the threshold are returned unchanged so the viewer can
    see at a glance which areas will register as bright LEDs.
    """
    gray = _detection_gray(frame)
    _, bright_mask = cv2.threshold(gray, max(0, threshold - 1), 255, cv2.THRESH_BINARY)
    dim_mask = cv2.bitwise_not(bright_mask)
    # Build a darkened + red-tinted version for dim pixels
    dark = cv2.convertScaleAbs(frame, alpha=0.2, beta=0)
    b, g, r = cv2.split(dark)
    r = cv2.add(r, 80)
    dark = cv2.merge([b, g, r])
    # Composite: original colour where bright, dark+red where dim
    bright_part = cv2.bitwise_and(frame, frame, mask=bright_mask)
    dim_part = cv2.bitwise_and(dark, dark, mask=dim_mask)
    return cv2.add(bright_part, dim_part)


def _mjpeg_frames(mgr: "CameraManager", target_width: int, frame_processor=None):
    """Sync generator — reads from a CameraManager, yielding MJPEG frames.

    Ends the stream (causing the browser to reconnect) if the pump has been
    dead for more than 5 seconds so _get_cam_mgr can create a fresh manager.
    An optional *frame_processor* callable is applied to each frame before
    encoding (used by the mask-preview stream).
    """
    frame_interval = 1.0 / _MJPEG_MAX_FPS
    last_seq = -1
    stale_since: Optional[float] = None
    while True:
        t0 = time.monotonic()

        with mgr._lock:
            current_seq = mgr._seq
            frame = mgr._latest

        if current_seq == last_seq or frame is None:
            # No new frame yet — check whether the pump is still alive
            if not mgr.is_alive():
                if stale_since is None:
                    stale_since = t0
                elif t0 - stale_since > 5.0:
                    break  # pump is gone; end stream so browser reconnects
            time.sleep(0.01)
            continue

        last_seq = current_seq
        stale_since = None

        # Process at native resolution (before downscaling) so the mask's blur
        # matches what the mapper and Auto-brightness measure.
        if frame_processor is not None:
            frame = frame_processor(frame)
        h, w = frame.shape[:2]
        if w != target_width:
            scale = target_width / max(1, w)
            frame = cv2.resize(frame, (target_width, max(1, int(h * scale))))
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            continue
        data = encoded.tobytes()
        yield (
            _MJPEG_BOUNDARY + b"\r\n"
            + b"Content-Type: image/jpeg\r\n"
            + b"Content-Length: " + str(len(data)).encode() + b"\r\n\r\n"
            + data + b"\r\n"
        )
        elapsed = time.monotonic() - t0
        remaining = frame_interval - elapsed
        if remaining > 0:
            time.sleep(remaining)


@app.get("/api/camera_peak_brightness/{camera_index}")
def camera_peak_brightness(camera_index: int):
    """Return the brightest pixel value in the latest camera frame."""
    try:
        mgr = _get_cam_mgr(camera_index)
    except CameraBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    frame = mgr.read_frame()
    if frame is None:
        # Manager may have just been created; give the pump a moment.
        frame, _ = mgr.read_frame_after(0, timeout=3.0)  # seq 0 == no frame yet
    if frame is None:
        raise HTTPException(status_code=503, detail="No frame available")
    _, max_val, _, _ = cv2.minMaxLoc(_detection_gray(frame))
    return {"peak": int(round(max_val))}


@app.get("/api/camera_stream/{camera_index}")
def camera_stream(camera_index: int, width: int = 640):
    try:
        mgr = _get_cam_mgr(camera_index)
    except CameraBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    target_width = max(160, min(width, 1280))
    return StreamingResponse(
        _mjpeg_frames(mgr, target_width),
        media_type="multipart/x-mixed-replace; boundary=mjpegframe",
        headers={"Cache-Control": "no-cache, no-store"},
    )


@app.get("/api/camera_mask_stream/{camera_index}")
def camera_mask_stream(camera_index: int, width: int = 640, threshold: int = 200):
    """MJPEG stream identical to camera_stream but with a brightness-mask overlay.

    Pixels whose brightness is below *threshold* are darkened and tinted red so
    the operator can see at a glance which areas will register as lit LEDs.
    The underlying CameraManager frame buffer is shared with the plain stream and
    the mapping pipeline — the mask is applied only to the encoded preview frames.
    """
    try:
        mgr = _get_cam_mgr(camera_index)
    except CameraBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    target_width = max(160, min(width, 1280))
    thr = max(0, min(threshold, 255))
    processor = lambda f: _apply_brightness_mask(f, thr)  # noqa: E731
    return StreamingResponse(
        _mjpeg_frames(mgr, target_width, frame_processor=processor),
        media_type="multipart/x-mixed-replace; boundary=mjpegframe",
        headers={"Cache-Control": "no-cache, no-store"},
    )


@app.get("/api/live_points")
def get_live_points(after: int = -1):

    with STATE_LOCK:

        total = len(LIVE_POINTS)

        if after >= 0:

            points = [pt for pt in LIVE_POINTS if pt["led"] > after]

        else:

            points = list(LIVE_POINTS)

    return {"points": points, "total": total}


@app.post("/api/stop")
def stop_mapping():

    with STATE_LOCK:

        if STATE["status"] not in {"running", "starting", "waiting_input", "wled_timeout"}:

            raise HTTPException(status_code=409, detail="No mapping in progress")

    STOP_EVENT.set()
    # Unblock any blocking waits so the mapping thread can exit cleanly
    _OVERRIDE_EVENT.set()
    global _WLED_ABORT
    _WLED_ABORT = True
    _WLED_RETRY_EVENT.set()

    return {"ok": True}


@app.post("/api/update_config")
def update_config(req: UpdateConfigRequest):
    """Patch the live MappingConfig while a capture is in progress."""
    with _ACTIVE_CONFIG_LOCK:
        if _ACTIVE_CONFIG is None:
            raise HTTPException(status_code=409, detail="No mapping in progress")
        if req.frames_per_led is not None:
            _ACTIVE_CONFIG.frames_per_led = req.frames_per_led
        if req.transition_ms is not None:
            _ACTIVE_CONFIG.transition_ms = req.transition_ms
        if req.prelight_delay is not None:
            _ACTIVE_CONFIG.prelight_delay = req.prelight_delay
        if req.capture_delay is not None:
            _ACTIVE_CONFIG.capture_delay = req.capture_delay
        if req.postlight_delay is not None:
            _ACTIVE_CONFIG.postlight_delay = req.postlight_delay
        if req.min_brightness is not None:
            _ACTIVE_CONFIG.min_brightness = req.min_brightness
        if req.skip_dim_leds is not None:
            _ACTIVE_CONFIG.skip_dim_leds = req.skip_dim_leds
            _ACTIVE_CONFIG.manual_override_fn = (
                None if req.skip_dim_leds else _manual_override_fn
            )
    return {"ok": True}


@app.post("/api/resolve_led")
def resolve_led(req: ResolveLedRequest):
    """Resolve a waiting_input pause.

    Send ``{"skip": true}`` to skip the LED, or provide ``norm_x``/``norm_y``
    (0-1 position inside the preview image) to place it.
    """
    with _OVERRIDE_LOCK:
        if not _OVERRIDE_PENDING.get("active"):
            raise HTTPException(status_code=409, detail="No LED override pending")
        if req.led is not None and req.led != _OVERRIDE_PENDING.get("led"):
            raise HTTPException(status_code=409, detail="Stale LED override")

        if req.skip or req.norm_x is None or req.norm_y is None:
            _OVERRIDE_PENDING["decision"] = None  # None → skip
        else:
            # Convert normalised 0-1 click position to the coordinate space that
            # Camera Space renders: p.x = item.x (canvas horizontal) and
            # p.y = item.y (canvas vertical).  The camera preview is displayed
            # with horizontal = norm_x and vertical = norm_y, so we map directly:
            #   item.x  ←  norm_x * frame_width
            #   item.y  ←  norm_y * frame_height
            native_w, native_h = 640, 480  # safe defaults
            with _cam_mgr_lock:
                mgr = _cam_mgr
            if mgr is not None:
                size = mgr.get_frame_size()
                if size is not None:
                    native_w, native_h = size
            _OVERRIDE_PENDING["decision"] = (
                req.norm_x * native_w,  # item.x  ← horizontal click * width
                req.norm_y * native_h,  # item.y  ← vertical   click * height
            )

    _OVERRIDE_EVENT.set()
    return {"ok": True}


@app.post("/api/retry_wled")
def retry_wled():
    """Resume mapping after the operator has fixed the WLED device."""
    with STATE_LOCK:
        if STATE["status"] != "wled_timeout":
            raise HTTPException(status_code=409, detail="Not in WLED timeout state")
    global _WLED_ABORT
    _WLED_ABORT = False
    _WLED_RETRY_EVENT.set()
    return {"ok": True}


@app.get("/api/result")
def get_result():

    if RESULT is None:

        raise HTTPException(status_code=404, detail="No capture result available")

    return {"entries": RESULT.entries}


@app.post("/api/convert")
def convert(req: ConvertRequest):

    if not MAPPING_CSV.exists():
        raise HTTPException(status_code=404, detail="mapping.csv not found — run capture first")

    try:
        rows = load_mapping(MAPPING_CSV)
    except Exception as exc:
        raise HTTPException(
            status_code=404,
            detail=f"mapping.csv is empty or damaged — run capture again ({exc})",
        ) from exc

    if req.step is None and req.width is None and req.height is None:

        raise HTTPException(status_code=400, detail="Provide step or width/height")

    effective_step = req.step if req.step is not None else 10.0

    grid = build_grid(rows, effective_step, req.width, req.height)

    # Do not write ledmap.json on server; UI handles download formatting

    payload = {
        "map": grid["map"],
        "width": grid["width"],
        "height": grid["height"],
        "meta": grid["meta"],
    }

    return payload


@app.post("/api/gaps")
def generate_gaps(req: ConvertRequest):

    data = convert(req)

    gap_map = [1 if value != -1 else -1 for value in data["map"]]

    # Do not write 2d-gaps.json on server; UI handles download formatting
    return gap_map


if __name__ == "__main__":

    import uvicorn

    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)

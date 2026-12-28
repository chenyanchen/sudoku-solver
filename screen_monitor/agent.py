"""Main coordination: capture loop, state machine, and Qt app lifecycle."""

from __future__ import annotations

import logging
import signal
import sys
import threading
import time
from typing import Any, Optional

import cv2
import numpy as np

from backend.cv.digit_cnn import DigitCnn
from backend.cv.digits import DigitReading, read_digits
from backend.solver.backtracking import Solved, solve_givens

# Downscale frames wider than this before detection.  Detection only needs
# to find grid corners; the digits are always re-warped from the original full-res frame.
_MAX_DETECT_WIDTH = 1280

from .detector import detect_candidates_in_regions, detect_candidates_with_corners
from .frame_hasher import (
    find_changed_regions,
    is_frame_changed,
    make_thumbnail,
    thumbnail_hash,
)
from .grid_tracker import (
    StabilityTracker,
    bbox_from_corners,
    grid_signature,
    puzzle_signature,
)
from .renderer import (
    build_render_key,
    compute_all_cell_positions,
    compute_hint_positions,
    should_render,
)
from .telemetry import FrameTelemetry, TelemetryRing
from .types import LruCache, MonitorConfig

LOGGER = logging.getLogger("screen_monitor")


def configure_logging(debug: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if debug else logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        force=True,
    )


def run_monitor(config: MonitorConfig) -> int:
    configure_logging(config.debug)

    try:
        import mss
        from PyQt6.QtWidgets import QApplication
    except ImportError as exc:
        LOGGER.error("Missing screen dependencies. Run: uv sync --extra screen")
        LOGGER.error("Import error: %s", exc)
        return 2

    from .overlay import OverlaySignals, OverlayWindow

    app = QApplication.instance() or QApplication(sys.argv)
    overlay = OverlayWindow()
    overlay.show()
    overlay.raise_()

    telemetry_ring = TelemetryRing(capacity=120)
    if config.debug_hud:
        overlay.set_debug_hud(True)
        overlay.set_telemetry_ring(telemetry_ring)
        from .otel import setup_metrics
        setup_metrics(telemetry_ring)

    signals = OverlaySignals()
    signals.update_signal.connect(overlay.set_cells)
    signals.clear_signal.connect(overlay.clear_cells)
    signals.confidence_signal.connect(overlay.set_confidence_cells)
    signals.geometry_signal.connect(overlay.move_to_screen)
    # FIX #2: worker crash triggers app exit instead of zombie overlay.
    signals.error_signal.connect(app.quit)

    reader = DigitCnn(model_path=config.model_path)

    stop_event = threading.Event()
    app.aboutToQuit.connect(stop_event.set)

    primary_screen = app.primaryScreen()
    screens = app.screens()

    def capture_worker() -> None:  # pragma: no cover
        try:
            _capture_loop(
                config, reader, signals, stop_event,
                mss, screens, primary_screen,
                telemetry_ring=telemetry_ring,
            )
        except Exception:
            LOGGER.exception("capture worker crashed")
            # FIX #2: notify Qt to quit.
            signals.error_signal.emit()
            stop_event.set()

    worker = threading.Thread(target=capture_worker, daemon=True)
    worker.start()

    def _handle_signal(_sig: int, _frame: Any) -> None:
        stop_event.set()
        app.quit()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    exit_code = app.exec()
    stop_event.set()
    worker.join(timeout=2.0)
    return int(exit_code)


def _match_qt_screen(
    mss_monitor: dict[str, Any],
    screens: list,
    fallback: Any,
) -> Any:
    """Match an mss monitor to a Qt screen by comparing position.

    On macOS, mss ``left``/``top`` (from CGDisplayBounds) and Qt
    ``screen.geometry()`` both use the global display coordinate system
    (logical points), but the enumeration *order* can differ between the
    two APIs.  Matching by position avoids index-order mismatches.
    """
    mss_x = int(mss_monitor["left"])
    mss_y = int(mss_monitor["top"])

    best_screen = fallback
    best_dist = float("inf")

    for screen in screens:
        geo = screen.geometry()
        dist = abs(geo.x() - mss_x) + abs(geo.y() - mss_y)
        if dist < best_dist:
            best_dist = dist
            best_screen = screen

    return best_screen


def _capture_loop(
    config: MonitorConfig,
    reader: DigitCnn,
    signals: Any,
    stop_event: threading.Event,
    mss: Any,
    screens: list,
    primary_screen: Any,
    telemetry_ring: TelemetryRing,
) -> None:
    """Main capture → detect → solve → render loop (runs in daemon thread)."""
    tracker = StabilityTracker()
    detect_cache = LruCache(config.detect_cache_max)
    solve_cache = LruCache(config.solve_cache_max)

    overlay_visible = False
    last_render_key: Any = None
    last_hint_count: int = -1
    hint_count_streak: int = 0
    last_valid_solution_at = 0.0
    prev_thumbs: dict[int, np.ndarray] = {}
    active_until = 0.0
    last_scan_at = 0.0
    last_known_grid_bbox: dict[int, tuple[float, float, float, float]] = {}

    with mss.mss() as sct:
        monitors = sct.monitors
        if len(monitors) <= 1:
            raise RuntimeError("No screen monitors available from mss")

        if config.monitor_index == 0:
            monitor_ids = list(range(1, len(monitors)))
        else:
            monitor_ids = [int(config.monitor_index)]

        for mid in monitor_ids:
            if mid < 1 or mid >= len(monitors):
                raise RuntimeError(
                    f"Invalid monitor index {mid}, available: 1..{len(monitors)-1}"
                )

        monitor_meta: dict[int, dict[str, Any]] = {}
        for mid in monitor_ids:
            monitor = monitors[mid]
            geometry = _match_qt_screen(monitor, screens, primary_screen).geometry()
            logical_offset = (float(geometry.x()), float(geometry.y()))
            scale_x = geometry.width() / monitor["width"]
            scale_y = geometry.height() / monitor["height"]

            LOGGER.debug(
                "monitor %d matched Qt screen at (%s), "
                "mss pos=(%d,%d) scale=(%.3f,%.3f)",
                mid, logical_offset,
                monitor["left"], monitor["top"],
                scale_x, scale_y,
            )

            screen_geo = (geometry.x(), geometry.y(), geometry.width(), geometry.height())

            monitor_meta[mid] = {
                "monitor": monitor,
                "logical_offset": logical_offset,
                "capture_to_logical_scale": (scale_x, scale_y),
                "screen_geometry": screen_geo,
            }

        # FIX #4: permission probe — check for all-black frames.
        for mid, meta in monitor_meta.items():
            probe = np.array(sct.grab(meta["monitor"]), dtype=np.uint8)
            if probe[:, :, :3].max() == 0:
                raise RuntimeError(
                    "Screen capture returned a blank frame (monitor %d). "
                    "Grant Screen Recording permission: "
                    "System Settings → Privacy & Security → Screen Recording" % mid
                )

        LOGGER.info(
            "screen monitor started: monitor_index=%s active_monitors=%s",
            config.monitor_index, monitor_ids,
        )

        while not stop_event.is_set():
            loop_start = time.perf_counter()
            now = time.monotonic()

            # --- Grab all monitors ---
            t_capture_start = time.perf_counter()
            grabs: list[tuple[int, np.ndarray, np.ndarray, list]] = []
            any_changed = False
            for mid in monitor_ids:
                frame_bgra = np.asarray(sct.grab(monitor_meta[mid]["monitor"]))
                thumb, changed, changed_regions = _diff_frame(
                    frame_bgra, prev_thumbs.get(mid), config.frame_change_threshold,
                )
                prev_thumbs[mid] = thumb
                any_changed = any_changed or changed
                grabs.append((mid, frame_bgra, thumb, changed_regions))
            capture_ms = (time.perf_counter() - t_capture_start) * 1000.0

            # --- FIX #1: skip when no change regardless of overlay state ---
            if any_changed:
                active_until = max(active_until, now + config.active_seconds)

            target_fps = (
                config.active_fps if now < active_until else config.idle_fps
            )

            if not any_changed:
                rescan_due = (now - last_scan_at) >= config.rescan_interval
                if not rescan_due:
                    telemetry_ring.push(FrameTelemetry(
                        fps=target_fps, capture_ms=capture_ms, state="idle",
                    ))
                    _sleep_until_next(loop_start, target_fps, stop_event)
                    continue

            # --- Detect + solve ---
            t_pipeline_start = time.perf_counter()
            frames = []
            for mid, frame_bgra, thumb, changed_regions in grabs:
                frame_bgr, detect_frame, ds = _detection_frames(frame_bgra)
                frames.append((mid, frame_bgr, detect_frame, thumb, changed_regions, ds))
            selected = _select_best_candidate(
                frames, config, reader, detect_cache, solve_cache, monitor_meta,
                last_known_grid_bbox=last_known_grid_bbox,
            )
            pipeline_ms = (time.perf_counter() - t_pipeline_start) * 1000.0
            last_scan_at = now

            if selected is None:
                lost = tracker.on_no_grid()
                state = "lost" if overlay_visible else "active"
                telemetry_ring.push(FrameTelemetry(
                    fps=target_fps, capture_ms=capture_ms,
                    detect_ms=pipeline_ms,
                    stable_count=0, state=state,
                ))
                if (
                    overlay_visible
                    and lost >= config.lost_frames
                    and (now - last_valid_solution_at) >= config.overlay_hold_seconds
                ):
                    signals.clear_signal.emit()
                    LOGGER.debug(
                        "overlay cleared: no grid for %d frames", lost,
                    )
                    overlay_visible = False
                    last_render_key = None
                _sleep_until_next(loop_start, target_fps, stop_event)
                continue

            (sel_corners, sel_sig, sel_bbox, sel_payload,
             sel_mid, sel_offset, sel_scale) = selected

            # Store grid bbox as fractional ROI for future ROI detection.
            # sel_bbox is in original (pre-downscale) coordinates.
            fh, fw = next(f[1] for f in frames if f[0] == sel_mid).shape[:2]
            last_known_grid_bbox[sel_mid] = (
                sel_bbox[0] / fw, sel_bbox[1] / fh,
                (sel_bbox[2] - sel_bbox[0]) / fw, (sel_bbox[3] - sel_bbox[1]) / fh,
            )

            stable = tracker.on_grid(sel_sig, sel_bbox, config)
            state = "stable" if stable >= config.stable_frames else "active"
            # A cache hit spent no digit/solve time this frame.
            timing = {} if sel_payload["_solve_cache_hit"] else sel_payload["_timing"]

            telemetry_ring.push(FrameTelemetry(
                fps=target_fps,
                capture_ms=capture_ms,
                detect_ms=pipeline_ms - timing.get("digits_ms", 0.0) - timing.get("solve_ms", 0.0),
                digits_ms=timing.get("digits_ms", 0.0),
                solve_ms=timing.get("solve_ms", 0.0),
                detect_cache_hit=sel_payload.get("_detect_cache_hit", False),
                solve_cache_hit=sel_payload.get("_solve_cache_hit", False),
                stable_count=stable,
                givens=int(sel_payload.get("givens") or 0),
                state=state,
            ))

            if stable < config.stable_frames and not overlay_visible:
                _sleep_until_next(loop_start, target_fps, stop_event)
                continue

            hint_cells = compute_hint_positions(
                sel_corners, sel_payload["hints"], sel_offset, sel_scale,
            )
            if not hint_cells:
                if overlay_visible:
                    signals.clear_signal.emit()
                    overlay_visible = False
                    last_render_key = None
                    last_hint_count = -1
                _sleep_until_next(loop_start, target_fps, stop_event)
                continue

            # Debounce hint count changes to suppress flicker of the digits.
            cur_hint_count = len(hint_cells)
            if cur_hint_count != last_hint_count:
                hint_count_streak += 1
                if hint_count_streak < 2 and overlay_visible:
                    # Keep previous overlay until new count stabilises.
                    _sleep_until_next(loop_start, target_fps, stop_event)
                    continue
                last_hint_count = cur_hint_count
                hint_count_streak = 0
            else:
                hint_count_streak = 0

            last_valid_solution_at = now
            render_scale = float((sel_scale[0] + sel_scale[1]) / 2.0)
            render_key = build_render_key(
                sel_sig, sel_bbox, render_scale, config.quantize_step,
            )
            if should_render(last_render_key, render_key):
                # Move overlay to the detected grid's screen first.
                screen_geo = monitor_meta[sel_mid]["screen_geometry"]
                signals.geometry_signal.emit(*screen_geo)
                signals.update_signal.emit(hint_cells)
                LOGGER.debug(
                    "overlay updated: monitor=%s hints=%d stable=%d",
                    sel_mid, len(hint_cells), stable,
                )
                last_render_key = render_key
                overlay_visible = True

                # Emit confidence data when debug HUD is active.
                if config.debug_hud:
                    cell_predictions = sel_payload.get("metadata", {}).get(
                        "cell_predictions",
                    )
                    if cell_predictions:
                        conf_cells = compute_all_cell_positions(
                            sel_corners, cell_predictions,
                            sel_offset, sel_scale,
                        )
                        if conf_cells:
                            signals.confidence_signal.emit(conf_cells)

            _sleep_until_next(loop_start, target_fps, stop_event)


def _rewarp_from_original(
    original_bgr: np.ndarray,
    corners: np.ndarray,
) -> np.ndarray:
    """Warp a 450x450 grid from the original full-res frame."""
    dst = np.float32([[0, 0], [449, 0], [449, 449], [0, 449]])
    matrix = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)
    return cv2.warpPerspective(original_bgr, matrix, (450, 450))


def _diff_frame(
    frame: np.ndarray, prev_thumb: Optional[np.ndarray], change_threshold: float,
) -> tuple[np.ndarray, bool, list]:
    """Return (thumb, changed, changed_regions) against the previous thumbnail."""
    thumb = make_thumbnail(frame)
    changed = is_frame_changed(prev_thumb, thumb, change_threshold)
    changed_regions = (
        find_changed_regions(prev_thumb, thumb)
        if changed and prev_thumb is not None else []
    )
    return thumb, changed, changed_regions


def _detection_frames(frame_bgra: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (full-res BGR, detection frame, downscale).

    Detection runs on a downscaled frame; the digits are re-warped from the full-res one.
    """
    frame_bgr = cv2.cvtColor(frame_bgra, cv2.COLOR_BGRA2BGR)
    if frame_bgr.shape[1] <= _MAX_DETECT_WIDTH:
        return frame_bgr, frame_bgr, 1.0
    ds = _MAX_DETECT_WIDTH / frame_bgr.shape[1]
    detect_frame = cv2.resize(frame_bgr, None, fx=ds, fy=ds, interpolation=cv2.INTER_AREA)
    return frame_bgr, detect_frame, ds


def _payload(result: DigitReading, solved: Solved, min_givens: int) -> Optional[dict[str, Any]]:
    """Overlay payload for a unique puzzle, else None."""
    if solved.solution is None or result.givens < min_givens or not solved.hints:
        return None
    return {
        "original_grid": result.grid,
        "solved_grid": solved.solution,
        "hints": solved.hints,
        "givens": result.givens,
        "metadata": result.metadata,
        "_timing": result.timing,
    }


def _select_best_candidate(
    frames: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, list, float]],
    config: MonitorConfig,
    reader: DigitCnn,
    detect_cache: LruCache,
    solve_cache: LruCache,
    monitor_meta: dict[int, dict[str, Any]],
    last_known_grid_bbox: dict[int, tuple[float, float, float, float]],
) -> Optional[tuple]:
    """Find the best solvable grid across all monitors/frames.

    Digits and solution are cached by the warped grid's visual signature.

    Returns a tuple of (corners, signature, bbox, payload,
    monitor_id, logical_offset, capture_to_logical_scale) or None.
    """
    best_givens = -1
    best: Optional[tuple] = None

    for mid, original_bgr, detect_frame, thumb, changed_regions, downscale in frames:
        frame_key = f"m{mid}:{thumbnail_hash(thumb)}"
        candidates = detect_cache.get(frame_key)
        detect_hit = candidates is not None
        if candidates is None:
            # Try ROI detection first: changed regions plus the last grid bbox.
            roi_candidates = None
            if changed_regions:
                regions = list(changed_regions)
                grid_roi = last_known_grid_bbox.get(mid)
                if grid_roi is not None and grid_roi not in regions:
                    regions.append(grid_roi)
                roi_candidates = detect_candidates_in_regions(detect_frame, regions)

            if roi_candidates:
                candidates = roi_candidates
            else:
                candidates = detect_candidates_with_corners(detect_frame)
            detect_cache.put(frame_key, candidates)

        if not candidates:
            continue

        for _warped_detect, corners in candidates:
            bbox = bbox_from_corners(corners)
            bbox_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            frame_area = detect_frame.shape[0] * detect_frame.shape[1]
            if bbox_area / frame_area < config.min_bbox_area_ratio:
                continue

            # Scale corners back to original frame coordinates.
            if downscale != 1.0:
                corners = corners / downscale
                bbox = bbox_from_corners(corners)

            # Re-warp from the original full-res frame for legible digits.
            warped = _rewarp_from_original(original_bgr, corners)

            # Visual hash cache: skip the Digit CNN when the warped grid looks the same.
            raw_sig = grid_signature(warped)
            cached = solve_cache.get(raw_sig)
            solve_hit = cached is not None
            if cached is None:
                result = read_digits(reader, warped)
                solve_start = time.perf_counter()
                solved = solve_givens(result.grid)
                result.timing["solve_ms"] = (time.perf_counter() - solve_start) * 1000.0
                payload = _payload(result, solved, config.min_givens)
                if payload is None and sum(result.timing.values()) > 500:
                    LOGGER.warning(
                        "slow failed recognition: %.0fms status=%s givens=%d",
                        sum(result.timing.values()), solved.status, result.givens,
                    )
                solve_cache.put(raw_sig, {"payload": payload})
            else:
                payload = cached["payload"]

            if payload is None or payload["givens"] <= best_givens:
                continue
            payload = {**payload, "_detect_cache_hit": detect_hit, "_solve_cache_hit": solve_hit}

            meta = monitor_meta[mid]
            puz_sig = puzzle_signature(payload["original_grid"])
            best = (
                corners,
                f"m{mid}:g:{puz_sig}",
                bbox,
                payload,
                mid,
                tuple(meta["logical_offset"]),
                tuple(meta["capture_to_logical_scale"]),
            )
            best_givens = payload["givens"]

    return best


def _sleep_until_next(
    loop_start: float,
    target_fps: float,
    stop_event: threading.Event,
) -> None:
    interval = 1.0 / max(float(target_fps), 0.1)
    elapsed = time.perf_counter() - loop_start
    remaining = max(0.0, interval - elapsed)
    stop_event.wait(remaining)

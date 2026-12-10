"""PyQt6 + pyqtgraph real-time pupil tracking and trigger dashboard."""

from __future__ import annotations

import math
import threading
from collections import deque
from typing import Optional

import cv2
import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtWidgets

from pupil_tracker.pipeline import PipelinePacket, RealTimePipeline
from pupil_tracker.sources.base import FrameSource
from pupil_tracker.sources.folder import FolderReplaySource
from pupil_tracker.sources.video import VideoFileSource
from pupil_tracker.trackers.classical import ClassicalPupilTracker
from pupil_tracker.triggers.outputs import TriggerOutput
from pupil_tracker.triggers.state_machine import TriggerStateMachine
from pupil_tracker.types import ROI


class PupilTrackerWindow(QtWidgets.QMainWindow):
    """Live viewer with draggable ROI, ellipse overlay, scrolling trace, and trigger controls."""

    def __init__(
        self,
        source: FrameSource,
        tracker: ClassicalPupilTracker,
        trigger_sm: TriggerStateMachine,
        trigger_out: Optional[TriggerOutput] = None,
        initial_roi: Optional[ROI] = None,
        csv_path: Optional[str] = None,
        history_len: int = 400,
    ) -> None:
        super().__init__()
        self.setWindowTitle("Pupil Tracker — Real-Time Closed-Loop Monitor")
        self.resize(1280, 760)

        self.source = source
        self.tracker = tracker
        self.tracker.config.return_debug_mask = True
        self.trigger_sm = trigger_sm

        self._latest_lock = threading.Lock()
        self._latest_packet: Optional[PipelinePacket] = None
        self._trace_lock = threading.Lock()
        self._times: deque[float] = deque(maxlen=history_len)
        self._raw_vals: deque[float] = deque(maxlen=history_len)
        self._smooth_vals: deque[float] = deque(maxlen=history_len)
        self._trigger_times: deque[float] = deque(maxlen=100)
        self._trigger_vals: deque[float] = deque(maxlen=100)
        self._total_triggers = 0
        self._cam_range_locked: Optional[tuple[int, int]] = None
        self._zoom_range_locked: Optional[tuple[int, int]] = None
        self._trace_ymax: float = 600.0

        self.pipeline = RealTimePipeline(
            source=source,
            tracker=tracker,
            trigger_sm=trigger_sm,
            trigger_out=trigger_out,
            roi=initial_roi,
            csv_path=csv_path,
            on_packet=self._on_packet,
        )

        self._build_ui(initial_roi)
        self.pipeline.start()

        self._ui_timer = QtCore.QTimer(self)
        self._ui_timer.timeout.connect(self._refresh_ui)
        self._ui_timer.start(50)  # 20 Hz UI refresh — smooth visually, minimizes GIL contention with tracker

    def _build_ui(self, initial_roi: Optional[ROI]) -> None:
        pg.setConfigOptions(imageAxisOrder="row-major", antialias=True)
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root_layout = QtWidgets.QHBoxLayout(central)

        # --- Left: Live camera + zoomed-in ROI crop with transparent green mask overlay ---
        left_splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        root_layout.addWidget(left_splitter, stretch=3)

        self._cam_view = pg.PlotWidget(title="Live Stream (drag/resize yellow ROI around eye)")
        self._cam_view.setAspectLocked(True)
        self._cam_view.invertY(True)
        self._cam_view.enableAutoRange(False, False)
        self._cam_view.hideButtons()
        self._img_item = pg.ImageItem()
        self._cam_view.addItem(self._img_item)

        self._mask_overlay_item = pg.ImageItem()
        self._mask_overlay_item.setZValue(5)
        self._cam_view.addItem(self._mask_overlay_item)

        rx, ry, rw, rh = (
            (initial_roi.x, initial_roi.y, initial_roi.w, initial_roi.h)
            if initial_roi is not None
            else (95, 75, 105, 105)
        )
        self._roi_widget = pg.RectROI(
            [rx, ry],
            [rw, rh],
            pen=pg.mkPen("y", width=2),
        )
        self._roi_widget.setZValue(10)
        self._roi_widget.sigRegionChanged.connect(self._on_roi_changed)
        self._cam_view.addItem(self._roi_widget)
        self.pipeline.set_roi(ROI(rx, ry, rw, rh))

        self._eye_curve = self._cam_view.plot(
            pen=pg.mkPen("#00d4ff", width=1.2, style=QtCore.Qt.PenStyle.DashLine)
        )
        self._eye_curve.setZValue(15)
        self._ellipse_curve = self._cam_view.plot(pen=pg.mkPen("#00ff66", width=2))
        self._ellipse_curve.setZValue(20)
        self._center_scatter = pg.ScatterPlotItem(
            size=9, symbol="+", pen=pg.mkPen("#00ff66", width=1.5), brush=None
        )
        self._center_scatter.setZValue(25)
        self._cam_view.addItem(self._center_scatter)
        left_splitter.addWidget(self._cam_view)

        # Bottom-left: Zoomed-in ROI eye close-up with transparent green mask + pupil overlay
        self._zoom_view = pg.PlotWidget(title="Zoomed Eye ROI + Segmentation Mask")
        self._zoom_view.setAspectLocked(True)
        self._zoom_view.invertY(True)
        self._zoom_view.enableAutoRange(False, False)
        self._zoom_view.hideButtons()
        self._zoom_img_item = pg.ImageItem()
        self._zoom_view.addItem(self._zoom_img_item)
        self._zoom_mask_item = pg.ImageItem()
        self._zoom_mask_item.setZValue(5)
        self._zoom_view.addItem(self._zoom_mask_item)
        self._zoom_ellipse_curve = self._zoom_view.plot(pen=pg.mkPen("#00ff66", width=2))
        self._zoom_ellipse_curve.setZValue(10)
        self._zoom_view.setVisible(False)
        left_splitter.addWidget(self._zoom_view)
        left_splitter.setSizes([520, 240])

        # --- Right: Live pupil trace + controls ---
        right_panel = QtWidgets.QVBoxLayout()
        root_layout.addLayout(right_panel, stretch=3)

        self._trace_plot = pg.PlotWidget(title="Pupil Size & Closed-Loop Trigger")
        self._trace_plot.setLabel("bottom", "Time (s)")
        self._trace_plot.setLabel("left", "Pupil Area (px²)")
        self._trace_plot.enableAutoRange(x=False, y=False)
        self._trace_plot.setYRange(0.0, self._trace_ymax, padding=0.02)
        self._trace_plot.addLegend()
        self._raw_curve = self._trace_plot.plot(
            pen=pg.mkPen((120, 180, 255, 120), width=1), name="Raw area"
        )
        self._smooth_curve = self._trace_plot.plot(
            pen=pg.mkPen("#00e5ff", width=2), name="Smoothed / Metric"
        )
        self._trig_scatter = pg.ScatterPlotItem(
            size=11,
            symbol="t",
            pen=pg.mkPen("#ff3366", width=2),
            brush=pg.mkBrush("#ff3366"),
            name="Trigger fired",
        )
        self._trace_plot.addItem(self._trig_scatter)

        self._line_on = pg.InfiniteLine(
            pos=self.trigger_sm.config.effective_threshold_on,
            angle=0,
            pen=pg.mkPen("#ff3366", width=1.5, style=QtCore.Qt.PenStyle.DashLine),
        )
        self._line_off = pg.InfiniteLine(
            pos=self.trigger_sm.config.effective_threshold_off,
            angle=0,
            pen=pg.mkPen("#ffaa00", width=1.2, style=QtCore.Qt.PenStyle.DotLine),
        )
        self._trace_plot.addItem(self._line_on)
        self._trace_plot.addItem(self._line_off)
        right_panel.addWidget(self._trace_plot, stretch=2)

        # Controls group
        controls_box = QtWidgets.QGroupBox("Tracker & Trigger Controls")
        form = QtWidgets.QGridLayout(controls_box)
        right_panel.addWidget(controls_box, stretch=1)

        # Row 0: Mode + Fit Shape + Auto threshold + Glint
        self._mode_combo = QtWidgets.QComboBox()
        self._mode_combo.addItems(["bright", "dark"])
        self._mode_combo.setCurrentText(self.tracker.config.mode)
        self._mode_combo.currentTextChanged.connect(self._update_tracker_cfg)
        form.addWidget(QtWidgets.QLabel("Pupil Mode:"), 0, 0)
        form.addWidget(self._mode_combo, 0, 1)

        self._shape_combo = QtWidgets.QComboBox()
        self._shape_combo.addItems(["circle", "ellipse"])
        self._shape_combo.setCurrentText(self.tracker.config.fit_shape)
        self._shape_combo.currentTextChanged.connect(self._update_tracker_cfg)
        form.addWidget(QtWidgets.QLabel("Pupil Shape:"), 0, 2)
        form.addWidget(self._shape_combo, 0, 3)

        # Row 1: Threshold checkboxes & offset/manual
        self._auto_thresh_cb = QtWidgets.QCheckBox("Auto Thresh")
        self._auto_thresh_cb.setChecked(self.tracker.config.auto_threshold)
        self._auto_thresh_cb.toggled.connect(self._update_tracker_cfg)
        form.addWidget(self._auto_thresh_cb, 1, 0)

        self._offset_spin = QtWidgets.QDoubleSpinBox()
        self._offset_spin.setRange(1.0, 120.0)
        self._offset_spin.setValue(self.tracker.config.threshold_offset)
        self._offset_spin.valueChanged.connect(self._update_tracker_cfg)
        form.addWidget(self._offset_spin, 1, 1)

        self._glint_cb = QtWidgets.QCheckBox("Suppress Glint")
        self._glint_cb.setChecked(self.tracker.config.suppress_glint)
        self._glint_cb.toggled.connect(self._update_tracker_cfg)
        form.addWidget(self._glint_cb, 1, 2)

        self._manual_thresh_spin = QtWidgets.QSpinBox()
        self._manual_thresh_spin.setRange(1, 254)
        self._manual_thresh_spin.setValue(self.tracker.config.manual_threshold)
        self._manual_thresh_spin.valueChanged.connect(self._update_tracker_cfg)
        form.addWidget(self._manual_thresh_spin, 1, 3)

        # Row 2: Trigger metric & direction
        self._metric_combo = QtWidgets.QComboBox()
        self._metric_combo.addItems(["radius_px", "area_px", "pct_baseline"])
        self._metric_combo.setCurrentText(self.trigger_sm.config.metric)
        self._metric_combo.currentTextChanged.connect(self._update_trigger_cfg)
        form.addWidget(QtWidgets.QLabel("Trigger Units:"), 2, 0)
        form.addWidget(self._metric_combo, 2, 1)

        self._dir_combo = QtWidgets.QComboBox()
        self._dir_combo.addItems(["above", "below"])
        self._dir_combo.setCurrentText(self.trigger_sm.config.direction)
        self._dir_combo.currentTextChanged.connect(self._update_trigger_cfg)
        form.addWidget(QtWidgets.QLabel("Direction:"), 2, 2)
        form.addWidget(self._dir_combo, 2, 3)

        # Row 3: Threshold On / Off
        self._thresh_on_label = QtWidgets.QLabel("Radius ON (px):")
        self._thresh_on_spin = QtWidgets.QDoubleSpinBox()
        self._thresh_on_spin.setRange(0.0, 20000.0)
        self._thresh_on_spin.setSingleStep(0.5)
        self._thresh_on_spin.setValue(self.trigger_sm.config.threshold_on)
        self._thresh_on_spin.valueChanged.connect(self._update_trigger_cfg)
        form.addWidget(self._thresh_on_label, 3, 0)
        form.addWidget(self._thresh_on_spin, 3, 1)

        self._thresh_off_label = QtWidgets.QLabel("Radius OFF (px):")
        self._thresh_off_spin = QtWidgets.QDoubleSpinBox()
        self._thresh_off_spin.setRange(0.0, 20000.0)
        self._thresh_off_spin.setSingleStep(0.5)
        self._thresh_off_spin.setValue(self.trigger_sm.config.threshold_off)
        self._thresh_off_spin.valueChanged.connect(self._update_trigger_cfg)
        form.addWidget(self._thresh_off_label, 3, 2)
        form.addWidget(self._thresh_off_spin, 3, 3)

        # Row 4: Dwell & Refractory
        self._dwell_spin = QtWidgets.QSpinBox()
        self._dwell_spin.setRange(1, 60)
        self._dwell_spin.setValue(self.trigger_sm.config.dwell_frames)
        self._dwell_spin.valueChanged.connect(self._update_trigger_cfg)
        form.addWidget(QtWidgets.QLabel("Dwell (frames):"), 4, 0)
        form.addWidget(self._dwell_spin, 4, 1)

        self._refrac_spin = QtWidgets.QDoubleSpinBox()
        self._refrac_spin.setRange(0.0, 60.0)
        self._refrac_spin.setSingleStep(0.1)
        self._refrac_spin.setValue(self.trigger_sm.config.refractory_s)
        self._refrac_spin.valueChanged.connect(self._update_trigger_cfg)
        form.addWidget(QtWidgets.QLabel("Refractory (s):"), 4, 2)
        form.addWidget(self._refrac_spin, 4, 3)

        # Row 5: Eye mask shape (circle/ellipse) + aspect + toggle
        self._eye_mask_cb = QtWidgets.QCheckBox("Eye Mask")
        self._eye_mask_cb.setChecked(self.tracker.config.use_eyeball_mask)
        self._eye_mask_cb.toggled.connect(self._update_tracker_cfg)
        form.addWidget(self._eye_mask_cb, 5, 0)

        self._eye_shape_combo = QtWidgets.QComboBox()
        self._eye_shape_combo.addItems(["circle", "ellipse"])
        init_eye_shape = (
            "circle" if abs(self.tracker.config.eyeball_aspect_ratio - 1.0) < 0.02 else "ellipse"
        )
        self._eye_shape_combo.setCurrentText(init_eye_shape)
        self._eye_shape_combo.currentTextChanged.connect(self._on_eye_shape_changed)
        form.addWidget(self._eye_shape_combo, 5, 1)

        self._eye_aspect_spin = QtWidgets.QDoubleSpinBox()
        self._eye_aspect_spin.setRange(0.45, 1.25)
        self._eye_aspect_spin.setSingleStep(0.05)
        self._eye_aspect_spin.setPrefix("ry/rx: ")
        self._eye_aspect_spin.setValue(self.tracker.config.eyeball_aspect_ratio)
        self._eye_aspect_spin.setEnabled(init_eye_shape == "ellipse")
        self._eye_aspect_spin.valueChanged.connect(self._update_tracker_cfg)
        form.addWidget(self._eye_aspect_spin, 5, 2)

        self._motion_cb = QtWidgets.QCheckBox("Motion-Track ROI")
        self._motion_cb.setChecked(self.pipeline.roi_follower.config.enabled)
        self._motion_cb.toggled.connect(self._on_motion_toggled)
        form.addWidget(self._motion_cb, 5, 3)

        # Row 6: Mask overlay toggle, Zoom ROI view toggle, playback & reset
        btn_row = QtWidgets.QHBoxLayout()
        self._mask_overlay_cb = QtWidgets.QCheckBox("Mask Overlay")
        self._mask_overlay_cb.setChecked(True)
        self._mask_overlay_cb.toggled.connect(self._on_mask_overlay_toggled)
        btn_row.addWidget(self._mask_overlay_cb)

        self._zoom_view_cb = QtWidgets.QCheckBox("Zoom ROI View")
        self._zoom_view_cb.setChecked(False)
        self._zoom_view_cb.toggled.connect(self._on_zoom_view_toggled)
        btn_row.addWidget(self._zoom_view_cb)

        self._pause_btn = QtWidgets.QPushButton("Pause")
        self._pause_btn.setCheckable(True)
        self._pause_btn.toggled.connect(self._on_pause_toggled)
        self._pause_btn.setEnabled(isinstance(self.source, (FolderReplaySource, VideoFileSource)))
        btn_row.addWidget(self._pause_btn)

        self._reset_btn = QtWidgets.QPushButton("Reset Baseline")
        self._reset_btn.clicked.connect(self.trigger_sm.reset)
        btn_row.addWidget(self._reset_btn)
        form.addLayout(btn_row, 6, 0, 1, 4)

        self._status_label = QtWidgets.QLabel("Waiting for frames...")
        mono = self._status_label.font()
        mono.setStyleHint(mono.StyleHint.Monospace)
        mono.setFamily("Monospace")
        self._status_label.setFont(mono)
        self._status_label.setFixedHeight(22)
        self._status_label.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed
        )
        right_panel.addWidget(self._status_label)
        self._sync_threshold_labels()

    def _on_motion_toggled(self, checked: bool) -> None:
        self.pipeline.roi_follower.config.enabled = checked

    def _on_mask_overlay_toggled(self, checked: bool) -> None:
        self.tracker.config.return_debug_mask = checked
        self._mask_overlay_item.setVisible(checked)
        self._zoom_mask_item.setVisible(checked)

    def _on_zoom_view_toggled(self, checked: bool) -> None:
        self._zoom_view.setVisible(checked)
        if checked:
            self._zoom_range_locked = None

    def _sync_threshold_labels(self) -> None:
        metric = self.trigger_sm.config.metric
        if metric == "radius_px":
            self._thresh_on_label.setText("Radius ON (px):")
            self._thresh_off_label.setText("Radius OFF (px):")
            self._thresh_on_spin.setSingleStep(0.5)
            self._thresh_off_spin.setSingleStep(0.5)
            self._trace_plot.setLabel("left", "Pupil Area (px²)")
            self._trace_ymax = max(600.0, self.trigger_sm.config.effective_threshold_on * 1.3)
        elif metric == "area_px":
            self._thresh_on_label.setText("Area ON (px²):")
            self._thresh_off_label.setText("Area OFF (px²):")
            self._thresh_on_spin.setSingleStep(10.0)
            self._thresh_off_spin.setSingleStep(10.0)
            self._trace_plot.setLabel("left", "Pupil Area (px²)")
            self._trace_ymax = max(600.0, self.trigger_sm.config.effective_threshold_on * 1.3)
        else:
            self._thresh_on_label.setText("Baseline ON (%):")
            self._thresh_off_label.setText("Baseline OFF (%):")
            self._thresh_on_spin.setSingleStep(5.0)
            self._thresh_off_spin.setSingleStep(5.0)
            self._trace_plot.setLabel("left", "% Baseline")
            self._trace_ymax = max(200.0, self.trigger_sm.config.effective_threshold_on * 1.3)
        self._trace_plot.setYRange(0.0, self._trace_ymax, padding=0.02)

    def _on_roi_changed(self) -> None:
        pos = self._roi_widget.pos()
        size = self._roi_widget.size()
        self.pipeline.set_roi(ROI(int(pos.x()), int(pos.y()), int(size.x()), int(size.y())))

    def _on_eye_shape_changed(self, shape: str) -> None:
        is_ellipse = shape == "ellipse"
        self._eye_aspect_spin.setEnabled(is_ellipse)
        self._eye_aspect_spin.blockSignals(True)
        if not is_ellipse:
            self._eye_aspect_spin.setValue(1.0)
        elif abs(self._eye_aspect_spin.value() - 1.0) < 0.02:
            self._eye_aspect_spin.setValue(0.70)
        self._eye_aspect_spin.blockSignals(False)
        self._update_tracker_cfg()

    def _update_tracker_cfg(self) -> None:
        self.tracker.config.mode = self._mode_combo.currentText()  # type: ignore[assignment]
        self.tracker.config.fit_shape = self._shape_combo.currentText()  # type: ignore[assignment]
        self.tracker.config.auto_threshold = self._auto_thresh_cb.isChecked()
        self.tracker.config.suppress_glint = self._glint_cb.isChecked()
        self.tracker.config.threshold_offset = float(self._offset_spin.value())
        self.tracker.config.manual_threshold = int(self._manual_thresh_spin.value())
        self.tracker.config.use_eyeball_mask = self._eye_mask_cb.isChecked()
        self.tracker.config.eyeball_aspect_ratio = (
            1.0
            if self._eye_shape_combo.currentText() == "circle"
            else float(self._eye_aspect_spin.value())
        )

    def _update_trigger_cfg(self) -> None:
        self.trigger_sm.config.metric = self._metric_combo.currentText()  # type: ignore[assignment]
        self.trigger_sm.config.direction = self._dir_combo.currentText()  # type: ignore[assignment]
        self.trigger_sm.config.threshold_on = float(self._thresh_on_spin.value())
        self.trigger_sm.config.threshold_off = float(self._thresh_off_spin.value())
        self.trigger_sm.config.dwell_frames = int(self._dwell_spin.value())
        self.trigger_sm.config.refractory_s = float(self._refrac_spin.value())
        self._sync_threshold_labels()
        self._line_on.setValue(self.trigger_sm.config.effective_threshold_on)
        self._line_off.setValue(self.trigger_sm.config.effective_threshold_off)

    def _on_pause_toggled(self, checked: bool) -> None:
        if isinstance(self.source, (FolderReplaySource, VideoFileSource)):
            self.source.paused = checked
            self._pause_btn.setText("Resume" if checked else "Pause")

    def _on_packet(self, pkt: PipelinePacket) -> None:
        with self._latest_lock:
            self._latest_packet = pkt
        with self._trace_lock:
            t = pkt.trigger.timestamp_s
            self._times.append(t)
            self._raw_vals.append(pkt.trigger.raw_area_px)
            self._smooth_vals.append(pkt.trigger.metric_value)
            if pkt.trigger.fired:
                self._total_triggers += 1
                self._trigger_times.append(t)
                self._trigger_vals.append(pkt.trigger.metric_value)

    def _refresh_ui(self) -> None:
        with self._latest_lock:
            pkt = self._latest_packet
        if pkt is None:
            return

        img = pkt.frame.image
        ih, iw = img.shape[:2]
        if self._cam_range_locked != (iw, ih):
            self._cam_view.setRange(xRange=(0, iw), yRange=(0, ih), padding=0.0)
            self._cam_range_locked = (iw, ih)
        # Downsample large frames (>640 px wide) for GUI display only so Qt holds the GIL ~4x less,
        # while mapping the image rect back to native (iw, ih) so ROI/ellipse coordinates stay exact.
        if iw > 640:
            disp = cv2.resize(img, (iw // 2, ih // 2), interpolation=cv2.INTER_AREA)
        else:
            disp = img
        self._img_item.setImage(disp, autoLevels=False, levels=(0, 255))
        self._img_item.setRect(QtCore.QRectF(0, 0, iw, ih))

        # Sync ROI box visually if dynamic motion tracking moved it
        if pkt.roi is not None and self.pipeline.roi_follower.config.enabled:
            cur_pos = self._roi_widget.pos()
            if abs(cur_pos.x() - pkt.roi.x) >= 1.0 or abs(cur_pos.y() - pkt.roi.y) >= 1.0:
                self._roi_widget.blockSignals(True)
                self._roi_widget.setPos([pkt.roi.x, pkt.roi.y], update=True)
                self._roi_widget.blockSignals(False)

        m = pkt.measurement
        roi = pkt.roi
        c_roi = roi.clamp(iw, ih) if roi is not None else None
        show_zoom = self._zoom_view_cb.isChecked()

        if show_zoom and c_roi is not None:
            crop = img[c_roi.y : c_roi.y + c_roi.h, c_roi.x : c_roi.x + c_roi.w]
            zh, zw = crop.shape[:2]
            if self._zoom_range_locked != (zw, zh):
                self._zoom_view.setRange(xRange=(0, zw), yRange=(0, zh), padding=0.0)
                self._zoom_range_locked = (zw, zh)
            self._zoom_img_item.setImage(crop, autoLevels=False, levels=(0, 255))

        if self._mask_overlay_cb.isChecked() and m.debug_mask is not None and c_roi is not None:
            mh, mw = m.debug_mask.shape[:2]
            rgba = np.zeros((mh, mw, 4), dtype=np.uint8)
            rgba[m.debug_mask > 0] = (0, 255, 100, 90)
            self._mask_overlay_item.setImage(rgba, autoLevels=False)
            self._mask_overlay_item.setRect(
                QtCore.QRectF(c_roi.x, c_roi.y, c_roi.w, c_roi.h)
            )
            self._mask_overlay_item.setVisible(True)
            if show_zoom:
                self._zoom_mask_item.setImage(rgba, autoLevels=False)
                self._zoom_mask_item.setVisible(True)
        else:
            self._mask_overlay_item.setVisible(False)
            if show_zoom:
                self._zoom_mask_item.setVisible(False)

        if (
            self.tracker.config.use_eyeball_mask
            and math.isfinite(m.eye_x)
            and math.isfinite(m.eye_y)
            and math.isfinite(m.eye_radius)
        ):
            theta = np.linspace(0, 2.0 * math.pi, 64)
            rx_m = m.eye_radius * self.tracker.config.eyeball_mask_shrink
            ry_m = rx_m * m.eye_aspect
            self._eye_curve.setData(m.eye_x + rx_m * np.cos(theta), m.eye_y + ry_m * np.sin(theta))
        else:
            self._eye_curve.setData([], [])

        if m.valid:
            theta = np.linspace(0, 2.0 * math.pi, 64)
            a = m.major_axis * 0.5
            b = m.minor_axis * 0.5
            ang = math.radians(m.angle_deg)
            cos_a, sin_a = math.cos(ang), math.sin(ang)
            ex = m.center_x + a * np.cos(theta) * cos_a - b * np.sin(theta) * sin_a
            ey = m.center_y + a * np.cos(theta) * sin_a + b * np.sin(theta) * cos_a
            self._ellipse_curve.setData(ex, ey)
            self._center_scatter.setData([m.center_x], [m.center_y])
            if show_zoom and c_roi is not None:
                self._zoom_ellipse_curve.setData(ex - c_roi.x, ey - c_roi.y)
        else:
            self._ellipse_curve.setData([], [])
            self._center_scatter.setData([], [])
            if show_zoom:
                self._zoom_ellipse_curve.setData([], [])

        with self._trace_lock:
            times = np.array(self._times, dtype=float)
            raw = np.array(self._raw_vals, dtype=float)
            smooth = np.array(self._smooth_vals, dtype=float)
            tt = np.array(self._trigger_times, dtype=float)
            tv = np.array(self._trigger_vals, dtype=float)
            n_trig = self._total_triggers

        if times.size > 0:
            if self.trigger_sm.config.metric in ("area_px", "radius_px"):
                self._raw_curve.setData(times, raw)
            else:
                self._raw_curve.setData([], [])
            self._smooth_curve.setData(times, smooth)

            # Smooth fixed-width scrolling X window (no horizontal jumping)
            t_end = float(times[-1])
            t_win = max(10.0, t_end - float(times[0]))
            self._trace_plot.setXRange(max(0.0, t_end - t_win), max(t_win, t_end), padding=0.0)

            # Monotonic-expand Y ceiling so the vertical axis never bounces frame-to-frame
            finite_vals = smooth[np.isfinite(smooth)]
            if finite_vals.size > 0:
                needed = max(
                    float(np.max(finite_vals)),
                    self.trigger_sm.config.effective_threshold_on,
                ) * 1.15
                if needed > self._trace_ymax:
                    self._trace_ymax = math.ceil(needed / 100.0) * 100.0
                    self._trace_plot.setYRange(0.0, self._trace_ymax, padding=0.02)

            if tt.size > 0:
                min_t = times[0]
                keep = tt >= min_t
                self._trig_scatter.setData(tt[keep], tv[keep])

        area_str = f"{m.area_px:6.1f}" if math.isfinite(m.area_px) else "   nan"
        status = (
            f"F:{m.frame_index:5d} | "
            f"{m.processing_ms:4.2f}ms | "
            f"A:{area_str} px² | "
            f"C:{m.confidence:4.2f} | "
            f"B:{int(pkt.trigger.is_blink)} | "
            f"Trig:{n_trig:3d} | "
            f"Drop:{self.pipeline.dropped_frames:3d}"
        )
        self._status_label.setText(status)

    def closeEvent(self, event) -> None:
        self._ui_timer.stop()
        self.pipeline.stop()
        super().closeEvent(event)


def launch_gui(
    source: FrameSource,
    tracker: ClassicalPupilTracker,
    trigger_sm: TriggerStateMachine,
    trigger_out: Optional[TriggerOutput] = None,
    initial_roi: Optional[ROI] = None,
    csv_path: Optional[str] = None,
) -> int:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    win = PupilTrackerWindow(
        source=source,
        tracker=tracker,
        trigger_sm=trigger_sm,
        trigger_out=trigger_out,
        initial_roi=initial_roi,
        csv_path=csv_path,
    )
    win.show()
    return app.exec()

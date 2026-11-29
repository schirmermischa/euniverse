#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# euniverse.py - A program to display MER colour images created with eummy

# MIT License

# Copyright (c) [2026] [Mischa Schirmer]

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import sys
import os
import logging
import argparse
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError

from PyQt5.QtWidgets import (QApplication, QMainWindow, QDockWidget, QWidget,
                             QMessageBox, QShortcut, QGraphicsView)
from PyQt5.QtGui import QKeySequence
from PyQt5.QtCore import Qt, QTimer

from .image_viewer import ImageViewer
from .control_dock import ControlDock
from .fullscreen_navigator import FullscreenNavigator

# Set up basic logging to terminal
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

class MainWindow(QMainWindow):
    def __init__(self, initial_file=None):
        super().__init__()
        self.setWindowTitle("Euniverse Explorer")
        
        # Centralized path management
        self.base_path = Path(__file__).parent
        
        try:
            self.init_ui()
        except Exception as e:
            logger.error(f"Failed to initialize UI: {e}")
            self.critical_error(f"UI Initialization failed: {e}")
            
        self.resize(1280, 1080)

        if initial_file:
            # Start loading only once the window is shown and the event loop is
            # running: a wait cursor set earlier (no window yet) is never
            # displayed, and an error dialog would appear before the main window.
            QTimer.singleShot(0, lambda: self._load_initial_file(initial_file))

    def _load_initial_file(self, path):
        """
        Load a TIFF given on the command line, bypassing the file dialog.
        Mirrors what ImageViewer.open_file_dialog does once a path is chosen.
        """
        path = os.path.abspath(path)
        if not os.path.isfile(path):
            logger.error(f"File not found: {path}")
            QMessageBox.critical(self, "File Not Found", f"No such file:\n{path}")
            return

        self.viewer.filepath = path
        self.viewer.dirpath  = os.path.dirname(path)
        self.viewer.load_image(path)

    def init_ui(self):
        """Builds the main layout and connects components."""
        self.setDockOptions(QMainWindow.AllowNestedDocks | QMainWindow.AnimatedDocks)
        
        # Set all corners to belong to left/right docks (better for widescreen)
        self.setCorner(Qt.TopLeftCorner, Qt.LeftDockWidgetArea)
        self.setCorner(Qt.TopRightCorner, Qt.RightDockWidgetArea)
        self.setCorner(Qt.BottomLeftCorner, Qt.LeftDockWidgetArea)
        self.setCorner(Qt.BottomRightCorner, Qt.RightDockWidgetArea)
        
        # Central widget
        self.viewer = ImageViewer(main_window=self)
        self.setCentralWidget(self.viewer)
        self.setStatusBar(self.viewer.status_bar)
        
        # Setup Control Dock
        self._setup_control_panel()

        # Full-screen mode: mini-navigator overlay, left again with Esc
        self.fs_navigator = FullscreenNavigator(self.viewer)
        self.viewer.fs_navigator = self.fs_navigator
        self._fs_state = None
        self._esc_shortcut = QShortcut(QKeySequence(Qt.Key_Escape), self)
        self._esc_shortcut.setEnabled(False)          # only active in full screen
        self._esc_shortcut.activated.connect(self.exit_fullscreen)

    def _setup_control_panel(self):
        """Internal helper to isolate docking logic."""
        self.control_widget = ControlDock(self.viewer)
        self.control_dock = QDockWidget("Controls", self)
        self.control_dock.setWidget(self.control_widget)
        self.control_dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        
        # Optional: Keep title bar but make it small/clean
        # self.control_dock.setTitleBarWidget(QWidget()) 
        
        self.addDockWidget(Qt.LeftDockWidgetArea, self.control_dock)
        self.viewer.set_control_dock(self.control_widget)

    def enter_fullscreen(self):
        """Hide dock, status bar and scrollbars; show the fading navigator."""
        if self.isFullScreen():
            return
        v = self.viewer
        self._fs_state = {
            "maximized":  self.isMaximized(),
            "dock":       self.control_dock.isVisible(),
            "status":     self.statusBar().isVisible(),
            "hbar":       v.horizontalScrollBarPolicy(),
            "vbar":       v.verticalScrollBarPolicy(),
        }
        # Keep the view centred on the same spot while the viewport grows/shrinks
        v.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.control_dock.hide()
        self.statusBar().hide()
        v.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        v.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.showFullScreen()
        self._esc_shortcut.setEnabled(True)
        self.fs_navigator.activate()
        QTimer.singleShot(500, self._restore_resize_anchor)

    def exit_fullscreen(self):
        if not self.isFullScreen() or self._fs_state is None:
            return
        st, v = self._fs_state, self.viewer
        self._esc_shortcut.setEnabled(False)
        self.fs_navigator.deactivate()
        v.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        v.setHorizontalScrollBarPolicy(st["hbar"])
        v.setVerticalScrollBarPolicy(st["vbar"])
        self.statusBar().setVisible(st["status"])
        self.control_dock.setVisible(st["dock"])
        self.showMaximized() if st["maximized"] else self.showNormal()
        self._fs_state = None
        QTimer.singleShot(500, self._restore_resize_anchor)

    def _restore_resize_anchor(self):
        self.viewer.setResizeAnchor(QGraphicsView.AnchorUnderMouse)

    def critical_error(self, message):
        """Graceful crash reporting."""
        QMessageBox.critical(self, "Critical Error", message)
        sys.exit(1)

def _prefer_xcb_on_wayland():
    """
    Qt5's native Wayland backend is slow and flaky for this viewer (sluggish
    panning, load hangs, "requestActivate" warnings), whereas the same code
    runs fast through XWayland.  On a Wayland session, ask Qt to try xcb
    first and fall back to Wayland if XWayland is unavailable.

    An explicit QT_QPA_PLATFORM always wins; set EUNIVERSE_NATIVE_WAYLAND=1
    to keep Qt's own choice.
    """
    if os.environ.get("QT_QPA_PLATFORM") or os.environ.get("EUNIVERSE_NATIVE_WAYLAND"):
        return
    if os.environ.get("XDG_SESSION_TYPE") == "wayland" or os.environ.get("WAYLAND_DISPLAY"):
        os.environ["QT_QPA_PLATFORM"] = "xcb;wayland"


def _enable_high_dpi():
    """
    Windows and macOS laptops usually run at 125-200 % display scaling: ask Qt
    to scale the interface (and use the exact factor, not a rounded one) and
    to render pixmaps at device resolution.  Must run before QApplication is
    created.  Linux is left alone (the desktop's own setting applies there).
    """
    if sys.platform not in ("win32", "darwin"):
        return
    if hasattr(Qt, "AA_EnableHighDpiScaling"):
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    if hasattr(Qt, "AA_UseHighDpiPixmaps"):
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    policy = getattr(Qt, "HighDpiScaleFactorRoundingPolicy", None)          # Qt >= 5.14
    if policy is not None and hasattr(QApplication, "setHighDpiScaleFactorRoundingPolicy"):
        QApplication.setHighDpiScaleFactorRoundingPolicy(policy.PassThrough)


def main():
    # 1. Versioning
    try:
        current_version = version("euniverse")
    except PackageNotFoundError:
        current_version = "dev-local"

    # 2. CLI Arguments
    parser = argparse.ArgumentParser(description="euniverse: Euclid data analysis")
    parser.add_argument('-v', '--version', action='version', version=f'%(prog)s {current_version}')
    parser.add_argument('--debug', action='store_true', help="Enable verbose logging")
    parser.add_argument('file', nargs='?', default=None,
                         help="MER tile TIFF file to load on startup")
    args = parser.parse_args()

    if args.debug:
        logger.setLevel(logging.DEBUG)

    # 3. Application Lifecycle
    _prefer_xcb_on_wayland()
    _enable_high_dpi()
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    
    try:
        window = MainWindow(initial_file=args.file)
        window.show()
        sys.exit(app.exec_())
    except Exception as e:
        logger.critical(f"Application crashed on startup: {e}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()

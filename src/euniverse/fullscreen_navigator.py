#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# MIT License -- Copyright (c) [2026] [Mischa Schirmer]; see LICENSE.

"""
fullscreen_navigator.py - minimal navigator overlay for full-screen mode.

A small semi-transparent frame in the lower-right corner of the image view,
modelled on Gwenview's full-screen navigator.  It shows only the outline of
the image and the rectangle of the part currently visible -- no image
content, no coordinates.  Click or drag inside it to pan.

The box fades in when the mouse moves over the view and fades out again
IDLE_MS after the mouse has stopped.
"""

from PyQt5.QtCore import (Qt, QEvent, QPointF, QRectF, QTimer,
                          QPropertyAnimation, pyqtProperty)
from PyQt5.QtGui import QPainter, QPen, QColor
from PyQt5.QtWidgets import QWidget


class FullscreenNavigator(QWidget):
    LONG_SIDE   = 100    # px, longer side of the image outline
    PAD         = 2      # px, widget margin around the outline (room for the pen)
    MARGIN      = 24     # px, distance from the viewport's lower-right corner
    IDLE_MS     = 1500   # fade out this long after the last mouse movement
    FADE_IN_MS  = 150
    FADE_OUT_MS = 500

    def __init__(self, viewer):
        super().__init__(viewer.viewport())
        self.viewer     = viewer
        self._vp        = viewer.viewport()
        self._opacity   = 0.0
        self._target    = 0.0
        self._active    = False
        self._dragging  = False
        self._img_rect  = QRectF()     # image outline in widget coordinates

        self.setMouseTracking(True)
        self.setCursor(Qt.SizeAllCursor)

        self._anim = QPropertyAnimation(self, b"opacity", self)
        self._anim.finished.connect(self._on_anim_finished)

        self._idle = QTimer(self)
        self._idle.setSingleShot(True)
        self._idle.timeout.connect(self._fade_out)

        self._vp.installEventFilter(self)
        self.hide()

    # ---- opacity property (animated) ---------------------------------
    def _get_opacity(self):
        return self._opacity

    def _set_opacity(self, value):
        self._opacity = value
        self.update()

    opacity = pyqtProperty(float, _get_opacity, _set_opacity)

    # ---- public API -----------------------------------------------------
    def activate(self):
        """Start reacting to the mouse (called on entering full screen)."""
        self._active = True
        self.poke()

    def deactivate(self):
        self._active   = False
        self._dragging = False
        self._idle.stop()
        self._anim.stop()
        self._target = 0.0
        self._set_opacity(0.0)
        self.hide()

    def poke(self):
        """Mouse activity: show the box and restart the idle timer."""
        if not self._active or not self._has_image():
            return
        self._reposition()
        if not self.isVisible():
            self.show()
            self.raise_()
        self._fade_to(1.0, self.FADE_IN_MS)
        self._idle.start(self.IDLE_MS)

    def sync(self):
        """The view moved or zoomed: redraw the view rectangle."""
        if self.isVisible():
            self._reposition()
            self.update()

    # ---- internals ----------------------------------------------------------
    def _has_image(self):
        pm = self.viewer.last_pixmap
        return pm is not None and not pm.isNull()

    def _fade_to(self, target, ms):
        if self._target == target:
            return
        self._target = target
        self._anim.stop()
        self._anim.setDuration(max(1, int(ms)))
        self._anim.setStartValue(self._opacity)
        self._anim.setEndValue(target)
        self._anim.start()

    def _fade_out(self):
        if self._dragging:                 # never vanish under the cursor mid-drag
            self._idle.start(self.IDLE_MS)
            return
        self._fade_to(0.0, self.FADE_OUT_MS)

    def _on_anim_finished(self):
        if self._target == 0.0:
            self.hide()                    # so it cannot swallow clicks

    def _reposition(self):
        if not self._has_image():
            return
        pm = self.viewer.last_pixmap
        s  = self.LONG_SIDE / max(pm.width(), pm.height())
        w  = max(1, round(pm.width()  * s))
        h  = max(1, round(pm.height() * s))
        self._img_rect = QRectF(self.PAD, self.PAD, w, h)
        self.resize(w + 2 * self.PAD, h + 2 * self.PAD)
        vp = self._vp.size()
        self.move(vp.width()  - self.width()  - self.MARGIN,
                  vp.height() - self.height() - self.MARGIN)

    def _pan_to(self, pos):
        pm = self.viewer.last_pixmap
        r  = self._img_rect
        if pm is None or r.isEmpty():
            return
        fx = min(max((pos.x() - r.left()) / r.width(),  0.0), 1.0)
        fy = min(max((pos.y() - r.top())  / r.height(), 0.0), 1.0)
        self.viewer.centerOn(QPointF(fx * pm.width(), fy * pm.height()))

    # ---- events ---------------------------------------------------------------
    def eventFilter(self, obj, event):
        if obj is self._vp:
            t = event.type()
            if t == QEvent.Resize:
                self._reposition()
            elif t in (QEvent.MouseMove, QEvent.Wheel):
                self.poke()
        return False

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._dragging = True
            self._pan_to(event.pos())
        event.accept()

    def mouseMoveEvent(self, event):
        self.poke()
        if self._dragging:
            self._pan_to(event.pos())
        event.accept()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._dragging = False
        event.accept()

    def paintEvent(self, event):
        if not self._has_image():
            return
        pm = self.viewer.last_pixmap
        r  = self._img_rect
        p  = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setOpacity(self._opacity)

        # Image outline (semi-transparent frame, no backing panel)
        p.setBrush(QColor(255, 255, 255, 28))
        p.setPen(QPen(QColor(255, 255, 255, 90), 1))
        p.drawRect(r)

        # Visible part of the image
        vr = self.viewer.mapToScene(self._vp.rect()).boundingRect()
        sx = r.width()  / pm.width()
        sy = r.height() / pm.height()
        v  = QRectF(r.left() + vr.left() * sx, r.top() + vr.top() * sy,
                    vr.width() * sx, vr.height() * sy).intersected(r)
        p.setBrush(QColor(255, 255, 255, 45))
        p.setPen(QPen(QColor(255, 255, 255, 150), 1.5))
        p.drawRect(v)
        p.end()

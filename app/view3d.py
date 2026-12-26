"""Embedded 3D rendering (VTK): translucent brain, lit tumor surface, necrotic core and a live
MPR plane that follows the crosshair."""
import numpy as np
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget
from PySide6.QtCore import Qt

from theme import C

try:
    import vtk
    from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
    from vtkmodules.util import numpy_support
    HAVE_VTK = True
except Exception:  # noqa: BLE001
    HAVE_VTK = False


def _hex(c):
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def _image(arr_zyx, spacing_zyx, dtype=np.uint8):
    """numpy (z, y, x) -> vtkImageData with VTK (x, y, z) ordering."""
    a = np.ascontiguousarray(arr_zyx.astype(dtype))
    img = vtk.vtkImageData()
    img.SetDimensions(a.shape[2], a.shape[1], a.shape[0])
    img.SetSpacing(spacing_zyx[2], spacing_zyx[1], spacing_zyx[0])
    arr = numpy_support.numpy_to_vtk(a.ravel(order="C"), deep=True)
    img.GetPointData().SetScalars(arr)
    return img


def _surface(mask_zyx, spacing, smooth_iter=25, decimate=0.0):
    img = _image(mask_zyx, spacing)
    fe = vtk.vtkFlyingEdges3D()
    fe.SetInputData(img)
    fe.SetValue(0, 0.5)
    src = fe
    if decimate > 0:
        dec = vtk.vtkQuadricDecimation()
        dec.SetInputConnection(fe.GetOutputPort())
        dec.SetTargetReduction(decimate)
        src = dec
    sm = vtk.vtkWindowedSincPolyDataFilter()
    sm.SetInputConnection(src.GetOutputPort())
    sm.SetNumberOfIterations(smooth_iter)
    sm.SetPassBand(0.05)
    sm.NonManifoldSmoothingOn()
    sm.NormalizeCoordinatesOn()
    nm = vtk.vtkPolyDataNormals()
    nm.SetInputConnection(sm.GetOutputPort())
    nm.SetFeatureAngle(80)
    nm.Update()
    return nm.GetOutput()


class View3D(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.ok = HAVE_VTK
        if not HAVE_VTK:
            lb = QLabel("3D view needs VTK:  pip install vtk")
            lb.setAlignment(Qt.AlignCenter)
            lb.setStyleSheet("background:%s; color:%s" % (C["viewer"], C["muted"]))
            lay.addWidget(lb)
            return
        self.vtkw = QVTKRenderWindowInteractor(self)
        lay.addWidget(self.vtkw)
        self.ren = vtk.vtkRenderer()
        self.ren.GradientBackgroundOn()
        self.ren.SetBackground(*_hex("#080706"))
        self.ren.SetBackground2(*_hex("#3b372f"))
        rw = self.vtkw.GetRenderWindow()
        rw.AddRenderer(self.ren)
        rw.SetMultiSamples(4)
        style = vtk.vtkInteractorStyleTrackballCamera()
        self.vtkw.SetInteractorStyle(style)
        self.actors = {}
        self.plane = None
        self._inited = False

    def showEvent(self, e):
        super().showEvent(e)
        if self.ok and not self._inited:
            self.vtkw.Initialize()
            self._inited = True

    def clear(self):
        if not self.ok:
            return
        self.ren.RemoveAllViewProps()
        self.actors = {}
        self.plane = None

    def set_run(self, run, tumor_rgb=(1.0, 0.35, 0.24)):
        if not self.ok:
            return
        self.clear()
        self.run = run
        sp = run.spacing
        # brain (decimated, translucent)
        bpd = _surface(run.brain[::2, ::2, ::2], tuple(s * 2 for s in sp), smooth_iter=30)
        self.actors["brain"] = self._actor(bpd, _hex("#9fb3cf"), 0.13, specular=0.05)
        if run.mask.any():
            self.actors["tumor"] = self._actor(_surface(run.mask, sp), tumor_rgb, 0.92, specular=0.45)
            if run.core.any():
                self.actors["core"] = self._actor(_surface(run.core, sp, 15), _hex(C["core"]), 1.0, specular=0.3)
        for a in self.actors.values():
            self.ren.AddActor(a)
        # MPR plane: grayscale volume, axial slice following the crosshair
        g = run.vol.astype(np.float32)
        lo, hi = run.p_lo, run.p_hi
        g8 = np.clip((g - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
        self.vimg = _image(g8, sp)
        lut = vtk.vtkLookupTable()
        lut.SetRange(0, 255)
        lut.SetSaturationRange(0, 0)
        lut.SetValueRange(0, 1)
        lut.SetAlphaRange(1, 1)
        lut.Build()
        lut.SetTableValue(0, 0, 0, 0, 0)          # background transparent
        cmap = vtk.vtkImageMapToColors()
        cmap.SetInputData(self.vimg)
        cmap.SetLookupTable(lut)
        cmap.Update()
        self.plane = vtk.vtkImageActor()
        self.plane.GetMapper().SetInputConnection(cmap.GetOutputPort())
        self.plane.SetOpacity(0.85)
        self.ren.AddActor(self.plane)
        self.set_slice(run.tumor_center()[0])
        self.reset_camera()

    def _actor(self, pd, rgb, opacity, specular=0.3):
        m = vtk.vtkPolyDataMapper()
        m.SetInputData(pd)
        m.ScalarVisibilityOff()
        a = vtk.vtkActor()
        a.SetMapper(m)
        p = a.GetProperty()
        p.SetColor(*rgb)
        p.SetOpacity(opacity)
        p.SetSpecular(specular)
        p.SetSpecularPower(30)
        p.SetDiffuse(0.85)
        p.SetAmbient(0.12)
        if opacity < 0.5:
            p.BackfaceCullingOn()
        return a

    def set_slice(self, z):
        if not self.ok or self.plane is None:
            return
        nx, ny, _ = self.vimg.GetDimensions()
        self.plane.SetDisplayExtent(0, nx - 1, 0, ny - 1, int(z), int(z))
        self.render()

    def set_visible(self, key, on):
        if self.ok and key in self.actors:
            self.actors[key].SetVisibility(on)
            self.render()

    def set_plane_visible(self, on):
        if self.ok and self.plane is not None:
            self.plane.SetVisibility(on)
            self.render()

    def set_tumor_color(self, rgb):
        if self.ok and "tumor" in self.actors:
            self.actors["tumor"].GetProperty().SetColor(*rgb)
            self.render()

    def reset_camera(self):
        if not self.ok:
            return
        cam = self.ren.GetActiveCamera()
        b = self.ren.ComputeVisiblePropBounds()
        c = [(b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2]
        cam.SetFocalPoint(*c)
        # look from front-left-above (radiology-style oblique)
        cam.SetPosition(c[0] - 170, c[1] + 270, c[2] + 420)
        cam.SetViewUp(0, 0, 1)
        self.ren.ResetCamera()
        cam.Zoom(1.7)
        self.render()

    def render(self):
        if self.ok:
            self.vtkw.GetRenderWindow().Render()

    def grab_png(self, path):
        if not self.ok:
            return False
        w2i = vtk.vtkWindowToImageFilter()
        w2i.SetInput(self.vtkw.GetRenderWindow())
        w2i.ReadFrontBufferOff()
        w2i.Update()
        wr = vtk.vtkPNGWriter()
        wr.SetFileName(path)
        wr.SetInputConnection(w2i.GetOutputPort())
        wr.Write()
        return True

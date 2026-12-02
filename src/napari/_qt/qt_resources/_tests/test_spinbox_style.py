from magicgui.widgets import Slider
from qtpy.QtWidgets import QAbstractSpinBox, QSpinBox

from napari._qt.qt_resources import get_stylesheet


def test_spinbox_without_buttons_fits_its_text(qtbot):
    """The value next to a magicgui slider shouldn't take the slider's space."""
    slider = Slider(value=30, max=100)
    qtbot.addWidget(slider.native)
    slider.native.setStyleSheet(get_stylesheet('dark'))
    slider.show()
    value = slider.native.findChild(QAbstractSpinBox)

    assert value.buttonSymbols() == QAbstractSpinBox.ButtonSymbols.NoButtons
    assert value.sizeHint().width() < 70
    # no explicit minimum, so layouts can't cut off the text
    assert value.minimumWidth() == 0


def test_spinbox_with_buttons_keeps_minimum_width(qtbot):
    spinbox = QSpinBox()
    qtbot.addWidget(spinbox)
    spinbox.setStyleSheet(get_stylesheet('dark'))
    spinbox.show()

    assert spinbox.minimumWidth() >= 70

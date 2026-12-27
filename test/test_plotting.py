import os
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

from rascal import plotting
from rascal.atlas import Atlas
from rascal.calibrator import Calibrator

base_dir = os.path.dirname(os.path.abspath(__file__))


@patch("matplotlib.pyplot.show")
def test_plot_calibration_lines(mock_show):
    plotting.plot_calibration_lines(elements=["He"])


@patch("matplotlib.pyplot.show")
def test_display_plot_calibration_lines_1_element(mock_show):
    plotting.plot_calibration_lines(
        elements=["He"],
        min_atlas_wavelength=2900,
        max_atlas_wavelength=4500,
        pixel_scale=0.25,
        min_intensity=100.0,
        label=True,
        display=True,
        save_fig=False,
    )


def test_save_plot_calibration_lines_1_element():
    plotting.plot_calibration_lines(
        elements=["He"],
        min_atlas_wavelength=2900,
        max_atlas_wavelength=4500,
        pixel_scale=0.25,
        min_intensity=100.0,
        label=True,
        display=False,
        save_fig=True,
        filename=os.path.join(base_dir, "test_output", "example_CuNeAr_calibration_lines"),
        fig_kwarg={"figsize": (30, 8)},
    )


def test_save_plot_calibration_lines_3_elements():
    plotting.plot_calibration_lines(
        elements=["Cu", "Ne", "Ar"],
        min_atlas_wavelength=2900,
        max_atlas_wavelength=4500,
        pixel_scale=0.25,
        min_intensity=100.0,
        label=False,
        display=False,
        save_fig=True,
        filename=os.path.join(base_dir, "test_output", "example_CuNeAr_calibration_lines"),
        fig_kwarg={"figsize": (30, 8)},
    )


def fit_example():
    # 4010 is closer than the assigned Xe line. The peaks at 11 and 40
    # were detected but not used in the fit.
    calibrator = Calibrator(np.array([10, 11, 20, 32, 40]), spectrum=np.arange(64.0))
    atlas = Atlas()
    atlas.add_user_atlas(["Hg", "Xe", "Ar", "Ne", "Cu"], [4010, 4010.5, 4019, 4035, 4040])
    calibrator.set_atlas(atlas)
    calibrator.polyval = np.polynomial.polynomial.polyval
    calibrator.fit_coeff = np.array([4000.0, 1.0])
    calibrator.matched_peaks = [10, 20, 32]
    calibrator.matched_atlas = [4010.5, 4019, 4035]
    return calibrator


def test_fit_matplotlib_uses_matched_lines():
    calibrator = fit_example()
    calibrator.use_matplotlib()
    fig = calibrator.plot_fit(tolerance=2, display=False)
    try:
        spectrum, residuals, solution = fig.axes
        assert [text.get_text() for text in spectrum.texts] == ["Xe:4010.50", "Ar:4019.00"]
        np.testing.assert_allclose(residuals.collections[0].get_offsets(), [[4010, -0.5], [4020, 1]])
        np.testing.assert_allclose(solution.collections[0].get_offsets(), [[4010, 10], [4020, 20]])
        rms = next(line for line in residuals.collections if line.get_label() == "RMS")
        np.testing.assert_allclose(rms.get_segments()[0][:, 1], np.sqrt(0.625))
    finally:
        plt.close(fig)


def test_fit_plotly_uses_matched_lines():
    calibrator = fit_example()
    calibrator.use_plotly()
    calibrator.matched_peaks = np.array(calibrator.matched_peaks)
    calibrator.matched_atlas = np.array(calibrator.matched_atlas)
    with patch("plotly.io.write_image") as write_image:
        calibrator.plot_fit(tolerance=2, display=False, save_fig=True)
    fig = write_image.call_args.args[0]
    assert [label.text for label in fig.layout.annotations] == ["Xe:4010.50", "Ar:4019.00"]
    residuals = next(t for t in fig.data if t.yaxis == "y2" and t.mode == "markers")
    np.testing.assert_allclose(residuals.x, [4010, 4020])
    np.testing.assert_allclose(residuals.y, [-0.5, 1])
    rms = next(t for t in fig.data if t.name == "RMS")
    np.testing.assert_allclose(np.abs(rms.y), np.sqrt(0.625))


def test_fit_without_stored_matches():
    calibrator = fit_example()
    calibrator.use_matplotlib()
    calibrator.matched_peaks = []
    calibrator.matched_atlas = []
    fig = calibrator.plot_fit(tolerance=0.25, display=False)
    try:
        np.testing.assert_allclose(fig.axes[1].collections[0].get_offsets(), [[4010, 0], [4040, 0]])
    finally:
        plt.close(fig)


def test_fit_without_matches_in_tolerance():
    calibrator = fit_example()
    calibrator.use_plotly()
    with patch("plotly.io.write_image") as write_image:
        calibrator.plot_fit(tolerance=0.1, display=False, save_fig=True)
    fig = write_image.call_args.args[0]
    assert not fig.layout.annotations
    assert not any(trace.name == "RMS" for trace in fig.data)


def test_fit_uses_manual_pairs_outside_the_atlas():
    calibrator = fit_example()
    calibrator.matched_peaks = [10.0, 64.5]
    calibrator.matched_atlas = [4010.5, 4067.75]
    calibrator.use_matplotlib()
    fig = calibrator.plot_fit(tolerance=np.inf, display=False)
    try:
        assert [label.get_text() for label in fig.axes[0].texts] == ["Xe:4010.50", "4067.75"]
        np.testing.assert_allclose(fig.axes[1].collections[0].get_offsets(), [[4010, -0.5], [4064.5, -3.25]])
    finally:
        plt.close(fig)


def test_fit_with_different_coefficients_ignores_stale_pairs():
    calibrator = fit_example()
    peaks, model, residual, labels = plotting._fit_matches(calibrator, [4003.0, 1.0], 0.1)
    np.testing.assert_allclose(peaks, [32])
    np.testing.assert_allclose(model, [4035])
    np.testing.assert_allclose(residual, [0])
    assert labels == ["Ne:4035.00"]

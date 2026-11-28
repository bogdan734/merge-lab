from mergelab.experiments import GRID
from mergelab.plot import change_grid, figure, results_table


def _result():
    grid = {f"{lm},{lu}": {"math": 2.0 - lm, "uk": 3.0 - lu, "en": 2.5 + 0.1 * lu} for lm in GRID for lu in GRID}
    test = {"base": {"math": 2.0, "uk": 3.0, "en": 2.5}, "average": {"math": 1.5, "uk": 2.7, "en": 2.55}}
    return {"dev_base": {"math": 2.0, "uk": 3.0, "en": 2.5}, "grid": grid, "test": test}


def test_change_grid_is_zero_at_the_base_and_negative_when_loss_drops():
    grid = change_grid(_result(), "math")
    assert grid[0][0] == 0.0
    assert grid[GRID.index(1.0)][0] == -50.0  # math weight 1.0 halves the loss in the fake result


def test_figure_writes_a_png(tmp_path):
    out = tmp_path / "g.png"
    figure(_result(), out)
    assert out.read_bytes()[:4] == b"\x89PNG"


def test_results_table_shows_relative_change():
    assert "| average | 1.500 (-25.0%) | 2.700 (-10.0%) | 2.550 (+2.0%) |" in results_table(_result())

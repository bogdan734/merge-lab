from mergelab.experiments import GRID
from mergelab.plot import change_grid, comparison_table, figure, results_table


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


def test_comparison_table_gives_an_interval_against_task_arithmetic():
    result = {
        "test_sums": {
            "base": {t: [(30.0, 10)] * 40 for t in ("math", "uk", "en")},
            "task arithmetic (1.0, 1.0)": {t: [(20.0 + i % 3, 10) for i in range(40)] for t in ("math", "uk", "en")},
            "average": {t: [(1.2 * (20.0 + i % 3), 10) for i in range(40)] for t in ("math", "uk", "en")},
        }
    }
    table = comparison_table(result)
    assert "| average | +20.0 to +20.0 | +20.0 to +20.0 | +20.0 to +20.0 |" in table
    assert "| base |" not in table

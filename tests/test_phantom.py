"""End-to-end test against the synthetic ground truth (about 1 min)."""
import pytest

from bonecanalnet.config import Config
from bonecanalnet.phantom import PhantomParams, make_phantom
from bonecanalnet.pipeline import run
from bonecanalnet.validate import compare


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    d = tmp_path_factory.mktemp("phantom")
    P = PhantomParams(shape=(520, 258, 225), seed=3, r_long=2.3, r_circ=1.7, r_rad=1.9, dz=22, dc=18, r_lacuna=1.5)
    vol, lab, truth = make_phantom(P, d, "p")
    run(d / "p.tif", d / "out", Config(closing_radius="12vox", macro_threshold="auto", make_3d=False, snow=False,
                                      n_bootstrap=20))
    return compare(d / "out", d / "p_truth.json", lab).set_index(["bone", "quantity"])


def test_compartments(result):
    for b in ("humerus", "ulna", "radius"):
        assert result.loc[(b, "Dice canal"), "pipeline"] > 0.98
        assert result.loc[(b, "Dice macro void"), "pipeline"] > 0.98
        assert abs(result.loc[(b, "canal volume Po.V"), "error"]) < 2          # %
        assert abs(result.loc[(b, "number of lacunae"), "error"]) <= 0.03 * result.loc[(b, "number of lacunae"), "truth"]


def test_topology(result):
    for b in ("humerus", "ulna", "radius"):
        assert result.loc[(b, "independent loops (voxel b1)"), "error"] == 0
        assert result.loc[(b, "independent loops (graph)"), "error"] == 0
        assert result.loc[(b, "network components"), "error"] == 0
        assert result.loc[(b, "transcortical components"), "error"] == 0
        assert abs(result.loc[(b, "junctions"), "error"]) <= max(3, 0.15 * result.loc[(b, "junctions"), "truth"])


def test_geometry(result):
    for b in ("humerus", "ulna", "radius"):
        assert abs(result.loc[(b, "total canal length"), "error"]) < 5          # %
        assert abs(result.loc[(b, "longitudinal length fraction"), "error"]) < 0.05
        r = result.loc[(b, "diameter of longitudinal canals")]
        assert abs(r.pipeline - r.truth) < 0.5                                   # voxels

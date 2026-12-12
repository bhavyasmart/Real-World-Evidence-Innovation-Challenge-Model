import pytest
from rwe.config import Config
from rwe import pipeline as P
from rwe.synthetic import make_synthetic


@pytest.fixture(scope="session", params=["kidney", "cancer"])
def built(request, tmp_path_factory):
    root = tmp_path_factory.mktemp(request.param)
    cfg = Config(overrides={"study": request.param}, root=root)
    srcs = make_synthetic(request.param, root / "raw", cfg, n_per_site=150, seed=1)
    reps = [P.ingest_one(cfg, s) for s in srcs]
    res = P.build_study(cfg)
    return dict(cfg=cfg, reps=reps, res=res, study=request.param, root=root)

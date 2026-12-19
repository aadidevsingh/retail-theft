from _util import *  # noqa
from rtd.features import FEATURE_DIM, flip_extra, flip_keypoints, window_features


def _kp(n=40, seed=0):
    return synth_track("normal", n, np.random.default_rng(seed))


def test_shape_and_finite():
    f = window_features(_kp()[:32])
    assert f.shape == (32, FEATURE_DIM) and np.isfinite(f).all()


def test_rejects_unreliable_poses():
    kp = _kp()[:32].copy()
    bad = kp.copy(); bad[..., 2] = 0.05
    assert window_features(bad) is None                      # nothing visible
    tiny = kp.copy(); tiny[..., :2] *= 0.02
    assert window_features(tiny) is None                     # person too small to analyse


def test_handles_missing_keypoints():
    kp = _kp()[:32].copy()
    kp[5:9, 9:11, :2] = np.nan; kp[5:9, 9:11, 2] = 0.9       # NaN positions
    kp[:, 15:17, 2] = 0.0                                    # ankles never visible (shelf in the way)
    assert np.isfinite(window_features(kp)).all()


def test_extra_flags_are_appended_and_default_to_unknown():
    kp = _kp()[:32]
    assert np.allclose(window_features(kp)[:, -4:], 0.5)      # no detector -> "unknown"
    ex = np.zeros((32, 4)); ex[:, 0] = 1; ex[3, 2] = np.nan
    f = window_features(kp, extra=ex)
    assert np.allclose(f[:, -4], 1) and f[3, -2] == 0.5
    try:
        window_features(kp, extra=np.zeros((5, 4)))
        raise AssertionError("bad extra shape should fail")
    except ValueError:
        pass


def test_mirroring_is_an_involution():
    kp = _kp()[:32]
    assert np.allclose(flip_keypoints(flip_keypoints(kp)), kp)
    ex = np.random.default_rng(0).random((32, 4))
    assert np.allclose(flip_extra(flip_extra(ex)), ex)

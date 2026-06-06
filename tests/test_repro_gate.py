import glob, os, numpy as np

def test_a0_refactor_is_bit_identical_to_reference():
    """A0 plumbing (temp threading, mu/logvar capture, head_type scaffold) must NOT
    change the gaussian baseline: regenerated mels must be bit-identical to the
    pre-change reference captured in Task 3."""
    ref_dir = "report/results/ref_local10/generate"
    new_dir = "report/results/after_a0/generate"
    ref = sorted(glob.glob(os.path.join(ref_dir, "*.npy")))
    assert len(ref) == 10, "run Task 3 first (pre-change reference)"
    for rp in ref:
        np_ = os.path.join(new_dir, os.path.basename(rp))
        assert os.path.exists(np_), f"missing {np_} (run Task 4 step 5)"
        a = np.load(rp); b = np.load(np_)
        assert a.shape == b.shape, f"shape differs for {rp}: {a.shape} vs {b.shape}"
        assert np.max(np.abs(a - b)) == 0.0, f"NOT bit-identical: {rp}"

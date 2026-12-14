"""Beat-grid labeling for alternating takes (e.g. 4 free / 4 dead per bar).

Labels come from WHEN a strike happened on the metronome grid, not from
counting strikes, so a missed beat or an extra bounce cannot shift the blocks.
Beat 0 = the first strike after the clap, which must be on the HIGH click.
"""
import numpy as np


def beat_index(t_first, t, period):
    return np.floor((np.asarray(t) - t_first) / period + 0.5).astype(int)


def grid_phase(t_primary, period):
    """Refine beat-0 time from all primary strikes (median phase residual)."""
    t_primary = np.asarray(t_primary)
    rel = t_primary - t_primary[0]
    return t_primary[0] + np.median(rel - np.round(rel / period) * period)


def block_label(beat_idx, pattern, block):
    beat_idx = np.asarray(beat_idx)
    labels = np.array(pattern)[(beat_idx // block) % len(pattern)]
    return labels, beat_idx % block

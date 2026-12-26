"""STA/LTA, used to pick event-rich training windows and as the classical baseline of the label checks."""
import numpy as np


def centred_sta_lta(x, nsta, nlta):
    """STA over the next nsta samples over LTA over the previous nlta samples (QuakeMigrate's 'centred')."""
    e = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    n = len(x)
    out = np.ones(n)
    i = np.arange(nlta, n - nsta)
    sta = (e[i + nsta] - e[i]) / nsta
    lta = (e[i] - e[i - nlta]) / nlta
    out[i] = sta / np.maximum(lta, 1e-30)
    return out

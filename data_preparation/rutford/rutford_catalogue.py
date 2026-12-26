"""
The Rutford icequake catalogue (Kufner et al. 2021) with its station list, and predicted arrivals: straight rays in
homogeneous ice, the catalogue's QuakeMigrate model.
"""
import numpy as np
import pandas as pd

from .build_rutford_continuous import OUT as CONTINUOUS

CATALOGUE = CONTINUOUS.parent / "rutford_catalogue"
VP, VS = 3.841, 1.970


def load_catalogue():
    c = pd.read_csv(CATALOGUE / "icequakes.txt", sep=r"\s+", usecols=["ids", "abs_time", "lon", "lat", "depth(km)", "ML"])
    c["time"] = pd.to_datetime(c.abs_time, format="ISO8601")
    s = pd.read_csv(CATALOGUE / "stations.txt", sep=r"\s+")
    return c, s


def travel_times(c, sta):
    lat0 = sta.lat
    dx = (c.lon - sta.lon) * 111.32 * np.cos(np.radians(lat0))
    dy = (c.lat - sta.lat) * 110.57
    dz = c["depth(km)"] + sta.ele / 1000.0
    d = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
    return d / VP, d / VS, d

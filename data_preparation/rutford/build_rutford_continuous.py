"""
Continuous records of the Rutford Ice Stream array (network 9B, BEAMISH, 1000 Hz, GH1/GH2/GHZ
geophones) for the icequake tests: whole days from every station, as raw miniSEED.

Training days and test days are two weeks apart and all have the full January array (35
stations). The catalogue (Kufner et al. 2021) isn't used here.

Files: data/rutford_continuous/<day>/<station>.mseed, one per station and day,
made of hourly requests to EarthScope. Finished files are skipped, so the build can be rerun or
resumed. A station-day with no data at all leaves no file.

    python -m data_preparation.rutford.build_rutford_continuous --workers 4
"""
import argparse
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

NETWORK = "9B"
CHANNELS = "GH?"
TRAIN_DAYS = ["2019-01-05", "2019-01-06"]
TEST_DAYS = ["2019-01-20", "2019-01-21", "2019-01-22"]
STATION_URL = ("https://service.earthscope.org/fdsnws/station/1/query?network={net}&level=station"
               "&starttime={day}T00:00:00&endtime={day}T23:59:59&format=text")
DATASELECT_URL = ("https://service.earthscope.org/fdsnws/dataselect/1/query?net={net}&sta={sta}"
                  "&cha={cha}&start={start}&end={end}")
OUT = Path(__file__).resolve().parents[2] / "data" / "rutford_continuous"


def fetch(url, tries=8):
    """
    The response body, or b'' when the service has no data (HTTP 204 or 404). When the
    service asks us to slow down (HTTP 429), waits minutes rather than seconds.
    """
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=300) as r:
                return r.read() if r.status == 200 else b""
        except urllib.error.HTTPError as e:
            if e.code in (204, 404):
                return b""
            if attempt == tries - 1:
                raise
            if e.code == 429:
                time.sleep(120 * (attempt + 1))
                continue
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == tries - 1:
                raise
        time.sleep(10 * (attempt + 1))


def stations(day):
    text = fetch(STATION_URL.format(net=NETWORK, day=day)).decode()
    return sorted({line.split("|")[1] for line in text.splitlines()[1:] if line.strip()})


def station_day(day, sta):
    target = OUT / day / f"{sta}.mseed"
    if target.exists():
        return sta, day, "cached", target.stat().st_size
    chunks = []
    for hour in range(24):
        start = f"{day}T{hour:02d}:00:00"
        end = f"{day}T{hour:02d}:59:59.999" if hour < 23 else f"{day}T23:59:59.999"
        chunks.append(fetch(DATASELECT_URL.format(net=NETWORK, sta=sta, cha=CHANNELS, start=start, end=end)))
    data = b"".join(chunks)
    if not data:
        return sta, day, "no data", 0
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.rename(target)
    return sta, day, "downloaded", len(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--days", nargs="*", default=TRAIN_DAYS + TEST_DAYS)
    args = parser.parse_args()

    jobs = [(day, sta) for day in args.days for sta in stations(day)]
    print(f"{len(jobs)} station-days over {len(args.days)} days", flush=True)
    total, t0 = 0, time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(station_day, day, sta) for day, sta in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            sta, day, status, size = fut.result()
            total += size
            print(f"[{i}/{len(jobs)}] {day} {sta}: {status} ({size / 1e6:.0f} MB; "
                  f"total {total / 1e9:.1f} GB, {(time.time() - t0) / 60:.0f} min)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()

"""Phase 5: the cross-country benchmark -- 20 km tasks, classic circling against planned climbs.

Every task of :func:`geneticwing.crosscountry.xc_family` is flown by:

* motor       - straight to the goal on the motor (the reference, score about 1)
* mc0.5, mc1  - the MacCready tactician with the classic circling rule
* ga0.5, ga1  - the same tactician, every climb flown by the latent GA over the
                command VAE (``--search-budget`` flights per plan), motor off
                in the climbs: the circling alone is compared
* safe0.5, safe1 - the GA climbs searched with a stall margin of 20 % (C_L and every
                wing section at most 0.8 of C_L max, against 0.9 for the others)
* prior0.5    - the same, with the best of 64 prior samples instead of the GA
* fast0.5, fast1 - the climbs flown by the generator distilled from the GA
                (``--flow``, from ``phase6_distill.py``): best of 64 samples, about 0.2 s per plan
* bmc, bga, bfast (0.5 or 1) - the same three without the thermal map: the pilot has
                a variometer and an EKF on the thermal (:mod:`geneticwing.blind`)

``--protect`` (default 0.9) gives every pilot's autopilot an inner-wing
protection: the C_L command is capped so that no wing section passes that
fraction of its stall (``geneticwing.strip.protected_cl``); 0 turns it off.

The tactician and the thermal field are identical for one task, so the
pilots differ only by how they climb (and by where that takes them next).

``--weather data/weather/<site>_<date>.npz`` flies the tasks of
:func:`geneticwing.weather.weather_task` instead: routes over a real place, in
thermals whose strength, depth, number and drift come from that day's archived
forecast, and which are born and die during the flight.

Reads the command VAE (not needed by the motor and circling-rule pilots) and
the generator. Writes ``crosscountry.json`` (one row per flight) and
``crosscountry_summary.txt`` in ``--out``, and with ``--record``
``ga_inflight.npz``, the input of ``phase6_distill.py --inflight``.

Run: ``python scenarios/phase5_crosscountry.py --vae D/physics/command_vae_d16.pt --tasks 64``
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from geneticwing.aircraft import SBXC_APPROX
from geneticwing.crosscountry import (
    Autopilot,
    MacCreadyPilot,
    MotorPilot,
    PlannedClimbPilot,
    fly_xc,
    xc_family,
)
from geneticwing.weather import ConvectiveDay, weather_task

PILOTS = (
    "motor",
    "mc0.5",
    "mc1",
    "ga0.5",
    "ga1",
    "safe0.5",
    "safe1",
    "prior0.5",
    "fast0.5",
    "fast1",
    "bmc0.5",
    "bmc1",
    "bga0.5",
    "bga1",
    "bfast0.5",
    "bfast1",
    "bnmpc0.5",
    "bnmpc1",
)
DEFAULT_PILOTS = ("motor", "mc0.5", "mc1", "ga0.5", "ga1", "fast0.5", "fast1")
_STATE: dict = {}


def _init_worker(vae_state, cfg):
    _STATE.update(cfg=cfg)
    if vae_state is None:  # rule pilots only: no torch needed
        return
    import torch

    from geneticwing.closedloop import DistilledPlanner, LatentPlanner, PriorPlanner, load_distilled
    from geneticwing.latent import ConditionalVAE, context_dim_of
    from geneticwing.torchsim import SimConfig

    torch.set_num_threads(1)
    c = vae_state["config"]
    vae = ConditionalVAE(
        c["dim"], context_dim_of(vae_state), c["latent_dim"], cfg["width"], cfg["depth"], c["beta"], device="cpu"
    )
    vae.load(vae_state)
    # The teacher's margins, and no motor: the planned climbs are pure soaring.
    glider = SimConfig(SBXC_APPROX, dt=0.4, knots=61, cl_limit=0.75, bank_max_deg=38.0, load_max=2.1, thrust_max=1e-6)
    _STATE.update(
        cfg=cfg,
        ga=LatentPlanner(vae, glider, cfg["search_budget"]),
        prior=PriorPlanner(vae, glider, 64),
        safe=LatentPlanner(vae, glider, cfg["search_budget"], cl_margin=0.8),
    )
    if cfg.get("flow"):
        _STATE["fast"] = DistilledPlanner(vae, glider, load_distilled(cfg["flow"], c["latent_dim"]), 64)
    for planner in ("ga", "prior", "safe", "fast"):  # plan with the forecast's layer depth instead of 1000 m
        if planner in _STATE:
            _STATE[planner].use_z_i = bool(cfg.get("use_z_i"))
    if cfg.get("record"):  # keep every GA climb plan, to distill the GA on the states met in flight
        _STATE["ga"].recorder = []


def make_pilot(name: str):
    wind_aware = bool(_STATE["cfg"].get("wind_aware"))
    late = _STATE["cfg"].get("deadline_margin")  # None: the published runs' tactician
    if name == "motor":
        return MotorPilot(wind_aware=wind_aware)
    kind = name.rstrip("0123456789.")
    setting = float(name[len(kind) :])
    if kind.startswith("b"):  # blind: no thermal map, a variometer and an EKF (geneticwing.blind)
        from geneticwing.blind import BlindPlannedPilot, BlindRulePilot

        seed = _STATE.get("instance", 0)
        if kind == "bmc":
            return BlindRulePilot(macready=setting, vario_seed=seed)
        return BlindPlannedPilot(
            macready=setting,
            planner=_STATE[kind[1:]],
            motor_in_climbs=False,
            inner_wing_protection=_STATE["cfg"]["protect"],
            vario_seed=seed,
            seed=seed,
        )
    if kind == "mc":
        return MacCreadyPilot(macready=setting, wind_aware=wind_aware, deadline_margin=late)
    return PlannedClimbPilot(
        macready=setting,
        planner=_STATE[kind],
        motor_in_climbs=False,
        inner_wing_protection=_STATE["cfg"]["protect"],
        wind_aware=wind_aware,
        deadline_margin=late,
    )


def make_task(instance: int):
    if _STATE["cfg"].get("weather"):  # thermals of a real day (geneticwing.weather)
        if "day" not in _STATE:
            _STATE["day"] = ConvectiveDay.load(Path(_STATE["cfg"]["weather"]))
        return weather_task(_STATE["day"], instance, distance=_STATE["cfg"]["distance"])
    return xc_family(instance, distance=_STATE["cfg"]["distance"])


def run(job):
    instance, name = job
    _STATE["instance"] = instance
    task = make_task(instance)
    recorder = _STATE["ga"].recorder if "ga" in _STATE else None
    if recorder is not None:
        recorder.clear()
    tic = time.perf_counter()
    f = fly_xc(task, make_pilot(name), autopilot=Autopilot(inner_wing_protection=_STATE["cfg"]["protect"]))
    rates = [(c["z1"] - c["z0"]) / max(c["t1"] - c["t0"], 1.0) for c in f.climbs]
    return {
        "instance": instance,
        "pilot": name,
        "thermals": len(task.thermals),
        "arrived": f.arrived,
        "start_hour": getattr(task, "start_hour", None),
        "duration": f.duration,
        "speed_kmh": f.speed_kmh,
        "cost": f.cost,
        "battery": f.battery,
        "stored": f.stored,
        "climbs": f.climbs,
        "climb_rate": float(np.mean(rates)) if rates else None,
        "climb_time": float(sum(c["t1"] - c["t0"] for c in f.climbs)),
        "violated": f.violated,
        "stalled": f.stalled,
        "wall": time.perf_counter() - tic,
        "records": list(recorder) if name.lstrip("b").startswith("ga") and recorder is not None else [],
    }


def summarize(results, pilots) -> str:
    lines = [
        f"{'pilot':<9}{'arrived':>8}{'cost':>7}{'battery kJ':>11}{'km/h':>7}{'climbs':>7}{'climb m/s':>10}"
        f"{'no violation':>13}{'stalled':>8}"
    ]
    for name in pilots:
        rows = [r for r in results if r["pilot"] == name]
        if not rows:
            continue
        rates = [r["climb_rate"] for r in rows if r["climb_rate"] is not None]
        lines.append(
            f"{name:<9}{100 * np.mean([r['arrived'] for r in rows]):>7.0f}%{np.mean([r['cost'] for r in rows]):>7.2f}"
            f"{np.mean([r['battery'] for r in rows]) / 1e3:>11.1f}{np.mean([r['speed_kmh'] for r in rows]):>7.1f}"
            f"{np.mean([len(r['climbs']) for r in rows]):>7.1f}{(np.mean(rates) if rates else float('nan')):>10.2f}"
            f"{100 * np.mean([not r['violated'] for r in rows]):>12.0f}%"
            f"{100 * np.mean([r['stalled'] for r in rows]):>7.0f}%"
        )
    # Paired comparison on the same tasks: the planned climbs against the circling rule at the same setting.
    for planned, rule in (
        ("ga0.5", "mc0.5"),
        ("ga1", "mc1"),
        ("fast0.5", "mc0.5"),
        ("fast1", "mc1"),
        ("fast0.5", "ga0.5"),
        ("fast1", "ga1"),
        ("safe0.5", "mc0.5"),
        ("safe1", "mc1"),
        ("prior0.5", "mc0.5"),
    ):
        a = {r["instance"]: r for r in results if r["pilot"] == planned}
        b = {r["instance"]: r for r in results if r["pilot"] == rule}
        common = sorted(set(a) & set(b))
        if not common:
            continue
        d_cost = np.array([a[i]["cost"] - b[i]["cost"] for i in common])
        d_speed = np.array([a[i]["speed_kmh"] - b[i]["speed_kmh"] for i in common])
        lines.append(
            f"{planned} - {rule} on {len(common)} tasks: cost {d_cost.mean():+.3f} (better on "
            f"{100 * np.mean(d_cost < 0):.0f} %), speed {d_speed.mean():+.2f} km/h (faster on "
            f"{100 * np.mean(d_speed > 0):.0f} %)"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--vae", type=Path, help="command VAE trained with --margins (needed by the planned climbs)")
    parser.add_argument("--out", type=Path, default=Path("results/phase5"), help="output folder")
    parser.add_argument("--tasks", type=int, default=64, help="number of tasks")
    parser.add_argument("--first", type=int, default=0, help="number of the first task")
    parser.add_argument("--distance", type=float, default=20_000.0, help="length of a task, m")
    parser.add_argument(
        "--pilots",
        nargs="+",
        default=list(DEFAULT_PILOTS),
        choices=PILOTS,
        help="pilots to fly (b...: without the thermal map)",
    )
    parser.add_argument("--protect", type=float, default=0.9, help="inner-wing protection (fraction of stall), 0 = off")
    parser.add_argument(
        "--flow", type=Path, help="generator distilled from the GA (phase6_distill.py), for the fast pilots"
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="save every GA climb plan (context, aircraft state, latent point) to <out>/ga_inflight.npz",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        help="crosscountry.json of an earlier run on the same tasks, whose pilots join the paired comparisons",
    )
    parser.add_argument(
        "--weather",
        type=Path,
        help="fly in the thermals of a real day: a grid saved by "
        "geneticwing.weather.fetch_day (data/weather/<site>_<date>.npz)",
    )
    parser.add_argument(
        "--wind-aware",
        type=int,
        choices=(0, 1),
        help="tactician counts the wind in its glides "
        "and looks for thermals again when low on the motor (default: 1 with --weather, else 0)",
    )
    parser.add_argument(
        "--deadline-margin",
        type=float,
        help="wind-aware tactician: motor on toward the goal when "
        "the time left is just enough to motor there, plus this margin in s (default: never)",
    )
    parser.add_argument("--search-budget", type=int, default=1_000, help="simulated flights per GA climb plan")
    parser.add_argument(
        "--use-z-i",
        action="store_true",
        help="planners model the thermal with its real layer depth "
        "(the forecast's) instead of the training family's 1000 m",
    )
    parser.add_argument("--width", type=int, default=512, help="hidden width of the VAE (as trained)")
    parser.add_argument("--depth", type=int, default=3, help="hidden layers of the VAE (as trained)")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="parallel processes (default: all cores)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    cfg = {
        "distance": args.distance,
        "search_budget": args.search_budget,
        "width": args.width,
        "depth": args.depth,
        "protect": args.protect if args.protect > 0 else None,
        "flow": str(args.flow) if args.flow else None,
        "record": args.record,
        "use_z_i": args.use_z_i,
        "weather": str(args.weather) if args.weather else None,
        "wind_aware": bool(args.weather) if args.wind_aware is None else bool(args.wind_aware),
        "deadline_margin": args.deadline_margin,
    }
    if not args.flow and any(p.lstrip("b").startswith("fast") for p in args.pilots):
        args.pilots = [p for p in args.pilots if not p.lstrip("b").startswith("fast")]
        print("no --flow: the fast pilots are left out", flush=True)
    planned = [p for p in args.pilots if p not in ("motor", "mc0.5", "mc1", "bmc0.5", "bmc1")]
    if planned and args.vae is None:
        parser.error(f"--vae is needed by {planned}")
    state = None
    if planned:
        import torch

        state = torch.load(args.vae, weights_only=False, map_location="cpu")
    slow_first = {
        "bnmpc1": -4,
        "bnmpc0.5": -3,
        "bga1": -2,
        "bga0.5": -1,
        "ga1": 0,
        "safe1": 1,
        "ga0.5": 2,
        "safe0.5": 3,
        "fast1": 4,
        "fast0.5": 5,
        "bfast1": 4,
        "bfast0.5": 5,
        "prior0.5": 6,
        "mc0.5": 7,
        "mc1": 8,
        "bmc0.5": 7,
        "bmc1": 8,
        "motor": 9,
    }
    jobs = sorted(
        ((i, p) for i in range(args.first, args.first + args.tasks) for p in args.pilots),
        key=lambda j: slow_first[j[1]],
    )
    print(
        f"{args.tasks} tasks of {args.distance / 1000:g} km x {len(args.pilots)} pilots = {len(jobs)} flights, "
        f"{args.workers} workers",
        flush=True,
    )
    results = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(state, cfg)) as pool:
        for k, r in enumerate(pool.map(run, jobs, chunksize=1)):
            results.append(r)
            if k % 25 == 0:
                print(f"[{time.perf_counter() - start:6.0f}s] {k + 1}/{len(jobs)}", flush=True)
    records = [x for r in results for x in r.pop("records")]
    if records:
        np.savez(
            args.out / "ga_inflight.npz",
            context=np.array([x["context"] for x in records]),
            state=np.array([x["state"] for x in records]),
            x=np.array([x["x"] for x in records]),
            fitness=np.array([x["fitness"] for x in records]),
            cost=np.array([x["cost"] for x in records]),
        )
        print(f"{len(records)} GA climb plans saved to {args.out / 'ga_inflight.npz'}", flush=True)
    (args.out / "crosscountry.json").write_text(json.dumps(results, indent=1))
    pilots = list(args.pilots)
    if args.baseline:  # earlier pilots on the same tasks, for the paired comparisons
        tasks = set(range(args.first, args.first + args.tasks))
        earlier = [
            r for r in json.loads(args.baseline.read_text()) if r["instance"] in tasks and r["pilot"] not in pilots
        ]
        results += earlier
        pilots = [p for p in PILOTS if p in {r["pilot"] for r in earlier}] + pilots
    text = summarize(results, pilots)
    (args.out / "crosscountry_summary.txt").write_text(text)
    print("\n" + text)
    print(f"done in {time.perf_counter() - start:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()

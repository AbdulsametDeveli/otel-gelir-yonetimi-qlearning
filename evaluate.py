"""
evaluate.py - Grades a QLearningAgent as a percentage of the best possible revenue.

Usage
    python evaluate.py                                    # practice market, ./agent.py
    python evaluate.py --agent my_agent.py --seeds 1      # quick check
    python evaluate.py --config configs/secret_config.json --json results.json
    python evaluate.py --config env:SECRET_CONFIG --json results.json   (autograder)

From your own Python script:
    from evaluate import run_evaluation
    result = run_evaluation(agent="agent.py", config="configs/practice_config.json", seeds=1)
    print(result["final_score"])

For every evaluation seed:
  1. A FRESH agent is created and trained on `training.episodes` random nights.
  2. It then manages the GRADED SEASON: 60 nights in calendar order (weekdays,
     weekends, conferences). Part way through, a competitor starts a price war.
     The agent keeps learning during the season, so it can adapt.
  3. On exactly the same nights, with exactly the same guests, we also run:
       - the Fixed price rule and the Tuned rule (reference lines)
       - the OPTIMAL policy, computed by dynamic programming with full knowledge
         of the market. Nobody can beat it on average.

FINAL SCORE: 0 = as good as the fixed-price rule, 100 = as good as the
optimal policy. (The report also shows % of optimal revenue.)
"""

import argparse
import importlib.util
import json
import statistics
import sys
import time
import traceback

from environment import HotelEnv, N_ACTIONS, NIGHT_TYPES, load_config
from baselines import FixedPriceRule, TunedRule
from optimal import optimal_policy


class IsolatedAgent:
    """Talks to a student's agent running in a separate process (agent_runner.py)."""

    def __init__(self, path, n_actions, train_episodes, seed):
        import os
        import subprocess
        runner = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agent_runner.py")
        env = {k: v for k, v in os.environ.items() if k != "SECRET_CONFIG"}
        self.proc = subprocess.Popen(
            [sys.executable, runner, os.path.abspath(path), str(n_actions), str(train_episodes), str(seed)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, env=env)
        first = self._read()
        if first != "ready":
            self.close()
            raise RuntimeError("could not create the agent:\n" + (first or {}).get("error", "no reply"))

    def _read(self):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("the agent process stopped unexpectedly")
        return json.loads(line)

    def _send(self, msg):
        self.proc.stdin.write(json.dumps(msg) + "\n")

    def act(self, obs):
        self._send(["act", obs])
        reply = self._read()
        if isinstance(reply, dict):
            self.close()
            raise RuntimeError("the agent crashed:\n" + reply["error"])
        return reply

    def learn(self, obs, action, reward, next_obs, done, info):
        self._send(["learn", obs, action, reward, next_obs, done, info])

    def end_episode(self):
        self._send(["end"])

    def close(self):
        try:
            self._send(["quit"])
            self.proc.stdin.close()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()

    def __del__(self):
        if self.proc.poll() is None:
            self.close()


def load_agent_class(path):
    spec = importlib.util.spec_from_file_location("student_agent", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.QLearningAgent


def season_nights(cfg, eval_seed):
    """The graded season: list of (night_seed, night_type, price_war)."""
    s = cfg["season"]
    nights = []
    for i in range(s["nights"]):
        if i in s["conference_nights"]:
            nt = "conference"
        elif i % 7 in (4, 5):                     # Friday and Saturday nights
            nt = "weekend"
        else:
            nt = "weekday"
        nights.append((eval_seed * 1000 + i, nt, i >= s["price_war_from_night"]))
    return nights


def run_night(env, policy, night, learn=False):
    seed, nt, pw = night
    obs = env.reset(seed=seed, night_type=nt, price_war=pw)
    revenue, info = 0.0, {}
    while True:
        action = policy.act(obs)
        next_obs, reward, done, info = env.step(action)
        if learn:
            policy.learn(obs, action, reward, next_obs, done, info)
        revenue += reward
        obs = next_obs
        if done:
            break
    if learn:
        policy.end_episode()
    return revenue, info["empty_rooms"], info["walked"]


def train(agent, env, episodes, seed, time_limit):
    start, curve = time.time(), []
    for ep in range(episodes):
        obs = env.reset(seed=seed * 1_000_000 + ep)         # random night type / price war
        total = 0.0
        while True:
            action = agent.act(obs)
            next_obs, reward, done, info = env.step(action)
            agent.learn(obs, action, reward, next_obs, done, info)
            total += reward
            obs = next_obs
            if done:
                break
        agent.end_episode()
        curve.append(total)
        if time.time() - start > time_limit:
            _log(f"    ! training stopped after {ep + 1} episodes: time limit of {time_limit}s reached")
            break
    return curve, time.time() - start


class _OptimalForSeason:
    """Looks up the right DP policy for whichever night is being sold."""
    def __init__(self, cfg, env):
        self.cfg, self.env = cfg, env

    def act(self, obs):
        return optimal_policy(self.cfg, self.env.night_type, self.env.price_war).act(obs)


def run_evaluation(agent="agent.py", config="configs/practice_config.json",
                   seeds=None, json_path=None, verbose=True):
    """Run the full evaluation and return the results as a dict.

    agent     : path to a .py file with a QLearningAgent class, OR the class itself
    config    : path to a config file, a config dict, or "env:VARNAME"
    seeds     : use only the first N evaluation seeds (None = all)
    json_path : also write the results to this file
    verbose   : print the progress and the report

    The returned dict has "final_score" (0 = fixed price, 100 = optimal),
    "score" and "pct_of_optimal" for every strategy and season part,
    "walked_guests_per_night", "empty_rooms_per_night", "per_seed" and "warnings".
    """
    global _VERBOSE
    _VERBOSE = verbose
    seeds_limit = seeds

    if isinstance(config, dict):
        cfg = config
    elif config.startswith("env:"):
        # Autograder mode: read the secret config from an environment variable
        # and remove it BEFORE the student's code is imported.
        import os
        var = config[4:]
        cfg = json.loads(os.environ.pop(var))
    else:
        import os
        if not os.path.exists(config):           # allow running from another folder
            config = os.path.join(os.path.dirname(os.path.abspath(__file__)), config)
        cfg = load_config(config)
    env = HotelEnv(cfg)
    seeds = cfg["season"]["eval_seeds"][: seeds_limit] if seeds_limit else cfg["season"]["eval_seeds"]
    episodes = cfg["training"]["episodes"]
    time_limit = cfg["training"]["time_limit_seconds"]
    war_from = cfg["season"]["price_war_from_night"]
    names = ["agent", "fixed", "tuned", "optimal", "untrained"]

    _log(f"Market: {cfg['name']} | seeds: {len(seeds)} | training nights per seed: {episodes}")
    _log(f"Graded season: {cfg['season']['nights']} nights, price war from night {war_from}\n")

    try:
        if isinstance(agent, type):
            AgentClass = agent                     # a class passed from Python: runs in this process
        else:
            # a file: run it in its own process, so it cannot see the simulator
            agent_path = agent

            def AgentClass(n_actions, train_episodes, seed):
                return IsolatedAgent(agent_path, n_actions, train_episodes, seed)
            AgentClass(n_actions=N_ACTIONS, train_episodes=1, seed=0).close()   # check it loads
    except Exception:
        traceback.print_exc()
        _log("\nCould not load QLearningAgent from", agent)
        result = {"error": "load_failed", "final_score": 0}
        _write_json(json_path, result)
        return result

    # totals[policy][part] with part in all / before / war / per night type
    parts = ["all", "before", "war"] + NIGHT_TYPES
    totals = {n: {p: 0.0 for p in parts} for n in names}
    empty_rooms = {n: 0 for n in names}
    walked = {n: 0 for n in names}
    per_seed, warnings = [], []

    for seed in seeds:
        _log(f"Seed {seed}")
        nights = season_nights(cfg, seed)
        seed_rev = {n: 0.0 for n in names}
        try:
            agent = AgentClass(n_actions=N_ACTIONS, train_episodes=episodes, seed=seed)
            curve, secs = train(agent, env, episodes, seed, time_limit)
            k = max(1, len(curve) // 10)
            _log(f"    trained {len(curve)} nights in {secs:.1f}s "
                  f"(avg revenue first 10%: {statistics.mean(curve[:k]):,.0f} "
                  f"-> last 10%: {statistics.mean(curve[-k:]):,.0f})")
            crashed = False
        except Exception:
            traceback.print_exc()
            warnings.append(f"seed {seed}: agent crashed during training; season revenue counted as 0")
            crashed = True

        try:
            fresh = AgentClass(n_actions=N_ACTIONS, train_episodes=episodes, seed=seed + 7)
        except Exception:
            fresh = None

        policies = {"fixed": FixedPriceRule(), "tuned": TunedRule(),
                    "optimal": _OptimalForSeason(cfg, env)}
        for i, night in enumerate(nights):
            results = {}
            if not crashed:
                try:
                    results["agent"] = run_night(env, agent, night, learn=True)
                except Exception:
                    traceback.print_exc()
                    warnings.append(f"seed {seed}: agent crashed on night {i}; rest of season counted as 0")
                    crashed = True
            if fresh is not None:
                try:
                    results["untrained"] = run_night(env, fresh, night, learn=False)
                except Exception:
                    fresh = None
            for n, pol in policies.items():
                results[n] = run_night(env, pol, night)
            for n in names:
                rev, empty, walk = results.get(n, (0.0, cfg["capacity"], 0))
                seed_rev[n] += rev
                empty_rooms[n] += empty
                walked[n] += walk
                totals[n]["all"] += rev
                totals[n]["war" if i >= war_from else "before"] += rev
                totals[n][night[1]] += rev

        pct = {n: 100 * seed_rev[n] / seed_rev["optimal"] for n in names}
        pts = {n: _score(seed_rev[n], seed_rev["fixed"], seed_rev["optimal"]) for n in names}
        per_seed.append({"seed": seed, "revenue": seed_rev, "pct_of_optimal": pct, "score": pts})
        _log(f"    score {pts['agent']:5.1f}  (agent {pct['agent']:5.1f}% of optimal | "
             f"fixed {pct['fixed']:5.1f}% | tuned {pct['tuned']:5.1f}% | untrained {pct['untrained']:5.1f}%)")
        if not crashed and fresh is not None and pts["untrained"] >= pts["agent"] - 10:
            warnings.append(f"seed {seed}: an UNTRAINED copy scored {pts['untrained']:.1f} vs trained "
                            f"{pts['agent']:.1f}. Training barely matters: policy may be hard-coded.")

    def p(n, part):
        return 100 * totals[n][part] / totals["optimal"][part] if totals["optimal"][part] else 0.0

    def sc(n, part):
        return _score(totals[n][part], totals["fixed"][part], totals["optimal"][part])

    final = sc("agent", "all")
    n_nights = len(seeds) * cfg["season"]["nights"]
    cols = ("agent", "tuned", "untrained")
    _log("\n" + "=" * 78)
    _log("SCORE: 0 = fixed price, 100 = optimal (negative = worse than a fixed price, floor -100)")
    _log(f"{'':<30}{'Your agent':>12}{'Tuned rule':>12}{'Untrained':>12}")
    _log("-" * 78)
    rows = [("Whole season", "all"), ("Before the price war", "before"), ("During the price war", "war")]
    rows += [(f"  {t} nights", t) for t in NIGHT_TYPES]
    for label, part in rows:
        _log(f"{label:<30}" + "".join(f"{sc(n, part):>12.1f}" for n in cols))
    _log("-" * 78)
    _log(f"{'% of optimal revenue':<30}" + "".join(f"{p(n, 'all'):>11.1f}%" for n in cols)
         + f"   (fixed price {p('fixed', 'all'):.1f}%)")
    _log(f"{'Empty rooms per night':<30}" + "".join(f"{empty_rooms[n] / n_nights:>12.1f}" for n in cols)
         + f"   (optimal {empty_rooms['optimal'] / n_nights:.1f})")
    _log(f"{'Walked guests per night':<30}" + "".join(f"{walked[n] / n_nights:>12.2f}" for n in cols)
         + f"   (optimal {walked['optimal'] / n_nights:.2f})")
    _log("-" * 78)
    _log(f"  FINAL SCORE: {final:.1f}   ({p('agent', 'all'):.1f}% of the best possible revenue)")
    for w in warnings:
        _log("  WARNING:", w)
    _log("=" * 78)

    result = {
        "market": cfg["name"], "final_score": round(final, 2),
        "score": {n: {part: round(sc(n, part), 2) for part in parts} for n in names},
        "pct_of_optimal": {n: {part: round(p(n, part), 2) for part in parts} for n in names},
        "empty_rooms_per_night": {n: empty_rooms[n] / n_nights for n in names},
        "walked_guests_per_night": {n: walked[n] / n_nights for n in names},
        "per_seed": per_seed, "warnings": warnings,
    }
    _write_json(json_path, result)
    return result


_VERBOSE = True


def _log(*args, **kwargs):
    if _VERBOSE:
        print(*args, **kwargs)


def _score(revenue, fixed, optimal):
    """0 = as good as the fixed-price rule, 100 = as good as the optimal policy.
    Floored at -100 (for example when an agent crashes and earns nothing)."""
    gap = optimal - fixed
    return max(-100.0, 100.0 * (revenue - fixed) / gap) if gap > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="agent.py")
    ap.add_argument("--config", default="configs/practice_config.json")
    ap.add_argument("--seeds", type=int, default=None, help="use only the first N evaluation seeds")
    ap.add_argument("--json", default=None, help="write results to this file (for autograders)")
    ap.add_argument("--quiet", action="store_true", help="print only the final score")
    args = ap.parse_args()
    result = run_evaluation(args.agent, args.config, args.seeds, args.json, verbose=not args.quiet)
    if args.quiet:
        print(f"FINAL SCORE: {result['final_score']:.1f}")
    if "error" in result:
        sys.exit(1)


def _write_json(path, data):
    if path:
        with open(path, "w") as f:
            json.dump(data, f, indent=2)


if __name__ == "__main__":
    main()

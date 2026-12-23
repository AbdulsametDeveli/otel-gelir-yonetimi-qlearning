"""
optimal.py - The best possible pricing and overbooking policy, computed by
dynamic programming with FULL knowledge of the market.

Because it knows the exact demand, which a real manager never does, no
strategy can beat it on average. Students are graded
relative to it.
"""

import math
from environment import N_ACTIONS, action_price, expected_requests


def _walk_costs(cfg):
    """Expected walk cost at the night itself, for every number of rooms sold."""
    cap, q = cfg["capacity"], cfg["overbooking"]["no_show_rate"]
    cost = cfg["overbooking"]["walk_cost"]
    limit = cap + cfg["overbooking"]["limit"]
    out = []
    for n in range(limit + 1):
        if n <= cap:
            out.append(0.0)
            continue
        p_show = 1 - q
        total = 0.0
        for k in range(cap + 1, n + 1):
            total += math.comb(n, k) * p_show ** k * q ** (n - k) * (k - cap) * cost
        out.append(total)
    return out


class OptimalPolicy:
    def __init__(self, cfg, night_type, price_war):
        T = cfg["booking_days"]
        limit = cfg["capacity"] + cfg["overbooking"]["limit"]
        terminal = [-c for c in _walk_costs(cfg)]
        V = list(terminal)                                  # V[sold] after the last day
        self.policy = [[0] * (limit + 1) for _ in range(T)]
        for day in range(T - 1, -1, -1):
            NV = list(terminal)                             # sold == limit: nothing more to sell
            means = [expected_requests(cfg, night_type, price_war, day, action_price(a))
                     for a in range(N_ACTIONS)]
            for sold in range(limit):
                best, best_a = -1e18, 0
                for a in range(N_ACTIONS):
                    v = _expected_value(means[a], sold, limit, action_price(a) or 0, V)
                    if v > best + 1e-9:
                        best, best_a = v, a
                NV[sold] = best
                self.policy[day][sold] = best_a
            V = NV
        self.expected_revenue = V[0]
        self.T = T
        self.limit = limit

    def act(self, obs):
        sold = obs["rooms_sold"]
        return self.policy[self.T - obs["days_left"]][sold] if sold < self.limit else 0


def _expected_value(mean, sold, limit, price, V):
    room = limit - sold
    if mean <= 0:
        return V[sold]
    p = math.exp(-mean)
    total, tail = 0.0, 1.0
    for d in range(room):
        total += p * (price * d + V[sold + d])
        tail -= p
        p *= mean / (d + 1)
        if p < 1e-13 and d > mean:
            tail = 0.0
            break
    return total + max(0.0, tail) * (price * room + V[limit])


_cache = {}


def optimal_policy(cfg, night_type, price_war):
    key = (cfg["name"], night_type, bool(price_war))
    if key not in _cache:
        _cache[key] = OptimalPolicy(cfg, night_type, price_war)
    return _cache[key]

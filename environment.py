"""
environment.py - Hotel revenue management simulator.

One EPISODE = selling the rooms for ONE night. Sales open 30 days before the
night. Every day you choose a price (or close sales) and guests book.

Who books:
  * Leisure guests book early and are price-sensitive.
  * Business travellers book late and will pay much more.
How many guests come also depends on the type of night (weekday / weekend /
conference) and on whether a competitor is running a price war.

Overbooking: some guests never show up. You may sell up to
`overbooking_limit` rooms more than the hotel has. If more guests arrive than
there are rooms, each extra guest is "walked" to another hotel at a high cost.
Bookings are prepaid and non-refundable, so a no-show still pays.

The simulator logic is the same for everyone. The numbers live in a config:
    configs/practice_config.json  -> students
    configs/secret_config.json    -> instructor only, used for grading
"""

import json
import math
import random

# ---------------------------------------------------------------------------
PRICES = [70, 100, 140, 190, 250]          # actions 0..4
CLOSED = len(PRICES)                       # action 5: stop selling today
N_ACTIONS = len(PRICES) + 1
NIGHT_TYPES = ["weekday", "weekend", "conference"]


def action_price(action):
    """Price for an action, or None if sales are closed."""
    if not 0 <= action < N_ACTIONS:
        raise ValueError(f"action must be in [0, {N_ACTIONS - 1}], got {action}")
    return None if action == CLOSED else PRICES[action]


def load_config(path):
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Demand model (also used by optimal.py)
# ---------------------------------------------------------------------------
def expected_requests(cfg, night_type, price_war, day, price):
    """Expected number of booking requests on `day` (0 = first day of sales)."""
    if price is None:
        return 0.0
    m = cfg["market"]
    t_mult = cfg["night_types"][night_type]
    frac = day / (cfg["booking_days"] - 1)                                   # 0 = 30 days out, 1 = last day

    leisure_wtp = m["leisure_wtp"]
    leisure_volume = m["leisure_volume"] * t_mult["leisure"]
    if price_war:
        leisure_wtp *= cfg["price_war"]["leisure_wtp_factor"]
        leisure_volume *= cfg["price_war"]["leisure_volume_factor"]
    leisure = leisure_volume * (1.0 - frac) ** m["leisure_timing"] * math.exp(-price / leisure_wtp)

    when = (1.0 - frac) if t_mult.get("business_books_early") else frac
    business = (m["business_volume"] * t_mult["business"] * when ** m["business_timing"]
                * math.exp(-price / m["business_wtp"]))
    return leisure + business


def poisson_from_uniform(u, mean):
    """Inverse-CDF Poisson draw. Every strategy gets the same u for the same
    day, so all strategies face the same 'luck'."""
    if mean <= 0:
        return 0
    k, p = 0, math.exp(-mean)
    cdf = p
    while u > cdf and k < 500:
        k += 1
        p *= mean / k
        cdf += p
    return k


# ---------------------------------------------------------------------------
class HotelEnv:
    def __init__(self, config):
        self.cfg = load_config(config) if isinstance(config, str) else config
        self.T = self.cfg["booking_days"]
        self.capacity = self.cfg["capacity"]
        self.overbooking_limit = self.cfg["overbooking"]["limit"]
        self.sell_limit = self.capacity + self.overbooking_limit

    def reset(self, seed=None, night_type=None, price_war=None):
        """Start selling a new night. Leave night_type / price_war as None to
        draw them at random (training)."""
        rng = random.Random(seed)
        tr = self.cfg["training"]
        if night_type is None:
            probs = tr["night_type_probs"]
            night_type = rng.choices(NIGHT_TYPES, weights=[probs[n] for n in NIGHT_TYPES])[0]
        if price_war is None:
            price_war = rng.random() < tr["price_war_prob"]
        self.night_type, self.price_war = night_type, bool(price_war)
        self.demand_uniforms = [rng.random() for _ in range(self.T)]
        self.show_uniforms = [rng.random() for _ in range(self.sell_limit)]
        self.day = 0
        self.sold = 0
        self.bookings_history = [0] * 7
        self.revenue = 0.0
        self.done = False
        return self._observation()

    def _observation(self):
        return {
            "days_left": self.T - self.day,            # 30 on the first day of sales, 1 on the last
            "rooms_sold": self.sold,
            "rooms_left": self.capacity - self.sold,   # negative = overbooked
            "capacity": self.capacity,
            "overbooking_limit": self.overbooking_limit,
            "night_type": self.night_type,             # announced: weekday / weekend / conference
            "competitor_price_index": 0.8 if self.price_war else 1.0,
            "bookings_history": list(self.bookings_history),   # last 7 days, oldest first
            "revenue_so_far": self.revenue,
        }

    def step(self, action):
        if self.done:
            raise RuntimeError("Episode is over, call reset().")
        price = action_price(action)
        mean = expected_requests(self.cfg, self.night_type, self.price_war, self.day, price)
        requests = poisson_from_uniform(self.demand_uniforms[self.day], mean)
        bookings = min(requests, self.sell_limit - self.sold)
        reward = bookings * (price or 0)
        self.sold += bookings
        self.revenue += reward
        self.bookings_history = self.bookings_history[1:] + [bookings]
        self.day += 1
        self.done = self.day >= self.T or self.sold >= self.sell_limit
        info = {"price": price, "requests": requests, "bookings": bookings,
                "turned_away": requests - bookings}

        if self.done:                                  # the night arrives
            q = self.cfg["overbooking"]["no_show_rate"]
            shows = sum(1 for u in self.show_uniforms[: self.sold] if u >= q)
            walked = max(0, shows - self.capacity)
            walk_cost = walked * self.cfg["overbooking"]["walk_cost"]
            reward -= walk_cost
            self.revenue -= walk_cost
            info.update({"guests_arrived": shows, "no_shows": self.sold - shows,
                         "walked": walked, "walk_cost": walk_cost,
                         "empty_rooms": max(0, self.capacity - shows)})
        return self._observation(), reward, self.done, info

"""
baselines.py - Rule-based revenue managers used as reference lines.

FixedPriceRule : one price for every night ("our rate is 190"). Stops selling
                 when the hotel is full; never overbooks.

TunedRule      : an experienced revenue manager's playbook, tuned on the
                 PRACTICE market. For each type of night: an early-bird price,
                 a late price from a set number of days before the night, an
                 early switch to the late price if the hotel fills up faster
                 than planned, and a fixed number of overbooked rooms.
                 It has no special handling for unannounced events.

Both expose the same act(obs) interface as the student agent.
"""

from environment import PRICES, CLOSED

P = {p: i for i, p in enumerate(PRICES)}


class FixedPriceRule:
    name = "Fixed price"

    def __init__(self, price=190):
        self.action = P[price]

    def act(self, obs):
        return CLOSED if obs["rooms_left"] <= 0 else self.action


class TunedRule:
    name = "Tuned rule"

    # night type -> (early price, late price, switch when days_left <= this,
    #                switch early when fewer than this share of rooms is left)
    PLAYBOOK = {
        "weekday":    (100, 250, 15, 0.50),
        "weekend":    (140, 250, 6, 0.35),
        "conference": (140, 250, 18, 0.20),
    }
    OVERBOOK = 6                   # extra rooms sold beyond capacity

    def __init__(self, playbook=None, overbook=None):
        if playbook:
            self.PLAYBOOK = playbook
        if overbook is not None:
            self.OVERBOOK = overbook

    def act(self, obs):
        if obs["rooms_left"] <= -self.OVERBOOK:
            return CLOSED
        early, late, switch, protect = self.PLAYBOOK[obs["night_type"]]
        if obs["days_left"] <= switch:
            return P[late]
        a = P[early]
        if obs["competitor_price_index"] < 1.0:
            a = max(0, a - 1)                         # price war: match the competitor early on
        if obs["rooms_left"] / obs["capacity"] < protect:
            a = P[late]                               # filling fast: protect rooms for late guests
        return a

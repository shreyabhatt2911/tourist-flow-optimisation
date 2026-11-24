"""Evaluation harness: does a recommendation policy reduce crowding, and at what cost?

Modules, in the order they are used:

* :mod:`.split` assigns each card to the train, validation or test period.
* :mod:`.dwell` estimates how long visitors stay at each venue.
* :mod:`.crowding` turns scans into occupancy, capacity and overflow.
* :mod:`.choice` models where a card goes next, with and without a recommendation.
* :mod:`.fit` fits all of the above on the training period.
* :mod:`.opportunities`, :mod:`.policies` and :mod:`.replay` replay a period under a policy.
* :mod:`.metrics` computes the crowding and user-cost metrics with bootstrap intervals.
* :mod:`.run` is the command-line runner.

Nothing here reads the clock, and every random draw comes from an explicitly seeded generator.
"""

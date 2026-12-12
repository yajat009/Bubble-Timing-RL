# python tests/test_oracle_recontact.py   toy masks for scripts/oracle_recontact.py (CPU, under a second)
import os, sys
import numpy as np
sys.path.insert(0, f"{os.path.dirname(os.path.dirname(os.path.abspath(__file__)))}/scripts")
from oracle_recontact import recontact


def movie(bottom, wall=lambda k: 0, n=12):
    """A 10 x 10 bubble with its lowest row at bottom(k), and a wall bubble wall(k) rows tall under it."""
    v = np.zeros((n, 128, 128), bool)
    for k in range(n): v[k, bottom(k):bottom(k) + 10, 60:70] = True; v[k, :wall(k), 62:68] = True
    return v


assert recontact(movie(lambda k: 3 + k), 64.5)["kind"] is None                                          # rises: no contact
r = recontact(movie(lambda k: max(4 - k, 0)), 64.5); assert (r["kind"], r["k"]) == ("fall_back", 4), r      # sinks to the wall alone
r = recontact(movie(lambda k: 5, lambda k: k), 64.5); assert (r["kind"], r["k"], r["wall_size"]) == ("merge", 5, 24), r   # a wall bubble grows into it
v = movie(lambda k: 2 + (k >= 3)); v[3:, :3, 64] = True; r = recontact(v, 64.5); assert (r["kind"], r["k"]) == ("unclear", 3), r   # contact while its center moves up, no wall blob one frame earlier
assert recontact(movie(lambda k: 0), 64.5) is None                                                        # never detached: no target
print("ALL OK")

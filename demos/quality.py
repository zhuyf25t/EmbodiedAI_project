"""Reproducible flags. Keep every recording even if it is excluded from fitting."""
import numpy as np

# Observations from visual review apply only to this specific release.
RELEASE = "a5fdbe5774d60cdd3e1e1791410e44f163126ab122407b45e706768b72ad71b8"
REVIEW = {("sort", 4): "possible_intervention", ("sort", 82): "possible_intervention",
          ("sort", 18): "red_cube_remaining"}


def inspect_episode(task, index, state, action, digest):
    state_span = float(np.ptp(state, axis=0).max())
    action_span = float(np.ptp(action, axis=0).max())
    static = max(state_span, action_span) < 1
    flags = ["near_static"] if static else []
    if digest == RELEASE and (task, index) in REVIEW:
        flags.append(REVIEW[task, index])
    moving = np.flatnonzero(np.abs(state - state[0]).max(axis=1) >= 1)
    return dict(task=task, episode_index=index, ticks=len(state), excluded=static, flags=flags,
                state_span=state_span, action_span=action_span,
                initial_wait_ticks=int(moving[0]) if len(moving) else len(state))

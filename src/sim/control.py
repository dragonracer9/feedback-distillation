import numpy as np


def policy(state):
    return -1 * np.asarray([0.5, 0.5]) @ state

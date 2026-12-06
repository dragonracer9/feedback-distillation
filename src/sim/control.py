import numpy as np


def policy(state):
    return -1 * np.asarray([5, 5]) @ state

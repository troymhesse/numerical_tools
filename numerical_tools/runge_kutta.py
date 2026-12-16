import numpy as np

################################
########## RK4 method ##########
################################

def next(dY, t:float, Y, h:float):
	k1 = np.array([f(t, *Y) for f in dY])
	k2 = np.array([f(t + h/2, *Y + k1 * h/2) for f in dY])
	k3 = np.array([f(t + h/2, *Y + k2 * h/2) for f in dY])
	k4 = np.array([f(t + h, *Y + k3 * h) for f in dY])

	t_next = t + h
	Y_next = Y + (h/6) * (np.array(k1) + 2*np.array(k2) + 2*np.array(k3) + np.array(k4))

	return t_next, Y_next


def rk4(dY, Y0, ti, tf, h):
	n = int((tf - ti) / h)
	t = np.zeros(n); Y = np.zeros((len(Y0), n))
	t[0] = ti; Y[:,0] = Y0

	for i in range(n-1):
		t[i+1], Y[:,i+1] = next(dY, t[i], Y[:,i], h)

	return t, Y


def rk4_grid(dY, Y0, ti, tf, h):
    Y0 = np.asarray(Y0)
    state_shape = Y0.shape

    if Y0.ndim == 1:
        return rk4(dY, Y0, ti, tf, h)

    if Y0.ndim != 3 or len(dY) != state_shape[0]:
        raise ValueError("Expected Y0 shape (l, m, n) and l derivative functions")

    l, m, n = state_shape

    def make_component(component, row, col):
        def derivative(t, *flat_state):
            state = np.asarray(flat_state).reshape(state_shape)
            # Evaluate the component derivative on the grid, then
            # select the value for this position.
            return np.asarray(dY[component](t, *state))[row, col]
        return derivative

    flat_dY = [
        make_component(component, row, col)
        for component in range(l)
        for row in range(m)
        for col in range(n)
    ]

    t, Y_flat = rk4(flat_dY, Y0.reshape(-1), ti, tf, h)
    return t, Y_flat.reshape(l, m, n, len(t))

################################
################################




#################################
########## RK45 method ##########
#################################

# Coefficients for the RK45 method
A = np.array([0, 1/4, 3/8, 12/13, 1, 1/2])
B = np.array([
    [0,          0,         0,         0,          0],
    [1/4,        0,         0,         0,          0],
    [3/32,       9/32,      0,         0,          0],
    [1932/2197, -7200/2197, 7296/2197, 0,          0],
    [439/216,   -8,         3680/513, -845/4104,   0],
    [-8/27,      2,        -3544/2565, 1859/4104, -11/40]
])
C4 = np.array([25/216, 0, 1408/2565, 2197/4104, -1/5, 0])
C5 = np.array([16/135, 0, 6656/12825, 28561/56430, -9/50, 2/55])
C_ERR = C5 - C4


def next45(dY, t:float, Y, h:float):
	k = np.empty((len(Y), 6))
	for i in range(6):
		x = t + A[i] * h
		y = Y
		for j in range(i):
			y = y + B[i, j] * k[:, j]
		k[:, i] = np.array([h * f(x, *y) for f in dY])

	t_next = t + h
	Y_next = Y + k @ C5

	error = np.abs(k @ C_ERR)

	return t_next, Y_next, error


def h_new(h, tol, error):
    err_max = max(np.max(error), 1e-30)
    factor = 0.9 * (tol / err_max)**(1/5)
    factor = np.clip(factor, 0.2, 5.0)
    return h * factor


def rk45(dY, Y0, ti, tf, h, tol, m1, m2):
    t = [ti]; Y = [np.asarray(Y0)]
    G = 6.67e-11
    c = 3e8
    r_isco = 6 * G * (m1 + m2) / c**2

    while t[-1] < tf and Y[-1][0] * (1 - Y[-1][1]) > r_isco:
        T_orb = 2 * np.pi * np.sqrt(Y[-1][0]**3 / G / (m1 + m2))
        h = min(h, tf - t[-1], T_orb / 100.0)
        t_next, Y_next, error = next45(dY, t[-1], Y[-1], h)

        while np.any(error > tol):
            h = h_new(h, tol, error)
            h = min(h, tf - t[-1], T_orb / 100.0)
            t_next, Y_next, error = next45(dY, t[-1], Y[-1], h)

        t.append(t_next)
        Y.append(Y_next)

        h = min(h_new(h, tol, error), T_orb / 100.0)

    return np.array(t), np.column_stack(Y)



def rk45_grid(dY, Y0, ti, tf, h, tol):
    """Independent RKF45 trajectories; grid histories and completion status."""
    Y0 = np.asarray(Y0, dtype=float)
    if Y0.ndim == 1:
        return rk45(dY, Y0, ti, tf, h, tol)
    if Y0.ndim != 3 or len(dY) != Y0.shape[0]:
        raise ValueError("Expected Y0 shape (l, m, n) and l derivatives")
    if not np.isfinite(ti) or not np.isfinite(tf) or tf < ti:
        raise ValueError("Expected finite times with tf >= ti")
    if not np.isfinite(h) or h <= 0:
        raise ValueError("h must be finite and positive")

    l, m, n = Y0.shape
    tol = np.asarray(tol, dtype=float)
    if tol.ndim == 1 and tol.shape == (l,):
        tol = tol[:, None, None]
    try:
        tol = np.broadcast_to(tol, Y0.shape).reshape(l, -1)
    except ValueError as exc:
        raise ValueError("tol must be scalar, per component, or match Y0") from exc
    if np.any(~np.isfinite(tol)) or np.any(tol <= 0):
        raise ValueError("tol must be finite and positive")

    c = np.array([25/216, 0, 1408/2565, 2197/4104, -1/5, 0])
    c_hat = np.array([16/135, 0, 6656/12825, 28561/56430, -9/50, 2/55])
    A = np.array([0, 1/4, 3/8, 12/13, 1, 1/2])
    B = np.array([
        [0, 0, 0, 0, 0],
        [1/4, 0, 0, 0, 0],
        [3/32, 9/32, 0, 0, 0],
        [1932/2197, -7200/2197, 7296/2197, 0, 0],
        [439/216, -8, 3680/513, -845/4104, 0],
        [-8/27, 2, -3544/2565, 1859/4104, -11/40],
    ])

    Y = Y0.reshape(l, -1).copy()
    t = np.full(m * n, ti, dtype=float)
    steps = np.full(m * n, h, dtype=float)
    status = np.full(m * n, "active", dtype="<U16")
    status[~np.all(np.isfinite(Y), axis=0)] = "invalid_initial"
    status[(status == "active") & (t >= tf)] = "finished"
    time_history = [[ti] for _ in range(m * n)]
    state_history = [[Y[:, p].copy()] for p in range(m * n)]
    rejected = np.zeros(m * n, dtype=int)

    while np.any(status == "active"):
        indices = np.flatnonzero(status == "active")
        step = np.minimum(steps[indices], tf - t[indices])
        stuck = (step <= 0) | (t[indices] + step <= t[indices])
        status[indices[stuck]] = "step_too_small"
        indices = indices[~stuck]
        step = step[~stuck]
        if not indices.size:
            continue

        old = Y[:, indices]
        current_t = t[indices]
        k = np.empty((6, l, len(indices)))
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            for i in range(6):
                y = old.copy()
                for j in range(i):
                    y = y + B[i, j] * k[j]
                x = current_t + A[i] * step
                for component, f in enumerate(dY):
                    k[i, component] = step * f(x, *y)
            candidate = old + np.tensordot(c_hat, k, axes=(0, 0))
            error = np.abs(np.tensordot(c_hat - c, k, axes=(0, 0)))
            ratio = np.max(error / tol[:, indices], axis=0)

        finite = np.all(np.isfinite(candidate), axis=0) & np.all(np.isfinite(error), axis=0)
        accepted = finite & (ratio <= 1)
        factor = np.full(len(indices), 0.5)
        zero = finite & (ratio == 0)
        factor[zero] = 5.0
        positive = finite & (ratio > 0)
        factor[positive] = np.clip(0.9 * ratio[positive] ** (-1/5), 0.2, 5.0)
        steps[indices] = step * factor

        good = indices[accepted]
        Y[:, good] = candidate[:, accepted]
        t[good] = current_t[accepted] + step[accepted]
        rejected[good] = 0
        for p in good:
            time_history[p].append(t[p])
            state_history[p].append(Y[:, p].copy())
        status[good[t[good] >= tf]] = "finished"

        bad = indices[~accepted]
        rejected[bad] += 1
        status[bad[rejected[bad] >= 100]] = "retry_limit"

    times = np.empty((m, n), dtype=object)
    states = np.empty((m, n), dtype=object)
    for p in range(m * n):
        index = np.unravel_index(p, (m, n))
        times[index] = np.asarray(time_history[p])
        states[index] = np.asarray(state_history[p]).T
    return times, states, status.reshape(m, n)

#################################
#################################





"""Numba RKF45 integrator for Peters orbital evolution.

The output contains every accepted step, including the first one that crosses
the ISCO threshold. Angles are in radians and all quantities use SI units.
"""
import math

import numpy as np
from numba import njit

G = 6.67e-11
LIGHT_SPEED = 3e8
_A = np.array([0, 1/4, 3/8, 12/13, 1, 1/2])
_B = np.array([
    [0, 0, 0, 0, 0],
    [1/4, 0, 0, 0, 0],
    [3/32, 9/32, 0, 0, 0],
    [1932/2197, -7200/2197, 7296/2197, 0, 0],
    [439/216, -8, 3680/513, -845/4104, 0],
    [-8/27, 2, -3544/2565, 1859/4104, -11/40],
])
_C5 = np.array([16/135, 0, 6656/12825, 28561/56430, -9/50, 2/55])
_CERR = _C5 - np.array([25/216, 0, 1408/2565, 2197/4104, -1/5, 0])


@njit
def peters_rhs(t, y, beta, mu):
    """Derivatives of semi-major axis, eccentricity and mean anomaly."""
    a, e, anomaly = y
    da = -beta / a**3 / (1-e**2)**(7/2) * (1 + 73/24*e**2 + 37/96*e**4)
    de = -19/12 * beta * e / a**4 / (1-e**2)**(5/2) * (1 + 121/304*e**2)
    dm = math.sqrt(mu / a**3)
    return np.array((da, de, dm))


@njit
def _next45(t, state, h, beta, mu):
    n = len(state)
    k = np.empty((6, n))
    for i in range(6):
        y = state.copy()
        for j in range(i):
            for component in range(n):
                y[component] += _B[i, j] * k[j, component]
        deriv = peters_rhs(t + _A[i] * h, y, beta, mu)
        for component in range(n):
            k[i, component] = h * deriv[component]
    candidate = state.copy()
    error = np.zeros(n)
    for component in range(n):
        for i in range(6):
            candidate[component] += k[i, component] * _C5[i]
            error[component] += k[i, component] * _CERR[i]
        error[component] = abs(error[component])
    return candidate, error


@njit
def _integrate(state, ti, tf, h, tol, mass_total, beta):
    capacity = 256
    times = np.empty(capacity)
    states = np.empty((3, capacity))
    times[0] = ti
    states[:, 0] = state
    count = 1
    t = ti
    mu = G * mass_total
    r_isco = 6 * mu / LIGHT_SPEED**2
    while t < tf and state[0] * (1 - state[1]) > r_isco:
        period = 2 * math.pi * math.sqrt(state[0]**3 / mu)
        h = min(h, tf - t, period / 100.0)
        while True:
            if not math.isfinite(h) or h <= 0 or t + h <= t:
                raise RuntimeError('Step size is too small to advance time')
            candidate, error = _next45(t, state, h, beta, mu)
            err_max = max(np.max(error), 1e-30)
            if not np.all(np.isfinite(candidate)) or not math.isfinite(err_max):
                raise RuntimeError('Non-finite state or error during integration')
            factor = min(5.0, max(0.2, 0.9 * (tol / err_max)**0.2))
            if err_max <= tol:
                break
            h *= factor
        t += h
        state = candidate
        if count == capacity:
            capacity *= 2
            new_times = np.empty(capacity)
            new_states = np.empty((3, capacity))
            new_times[:count] = times
            new_states[:, :count] = states
            times, states = new_times, new_states
        times[count] = t
        states[:, count] = state
        count += 1
        h = min(h * factor, period / 100.0)
    return times[:count].copy(), states[:, :count].copy()


def rk45_peters(Y0, ti, tf, h, tol, m1, m2, beta):
    """Integrate [a, e, M] with scalar absolute tolerance and an orbital cap.

    beta is passed explicitly so it can be supplied by the caller's model.
    Returns times and a (3, number_of_times) state array.
    """
    state = np.asarray(Y0, dtype=np.float64)
    if state.shape != (3,) or not np.all(np.isfinite(state)):
        raise ValueError('Y0 must contain three finite values [a, e, M]')
    if state[0] <= 0 or not 0 <= state[1] < 1:
        raise ValueError('Expected a > 0 and 0 <= e < 1')
    if not all(math.isfinite(v) for v in (ti, tf, h, tol, m1, m2, beta)):
        raise ValueError('Inputs must be finite')
    if tf < ti or h <= 0 or tol <= 0 or m1 <= 0 or m2 <= 0 or beta < 0:
        raise ValueError('Expected tf >= ti, positive h, tol, masses, and nonnegative beta')
    return _integrate(state.copy(), ti, tf, h, tol, m1 + m2, beta)

"""Independent linear KG check on the exact Q=0 periodic orbit."""
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq


def neutral_orbit(xi, density_ratio):
    ref = (1.5 / (1 - .75 / xi) if xi >= 10 else
           1.5 * np.sqrt(1 - 3 / (16 * xi)))
    target = ref * density_ratio
    def potential(u):
        return u*u - u**4/(2*xi) + u**6/(3*xi)
    def action(a):
        return 4/np.pi * quad(lambda u: np.sqrt(max(0., potential(a)-potential(u))), 0, a,
                              epsabs=1e-11)[0]
    amplitude = brentq(lambda a: action(a)-target, 1e-8, 5, xtol=1e-13)
    def rhs(t, z):
        u, v = z
        return v, -u + u**3/xi - u**5/xi
    def zero(t, z):
        return z[0]
    zero.terminal = True
    zero.direction = -1
    quarter = solve_ivp(rhs, (0, 10), (amplitude, 0), method="DOP853", events=zero,
                        rtol=2e-12, atol=2e-13).t_events[0][0]
    period = 4 * quarter
    orbit = solve_ivp(rhs, (0, period/2), (amplitude, 0), method="DOP853", dense_output=True,
                      rtol=2e-12, atol=2e-13).sol
    assert abs(orbit(period/2)[0] + amplitude) < 1e-10
    return period/2, orbit


def spectrum(xi, density_ratio, k):
    half, orbit = neutral_orbit(xi, density_ratio)
    k = np.asarray(k)
    cols = len(k)
    def rhs(t, y):
        w = orbit(t)[0]**2
        om2 = np.array([k*k+1+(-w+w*w)/xi, k*k+1+(-3*w+5*w*w)/xi])
        p, v = y.reshape(2, 2, 2, cols)
        return np.array([v, -om2[None, ...]*p]).ravel()
    y0 = np.zeros((2, 2, 2, cols))
    y0[0, 0] = 1
    y0[1, 1] = 1
    p, v = solve_ivp(rhs, (0, half), y0.ravel(), method="DOP853",
                     rtol=4e-11, atol=7e-12).y[:, -1].reshape(y0.shape)
    determinant_err = float(np.max(np.abs(p[0]*v[1] - p[1]*v[0] - 1)))
    assert determinant_err < 5e-9
    tr = np.abs(p[0] + v[1])/2
    gamma = np.where(tr-1 > 5e-10, np.arccosh(np.maximum(1, tr))/half, 0.)
    return gamma, determinant_err


def run():
    rows = []
    for xi in (100., 10., .5):
        for dens in (.5, .6, .7, .85, 1., 1.2):
            edge = min(.8, 4/np.sqrt(xi))
            low = np.linspace(0., edge, 141)
            high = np.linspace(max(.8, np.sqrt(3)-4/xi), np.sqrt(3)+min(2., 4/xi), 321)
            gam, err = spectrum(xi, dens, np.r_[low, high])
            data = dict(xi=xi, density_ratio=dens, determinant_error=err)
            for band, grid, g in (("low", low, gam[:, :len(low)]),
                                  ("high", high, gam[:, len(low):])):
                for channel, line in zip(("charge", "amplitude"), g):
                    m = int(np.argmax(line))
                    data[f"{band}_{channel}"] = {
                        "gamma_per_Mt": float(line[m]),
                        "k_over_M": float(grid[m]) if line[m] else None,
                        "search_window": [float(grid[0]), float(grid[-1])],
                    }
            rows.append(data)
    return rows

"""Stable baseline cumulative hazards, densities and derivatives on log time.

All families have a time-scale parameter exp(mu). Generalized gamma uses
Prentice (mu, log(sigma), Q), including negative Q and the log-normal limit.
Gompertz has positive shape: a proper increasing-hazard distribution, without
an unrequested cure fraction. Derivatives of gamma shapes use central differences;
time/scale and all predictor derivatives are analytic.
"""
import numpy as np
from scipy import special

FAMILIES = ('exponential', 'weibull', 'loglogistic', 'lognormal', 'gamma',
            'generalized_gamma', 'gompertz')
LOG2PI = np.log(2*np.pi)


def exp(value):
    return np.exp(np.clip(value, -700., 500.))


def _log_gamma_probability(shape, value, upper=True):
    probability = special.gammaincc(shape, value) if upper else special.gammainc(shape, value)
    with np.errstate(divide='ignore'):
        answer = np.log(probability)
    missing = ~np.isfinite(answer)
    if missing.any():
        x = np.maximum(value[missing], np.finfo(float).tiny)
        if upper:
            # Standard upper incomplete-gamma asymptotic expansion, only used
            # where the probability has already underflowed in the far tail.
            term = np.ones_like(x)
            total = term.copy()
            for j in range(1, 13):
                term *= (shape-j)/x
                total += term
            answer[missing] = (shape-1)*np.log(x)-x-special.gammaln(shape)+np.log(np.maximum(total, 1e-300))
        else:
            term = np.ones_like(x)
            total = term.copy()
            for j in range(1, 30):
                term *= x/(shape+j)
                total += term
            answer[missing] = shape*np.log(x)-x-special.gammaln(shape+1)+np.log(total)
    return np.minimum(answer, 0.)


def _values(family, z, theta):
    mu = theta[0]
    u = z-mu
    if family in ('exponential', 'weibull'):
        k = 1. if family == 'exponential' else np.exp(theta[1])
        v = k*u
        h = exp(v)
        return h, np.log(k)+v-z, k*h, np.full_like(z, k-1)
    if family == 'loglogistic':
        k = np.exp(theta[1])
        v = k*u
        h = np.logaddexp(0, v)
        p = special.expit(v)
        return h, np.log(k)+v-z-h, k*p, k*(1-p)-1
    if family == 'lognormal' or family == 'generalized_gamma' and abs(theta[2]) < 1e-5:
        sigma = np.exp(theta[1])
        w = u/sigma
        logsf = special.log_ndtr(-w)
        h = -logsf
        logpdf = -theta[1]-z-.5*LOG2PI-.5*w*w
        hz = exp(-.5*LOG2PI-.5*w*w-logsf)/sigma
        return h, logpdf+h, hz, -1-w/sigma+hz
    if family == 'gamma':
        a = np.exp(theta[1])
        x = exp(u)
        h = -_log_gamma_probability(a, x)
        logpdf = a*u-x-special.gammaln(a)-z
        hz = exp(logpdf+h+z)
        return h, logpdf+h, hz, a-1-x+hz
    if family == 'generalized_gamma':
        sigma, q = np.exp(theta[1]), theta[2]
        k = q**-2
        w = u/sigma
        v = q*w
        ev = exp(v)
        h = -_log_gamma_probability(k, k*ev, upper=q > 0)
        if k > 1e5:
            constant = -.5*LOG2PI-q*q/12+q**6/360
        else:
            constant = np.log(abs(q))+k*np.log(k)-k-special.gammaln(k)
        logpdf = constant-theta[1]-z-k*(np.expm1(np.clip(v, -700, 500))-v)
        hz = exp(logpdf+h+z)
        return h, logpdf+h, hz, -1-np.expm1(np.clip(v, -700, 500))/(q*sigma)+hz
    if family == 'gompertz':
        c = np.exp(theta[1])
        x = np.minimum(exp(u), 500.)
        h = c*np.expm1(x)
        return h, theta[1]-mu+x, c*x*np.exp(x), x
    raise ValueError(f'Unknown baseline family: {family}')


def baseline(family, log_time, theta, *, derivatives=True):
    z = np.asarray(log_time, float)
    theta = np.asarray(theta, float)
    h, logh, hz, loghz = _values(family, z, theta)
    if not derivatives:
        return h, logh, hz, loghz
    dh, dl = [-hz], [-1-loghz]
    if family == 'weibull':
        v = np.exp(theta[1])*(z-theta[0])
        dh.append(v*h)
        dl.append(1+v)
    elif family == 'loglogistic':
        v = np.exp(theta[1])*(z-theta[0])
        p = special.expit(v)
        dh.append(v*p)
        dl.append(1+v*(1-p))
    elif family == 'lognormal':
        w = (z-theta[0])/np.exp(theta[1])
        r = hz*np.exp(theta[1])
        dh.append(-w*r)
        dl.append(-1+w*w-w*r)
    elif family == 'gompertz':
        dh.append(h)
        dl.append(np.ones_like(z))
    elif family in ('gamma', 'generalized_gamma'):
        for j in range(1, len(theta)):
            step = 2e-5*max(1., abs(theta[j]))
            high, low = theta.copy(), theta.copy()
            high[j] += step
            low[j] -= step
            hp, lp, *_ = _values(family, z, high)
            hm, lm, *_ = _values(family, z, low)
            dh.append((hp-hm)/(2*step))
            dl.append((lp-lm)/(2*step))
    return h, logh, hz, loghz, np.column_stack(dh), np.column_stack(dl)


def initial(family, time, event):
    if family not in FAMILIES:
        raise ValueError(f'Unknown family: {family}')
    scale = np.sum(time)/max(1, np.sum(event))
    if family == 'exponential':
        return np.array([np.log(scale)])
    if family in ('weibull', 'loglogistic', 'gamma'):
        return np.array([np.log(scale), 0.])
    if family in ('lognormal', 'generalized_gamma'):
        base = [np.log(np.median(time)), np.log(.8)]
        return np.array(base+([.5] if family == 'generalized_gamma' else []))
    return np.array([np.log(scale*3), np.log(3.)])


def bounds(family):
    result = [(-10., 20.)]
    if family in ('weibull', 'loglogistic', 'gamma'):
        result.append((-4., 5.))
    elif family in ('lognormal', 'generalized_gamma'):
        result.append((-3., 3.))
        if family == 'generalized_gamma':
            result.append((-5., 5.))
    elif family == 'gompertz':
        result.append((-12., 12.))
    return result


def sample(family, theta, size, rng):
    """Continuous event times, before the diagnostic observation-day rounding."""
    scale = np.exp(theta[0])
    if family == 'exponential':
        return rng.exponential(scale, size)
    if family == 'weibull':
        return scale*rng.weibull(np.exp(theta[1]), size)
    if family == 'loglogistic':
        return scale*np.exp(rng.logistic(size=size)/np.exp(theta[1]))
    if family == 'lognormal':
        return rng.lognormal(theta[0], np.exp(theta[1]), size)
    if family == 'gamma':
        return rng.gamma(np.exp(theta[1]), scale, size)
    if family == 'gompertz':
        return scale*np.log1p(rng.exponential(size=size)/np.exp(theta[1]))
    if family == 'generalized_gamma':
        sigma, q = np.exp(theta[1]), theta[2]
        if abs(q) < 1e-5:
            return rng.lognormal(theta[0], sigma, size)
        k = q**-2
        return scale*exp(sigma*np.log(rng.gamma(k, 1., size)/k)/q)
    raise ValueError(f'Unknown family: {family}')

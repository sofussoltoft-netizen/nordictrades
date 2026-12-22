"""Kursdata som tabeller (tid x symbol) plus beregninger, der kun ser bagud i tiden."""
import numpy as np


class Market:
    """o,h,l,c,v: (T,N). sess: dagens nummer. mso: minutter fra åbning til barens slutning.
    mtc: minutter fra barens slutning til dagen lukker."""

    def __init__(self, name, syms, ts, o, h, l, c, v, sess, mso, mtc, days, tradable=None):
        self.name, self.syms, self.ts = name, list(syms), np.asarray(ts)
        self.o, self.h, self.l, self.c, self.v = o, h, l, c, v
        self.sess, self.mso, self.mtc, self.days = sess, mso, mtc, list(days)
        self.tradable = np.ones(len(syms), bool) if tradable is None else tradable
        first = np.r_[True, sess[1:] != sess[:-1]]
        self.start = np.maximum.accumulate(np.where(first, np.arange(len(ts)), 0))
        self._cache = {}

    def i(self, sym):
        return self.syms.index(sym)

    def cut(self, T):
        return Market(self.name, self.syms, self.ts[:T], self.o[:T], self.h[:T], self.l[:T], self.c[:T],
                      self.v[:T], self.sess[:T], self.mso[:T], self.mtc[:T], self.days, self.tradable)

    def memo(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    # --- dagens egne tal ---
    def day_open(self):
        return self.o[self.start]

    def day_ret(self):
        return self.c / self.day_open() - 1

    def prev_close(self):
        pc = np.full_like(self.c, np.nan)
        ok = self.start > 0
        pc[ok] = self.c[self.start[ok] - 1]
        return pc

    def vwap(self):
        def f():
            tp = (self.h + self.l + self.c) / 3
            pv, vv = np.cumsum(tp * self.v, 0), np.cumsum(self.v, 0)
            p0 = np.where((self.start > 0)[:, None], pv[self.start - 1], 0)
            v0 = np.where((self.start > 0)[:, None], vv[self.start - 1], 0)
            d = vv - v0
            return np.where(d > 0, (pv - p0) / np.where(d > 0, d, 1), self.c)
        return self.memo("vwap", f)

    def day_range(self, a, b):
        """Højeste/laveste i minutterne (a, b] efter åbning. NaN indtil b er nået."""
        def f():
            hi, lo = np.full_like(self.c, np.nan), np.full_like(self.c, np.nan)
            for s in np.unique(self.start):
                e = s + int(np.sum(self.start == s))
                m = self.mso[s:e]
                w = np.where((m > a) & (m <= b))[0]
                done = np.where(m >= b)[0]
                if len(w) and len(done):
                    hi[s + done[0]:e] = self.h[s + w].max(0)
                    lo[s + done[0]:e] = self.l[s + w].min(0)
            return hi, lo
        return self.memo(("range", a, b), f)

    def at(self, x, minute):
        """Værdien af x på minuttet 'minute' efter åbning, båret frem resten af dagen."""
        out = np.full_like(x, np.nan)
        for s in np.unique(self.start):
            e = s + int(np.sum(self.start == s))
            w = np.where(self.mso[s:e] >= minute)[0]
            if len(w):
                out[s + w[0]:e] = x[s + w[0]]
        return out

    def rel_volume(self, days=10):
        """Barens volumen ift. snittet på samme tidspunkt de foregående dage."""
        def f():
            out = np.full_like(self.v, np.nan)
            hist = {}
            for t in range(len(self.ts)):
                q = hist.setdefault(int(self.mso[t]), [])
                if len(q) >= 5:
                    m = np.mean(q[-days:], 0)
                    out[t] = np.where(m > 0, self.v[t] / np.where(m > 0, m, 1), np.nan)
                q.append(self.v[t])
            return out
        return self.memo(("rv", days), f)


def lag(x, n):
    out = np.full_like(x, np.nan, dtype=float)
    if n < len(x):
        out[n:] = x[:-n] if n else x
    return out


def ret(x, n):
    return x / lag(x, n) - 1


def ema(x, n):
    a, out = 2 / (n + 1), np.empty_like(x)
    out[0] = x[0]
    for t in range(1, len(x)):
        out[t] = a * x[t] + (1 - a) * out[t - 1]
    out[:n] = np.nan
    return out


def _roll(x, n, fn):
    out = np.full_like(x, np.nan)
    for a in range(n - 1, len(x), 4096):        # i bidder, så std ikke fylder hele hukommelsen
        b = min(a + 4096, len(x))
        out[a:b] = fn(np.lib.stride_tricks.sliding_window_view(x[a - n + 1:b], n, axis=0), -1)
    return out


def mean(x, n):
    return _roll(x, n, np.mean)


def std(x, n):
    return _roll(x, n, np.std)


def rmax(x, n):
    return _roll(x, n, np.max)


def rmin(x, n):
    return -rmax(-x, n)


def rsi(c, n):
    d = np.diff(c, axis=0, prepend=c[:1])
    up, dn = ema(np.maximum(d, 0), 2 * n - 1), ema(np.maximum(-d, 0), 2 * n - 1)
    return 100 * up / np.where(up + dn > 0, up + dn, np.nan)


def crossed_up(a, b):
    return (a > b) & (lag(a, 1) <= lag(b, 1))

"""Hvorfor afviger CAP 6. august? Markpris og handlet kurs minut for minut omkring udgangen, i procent af kursen ved indgangen."""
import time

from . import meldinger_ny as m

F = m.okx_futures(); n, _, _ = F["CAP"]; t = 1785981600 + 0
import calendar
t = calendar.timegm((2026, 8, 6, 1, 55, 0)); K = m.okx_kurs(n, t + 3300, t + 34200); p = next(x for x in K if x[0] >= t + 3660)[1]
d = m.hent(m.OKX + "market/history-candles", instId=n, bar="1m", after=(t + 33600) * 1000, limit=100)["data"]; H = {int(x[0]) // 1000: (float(x[4]), float(x[5])) for x in d}
d = m.hent(m.OKX + "market/history-candles", instId=n, bar="1m", after=(t + 4500) * 1000, limit=100)["data"]; H.update({int(x[0]) // 1000: (float(x[4]), float(x[5])) for x in d})
for u, a, b in K:
    if t + 3400 <= u <= t + 4200 or t + 31800 <= u <= t + 33300: print("KX", time.strftime("%H:%M", time.gmtime(u)), "mark %+.2f%% -> %+.2f%%" % (100 * a / p - 100, 100 * b / p - 100), "| handlet %+.2f%% antal %.0f" % (100 * H[u][0] / p - 100, H[u][1]) if u in H else "| -", flush=True)

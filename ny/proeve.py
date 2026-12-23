"""Kort prøve af den rettede udgave af de dybe bud på de rigtige bud, uden at gemme noget."""
import tempfile
import time
from pathlib import Path

from bots import revolutx_live as r

r.VARM, r.STOP = 150, 60
byd, set_, bedre = r.Dyb.byd, [0, 0], [0]


def med(self, t, M, trin, valgt, bid):
    for j, (_, bud) in self.bud.items():
        if bud[-1][1] > M[j] * (1 + r.rx.UDNYT):
            bedre[0] += bid[j] > bud[-1][1]
    byd(self, t, M, trin, valgt, bid)
    set_[0] = max(set_[0], len(self.bud)); set_[1] += 1


r.Dyb.byd = med
d = Path(tempfile.mkdtemp()); a = time.time()
r.main(9, d, dybe=True)
print("NP sekunder", round(time.time() - a), "| flest bud ad gangen", set_[0], "| gange kaldt", set_[1], "| gange hvor andre bød mere, da kursen faldt forbi os", bedre[0])
for f in sorted(d.iterdir()): print("NP", f.name, f.stat().st_size, "|", f.read_text().replace("\n", " / ")[:600])
print("NP side", {k: v for k, v in r.site_data("dybe", d).items() if k not in ("kurve", "seneste")})

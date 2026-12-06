"""charts.py — the Measured charts in the labs, drawn from the bench/*.csv files that
chainDump[] (dump.q) writes. Run from the repo root, after it:

    python3 charts.py            # writes measured/A1.svg … measured/C3.svg

Each SVG uses the page's CSS variables (--s0, --sig, --sh, --fg, --muted, --line, --sheet), so it
follows the document's light and dark themes. Needs numpy and pandas only."""
import numpy as np, pandas as pd, math, os
B = os.environ.get("BENCH", "bench")
F = 'font-family="Schibsted Grotesk,sans-serif"'
M = 'font-family="JetBrains Mono,monospace"'
C0, C1, C2, REF = "var(--s0)", "var(--sig)", "var(--sh)", "var(--muted)"   # blue / orange / teal
rd = lambda f: pd.read_csv(os.path.join(B, f))

def esc(s): return str(s).replace("&", "&amp;").replace("<", "&lt;")
def T(x, y, s, size=11, fill="var(--muted)", anchor="start", fam=F, extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" {fam} font-size="{size}" fill="{fill}" {extra}>{esc(s)}</text>'
HALO = 'stroke="var(--sheet)" stroke-width="3" paint-order="stroke"'

def fmt(v):
    a = abs(v)
    if a == 0: return "0"
    if a >= 1000: return f"{v:,.0f}"
    if a >= 10: return f"{v:.0f}"
    if a >= 1: return f"{v:.2f}".rstrip("0").rstrip(".")
    if a >= 0.01: return f"{v:.3f}".rstrip("0").rstrip(".")
    return f"{v:.1e}"

class Panel:
    """One plot area: scales, recessive grid, axes, title."""
    def __init__(s, x, y, w, h, xl, yl, title, xt=None, yt=None, xlab="", ylab="", logx=False, logy=False, xfmt=fmt, yfmt=fmt):
        s.x, s.y, s.w, s.h, s.xl, s.yl, s.logx, s.logy = x, y, w, h, xl, yl, logx, logy
        s.o = [T(x, y - 12, title, 12, "var(--fg)", extra='font-weight="600"')]
        for v in (yt if yt is not None else np.linspace(*yl, 5)):
            yy = s.sy(v)
            s.o.append(f'<line x1="{x}" x2="{x+w}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="var(--line)" stroke-width="1"/>')
            s.o.append(T(x - 6, yy + 3.5, yfmt(v), 10, anchor="end", fam=M))
        for v in (xt if xt is not None else np.linspace(*xl, 5)):
            s.o.append(T(s.sx(v), y + h + 15, xfmt(v), 10, anchor="middle", fam=M))
        s.o.append(f'<line x1="{x}" x2="{x+w}" y1="{y+h}" y2="{y+h}" stroke="var(--muted)" stroke-width="1"/>')
        if xlab: s.o.append(T(x + w / 2, y + h + 31, xlab, 10.5, anchor="middle"))
        if ylab: s.o.append(T(x - 46, y + h / 2, ylab, 10.5, anchor="middle", extra=f'transform="rotate(-90 {x-46} {y+h/2})"'))
    def sx(s, v):
        a, b = s.xl
        if s.logx: v, a, b = math.log10(v), math.log10(a), math.log10(b)
        return s.x + (min(max(v, a), b) - a) / (b - a) * s.w
    def sy(s, v):
        a, b = s.yl
        if s.logy: v, a, b = math.log10(max(v, 1e-12)), math.log10(a), math.log10(b)
        return s.y + s.h - (min(max(v, a), b) - a) / (b - a) * s.h
    def line(s, xs, ys, col, w=2, dash="", tip="", op=1):
        pts = " ".join(f"{s.sx(a):.1f},{s.sy(b):.1f}" for a, b in zip(xs, ys))
        d = f' stroke-dasharray="{dash}"' if dash else ""
        t = f"<title>{esc(tip)}</title>" if tip else ""
        s.o.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{w}" stroke-linejoin="round" stroke-opacity="{op}"{d}>{t}</polyline>')
    def band(s, xs, lo, hi, col, op=.18, tip=""):
        pts = [f"{s.sx(a):.1f},{s.sy(b):.1f}" for a, b in zip(xs, hi)] + [f"{s.sx(a):.1f},{s.sy(b):.1f}" for a, b in zip(xs[::-1], lo[::-1])]
        t = f"<title>{esc(tip)}</title>" if tip else ""
        s.o.append(f'<polygon points="{" ".join(pts)}" fill="{col}" fill-opacity="{op}" stroke="none">{t}</polygon>')
    def hline(s, v, col=REF, lab="", dash="4 3", right=True):
        yy = s.sy(v)
        s.o.append(f'<line x1="{s.x}" x2="{s.x+s.w}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{col}" stroke-width="1.2" stroke-dasharray="{dash}"/>')
        if lab: s.o.append(T(s.x + s.w - 4 if right else s.x + 4, yy - 5, lab, 10, "var(--fg)", "end" if right else "start", extra=HALO))
    def vline(s, v, col=REF, lab="", dash="4 3", top=0):
        xx = s.sx(v)
        s.o.append(f'<line x1="{xx:.1f}" x2="{xx:.1f}" y1="{s.y}" y2="{s.y+s.h}" stroke="{col}" stroke-width="1.2" stroke-dasharray="{dash}"/>')
        if lab: s.o.append(T(xx + 5, s.y + 10 + top, lab, 10, "var(--fg)", extra=HALO))
    def bars(s, x0s, x1s, ys, col, tips, op=1):
        for a, b, v, t in zip(x0s, x1s, ys, tips):
            X0, X1 = s.sx(a) + 1, s.sx(b) - 1
            Y = s.sy(v); H = s.y + s.h - Y
            if H <= 0: continue
            r = min(3, (X1 - X0) / 2, H)
            s.o.append(f'<path d="M{X0:.1f},{s.y+s.h:.1f} V{Y+r:.1f} Q{X0:.1f},{Y:.1f} {X0+r:.1f},{Y:.1f} H{X1-r:.1f} Q{X1:.1f},{Y:.1f} {X1:.1f},{Y+r:.1f} V{s.y+s.h:.1f}Z" fill="{col}" fill-opacity="{op}"><title>{esc(t)}</title></path>')
    def dot(s, x, y, col, tip="", r=4.5, op=1, ring=True):
        st = ' stroke="var(--sheet)" stroke-width="1.5"' if ring else ""
        t = f"<title>{esc(tip)}</title>" if tip else ""
        s.o.append(f'<circle cx="{s.sx(x):.1f}" cy="{s.sy(y):.1f}" r="{r}" fill="{col}" fill-opacity="{op}"{st}>{t}</circle>')
    def label(s, x, y, txt, col="var(--fg)", anchor="start", dx=6, dy=-6, size=10.5):
        s.o.append(T(s.sx(x) + dx, s.sy(y) + dy, txt, size, col, anchor, extra=HALO))
    def svg(s): return "".join(s.o)

def legend(x, y, items):
    o, cx = [], x
    for lab, col, dash in items:
        if dash == "dot":
            o.append(f'<circle cx="{cx+9}" cy="{y-4}" r="4" fill="{col}"/>')
        else:
            d = f' stroke-dasharray="{dash}"' if dash else ""
            o.append(f'<line x1="{cx}" x2="{cx+18}" y1="{y-4}" y2="{y-4}" stroke="{col}" stroke-width="2.5"{d}/>')
        o.append(T(cx + 24, y, lab, 10.5, "var(--fg)"))
        cx += 34 + 6.2 * len(lab)
    return "".join(o)

def svg(W, H, aria, parts):
    return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(aria)}">' + "".join(parts) + "</svg>"

# ───────────────────────── A1 ─────────────────────────
def a1():
    far = rd("a1_far.csv"); r = rd("a1_rho.csv")
    p = Panel(70, 40, 360, 220, (-3.5, 10.5), (-3.5, 10.5), "Twenty sweeps from (0, 10): the staircase", xt=[-2, 0, 2, 4, 6, 8, 10],
              yt=[-2, 0, 2, 4, 6, 8, 10], xlab="x", ylab="y")
    p.line([-3.5, 10.5], [-3.5, 10.5], REF, 1, dash="2 3", tip="the ridge x = y")
    for rho, col in [(0.9, C0), (0.99, C1)]:
        c = far[far.rho == rho].head(20)
        xs, ys = [0.0], [10.0]
        for a, b in zip(c.x, c.y):
            xs += [a, a]; ys += [ys[-1], b]
        p.line(xs, ys, col, 1.6, tip=f"ρ = {rho}: x moves along a row, then y along a column")
        p.dot(xs[-1], ys[-1], col, f"ρ = {rho}: after 20 sweeps ({xs[-1]:.2f}, {ys[-1]:.2f})", 4)
    p.dot(0, 10, "var(--fg)", "start (0, 10)", 4)
    p.label(0, 10, "start", dy=-8)
    c99 = far[far.rho == 0.99].head(20)
    p.label(c99.x.iloc[-1], c99.y.iloc[-1], "ρ = 0.99, sweep 20", C1, "start", 8, 4)
    p.label(0.3, 0.6, "ρ = 0.9 has arrived", C0, "start", 6, 18)
    q = Panel(560, 40, 380, 220, (-0.05, 1.05), (100, 30000), "ESS of x in 20,000 sweeps, by ρ", xt=[0, .5, .9, .99],
              yt=[100, 1000, 10000], logy=True, xlab="correlation ρ", ylab="ESS (log scale)",
              xfmt=lambda v: f"{v:g}", yfmt=lambda v: f"{v:,.0f}")
    q.line(r.rho, r.essTheory, REF, 1.4, dash="4 3", tip="theory n(1−ρ²)/(1+ρ²)")
    q.line(r.rho, r.essX, C0, 2.2, tip="Gibbs, measured")
    q.line(r.rho, r.essBlock, C1, 2.2, tip="both at once (exact draws)")
    for _, w in r.iterrows():
        q.dot(w.rho, w.essX, C0, f"ρ {w.rho}: Gibbs ESS {w.essX:,.0f} (theory {w.essTheory:,.0f}); lag-1 {w.lag1X:.3f} vs ρ² {w.lag1Theory:.3f}", 4)
        q.dot(w.rho, w.essBlock, C1, f"ρ {w.rho}: block ESS {w.essBlock:,.0f}", 4)
    q.label(0.99, 238, "238", C0, "end", -8, 4)
    return svg(980, 310, "Lab A1 measured. Left: from the start (0, 10), Gibbs moves in right-angled steps; with correlation 0.9 it reaches the bulk in a few sweeps, with 0.99 it is still far up the ridge after 20. Right: effective sample size of x in 20,000 sweeps falls from about 20,000 at rho 0 to 238 at rho 0.99, on the theoretical curve n(1−ρ²)/(1+ρ²); drawing both at once keeps about 20,000.",
               [p.svg(), q.svg(), legend(70, 302, [("ρ = 0.9", C0, ""), ("ρ = 0.99", C1, "")]),
                legend(560, 302, [("Gibbs", C0, ""), ("both at once", C1, ""), ("theory", REF, "4 3")])])

# ───────────────────────── A2 ─────────────────────────
def a2():
    a = rd("a2_acf.csv")
    p = Panel(70, 40, 380, 200, (1, 30), (-0.1, 1), "Autocorrelation of μ", xt=[1, 10, 20, 30], yt=[0, .25, .5, .75, 1], xlab="lag")
    p.hline(0, REF)
    p.line(a.lag[:30], a.muMH[:30], C1, 2, tip="Chapter One's MH on the same data")
    p.line(a.lag[:30], a.mu[:30], C0, 2.2, tip="Gibbs")
    p.label(3, a.muMH[2], "Chapter One's MH", C1, "start", 8, -4)
    p.label(10, a.mu[9], "Gibbs: no memory", C0, "start", 0, -10)
    q = Panel(590, 40, 350, 200, (0, 2), (0, 200000), "Effective draws of μ per second", xt=[], yt=[0, 50000, 100000, 150000, 200000],
              yfmt=lambda v: f"{v/1000:.0f}k")
    vals = [(0, 189407, C0, "Gibbs: 19,000 effective draws in 0.100 s"), (1, 41494, C1, "Chapter One MH: 4,420 in 0.107 s")]
    for i, v, c, t in vals:
        q.bars([i + .2], [i + .8], [v], c, [t])
        q.o.append(T(q.sx(i + .5), q.sy(v) - 6, f"{v/1000:.0f}k", 11, "var(--fg)", "middle", M))
    q.o.append(T(q.sx(.5), q.y + q.h + 16, "Gibbs", 11, "var(--fg)", "middle"))
    q.o.append(T(q.sx(1.5), q.y + q.h + 16, "Chapter One MH", 11, "var(--fg)", "middle"))
    return svg(980, 285, "Lab A2 measured. Left: the Gibbs chain for mu has no autocorrelation at any lag; Chapter One's Metropolis–Hastings chain on the same data starts near 0.6 and decays over about ten lags. Right: effective draws of mu per second, 189 thousand for Gibbs against 41 thousand for Metropolis–Hastings.",
               [p.svg(), q.svg()])

# ───────────────────────── A3 ─────────────────────────
def a3():
    d = rd("a3_draws.csv"); pth = rd("a3_path.csv"); r = rd("a3_rho.csv")
    p = Panel(70, 40, 360, 230, (0.35, 1.25), (-0.05, 0.75), "(β₁, β₂) at ρ = 0.95: the first 40 sweeps", xt=[.4, .6, .8, 1, 1.2],
              yt=[0, .2, .4, .6], xlab="β₁ (first factor)", ylab="β₂ (second factor)")
    for a_, b_ in zip(d.b1Block[:1200], d.b2Block[:1200]):
        p.dot(a_, b_, REF, "", 1.4, .35, False)
    xs, ys = [0.0], [0.0]
    for a_, b_ in zip(pth.b1Site[:40], pth.b2Site[:40]):
        xs += [a_, a_]; ys += [ys[-1], b_]
    p.line(xs[1:], ys[1:], C0, 1.4, tip="one at a time: β₁ then β₂, each given the other")
    p.line(list(pth.b1Block[:40]), list(pth.b2Block[:40]), C1, 1, op=.7, tip="block: both at once")
    p.dot(pth.b1Site[0], pth.b2Site[0], C0, f"one at a time, sweep 1: ({pth.b1Site[0]:.2f}, {pth.b2Site[0]:.2f})", 4)
    p.label(pth.b1Site[0], pth.b2Site[0], "sweep 1", C0, "start", 6, 12)
    p.label(0.98, 0.70, "grey: 1,200 posterior draws", REF, "end", 0, 0, 10)
    q = Panel(580, 40, 360, 230, (-0.05, 1.05), (50, 6000), "ESS of β₁ in 4,500 kept sweeps", xt=[0, .5, .9, .99],
              yt=[100, 1000, 4500], logy=True, xlab="correlation of the two factors", ylab="ESS (log scale)",
              xfmt=lambda v: f"{v:g}", yfmt=lambda v: f"{v:,.0f}")
    q.line(r.rho, r.essBlock, C1, 2.2, tip="block")
    q.line(r.rho, r.essSite, C0, 2.2, tip="one at a time")
    for _, w in r.iterrows():
        q.dot(w.rho, w.essSite, C0, f"ρ {w.rho}: one at a time ESS {w.essSite:,.0f}, lag-1 {w.lag1Site:.2f}, posterior corr(β₁,β₂) {w.postCorB1B2:.2f}", 4)
        q.dot(w.rho, w.essBlock, C1, f"ρ {w.rho}: block ESS {w.essBlock:,.0f}", 4)
    q.label(0.99, r.essSite.iloc[-1], f"{r.essSite.iloc[-1]:.0f}", C0, "end", -8, 4)
    return svg(980, 320, "Lab A3 measured. Left: at factor correlation 0.95 the posterior of the two betas is a narrow diagonal ridge; one-at-a-time Gibbs moves along it in small right-angled steps, block Gibbs jumps anywhere on it. Right: effective sample size of beta one stays near 4,500 for the block sampler at every correlation but falls to 71 for one-at-a-time at correlation 0.99.",
               [p.svg(), q.svg(), legend(70, 312, [("one at a time", C0, ""), ("block", C1, "")]),
                legend(580, 312, [("one at a time", C0, ""), ("block", C1, "")])])

# ───────────────────────── B1 ─────────────────────────
def b1():
    d = rd("b1_days.csv"); ln = rd("b1_lines.csv")
    p = Panel(70, 40, 380, 230, (-4, 4), (-16, 16), "Daily returns, % (1,000 days)", xt=[-4, -2, 0, 2, 4], yt=[-15, -10, -5, 0, 5, 10, 15],
              xlab="market, %", ylab="stock, %")
    for a_, b_, l_ in zip(d.rm * 100, d.ri * 100, d.lam):
        col = C1 if l_ < .3 else REF
        p.dot(a_, b_, col, f"market {a_:.2f}%, stock {b_:.2f}%, weight λ {l_:.2f}", 2.2 if l_ >= .3 else 3.2, .55 if l_ >= .3 else .95, False)
    for m, col, dash, nm in [("ols", REF, "5 3", "least squares"), ("posterior", C0, "", "Student-t, by Gibbs")]:
        w = ln[ln.method == m].iloc[0]
        p.line([-4, 4], [100 * w.alpha + w.beta * -4, 100 * w.alpha + w.beta * 4], col, 2, dash, tip=f"{nm}: β {w.beta:.3f}")
    q = Panel(580, 40, 360, 230, (0, 15), (0, 2.2), "Each day's weight λ against its residual", xt=[0, 5, 10, 15],
              yt=[0, .5, 1, 1.5, 2], xlab="|residual|, %", ylab="posterior mean λ")
    for e_, l_ in zip(d.e.abs() * 100, d.lam):
        q.dot(e_, l_, C1 if l_ < .3 else C0, f"|e| {e_:.2f}%: λ {l_:.2f}", 2.2, .7, False)
    q.hline(1, REF, "λ = 1: a normal day")
    big = d.loc[d.e.abs().idxmax()]
    q.label(abs(big.e) * 100, big.lam, f"day {int(big.day)}: −{abs(big.e)*100:.1f}%, λ {big.lam:.2f}", "var(--fg)", "end", -6, -10)
    return svg(980, 320, "Lab B1 measured. Left: 1,000 days of stock against market returns with fat-tailed noise; the least-squares and Student-t lines nearly overlap, beta 1.247 against 1.234, but the Student-t interval is 28 percent narrower. Days given weight under 0.3 are in orange. Right: each day's posterior mean weight lambda falls as its residual grows; the worst day, a 14.3 percent miss, gets weight 0.02.",
               [p.svg(), q.svg(), legend(70, 312, [("least squares", REF, "5 3"), ("Student-t by Gibbs", C0, ""), ("λ < 0.3", C1, "dot")])])

# ───────────────────────── B2 ─────────────────────────
def b2():
    a = rd("b2_acf.csv"); c = rd("b2_compare.csv")
    nm = {"singleSite": "single-site", "kscBlock": "KSC block", "kscCollapsed": "KSC collapsed"}
    cols = {"singleSite": C0, "kscBlock": C2, "kscCollapsed": C1}
    p = Panel(70, 40, 330, 210, (1, 200), (-0.1, 1), "Autocorrelation of σ_η", xt=[1, 50, 100, 150, 200], yt=[0, .25, .5, .75, 1],
              xlab="lag (sweeps)")
    p.hline(0, REF)
    for k in ["singleSite", "kscBlock", "kscCollapsed"]:
        p.line(a.lag, a[k], cols[k], 2, tip=nm[k])
    p.o.append(T(p.x + p.w, p.y + p.h + 44, "single-site keeps 1 sweep in 1; KSC keeps 1 in 1 too, 5,000 sweeps", 9.5, REF, "end"))
    q = Panel(510, 40, 190, 210, (0, 3), (0, 25), "ESS of σ_η per 1,000 sweeps", xt=[], yt=[0, 5, 10, 15, 20, 25])
    r_ = Panel(780, 40, 190, 210, (0, 3), (0, 50), "ESS of σ_η per second", xt=[], yt=[0, 10, 20, 30, 40, 50])
    for i, k in enumerate(["singleSite", "kscBlock", "kscCollapsed"]):
        w = c[c.sampler == k].iloc[0]
        q.bars([i + .15], [i + .85], [w.essSigmaPer1k], cols[k], [f"{nm[k]}: {w.essSigmaPer1k:.1f} per 1,000 sweeps"])
        q.o.append(T(q.sx(i + .5), q.sy(w.essSigmaPer1k) - 6, f"{w.essSigmaPer1k:.1f}", 10.5, "var(--fg)", "middle", M))
        r_.bars([i + .15], [i + .85], [w.essSigmaPerSec], cols[k], [f"{nm[k]}: {w.essSigmaPerSec:.1f} per second ({w.seconds:.1f} s run)"])
        r_.o.append(T(r_.sx(i + .5), r_.sy(w.essSigmaPerSec) - 6, f"{w.essSigmaPerSec:.1f}", 10.5, "var(--fg)", "middle", M))
    p.o = [o for o in p.o if "single-site keeps" not in o]
    return svg(990, 300, "Labs B2 and B3 measured. Left: autocorrelation of sigma eta decays slowest for the single-site sampler, faster for the Kim–Shephard–Chib block sampler, fastest for the collapsed version. Middle: effective draws of sigma eta per 1,000 sweeps, 3.1, 10.2 and 23.5. Right: per second the order reverses, 46.4 for single-site against 4.3 and 3.5, because q runs the single-site sweep as two vector operations and the others as scans.",
               [p.svg(), q.svg(), r_.svg(), legend(70, 292, [(nm[k], cols[k], "") for k in ["singleSite", "kscBlock", "kscCollapsed"]])])

# ───────────────────────── B3 ─────────────────────────
def b3():
    d = rd("b3_path.csv"); v = rd("b3_var99.csv").var99.values
    t = d.t.values; s = lambda h: np.exp(h / 2)
    p = Panel(70, 40, 560, 230, (0, 1500), (0, 4.5), "Daily volatility, %: the path, sampled", xt=[0, 300, 600, 900, 1200, 1500],
              yt=[0, 1, 2, 3, 4], xlab="day")
    for a_, b_ in zip(t[::2], np.abs(d.y.values[::2])):
        p.dot(a_, b_, REF, "", 1.1, .35, False)
    p.band(t, s(d.hQ05.values), s(d.hQ95.values), C0, .22, "90% band, KSC collapsed")
    p.line(t, s(d.hTrue.values), C1, 1.3, tip="true e^(h/2)")
    p.line(t, s(d.hMean.values), C0, 1.6, tip="posterior mean of e^(h/2), from the mean of h")
    p.label(60, 4.2, "grey: |return| each day", REF, "start", 0, 0, 10)
    lo, med, hi = np.quantile(v, [.05, .5, .95])
    q = Panel(720, 40, 230, 230, (0.5, 4), (0, .3), "Tomorrow's 99% VaR, %", xt=[1, 2, 3, 4], yt=[0, .1, .2, .3],
              xlab="one-day VaR, %", yfmt=lambda x: f"{x:.0%}")
    c_, e_ = np.histogram(v, bins=np.arange(0.5, 4.01, 0.125)); c_ = c_ / c_.sum()
    q.bars(e_[:-1], e_[1:], c_, C0, [f"{a:.2f}–{b:.2f}%: {x:.1%}" for a, b, x in zip(e_[:-1], e_[1:], c_)], .85)
    q.vline(med, "var(--fg)", f"median {med:.2f}", "")
    q.vline(lo, REF, f"{lo:.2f}", "3 3", 16); q.vline(hi, REF, f"{hi:.2f}", "3 3", 16)
    return svg(980, 320, f"Lab B3 measured. Left: 1,500 days of simulated returns; the posterior mean volatility path and its 90 percent band track the true volatility. Right: the posterior of tomorrow's one-day 99 percent VaR, median {med:.2f} percent with a 90 percent band from {lo:.2f} to {hi:.2f}.",
               [p.svg(), q.svg(), legend(70, 312, [("true", C1, ""), ("posterior mean", C0, ""), ("90% band", C0, "dot")])])

# ───────────────────────── C1 ─────────────────────────
def c1():
    m = rd("c1_mix.csv")
    p = Panel(70, 40, 380, 210, (0.2, 5), (0, 1100), "ESS of c per 1,000 sweeps, by spread ÷ noise", xt=[.25, .5, 1, 2, 4], logx=True,
              yt=[0, 250, 500, 750, 1000], xlab="c ÷ σᵤ (log scale)", xfmt=lambda v: f"{v:g}")
    p.line(m.ratio, m.essPer1k, C0, 2.2, tip="ESS of c")
    for _, w in m.iterrows():
        p.dot(w.ratio, w.essPer1k, C0, f"c/σᵤ {w.ratio:g}: ESS {w.essPer1k:.0f} per 1,000, lag-1 {w.lag1:.2f}", 4.5)
        p.label(w.ratio, w.essPer1k, f"{w.essPer1k:.0f}", "var(--fg)", "middle", 0, -10)
    q = Panel(580, 40, 360, 210, (0.2, 5), (0.5, 1), "Trade signs classified correctly", xt=[.25, .5, 1, 2, 4], logx=True,
              yt=[.5, .6, .7, .8, .9, 1], xlab="c ÷ σᵤ (log scale)", xfmt=lambda v: f"{v:g}", yfmt=lambda v: f"{v:.0%}")
    q.line(m.ratio, m.signsRight, C1, 2.2)
    for _, w in m.iterrows():
        q.dot(w.ratio, w.signsRight, C1, f"c/σᵤ {w.ratio:g}: {w.signsRight:.1%} of signs right; c {w.postMean:.4f} vs true {w.c:g}", 4.5)
    q.hline(.5, REF, "a coin")
    return svg(980, 295, "Lab C1 measured. Left: effective draws of the half-spread c per 1,000 sweeps rise from 59 when the spread is a quarter of the price noise to the full 1,000 when it is four times it. Right: the share of trade signs classified correctly rises from 63 percent to 98 percent over the same range.",
               [p.svg(), q.svg()])

# ───────────────────────── C2 ─────────────────────────
def c2():
    c = rd("c2_curve.csv"); a = rd("c2_acf.csv")
    raw = [0.5951009, 0.412037, 0.2659236, 0.1287129, 0.06296852, 0.03506098]   # gibbsData.txt: raw fill rate by ticks
    p = Panel(70, 40, 400, 220, (-0.3, 5.3), (0, .7), "P(fill) by distance from the touch", xt=list(range(6)), yt=[0, .1, .2, .3, .4, .5, .6, .7],
              xlab="ticks from the touch (queue 7.4 lots, balanced book)", yfmt=lambda v: f"{v:.0%}")
    p.band(c.ticks.values, c.q05.values, c.q95.values, C0, .22, "90% band")
    p.line(c.ticks, c.truth, C1, 1.6, "5 3", "truth")
    p.line(c.ticks, c.pMean, C0, 2.2, tip="posterior mean")
    for i, r_ in enumerate(raw):
        p.dot(i, r_, REF, f"{i} ticks: raw fill rate {r_:.1%} (all queues and books)", 3.5)
    for _, w in c.iterrows():
        p.dot(w.ticks, w.pMean, C0, f"{int(w.ticks)} ticks: {w.pMean:.1%} [{w.q05:.1%}, {w.q95:.1%}]; truth {w.truth:.1%}", 3.5)
    q = Panel(590, 40, 350, 220, (1, 30), (-0.1, 1), "Autocorrelation of each coefficient", xt=[1, 10, 20, 30], yt=[0, .25, .5, .75, 1], xlab="lag")
    q.hline(0, REF)
    for k, col, dash in [("const", C0, ""), ("ticks", C1, ""), ("logQueue", C2, ""), ("imbalance", REF, "4 3")]:
        q.line(a.lag[:30], a[k][:30], col, 2, dash, tip=k)
    return svg(980, 310, "Lab C2 measured. Left: posterior probability that a child limit order fills within its minute, by ticks from the touch, with a 90 percent band, against the truth and the raw fill rates. Right: the coefficients' chains have lag-one autocorrelation 0.58 to 0.70, gone by lag ten.",
               [p.svg(), q.svg(), legend(70, 302, [("posterior mean", C0, ""), ("truth", C1, "5 3"), ("raw rate", REF, "dot")]),
                legend(590, 302, [("const", C0, ""), ("ticks", C1, ""), ("queue", C2, ""), ("imbalance", REF, "4 3")])])

# ───────────────────────── C3 ─────────────────────────
def c3():
    n = rd("c3_counts.csv"); t = rd("c3_tau.csv")
    p = Panel(70, 40, 540, 220, (0, 391), (0, 65), "Trades per minute, one session", xt=[1, 60, 120, 180, 240, 300, 360, 390],
              yt=[0, 20, 40, 60], xlab="minute of the session")
    p.bars(n.minute - .5, n.minute + .5, n.trades, REF, [f"minute {m}: {k} trades" for m, k in zip(n.minute, n.trades)], .55)
    p.line([1, 232.5], [35.06, 35.06], C0, 2, tip="λ₁ 35.06")
    p.line([232.5, 390], [41.08, 41.08], C0, 2, tip="λ₂ 41.08")
    p.vline(231, C1, "true change, minute 231", "4 3")
    q = Panel(700, 40, 250, 220, (215, 255), (0, .12), "Posterior of τ", xt=[220, 230, 240, 250], yt=[0, .04, .08, .12],
              xlab="minute", yfmt=lambda v: f"{v:.0%}")
    w = t[(t.tau >= 215) & (t.tau <= 255)]
    q.bars(w.tau - .5, w.tau + .5, w.gibbs, C0, [f"τ = {a}: Gibbs {g:.2%}, exact {e:.2%}" for a, g, e in zip(w.tau, w.gibbs, w.p)], .8)
    q.line(w.tau, w.p, C1, 1.6, tip="exact posterior (λ integrated out)")
    return svg(990, 310, "Lab C3 measured. Left: 390 minutes of trade counts with the two posterior mean rates, 35.06 before and 41.08 after; the true change is at minute 231. Right: the posterior of the change minute from Gibbs, as bars, against the exact posterior as a line; both peak at 231 and differ by a total variation distance of 0.016.",
               [p.svg(), q.svg(), legend(700, 302, [("Gibbs", C0, "dot"), ("exact", C1, "")])])

# ───────────────────────── D (interval rows) ─────────────────────────
def rows(title, names, ns, raw, post, lo, hi, truth, xl, xt, xlab, xf, W=980, aria="", note=""):
    k = len(names); top = 46; rh = 36; h = rh * k
    p = Panel(190, top, 560, h, xl, (0, k), title, xt=xt, yt=[], xlab=xlab, xfmt=xf)
    p.o = [o for o in p.o if 'text-anchor="end"' not in o]
    for i in range(k):
        y = k - i - .5
        p.o.append(T(p.x - 12, p.sy(y) - 1, f"{names[i]}", 11.5, "var(--fg)", "end", extra='font-weight="600"'))
        p.o.append(T(p.x - 12, p.sy(y) + 11, f"n {ns[i]:,}", 9.5, "var(--muted)", "end"))
        yy = p.sy(y)
        p.o.append(f'<line x1="{p.sx(lo[i]):.1f}" x2="{p.sx(hi[i]):.1f}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="var(--s0)" stroke-width="6" stroke-opacity=".28" stroke-linecap="round"><title>90% band {xf(lo[i])} to {xf(hi[i])}</title></line>')
        if raw[i] == raw[i]:
            a, b = sorted([p.sx(raw[i]), p.sx(post[i])])
            p.o.append(f'<line x1="{a:.1f}" x2="{b:.1f}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="var(--muted)" stroke-width="1" stroke-dasharray="2 2"/>')
            p.dot(raw[i], y, REF, f"{names[i]}: raw {xf(raw[i])}", 4)
        if truth is not None:
            tx = p.sx(truth[i]); p.o.append(f'<line x1="{tx:.1f}" x2="{tx:.1f}" y1="{yy-9:.1f}" y2="{yy+9:.1f}" stroke="var(--sig)" stroke-width="2.2"><title>truth {xf(truth[i])}</title></line>')
        p.dot(post[i], y, C0, f"{names[i]}: posterior {xf(post[i])} [{xf(lo[i])}, {xf(hi[i])}]", 5)
    items = [("raw", REF, "dot"), ("posterior mean, 90% band", C0, "dot")] + ([("truth", C1, "")] if truth is not None else [])
    H = top + h + 70
    return p, H, items

def d1():
    t = rd("d1_algos.csv")
    p, H, it = rows("Arrival slippage by algo, bps (+ = favourable)", list(t.algo), list(t.n), list(t.raw), list(t.post), list(t.q05), list(t.q95),
                    [-3, -4, -6, -1], (-9, 1), [-8, -6, -4, -2, 0], "mean slipBps", lambda v: f"{v:.1f}")
    for i, (a, pb) in enumerate(zip(t.algo, t.pBest)):
        p.o.append(T(p.x + p.w + 16, p.sy(len(t) - i - .5) + 4, f"P(cheapest) {pb:.2f}", 11, "var(--fg)", "start"))
    return svg(980, H, "Lab D1 measured. Raw and posterior mean arrival slippage for four algos with 400, 200, 60 and 10 parents. The 60-parent POV algo's raw minus 7.5 bps is pulled to minus 4.7; the 10-parent IS algo keeps a wide band and a 0.40 probability of being cheapest.",
               [p.svg(), legend(190, H - 10, it)])

def d2():
    t = rd("d2_shrunk.csv"); order = list(t[t.horizonSec == 60].sort_values("n", ascending=False).sym)
    ns = dict(zip(t[t.horizonSec == 60].sym, t[t.horizonSec == 60].n))
    k = len(order); top = 50; rh = 30; h = rh * k; o = []
    for i, s_ in enumerate(order):
        y = top + (i + .5) * rh
        o.append(T(118, y - 1, s_, 11.5, "var(--fg)", "end", extra='font-weight="600"'))
        o.append(T(118, y + 11, f"n {ns[s_]:,}", 9.5, "var(--muted)", "end"))
    for c, (hs, xl, xt, nm) in enumerate([(1, (-1.5, 2.5), [-1, 0, 1, 2], "1 second"), (10, (-4, 5), [-4, 0, 4], "10 seconds"), (60, (-12, 12), [-10, 0, 10], "1 minute")]):
        u = t[t.horizonSec == hs].set_index("sym").loc[order]
        p = Panel(140 + c * 285, top, 245, h, xl, (0, k), f"Markout at {nm}, bps", xt=xt, yt=[], xfmt=lambda v: f"{v:g}")
        p.o = [x for x in p.o if 'text-anchor="end"' not in x]
        p.vline(0, "var(--line)", "", "")
        for i, (s_, w) in enumerate(u.iterrows()):
            yv = k - i - .5; yy = p.sy(yv)
            p.o.append(f'<line x1="{p.sx(w.lo):.1f}" x2="{p.sx(w.hi):.1f}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="var(--s0)" stroke-width="6" stroke-opacity=".28" stroke-linecap="round"><title>{s_}, {nm}: 90% band {w.lo:.2f} to {w.hi:.2f}</title></line>')
            a_, b_ = sorted([p.sx(w.ybar), p.sx(w.post)])
            p.o.append(f'<line x1="{a_:.1f}" x2="{b_:.1f}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="var(--muted)" stroke-width="1" stroke-dasharray="2 2"/>')
            p.dot(w.ybar, yv, REF, f"{s_}, {nm}: raw {w.ybar:.2f} (se {w.se:.2f})", 3.5)
            p.dot(w.post, yv, C0, f"{s_}, {nm}: posterior {w.post:.2f} [{w.lo:.2f}, {w.hi:.2f}]", 4.5)
        o.append(p.svg())
    H = top + h + 60
    return svg(980, H, "Lab D2 measured. Markouts for twelve symbols at one second, ten seconds and one minute: raw mean and shrunk posterior with a 90 percent band. Shrinkage grows with the horizon as the noise grows; busy names barely move at any horizon, thin ones such as F, SIRI and GME are pulled towards the pool, most at one minute.",
               o + [legend(140, H - 10, [("raw", REF, "dot"), ("posterior mean, 90% band", C0, "dot")])])

def d3():
    t = rd("d3_venues.csv")
    p, H, it = rows("P(fill) at the touch by venue, 7.4-lot queue, balanced book", list(t.venue), list(t.n), list(t.rawTouch), list(t.post), list(t.q05), list(t.q95),
                    list(t.truth), (0, 1), [0, .25, .5, .75, 1], "probability of a fill within the minute", lambda v: f"{v:.0%}", W=980)
    q = Panel(840, 46, 120, 36 * len(t), (0, 1400), (0, 4), "ESS of 5,000", xt=[0, 1400], yt=[], xfmt=lambda v: f"{v:,.0f}")
    q.o = [o for o in q.o if 'text-anchor="end"' not in o]
    ce = rd("d3_centring.csv"); lab = {"ticks": "ticks", "logQueue": "queue", "imbalance": "imbal.", "alphaARCA": "α ARCA"}
    for i, (nm, u, c) in enumerate(zip([lab[x] for x in ce.param], ce.essUncentred.round().astype(int), ce.essCentred.round().astype(int))):
        y = 4 - i - .5; yy = q.sy(y)
        q.o.append(T(q.x - 6, yy + 4, nm, 10, "var(--fg)", "end"))
        q.o.append(f'<rect x="{q.x}" y="{yy-9:.1f}" width="{q.sx(c)-q.x:.1f}" height="7" fill="var(--s0)"><title>{nm}: centred ESS {c}</title></rect>')
        q.o.append(f'<rect x="{q.x}" y="{yy+1:.1f}" width="{q.sx(u)-q.x:.1f}" height="7" fill="var(--muted)"><title>{nm}: uncentred ESS {u}</title></rect>')
    return svg(980, H, "Lab D3 measured. Posterior probability of a fill at the touch for eight venues, against the raw rate at the touch and the truth; thin venues with raw 0 and 1 are pulled to about 0.50 and 0.67. Right: centring the covariates raises the ESS of the queue coefficient from 133 to 1,356 and of ARCA's level from 121 to 1,004.",
               [p.svg(), q.svg(), legend(190, H - 10, it + [("centred ESS", C0, ""), ("uncentred", REF, "")])])

if __name__ == "__main__":
    os.makedirs("measured", exist_ok=True)
    for nm, f in [("A1", a1), ("A2", a2), ("A3", a3), ("B1", b1), ("B2", b2), ("B3", b3), ("C1", c1), ("C2", c2), ("C3", c3), ("D1", d1), ("D2", d2), ("D3", d3)]:
        open(f"measured/{nm}.svg", "w").write(f())
        print("wrote measured/" + nm + ".svg")

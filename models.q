if[not `gb in key `; system"l gibbs.q"];                                      / models need the .gb engine (it loads .mc)
/ models.q — Chapter Two's labs: synthetic data (.sim) and, for each model, its full conditionals and one sweep.
/ A sweep maps a state (a dictionary) to the next one; .gb.chain runs it. Data come first in every
/ argument list and the state last, so a sweep with its data supplied is a projection of one argument.

/ ======================= synthetic data =======================
.sim.norm:{[n;mu;s] mu+s*.mc.nrm n}
.sim.tn:{[N;v] z:.mc.nrm N; g:(N;v)#.mc.nrm N*v; z%sqrt (sum each g*g)%v}      / Student-t, v df (integer)

/ ======================= A1 · two coordinates =======================
/ (x, y) ~ N(0, [1 ρ; ρ 1]).   x | y ~ N(ρy, 1−ρ²),   y | x ~ N(ρx, 1−ρ²).
/ gibbsz takes its normals as an n×2 matrix, so the PyKX check can feed NumPy the same ones.
.bv.gibbsz:{[r;th0;Z] {[r;th;z] sd:sqrt 1-r*r; x:(r*th 1)+sd*z 0; (x;(r*x)+sd*z 1)}[r]\[th0;Z]}
.bv.gibbs:{[r;th0;n] .bv.gibbsz[r;th0;(n;2)#.mc.nrm 2*n]}
.bv.exact:{[r;n] x:.mc.nrm n; flip (x;(r*x)+(sqrt 1-r*r)*.mc.nrm n)}            / both at once: the block "sampler"

/ ======================= A2 · normal returns, μ and σ² =======================
/ y_t ~ N(μ, σ²), prior p(μ, σ²) ∝ 1/σ²: Chapter One's flat prior on μ and on log σ.
/ μ | σ², y ~ N(ȳ, σ²/n)        σ² | μ, y ~ IG(n/2, Σ(y−μ)²/2)
.nm.step:{[y;s] n:count y; mu:(avg y)+(sqrt s[`s2]%n)*first .mc.nrm 1; e:y-mu;
  `mu`s2!(mu;.gb.ig[.5*n;.5*e wsum e])}
/ the same posterior in closed form: μ | y ~ t_(n−1)(ȳ, s²/n),  σ² | y ~ IG((n−1)/2, (n−1)s²/2)
.nm.closed:{[y] n:count y; sq:n*var y;
  `muMean`muSd`s2Mean`s2Sd!(avg y;sqrt sq%n*n-3;sq%n-3;(sq%n-3)%sqrt .5*n-5)}

/ ======================= A3 · regression, block or one at a time =======================
/ y = Xβ + e, e ~ N(0, σ²I), flat prior on β, p(σ²) ∝ 1/σ². A sweep needs only X'X, X'y, y'y and n.
.sim.reg:{[n;rho;b;s] z1:.mc.nrm n; z2:(rho*z1)+(sqrt 1-rho*rho)*.mc.nrm n;   / two factors, correlation ρ
  X:1f,'0.01*flip (z1;z2); `X`y!(X;(X mmu b)+s*.mc.nrm n)}
.reg.suff:{[X;y] A:flip[X] mmu X; Ai:inv A; Xy:flip[X] mmu y;
  `A`Xy`yy`n`bhat`L!(A;Xy;y wsum y;count y;Ai mmu Xy;.mc.chol Ai)}
.reg.ee:{[S;b] S[`yy]-(2*b wsum S`Xy)-b wsum S[`A] mmu b}                     / e'e at β, without the n rows
.reg.s2:{[S;b] .gb.ig[.5*S`n;.5*.reg.ee[S;b]]}                                 / σ² | β ~ IG(n/2, e'e/2)
/ block: β | σ² ~ N(β̂, σ²(X'X)⁻¹), every coefficient at once
.reg.block:{[S;s] b:.gb.mvn[S`bhat;(sqrt s`s2)*S`L]; `b`s2!(b;.reg.s2[S;b])}
/ one at a time: β_j | β_−j, σ² ~ N((x_j'y − Σ_(l≠j) A_jl β_l)/A_jj, σ²/A_jj)
.reg.site1:{[S;s2;b;j] A:S`A; m:(S[`Xy]j)-(A[j] wsum b)-A[j;j]*b j;
  @[b;j;:;(m%A[j;j])+(sqrt s2%A[j;j])*first .mc.nrm 1]}
.reg.site:{[S;s] b:.reg.site1[S;s`s2]/[s`b;til count s`b]; `b`s2!(b;.reg.s2[S;b])}

/ ======================= B1 · fat tails, by augmentation =======================
/ y = Xβ + e, e_i ~ t_ν(0, σ²), written as e_i | λ_i ~ N(0, σ²/λ_i) with λ_i ~ Gamma(ν/2, rate ν/2).
/ β | λ, σ²   ~ N((X'ΛX)⁻¹X'Λy, σ²(X'ΛX)⁻¹)        weighted least squares, plus noise
/ σ² | β, λ   ~ IG(n/2, Σλ_i e_i²/2)
/ λ_i | β, σ², ν ~ Gamma((ν+1)/2, rate (ν + e_i²/σ²)/2)   one vector draw: the shape is common
/ ν | λ       no standard family: one Metropolis step on u = log(ν−2). Prior ν−2 ~ Exponential(0.1).
.sim.capmT:{[n;a;b;s;v] rm:0.0003+0.011*.mc.nrm n; `X`y!(1f,'rm;a+(b*rm)+s*.sim.tn[n;v])}
.tr.lnu:{[lam;v] n:count lam; h:.5*v;                                          / log p(ν | λ) + log prior, up to a constant
  (n*(h*log h)-.mc.lgam h)+((h-1)*sum log lam)-(h*sum lam)+.1*v-2}
.tr.step:{[X;y;sc;s]
  lam:s`lam; v:s`v; n:count y;
  W:X*lam; Ai:inv flip[X] mmu W;                                               / (X'ΛX)⁻¹
  b:.gb.mvn[Ai mmu flip[W] mmu y;(sqrt s`s2)*.mc.chol Ai];
  e:y-X mmu b; s2:.gb.ig[.5*n;.5*lam wsum e*e];
  lam:.gb.gam[n;.5*v+1]%.5*v+(e*e)%s2;                                         / gamma(shape, rate) = G/rate
  u:log v-2; up:u+sc*first .mc.nrm 1; vp:2+exp up;                             / the Metropolis step: + u is the Jacobian
  ok:(log 1-first 1?1f)<(.tr.lnu[lam;vp]+up)-.tr.lnu[lam;v]+u;
  `b`s2`lam`v`acc!(b;s2;lam;$[ok;vp;v];s[`acc]+ok)}
.tr.init:{[X;y] b:inv[flip[X] mmu X] mmu flip[X] mmu y; e:y-X mmu b;
  `b`s2`lam`v`acc!(b;var e;(count y)#1f;5f;0)}

/ ======================= B2–B3 · stochastic volatility =======================
/ y_t = e^(h_t/2) ε_t,  h_t = μ + φ(h_(t−1) − μ) + σ η_t,  h_1 ~ N(μ, σ²/(1−φ²)).  y in % a day.
/ Priors: μ ~ N(0, 10²),  φ uniform on (−1, 1),  σ² ~ IG(2.5, 0.025).
.sim.sv:{[T;mu;phi;s] h0:mu+(s%sqrt 1-phi*phi)*first .mc.nrm 1;
  h:h0,{[mu;phi;s;h;z] mu+(phi*h-mu)+s*z}[mu;phi;s]\[h0;.mc.nrm T-1];
  `h`y!(h;(exp .5*h)*.mc.nrm T)}

/ the parameters given the path h — the same three conditionals for every SV sampler below
.svm.par:{[h;s] mu:s`mu; phi:s`phi; s2:s`s2; T:count h;
  / φ: propose from the AR(1) regression's normal, N(φ̂, σ²/Σx²); keep with the ratio of what that
  / normal leaves out, √(1−φ²) exp(−(1−φ²)(h_1−μ)²/2σ²). An independence step inside Gibbs.
  x:-1_h-mu; z:1_h-mu; sxx:x wsum x; ph:(x wsum z)%sxx;
  pp:ph+(sqrt s2%sxx)*first .mc.nrm 1;
  g:{[s2;h1;p] $[1<=abs p; -0w; (.5*log 1-p*p)-.5*(1-p*p)*h1*h1%s2]}[s2;h[0]-mu];
  phi:$[(log 1-first 1?1f)<(g pp)-g phi; pp; phi];
  / μ | φ, σ², h: normal
  P:(((1-phi*phi)+(T-1)*(1-phi)*1-phi)%s2)+1%100f;
  num:(((1-phi*phi)*h 0)+(1-phi)*sum (1_h)-phi*-1_h)%s2;
  mu:(num%P)+(sqrt 1%P)*first .mc.nrm 1;
  / σ² | μ, φ, h: inverse gamma
  e:(1_h-mu)-phi*-1_h-mu; sq:((1-phi*phi)*(h[0]-mu)*h[0]-mu)+e wsum e;
  `mu`phi`s2!(mu;phi;.gb.ig[2.5+.5*T;0.025+.5*sq])}

/ B2 · single-site: each h_t from p(h_t | h_(t−1), h_(t+1), y_t). Propose from the AR(1) part,
/ N(m_t, v_t), and keep with the likelihood ratio: an independence Metropolis step per site.
/ h_t depends only on its neighbours, so odd t then even t are two vector updates (as Roll's signs).
.svm.hsite:{[y;mu;phi;s2;h;ix]
  T:count h; d:1+phi*phi; hp:0n,-1_h; hn:(1_h),0n;
  m:mu+phi*((hp-mu)+hn-mu)%d; v:T#s2%d;
  m[0]:mu+phi*h[1]-mu; m[T-1]:mu+phi*h[T-2]-mu; v[0,T-1]:s2;                  / the ends have one neighbour
  hx:m[ix]+(sqrt v ix)*.mc.nrm count ix;
  ll:{[y;h] neg .5*h+(y*y)*exp neg h};                                         / log N(y; 0, e^h)
  ok:(log 1-(count ix)?1f)<(ll[y ix;hx])-ll[y ix;h ix];
  @[h;ix;:;?[ok;hx;h ix]]}
.svm.siteStep:{[y;ix;s] h:.svm.hsite[y;s`mu;s`phi;s`s2]/[s`h;ix];
  (.svm.par[h;s]),`h`hacc!(h;avg h<>s`h)}
.svm.ix:{i:til x; (i where 1=i mod 2;i where 0=i mod 2)}
.svm.init:{[y] `mu`phi`s2`h`hacc!(0f;0.9;0.05;(count y)#log var y;0f)}

/ B3 · Kim, Shephard & Chib (1998): log y_t² = h_t + log ε_t², and log χ²₁ is close to a mix of seven normals.
/ Given which normal each day drew from (s_t), the model is linear and Gaussian in h:
/ the whole path is one draw, by forward filtering, backward sampling.
.ksc.q:0.00730 0.10556 0.00002 0.04395 0.34001 0.24566 0.25750
.ksc.m:(-10.12999 -3.97281 -8.56686 2.77786 0.61942 1.79518 -1.08819)-1.2704
.ksc.v:5.79596 2.61369 5.17950 0.16735 0.64009 0.34023 1.26261
.ksc.ys:{log 0.0001+x*x}                                                       / y* = log(y² + c), c keeps log off 0
/ s_t | h_t, y*_t: categorical, weight q_i N(y*_t − h_t; m_i, v_i)
.ksc.ind:{[ys;h] E:{x*x} (ys-h)-\:.ksc.m;
  .gb.catl {(log .ksc.q)-.5*(log .ksc.v)+x%.ksc.v} each E}
/ the path h | o, R, μ, φ, σ²: Kalman filter forward, then sample backward. o_t = h_t + N(0, R_t).
.ksc.ffbs:{[mu;phi;s2;o;R]
  f:{[mu;phi;s2;x;o;R] a:mu+phi*x[0]-mu; P:(phi*phi*x 1)+s2; K:P%P+R; (a+K*o-a;P*1-K)}[mu;phi;s2];
  F:f\[(mu;s2%1-phi*phi);o;R]; m:F[;0]; C:F[;1];                              / start: predicts N(μ, σ²/(1−φ²))
  z:.mc.nrm count o; hT:(last m)+(sqrt last C)*last z;
  b:{[mu;phi;s2;hn;m;C;z] J:phi*C%(phi*phi*C)+s2; (m+J*hn-mu+phi*m-mu)+z*sqrt C-J*phi*C}[mu;phi;s2]\[hT;reverse -1_m;reverse -1_C;reverse -1_z];
  reverse hT,b}
/ the log likelihood of o given (μ, φ, σ²), h integrated out: the same filter, summing log N(o_t; a_t, P_t + R_t)
.ksc.kll:{[mu;phi;s2;o;R]
  if[(1<=abs phi)|s2<=0; :-0w];
  f:{[mu;phi;s2;x;o;R] a:mu+phi*x[0]-mu; P:(phi*phi*x 1)+s2; F:P+R; e:o-a; K:P%F;
     (a+K*e;P*1-K;x[2]-.5*(log F)+e*e%F)}[mu;phi;s2];
  last f/[(mu;s2%1-phi*phi;0f);o;R]}
/ blocked: s | h, then h | s (one FFBS draw), then (μ, φ, σ²) | h as in B2
.ksc.bstep:{[ys;s] si:.ksc.ind[ys;s`h];
  h:.ksc.ffbs[s`mu;s`phi;s`s2;ys-.ksc.m si;.ksc.v si];
  (.svm.par[h;s]),`h`hacc!(h;1f)}
/ collapsed: s | h, then (μ, φ, σ²) | s with h integrated out — Chapter One's component-wise MH sweep,
/ on θ = (μ; atanh φ; log σ) — then h | s, θ by FFBS. Priors as above; the last terms are Jacobians.
.ksc.tanh:{e:exp 2*x; (e-1)%e+1}
.ksc.lp:{[o;R;th] mu:th 0; phi:.ksc.tanh th 1; s2:exp 2*th 2;
  (.ksc.kll[mu;phi;s2;o;R])+(log 1-phi*phi)-(mu*mu%200)+(2.5*log s2)+0.025%s2}
.ksc.cstep:{[ys;sc;s] si:.ksc.ind[ys;s`h]; o:ys-.ksc.m si; R:.ksc.v si;
  m:.mc.rwm[.ksc.lp[o;R];sc];
  t:.mc.sweep[m;`th`lp`acc!(s`th;m[`lp] s`th;s`acc);.mc.nrm 3;1-3?1f];
  th:t`th; mu:th 0; phi:.ksc.tanh th 1; s2:exp 2*th 2;
  `mu`phi`s2`h`hacc`th`acc!(mu;phi;s2;.ksc.ffbs[mu;phi;s2;o;R];1f;th;t`acc)}
/ Kim, Shephard & Chib's correction for the mixture: weight each kept state by p(y | h) / p̃(y* | h), the true
/ likelihood of the returns over the seven-normal one. Weighted averages over the kept states then target the exact
/ posterior: consistent as the number of states grows, not unbiased at a finite number, and with Monte Carlo error
/ that the weights' effective size (1/Σw²) measures. Constants, and the Jacobian of y → y*, cancel.
.ksc.lw:{[y;ys;h] lt:sum neg .5*h+(y*y)*exp neg h;                            / log N(y; 0, e^h), summed over days
  la:sum {[d] log sum .ksc.q*(exp neg .5*(d-.ksc.m)*(d-.ksc.m)%.ksc.v)%sqrt .ksc.v} each ys-h;   / log mixture density of y* − h
  lt-la}
.ksc.reweight:{[y;ys;S] lw:.ksc.lw[y;ys] each S@\:`h; w:exp lw-max lw; w%sum w}     / normalised weights, one per kept state
.ksc.cinit:{[y] s:.svm.init y; s,`th`acc!((s`mu;.5*log (1+s`phi)%1-s`phi;.5*log s`s2);3#0)}
/ tomorrow's one-day 99% VaR (in %) from one state: draw h_(T+1), then 2.326 e^(h/2)
.svm.var99:{[s] h1:s[`mu]+(s[`phi]*last[s`h]-s`mu)+(sqrt s`s2)*first .mc.nrm 1; 2.326*exp .5*h1}

/ ======================= C1 · Roll's spread, by Gibbs (as in Chapter One) =======================
/ p_t = m_t + c q_t,  m_t = m_(t-1) + u_t,  u ~ N(0,σ²),  q_t = ±1 (buy/sell), latent.
/ Three full conditionals: q | c,σ² (odd t then even t), c | q,σ² (normal, c>0), σ² | c,q (inverse chi-square).
.sim.roll:{[n;c;su]                                                         / Roll (1984): p = m + c q
  q:-1 1f n?2; m:100+sums su*.mc.nrm n; `p`q!(m+c*q;q)}
.roll.qdraw:{[dp;c;s2;q;ix]
  T:count dp; qp:0f,-1_q; qn:(1_q),0f;
  a:0f,dp; b:dp,0f; mA:0f,T#1f; mB:(T#1f),0f;                  / u_t and u_(t+1) terms, masked at the ends
  uAp:a-c*1-qp; uAm:a+c*1+qp; uBp:b-c*qn-1; uBm:b-c*qn+1;        / residuals if q_t = +1 / -1
  d:((mA*(uAm*uAm)-uAp*uAp)+mB*(uBm*uBm)-uBp*uBp)%2*s2;         / log P(+1) - log P(-1)
  @[q;ix;:;-1f+2*((count ix)?1f)<(1%1+exp neg d) ix]}
.roll.step:{[dp;ix;s]
  q:.roll.qdraw[dp;s`c;s`s2]/[s`q;ix];
  dq:1_deltas q;
  vc:1%1f+(dq wsum dq)%s`s2;                                     / prior c ~ N+(0,1)
  c:.mc.tn[vc*(dq wsum dp)%s`s2;sqrt vc];
  u:dp-c*dq; s2:(u wsum u)%.mc.chi2 count dp;                    / Jeffreys prior on σ²
  `c`s2`q`qs`cs`s2s!(c;s2;q;s[`qs]+q>0;s[`cs],c;s[`s2s],s2)}
.roll.gibbsIx:{[p;n;ix] dp:1_deltas p;
  q0:{?[x=0f;1f;x]} `float$signum deltas p;                      / start from the tick test
  n .roll.step[dp;ix]/`c`s2`q`qs`cs`s2s!(0.01;var dp;q0;(count p)#0;`float$();`float$())}
/ two orders of the same sweep: odd signs then even (two vector draws), or one sign at a time (T draws)
.roll.gibbs:{[p;n] i:til count p; .roll.gibbsIx[p;n;(i where 1=i mod 2;i where 0=i mod 2)]}
.roll.gibbsSeq:{[p;n] .roll.gibbsIx[p;n;enlist each til count p]}
/ Roll's moment estimator, as a half-spread: sqrt(-cov(Δp_t, Δp_(t-1))) = c
.roll.moment:{d:1_deltas x; g:cov[1_d;neg[1]_d]; $[g<0;sqrt neg g;0n]}

/ ======================= C2 · will it fill? Probit by augmentation =======================
/ y_i = 1 if child limit order i filled within its minute. y_i = (z_i > 0), z_i ~ N(x_i β, 1): Albert & Chib (1993).
/ z_i | β, y_i ~ N(x_i β, 1) cut to (0, ∞) if filled, (−∞, 0) if not        β | z ~ N((X'X)⁻¹X'z, (X'X)⁻¹), flat prior
/ x = (1; ticks from the touch; log queue ahead, lots; book imbalance toward us, −1..1)
.sim.fills:{[n] d:`float$n?6; lq:2+0.7*.mc.nrm n; im:-1+2*n?1f; X:flip (n#1f;d;lq;im);
  `X`y!(X;0<(X mmu 0.9 -0.45 -0.35 0.6)+.mc.nrm n)}
.pb.suff:{[X] Ai:inv flip[X] mmu X; `X`P`L!(X;Ai mmu flip X;.mc.chol Ai)}      / P = (X'X)⁻¹X': β̂ = P z
.pb.step:{[S;y;s] m:S[`X] mmu s`b; w:where y; v:where not y;
  z:(count y)#0f; z[w]:.gb.tnl[m w;(count w)#0f]; z[v]:.gb.tnu[m v;(count v)#0f];
  enlist[`b]!enlist .gb.mvn[S[`P] mmu z;S`L]}
/ P(fill) at each distance 0..5 ticks, queue and imbalance held at lq, im, one row per draw of β
.pb.curve:{[D;lq;im] {[D;lq;im;d] .gb.ncdf D mmu (1f;d;lq;im)}[D;lq;im] each `float$til 6}

/ ======================= C3 · when did the flow change? A change point =======================
/ N_t trades in minute t: Poisson(λ1) for t ≤ τ, Poisson(λ2) after. λ ~ Gamma(a0, b0), τ uniform on 1..T−1.
/ λ1 | τ ~ Gamma(a0 + S_τ, b0 + τ)     λ2 | τ ~ Gamma(a0 + S_T − S_τ, b0 + T − τ)      S_τ = N_1 + … + N_τ
/ τ | λ1, λ2: discrete; log p(τ | ·) = S_τ log λ1 − τ λ1 + (S_T − S_τ) log λ2 − (T − τ) λ2, all τ at once.
.sim.pois1:{[l] L:exp neg l; k:-1; p:1f; while[p>L; p*:first 1?1f; k+:1]; k}   / Knuth: count uniforms until the product drops below e^−λ
.sim.cp:{[T;tau;l1;l2] .sim.pois1 each (tau#l1),(T-tau)#l2}
.cp.step:{[N;a0;b0;s] T:count N; S:sums N; t:s`tau; ST:last S;
  l1:(first .gb.gam[1;a0+S t-1])%b0+t;
  l2:(first .gb.gam[1;a0+ST-S t-1])%b0+T-t;
  k:1+til T-1; Sk:S k-1;
  lw:((Sk*log l1)-k*l1)+((ST-Sk)*log l2)-(T-k)*l2;
  `l1`l2`tau!(l1;l2;1+.gb.cat1 lw)}
/ the exact posterior of τ, λ integrated out (gamma–Poisson): the check on the sampler
.cp.exact:{[N;a0;b0] T:count N; S:sums N; ST:last S; k:1+til T-1; Sk:S k-1;
  lw:{[a0;b0;s;t] (.mc.lgam a0+s)-(a0+s)*log b0+t}[a0;b0]'[Sk;k]+{[a0;b0;s;t] (.mc.lgam a0+s)-(a0+s)*log b0+t}[a0;b0]'[ST-Sk;T-k];
  p:exp lw-max lw; ([] tau:k; p:p%sum p)}

/ ======================= D · TCA: Anatomy of a Fill's numbers, by Gibbs =======================
/ Inputs have the shape of Anatomy of a Fill's outputs: arrival slipBps per parent (+ = favourable),
/ markouts in bps per fill and horizon, and fills of child limit orders by venue.

/ ── D1 · arrival slippage by algo: Student-t fills by augmentation, algos pooled ─────────────
/ y_i ~ N(μ_g(i), σ²/λ_i), λ_i ~ Gamma(ν/2, rate ν/2); μ_k ~ N(μ0, τ²); μ0 flat; τ² ~ IG(2, 4) (τ ≈ 2 bps); ν−2 ~ Exp(0.1).
/ μ_k | · : normal, precision Σ_k λ_i/σ² + 1/τ²     μ0 | μ, τ² : N(mean μ, τ²/K)     τ² | μ, μ0 : IG(2 + K/2, 4 + Σ(μ_k−μ0)²/2)
/ σ² | · : IG(n/2, Σλe²/2)     λ_i | · : Gamma((ν+1)/2, rate (ν + e_i²/σ²)/2)     ν | λ : one Metropolis step, as B1
.sim.slip:{[]
  a:`VWAP`TWAP`POV`IS; n:400 200 60 10; mu:-3 -4 -6 -1f;
  g:raze n#'til count a;
  ([] parentOrderID:til count g; algo:a g; slipBps:mu[g]+15*.sim.tn[count g;3])}
.sl.step:{[g;y;K;sc;s]
  n:count y; lam:s`lam; s2:s`s2; t2:s`t2; v:s`v;
  P:(@[K#0f;g;+;lam]%s2)+1%t2;                                     / each algo's precision: its parents' weights
  mu:((((@[K#0f;g;+;lam*y])%s2)+s[`m0]%t2)%P)+(sqrt 1%P)*.mc.nrm K;
  m0:(avg mu)+(sqrt t2%K)*first .mc.nrm 1;
  d:mu-m0; t2:.gb.ig[2+.5*K;4+.5*d wsum d];
  e:y-mu g; s2:.gb.ig[.5*n;.5*lam wsum e*e];
  lam:.gb.gam[n;.5*v+1]%.5*v+(e*e)%s2;
  u:log v-2; up:u+sc*first .mc.nrm 1; vp:2+exp up;
  ok:(log 1-first 1?1f)<(.tr.lnu[lam;vp]+up)-.tr.lnu[lam;v]+u;
  `mu`m0`t2`s2`lam`v`acc!(mu;m0;t2;s2;lam;$[ok;vp;v];s[`acc]+ok)}
.sl.init:{[g;y;K] `mu`m0`t2`s2`lam`v`acc!(K#avg y;avg y;4f;var y;(count y)#1f;5f;0)}
.sl.f:{(x`m0),(sqrt x`t2),(sqrt x`s2),(x`v),x`mu}                 / μ0, τ, σ, ν, μ_1 … μ_K
/ per algo: parents, raw mean, posterior mean and 90% band of μ_k, P(this algo is the cheapest)
.sl.byAlgo:{[t;a;D] K:count a; M:D[;4+til K];
  raw:exec avg slipBps by algo from t;
  ([] algo:a; n:(count each group t`algo) a; raw:raw a; post:avg M;
      q05:.mc.qt[.05] each flip M; q95:.mc.qt[.95] each flip M; pBest:avg each flip M=max each M)}

/ ── D2 · markouts by symbol and horizon, every conditional exact ─────────────────
/ ȳ_s ~ N(θ_s, se_s²); θ_s ~ N(μ, τ²); μ flat; uniform prior on τ, so p(τ²) ∝ τ⁻¹.
/ θ_s | · : normal, precision 1/se_s² + 1/τ²     μ | θ, τ² : N(mean θ, τ²/S)     τ² | θ, μ : IG((S−1)/2, Σ(θ_s−μ)²/2)
.sim.marks:{[]
  S:`AAPL`MSFT`AMZN`NVDA`META`GOOG`JPM`XOM`KO`F`SIRI`GME; n:3000 2500 1500 1200 800 600 300 150 60 25 10 4;
  g:raze n#'til count S; u:.mc.nrm count S;
  H:0D00:00:01 0D00:00:10 0D00:01:00; b:-0.8 -2 -3.5; t:0.6 1.2 2.5; e:4 9 18f;
  raze {[S;g;u;h;b;t;e] ([] sym:S g; horizon:(count g)#h; bps:b+(t*u g)+e*.mc.nrm count g)}[S;g;u]'[H;b;t;e]}
.mark.agg:{[m] 0!select n:count i, ybar:avg bps, se:(dev bps)%sqrt count i by horizon, sym from m}
.mk.step:{[y;se;s] S:count y; t2:s`t2;
  P:(1%se*se)+1%t2; th:(((y%se*se)+s[`mu]%t2)%P)+(sqrt 1%P)*.mc.nrm S;
  mu:(avg th)+(sqrt t2%S)*first .mc.nrm 1;
  d:th-mu; `th`mu`t2!(th;mu;.gb.ig[.5*S-1;.5*d wsum d])}

/ ── D3 · fill probability by venue: C2's probit, venues pooled ─────────────────
/ z_i ~ N(α_v(i) + x_iβ, 1), filled ⇔ z_i > 0; x = (ticks; log queue; imbalance); α_v ~ N(α0, τ²); α0, β flat; uniform on τ.
/ z | · : truncated normals     β | z, α : N((X'X)⁻¹X'(z − α_v), (X'X)⁻¹)     α_v | · : normal, precision n_v + 1/τ²
/ α0 | α, τ² : N(mean α, τ²/J)     τ² | α, α0 : IG((J−1)/2, Σ(α_v−α0)²/2)
.sim.vfill:{[]
  V:`ARCA`BATS`EDGX`IEX`MEMX`LTSE`DARK1`DARK2; n:2500 1200 600 300 120 50 20 8;
  a:0.9+0.1 -0.2 0.25 -0.35 0.3 0 -0.5 0.4;
  g:raze n#'til count V; N:count g;
  X:flip (`float$N?6;2+0.7*.mc.nrm N;-1+2*N?1f);
  `V`g`X`y`alpha!(V;g;X;0<(a g)+(X mmu -0.45 -0.35 0.6)+.mc.nrm N;a)}
/ centre:1b subtracts each covariate's mean, so α_v is a venue's level at the average order rather than at
/ x = 0 (an order at the touch with one lot queued): without it α_v and β trade off, and both mix slowly.
.vf.suff:{[X;centre] m:$[centre;avg X;(count first X)#0f]; X:X-\:m; Ai:inv flip[X] mmu X;
  `X`P`L`m!(X;Ai mmu flip X;.mc.chol Ai;m)}
.vf.step:{[S;g;y;J;s] a:s`a; t2:s`t2;
  m:(a g)+S[`X] mmu s`b; w:where y; v:where not y;
  z:(count y)#0f; z[w]:.gb.tnl[m w;(count w)#0f]; z[v]:.gb.tnu[m v;(count v)#0f];
  b:.gb.mvn[S[`P] mmu z-a g;S`L];
  r:z-S[`X] mmu b; P:(@[J#0f;g;+;1f])+1%t2;
  a:(((@[J#0f;g;+;r])+s[`a0]%t2)%P)+(sqrt 1%P)*.mc.nrm J;
  a0:(avg a)+(sqrt t2%J)*first .mc.nrm 1;
  d:a-a0; `a`b`a0`t2!(a;b;a0;.gb.ig[.5*J-1;.5*d wsum d])}
.vf.f:{(x`a0),(sqrt x`t2),(x`b),x`a}                               / α0, τ, β (3), α_1 … α_J
/ P(fill at the touch) for each venue and draw: queue lq, balanced book, Φ(α_v + β·(x − m)), x = (0; lq; 0)
.vf.touch:{[S;D;J;lq] x:(0f;lq;0f)-S`m; {[x;J;r] .gb.ncdf (r 5+til J)+x wsum r 2 3 4}[x;J] each D}

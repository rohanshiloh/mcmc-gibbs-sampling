/ mcmc-gibbs-sampling : write every lab's output to gibbsData.txt
/ usage, in a q session started in the repo root:   \l dump.q      then   gibbsDump[]
/ It loads mcmc.q, gibbs.q and models.q itself if they are not loaded yet, and writes into the
/ directory q was started in, wherever the repo lives.
/ Each query is trapped, so one failure prints its error and the rest still run.
/ Every lab from A1 to D3 runs on the same seed, so two runs write the same file.
/ A few minutes, most of it Labs B2 and B3 (stochastic volatility: 1,500 latent volatilities a sweep).
/ Names made here start with dmp, so nothing of the labs' own is overwritten.
/ chainDump[] then writes the chains and diagnostics behind the charts to bench/*.csv;
/ python3 gibbs_check.py adds its checks to both.

if[not `mc in key `; system"l mcmc.q"];
if[not `gb in key `; system"l gibbs.q"];
if[not all `bv`nm`reg`tr`svm`ksc`roll`pb`cp`sl`mk`vf in key `; system"l models.q"];

DMPDIR:raze system"cd";                          / write beside the files: start q in the repo root
if[not `gibbs.q in key hsym `$DMPDIR; -1"dump: ",DMPDIR," has no gibbs.q: start q in the repo root"];

/ seconds a niladic function takes, with its result: (result; seconds)
dmpTime:{[f] t0:.z.p; r:f[]; (r;1e-9*`long$.z.p-t0)}

gibbsQueries:(
  ".z.P";
  "(.z.K;.z.k;.z.o)";
  "system\"S 42\"";
  / ── the draws, checked against their moments (200,000 each)
  "([] family:`gamma0.3`gamma2.5`gamma750`beta2_5; mean:(avg .gb.gam[200000;0.3];avg .gb.gam[200000;2.5];avg .gb.gam[200000;750];avg .gb.beta[200000;2;5]); exact:0.3 2.5 750,2%7)";
  "dmpTn:{[m;lo] x:.gb.tnl[200000#m;200000#lo]; `m`lo`mean`min!(m;lo;avg x;min x)}'[0 1 -3 -8f;0 0 0 0f]; dmpTn";
  "`exactTnMean_m0`exactTnMean_m1`exactTnMean_m3`exactTnMean_m8!0.7978846 1.2876 0.2831 0.1214";
  "`ncdfAt0`ncdfAt1.96`ncdfAtMinus3!.gb.ncdf 0 1.96 -3f";
  / ── Lab A1: two coordinates, and what correlation does to a sweep
  "dmpRho:0 0.5 0.9 0.99";
  "\\t dmpBv:{.bv.gibbs[x;0 0f;20000]} each dmpRho";
  "dmpA1:([] rho:dmpRho; meanX:{avg x[;0]} each dmpBv; sdX:{dev x[;0]} each dmpBv; corXY:{x[;0] cor x[;1]} each dmpBv; lag1X:{first .mc.acf[x[;0];1]} each dmpBv; lag1Theory:dmpRho*dmpRho; essX:{.gb.ess x[;0]} each dmpBv; essTheory:20000*(1-dmpRho*dmpRho)%1+dmpRho*dmpRho; essBlock:{.gb.ess (.bv.exact[x;20000])[;0]} each dmpRho); dmpA1";
  "dmpFar:{.bv.gibbs[x;0 10f;200]} each 0.9 0.99; `rho90_x_after10`rho99_x_after10`rho99_x_after100!(dmpFar[0;9;0];dmpFar[1;9;0];dmpFar[1;99;0])";
  "dmpZ:(1000;2)#.mc.nrm 2000; (.bv.gibbsz[0.9;0 0f;dmpZ])~.bv.gibbsz[0.9;0 0f;dmpZ]";
  / ── Lab A2: normal returns, μ and σ² from their conditionals
  "dmpR:.sim.norm[2500;0.0004;0.01]";
  "dmpNs:.nm.step dmpR";
  "dmpNr:dmpTime {.gb.chain[dmpNs;{x`mu`s2};`mu`s2!(0f;0.0004);20000;1000]}; dmpN:dmpNr 0; `seconds`sweeps!(dmpNr 1;20000)";
  "dmpD2:1000_dmpN`draws; .gb.summ[`mu`sigma2;dmpD2]";
  ".nm.closed dmpR";
  "`muMean`muSd`s2Mean`s2Sd!(avg dmpD2[;0];dev dmpD2[;0];avg dmpD2[;1];dev dmpD2[;1])";
  "dmpAcf2:.mc.acf[;50] each flip dmpD2; `lag1`lag2`lag5!/:dmpAcf2[;0 1 4]";
  "dmpStarts:(-0.01 1e-6;0.01 1e-6;-0.01 0.01;0.01 0.01)";
  "\\t dmpChs:{(.gb.chain[dmpNs;{x`mu`s2};`mu`s2!x;5000;1000])`draws} each dmpStarts";
  "{x[0]} each dmpChs";
  "dmpRhat2:{[n] `n`rhatMu`rhatS2`splitRhatMu!(n;.mc.rhat {[n;c](n#c)[;0]}[n] each dmpChs;.mc.rhat {[n;c](n#c)[;1]}[n] each dmpChs;.mc.rhatSplit {[n;c](n#c)[;0]}[n] each dmpChs)} each 10 20 50 100 500 5000; dmpRhat2";
  "dmpPostN:{[r;th] z:(r-th 0)%exp th 1; (neg (count r)*th 1)-.5*z wsum z}";
  "dmpMh:dmpTime {.mc.mwg[.mc.rwm[dmpPostN dmpR;0.0005 0.035];(0f;log 0.02);20000]}";
  "dmpMhD:{(x 0;exp 2*x 1)} each 1000_(dmpMh 0)`th; `sampler`seconds`essMu`essS2`essMuPerSec!/:((`gibbs;dmpNr 1;.gb.ess dmpD2[;0];.gb.ess dmpD2[;1];(.gb.ess dmpD2[;0])%dmpNr 1);(`chapterOneMH;dmpMh 1;.gb.ess dmpMhD[;0];.gb.ess dmpMhD[;1];(.gb.ess dmpMhD[;0])%dmpMh 1))";
  / ── Lab A3: block or one at a time, as the factors correlate
  "dmpRegOne:{[r] d:.sim.reg[1000;r;0.0002 0.8 0.4;0.01]; S:.reg.suff[d`X;d`y]; s0:`b`s2!(0 0 0f;0.0001); f:{(x`b),x`s2}; cs:dmpTime {[S;s0;f;x] .gb.chain[.reg.site S;f;s0;5000;1000]}[S;s0;f]; cb:dmpTime {[S;s0;f;x] .gb.chain[.reg.block S;f;s0;5000;1000]}[S;s0;f]; Ds:500_(cs 0)`draws; Db:500_(cb 0)`draws; `rho`postCorB1B2`lag1Site`lag1Block`essSite`essBlock`msSite`msBlock!(r;Db[;1] cor Db[;2];first .mc.acf[Ds[;1];1];first .mc.acf[Db[;1];1];.gb.ess Ds[;1];.gb.ess Db[;1];1000*cs 1;1000*cb 1)}";
  "\\t dmpA3:dmpRegOne each 0 0.5 0.9 0.95 0.99";
  "dmpA3";
  "dmpD3:.sim.reg[1000;0.95;0.0002 0.8 0.4;0.01]; dmpS3:.reg.suff[dmpD3`X;dmpD3`y]; dmpS3`bhat";
  "dmpC3s:.gb.chain[.reg.site dmpS3;{(x`b),x`s2};`b`s2!(0 0 0f;0.0001);20000;1000]; .gb.summ[`alpha`b1`b2`s2;1000_dmpC3s`draws]";
  "dmpC3b:.gb.chain[.reg.block dmpS3;{(x`b),x`s2};`b`s2!(0 0 0f;0.0001);20000;1000]; .gb.summ[`alpha`b1`b2`s2;1000_dmpC3b`draws]";
  "dmpPathS:(.gb.chain[.reg.site dmpS3;{x`b};`b`s2!(0 0 0f;0.0001);200;200])`draws; dmpPathB:(.gb.chain[.reg.block dmpS3;{x`b};`b`s2!(0 0 0f;0.0001);200;200])`draws; `siteAfter10`siteAfter200`blockAfter1!(dmpPathS[9;1 2];dmpPathS[199;1 2];dmpPathB[0;1 2])";
  / ── Lab B1: fat tails by augmentation, ν by Metropolis inside Gibbs
  "dmpCt:.sim.capmT[1000;0.0001;1.2;0.01;3]";
  "dmpOlsT:inv[flip[dmpCt`X] mmu dmpCt`X] mmu flip[dmpCt`X] mmu dmpCt`y; dmpEo:dmpCt[`y]-dmpCt[`X] mmu dmpOlsT; `alphaAnnOls`betaOls`betaSeOls!(252*dmpOlsT 0;dmpOlsT 1;sqrt ((dmpEo wsum dmpEo)%998)*(inv flip[dmpCt`X] mmu dmpCt`X)[1;1])";
  "dmpTs:.tr.step[dmpCt`X;dmpCt`y;0.4]";
  "\\t dmpT1:.gb.chain[dmpTs;{(x`b),(sqrt x`s2),x`v};.tr.init[dmpCt`X;dmpCt`y];6000;10]";
  "(enlist`nuAccept)!enlist ((last dmpT1`states)`acc)%6000";
  "dmpDt:1000_dmpT1`draws; .gb.summ[`alpha`beta`sigma`nu;dmpDt]";
  "`alphaAnnPost`alphaAnnQ05`alphaAnnQ95`pAlphaPositive!(252*avg dmpDt[;0];252*.mc.qt[.05] dmpDt[;0];252*.mc.qt[.95] dmpDt[;0];avg 0<dmpDt[;0])";
  "dmpLam:avg 100_(dmpT1`states)@\\:`lam; dmpEt:dmpCt[`y]-dmpCt[`X] mmu avg dmpDt[;0 1]";
  "5#`absE xdesc ([] day:til 1000; eBps:1e4*dmpEt; absE:abs dmpEt; lam:dmpLam)";
  "`lamMeanAll`lamMedian`lamQ01!(avg dmpLam;med dmpLam;.mc.qt[.01] dmpLam)";
  "dmpAcfT:.mc.acf[;100] each flip dmpDt; `lag1`lag10!/:dmpAcfT[;0 9]";
  / ── Labs B2–B3: stochastic volatility, the path sampled three ways
  "dmpSv:.sim.sv[1500;0f;0.97;0.2]; dmpY:dmpSv`y; `T`sdY`truthLastSigma!(count dmpY;dev dmpY;exp .5*last dmpSv`h)";
  "dmpIx:.svm.ix 1500; dmpYs:.ksc.ys dmpY";
  "dmpB2r:dmpTime {.gb.chain[.svm.siteStep[dmpY;dmpIx];{x`mu`phi`s2};.svm.init dmpY;20000;10]}; dmpB2:dmpB2r 0; `seconds`sweeps`hAccept!(dmpB2r 1;20000;avg 500_(dmpB2`states)@\\:`hacc)";
  "dmpD8:{(x 0;x 1;sqrt x 2)} each 5000_dmpB2`draws; .gb.summ[`mu`phi`sigma;dmpD8]";
  "dmpB3r:dmpTime {.gb.chain[.ksc.bstep dmpYs;{x`mu`phi`s2};.svm.init dmpY;5000;5]}; dmpB3:dmpB3r 0; `seconds`sweeps!(dmpB3r 1;5000)";
  "dmpD9:{(x 0;x 1;sqrt x 2)} each 1000_dmpB3`draws; .gb.summ[`mu`phi`sigma;dmpD9]";
  "dmpB3cr:dmpTime {.gb.chain[.ksc.cstep[dmpYs;0.4 0.25 0.25];{x`mu`phi`s2};.ksc.cinit dmpY;5000;5]}; dmpB3c:dmpB3cr 0; `seconds`sweeps`accept!(dmpB3cr 1;5000;((last dmpB3c`states)`acc)%5000)";
  "dmpD10:{(x 0;x 1;sqrt x 2)} each 1000_dmpB3c`draws; .gb.summ[`mu`phi`sigma;dmpD10]";
  "dmpSvRow:{[nm;D;sec;sw] k:count D; e:.gb.ess each flip D; `sampler`sweepsKept`seconds`essMuPer1k`essPhiPer1k`essSigmaPer1k`essSigmaPerSec!(nm;k;sec),(1000*e%k),(e 2)%sec*k%sw}";
  "dmpSvT:(dmpSvRow[`singleSite;dmpD8;dmpB2r 1;20000];dmpSvRow[`kscBlock;dmpD9;dmpB3r 1;5000];dmpSvRow[`kscCollapsed;dmpD10;dmpB3cr 1;5000]); dmpSvT";
  "dmpAcfSv:{.mc.acf[x[;2];200]} each (dmpD8;dmpD9;dmpD10); `lag1`lag10`lag50!/:dmpAcfSv[;0 9 49]";
  "dmpHc:flip 200_(dmpB3c`states)@\\:`h; dmpHs:flip 500_(dmpB2`states)@\\:`h; `corPathMeans`maxAbsDiff!((avg each dmpHc) cor avg each dmpHs;max abs (avg each dmpHc)-avg each dmpHs)";
  "dmpVar:.svm.var99 each 200_dmpB3c`states; `var99q05`q50`q95`atTrueLastH!(.mc.qt[.05 .5 .95] dmpVar),2.326*exp .5*last dmpSv`h";
  / ── Lab B3: Kim, Shephard & Chib's reweighting, which removes the mixture's approximation
  "dmpRw:.ksc.reweight[dmpY;dmpYs;200_dmpB3c`states]; dmpPar:{(x`mu;x`phi;sqrt x`s2)} each 200_dmpB3c`states; `states`weightEss`maxWeight!(count dmpRw;1%dmpRw wsum dmpRw;max dmpRw)";
  "([] param:`mu`phi`sigma; unweighted:avg dmpPar; reweighted:dmpRw wsum dmpPar; exactSingleSite:avg dmpD8; sdUnweighted:dev each flip dmpPar; sdReweighted:sqrt (dmpRw wsum dmpPar*dmpPar)-(dmpRw wsum dmpPar) xexp 2)";
  "dmpVarW:`var99q05`q50`q95!{[w;x;p] i:iasc x; x i (sums w i) binr p}[dmpRw;dmpVar] each .05 .5 .95; dmpVarW";
  / ── Lab C1: Roll, properly
  "dmpS:.sim.roll[5000;0.02;0.01]";
  "\\t dmpG:.roll.gibbs[dmpS`p;1500]";
  ".gb.summ[`c`sigma_u;flip (300_dmpG`cs;sqrt 300_dmpG`s2s)]";
  "(enlist`rollMoment)!enlist .roll.moment dmpS`p";
  "dmpPb:dmpG[`qs]%1500; `signsRightGibbs`signsRightTick!(avg (dmpPb>0.5)=dmpS[`q]>0;avg (0<{?[x=0f;1f;x]} `float$signum deltas dmpS`p)=dmpS[`q]>0)";
  "dmpS1:.sim.roll[1000;0.02;0.01]";
  "dmpGv:dmpTime {.roll.gibbs[dmpS1`p;600]}; dmpGs:dmpTime {.roll.gibbsSeq[dmpS1`p;600]}";
  "([] order:`oddEven`oneAtATime; seconds:(dmpGv 1;dmpGs 1); cMean:avg each (100_(dmpGv 0)`cs;100_(dmpGs 0)`cs); cSd:dev each (100_(dmpGv 0)`cs;100_(dmpGs 0)`cs); essC:.gb.ess each (100_(dmpGv 0)`cs;100_(dmpGs 0)`cs))";
  "dmpRollMix:{[c] s:.sim.roll[3000;c;0.01]; r:dmpTime {[s;x] .roll.gibbs[s`p;1000]}[s]; g:r 0; x:200_g`cs; `c`ratio`postMean`postSd`lag1`essPer1k`signsRight`seconds!(c;c%0.01;avg x;dev x;first .mc.acf[x;1];1000*(.gb.ess x)%count x;avg ((g[`qs]%1000)>0.5)=s[`q]>0;r 1)}";
  "\\t dmpRm:dmpRollMix each 0.0025 0.005 0.01 0.02 0.04";
  "dmpRm";
  / ── Lab C2: will it fill? Probit by augmentation
  "dmpF:.sim.fills[4000]; dmpPS:.pb.suff dmpF`X; (enlist`fillRate)!enlist avg dmpF`y";
  "\\t dmpPbc:.gb.chain[.pb.step[dmpPS;dmpF`y];{x`b};enlist[`b]!enlist 4#0f;6000;1000]";
  "dmpDp:1000_dmpPbc`draws; update truth:0.9 -0.45 -0.35 0.6 from .gb.summ[`const`ticks`logQueue`imbalance;dmpDp]";
  "dmpAcfP:.mc.acf[;100] each flip dmpDp; `lag1`lag10`lag50!/:dmpAcfP[;0 9 49]";
  "dmpCv:.pb.curve[dmpDp;2f;0f]; dmpCurve:([] ticks:til 6; pMean:avg each dmpCv; q05:.mc.qt[.05] each dmpCv; q95:.mc.qt[.95] each dmpCv; truth:{.gb.ncdf (0.9 -0.45 -0.35 0.6) wsum (1f;x;2f;0f)} each `float$til 6); dmpCurve";
  "0!select n:count i, rawFillRate:avg y by ticks from ([] ticks:`long$dmpF[`X][;1]; y:dmpF`y)";
  / ── Lab C3: when did the flow change?
  "dmpNc:.sim.cp[390;231;35f;41f]; `minutes`trades`meanBefore`meanAfter!(count dmpNc;sum dmpNc;avg 231#dmpNc;avg 231_dmpNc)";
  "\\t dmpCp:.gb.chain[.cp.step[dmpNc;1f;0.02];{`float$x`l1`l2`tau};`l1`l2`tau!(30f;30f;195);10000;1000]";
  "dmpDc:1000_dmpCp`draws; .gb.summ[`lambda1`lambda2`tau;dmpDc]";
  "dmpEx:.cp.exact[dmpNc;1f;0.02]; dmpTauG:@[(count dmpEx)#0f;(`long$dmpDc[;2])-1;+;1%count dmpDc]";
  "`modeGibbs`modeExact`pTau225to237Gibbs`pTau225to237Exact`tvDistance!(1+dmpTauG?max dmpTauG;dmpEx[`tau] dmpEx[`p]?max dmpEx`p;sum dmpTauG 224+til 13;sum dmpEx[`p] 224+til 13;.5*sum abs dmpTauG-dmpEx`p)";
  "(enlist`pJump)!enlist avg dmpDc[;1]>dmpDc[;0]";
  / ── Lab D1: which algo is cheaper? Student-t by augmentation, algos pooled
  "dmpSl:.sim.slip[]; dmpSlA:`VWAP`TWAP`POV`IS; dmpSlG:dmpSlA?dmpSl`algo; `n`rawMean`rawSd!(count dmpSl;avg dmpSl`slipBps;dev dmpSl`slipBps)";
  "\\t dmpD1c:.gb.chain[.sl.step[dmpSlG;dmpSl`slipBps;4;0.4];.sl.f;.sl.init[dmpSlG;dmpSl`slipBps;4];6000;10]";
  "(enlist`nuAccept)!enlist ((last dmpD1c`states)`acc)%6000";
  "dmpDD1:1000_dmpD1c`draws; .gb.summ[`mu0`tau`sigma`nu`VWAP`TWAP`POV`IS;dmpDD1]";
  "dmpSlT:.sl.byAlgo[dmpSl;dmpSlA;dmpDD1]; dmpSlT";
  "(enlist`pISbeatsVWAP)!enlist avg dmpDD1[;7]>dmpDD1[;4]";
  / ── Lab D2: markouts by symbol, every conditional exact
  "dmpMk:.sim.marks[]; dmpAg:.mark.agg dmpMk; count dmpMk";
  "dmpH:0D00:00:01 0D00:00:10 0D00:01:00";
  "\\t dmpD2c:{[h] a:select from dmpAg where horizon=h; `a`c!(a;.gb.chain[.mk.step[a`ybar;a`se];{(x`mu),(sqrt x`t2),x`th};`th`mu`t2!(a`ybar;avg a`ybar;1f);20000;1000])} each dmpH";
  "raze {[h;r] update horizon:h from .gb.summ[`mu`tau;(2000_r[`c]`draws)[;0 1]]}'[dmpH;dmpD2c]";
  "dmpSh2:raze {[r] D:2000_r[`c]`draws; T:D[;2+til count r`a]; update post:avg T, lo:.mc.qt[.05] each flip T, hi:.mc.qt[.95] each flip T from r`a} each dmpD2c; select sym,n,ybar,se,post,lo,hi from dmpSh2 where horizon=0D00:01:00";
  "dmpAcfD2:{.mc.acf[(2000_x[`c]`draws)[;1];50]} each dmpD2c; ([] horizon:dmpH; lag1Tau:dmpAcfD2[;0]; lag10Tau:dmpAcfD2[;9]; essTau:{.gb.ess (2000_x[`c]`draws)[;1]} each dmpD2c)";
  / ── Lab D3: fill probability by venue, C2's probit with venues pooled
  "dmpVf:.sim.vfill[]; dmpVS:.vf.suff[dmpVf`X;1b]; `orders`fillRate`means!(count dmpVf`y;avg dmpVf`y;dmpVS`m)";
  "\\t dmpD3c:.gb.chain[.vf.step[dmpVS;dmpVf`g;dmpVf`y;8];.vf.f;`a`b`a0`t2!(8#0f;3#0f;0f;1f);6000;1000]";
  "dmpDD3:1000_dmpD3c`draws; .gb.summ[`alpha0`tau`ticks`logQueue`imbalance,dmpVf`V;dmpDD3]";
  "dmpTch:.vf.touch[dmpVS;dmpDD3;8;2f]; dmpGi:group[dmpVf`g] til 8; dmpVT:([] venue:dmpVf`V; n:count each dmpGi; rawFill:avg each dmpVf[`y] dmpGi; rawTouch:{[i] avg dmpVf[`y] i where 0=dmpVf[`X][i;0]} each dmpGi; post:avg dmpTch; q05:.mc.qt[.05] each flip dmpTch; q95:.mc.qt[.95] each flip dmpTch; truth:.gb.ncdf (dmpVf`alpha)-0.7); dmpVT";
  "dmpAcfD3:.mc.acf[;50] each flip dmpDD3[;0 1 2 3 5]; ([] param:`alpha0`tau`ticks`logQueue`alphaARCA; lag1:dmpAcfD3[;0]; lag10:dmpAcfD3[;9])";
  / ── the same model, covariates left uncentred: what centring bought
  "dmpVU:.vf.suff[dmpVf`X;0b]";
  "\\t dmpD3u:.gb.chain[.vf.step[dmpVU;dmpVf`g;dmpVf`y;8];.vf.f;`a`b`a0`t2!(8#0f;3#0f;0f;1f);6000;1000]";
  "dmpDD3u:1000_dmpD3u`draws; ([] param:`ticks`logQueue`imbalance`alphaARCA; truth:-0.45 -0.35 0.6 1.0; centredMean:avg dmpDD3[;2 3 4 5]; uncentredMean:avg dmpDD3u[;2 3 4 5]; essCentred:.gb.ess each flip dmpDD3[;2 3 4 5]; essUncentred:.gb.ess each flip dmpDD3u[;2 3 4 5]; lag1Uncentred:{first .mc.acf[x;1]} each flip dmpDD3u[;2 3 4 5])");

gibbsDump:{[]
  file:hsym `$DMPDIR,"/gibbsData.txt";
  c:system"c"; system"c 2000 2000";                 / wide console so tables are not truncated
  run:{[q] "q)",q,"\n",@[{.Q.s value x};q;{"'",x,"\n"}],"\n"};
  out:raze run each gibbsQueries;
  system"c ",(" " sv string c);                     / restore the console size
  file 0: "\n" vs out;
  -1"wrote ",(1_string file);
  file };

/ the chains behind the charts: one CSV each in bench/. Run gibbsDump[] first.
chainDump:{[]
  if[not `dmpBv in key `.; :"run gibbsDump[] first"];
  system"mkdir -p ",DMPDIR,"/bench";
  w:{[nm;t] p:hsym `$DMPDIR,"/bench/",nm,".csv"; p 0: csv 0: t;
     -1"wrote ",(1_string p)," · ",string[count t]," rows"; p};
  / A1: the ρ table, the first 200 sweeps from a far start, and 2,000 draws per ρ for the scatter
  w["a1_rho"; dmpA1];
  w["a1_far"; raze {[r;c] ([] rho:r; i:til count c; x:c[;0]; y:c[;1])}'[0.9 0.99;dmpFar]];
  w["a1_draws"; raze {[r;c] ([] rho:r; i:til 2000; x:2000#c[;0]; y:2000#c[;1])}'[dmpRho;dmpBv]];
  / A2: the chain, its autocorrelation, R-hat as chains lengthen, Gibbs against Chapter One's MH
  w["a2_chain"; ([] i:til count dmpN`draws; mu:(dmpN`draws)[;0]; s2:(dmpN`draws)[;1])];
  w["a2_acf"; ([] lag:1+til 50; mu:dmpAcf2 0; s2:dmpAcf2 1; muMH:.mc.acf[dmpMhD[;0];50])];
  w["a2_rhat"; dmpRhat2];
  / A3: ESS against correlation, and the first 200 sweeps of each sampler in the (β1, β2) plane
  w["a3_rho"; dmpA3];
  w["a3_path"; ([] i:til 200; b1Site:dmpPathS[;1]; b2Site:dmpPathS[;2]; b1Block:dmpPathB[;1]; b2Block:dmpPathB[;2])];
  w["a3_draws"; ([] b1Site:2000#(1000_dmpC3s`draws)[;1]; b2Site:2000#(1000_dmpC3s`draws)[;2]; b1Block:2000#(1000_dmpC3b`draws)[;1]; b2Block:2000#(1000_dmpC3b`draws)[;2])];
  / B1: draws, and each day's weight against its residual
  w["b1_draws"; ([] alpha:dmpDt[;0]; beta:dmpDt[;1]; sigma:dmpDt[;2]; nu:dmpDt[;3])];
  w["b1_days"; ([] day:til 1000; rm:dmpCt[`X][;1]; ri:dmpCt`y; e:dmpEt; lam:dmpLam)];
  w["b1_lines"; ([] method:`ols`posterior; alpha:(dmpOlsT 0;avg dmpDt[;0]); beta:(dmpOlsT 1;avg dmpDt[;1]))];
  / B2–B3: the three samplers' σ chains and ACFs, the path, the VaR draws
  w["b2_sigma"; ([] i:til 2000; singleSite:2000#dmpD8[;2]; kscBlock:2000#dmpD9[;2]; kscCollapsed:2000#dmpD10[;2])];
  w["b2_acf"; ([] lag:1+til 200; singleSite:dmpAcfSv 0; kscBlock:dmpAcfSv 1; kscCollapsed:dmpAcfSv 2)];
  w["b2_compare"; dmpSvT];
  w["b3_path"; ([] t:til 1500; y:dmpY; hTrue:dmpSv`h; hMean:avg each dmpHc; hQ05:.mc.qt[.05] each dmpHc; hQ95:.mc.qt[.95] each dmpHc; hMeanSite:avg each dmpHs)];
  w["b3_var99"; ([] var99:dmpVar)];
  / C1: the chain, the signs, the mixing table
  w["c1_chain"; ([] i:til count dmpG`cs; c:dmpG`cs; sigma_u:sqrt dmpG`s2s)];
  w["c1_mix"; dmpRm];
  / C2: draws and the fill curve
  w["c2_draws"; ([] const:dmpDp[;0]; ticks:dmpDp[;1]; logQueue:dmpDp[;2]; imbalance:dmpDp[;3])];
  w["c2_curve"; dmpCurve];
  w["c2_acf"; ([] lag:1+til 100; const:dmpAcfP 0; ticks:dmpAcfP 1; logQueue:dmpAcfP 2; imbalance:dmpAcfP 3)];
  / C3: the counts, and τ by Gibbs against the exact posterior
  w["c3_counts"; ([] minute:1+til count dmpNc; trades:dmpNc)];
  w["c3_tau"; update gibbs:dmpTauG from dmpEx];
  / D1–D3: the algo table, the shrunk markouts, the venue table
  w["d1_algos"; dmpSlT];
  w["d2_shrunk"; select horizonSec:`long$horizon%0D00:00:01, sym, n, ybar, se, post, lo, hi from dmpSh2];
  w["d3_venues"; dmpVT];
  w["d3_centring"; ([] param:`ticks`logQueue`imbalance`alphaARCA; essCentred:.gb.ess each flip dmpDD3[;2 3 4 5]; essUncentred:.gb.ess each flip dmpDD3u[;2 3 4 5])] };

-1"dump → gibbsDump[]  writes ",DMPDIR,"/gibbsData.txt; then chainDump[] writes bench/*.csv";

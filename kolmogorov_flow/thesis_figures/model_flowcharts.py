"""Writes model_flowcharts.tex, the TikZ flowcharts of all models except the local EDMD with carried vorticity. usage: python model_flowcharts.py"""
B=chr(92)
def fig(body,cap,lab):
    return B+"begin{figure}[H]\n"+B+"centering\n"+B+"begin{tikzpicture}[flow]\n"+body.strip()+"\n"+B+"end{tikzpicture}\n"+B+"caption{"+cap+"}\n"+B+"label{fig:"+lab+"flow}\n"+B+"end{figure}\n"
def w(name,y,t,st="wide"): return rf"\node[{st}] ({name}) at (0,{y}) {{{t}}};"
def two(y,l,r): return rf"\node[blue] (l) at (-3.25,{y}) {{{l}}};"+"\n"+rf"\node[orange] (r) at (3.25,{y}) {{{r}}};"
def split(a,y): return rf"\coordinate (split) at (0,{y});"+"\n"+rf"\draw[->] ({a}.south) -- (split) -| (l.north);"+"\n"+r"\draw[->] (split) -| (r.north);"
def join(b): return rf"\draw[->] (l.south) -- (l.south |- {b}.north);"+"\n"+rf"\draw[->] (r.south) -- (r.south |- {b}.north);"
def ar(a,b,t=""): return rf"\draw[->] ({a}) -- "+(rf"node[right,lab]{{{t}}} " if t else "")+f"({b});"
def loop(a,b,t="next step"): return rf"\draw[->,dashed] ({a}.west) -- node[above,lab]{{{t}}} (-6.9,0 |- {a}.west) |- ({b}.west);"
def rloop(a,y,x,t): return rf"\draw[->] ({a}.east) -- node[above,lab]{{{t}}} (6.9,0 |- {a}.east) |- ({x},{y});"
N="\n"
F=[]
F.append(("operator",N.join([
 w("in",0,r"\textbf{Last five window operators} $\tilde{A}_{k-4},\dots,\tilde{A}_k$\\ each fitted to $w=50$ snapshot pairs"),
 two(-2.5,r"\textbf{Last operator kept}\\ $\hat{A}_{k+1}\coloneqq\tilde{A}_k$",r"\textbf{Network for operators}\\ $\hat{A}_{k+1}\coloneqq\tilde{A}_k+$ change predicted\\ by a neural network"),
 split("in",-1.25), w("st",-4.9,r"\textbf{DMD step}\\[2pt] $\hat{\mathbf{z}}_{k+1}=\hat{A}_{k+1}\mathbf{z}_k$","gray"), join("st"),
 w("out",-6.8,r"\textbf{Next snapshot} $\hat{\mathbf{x}}_{k+1}=U_r\hat{\mathbf{z}}_{k+1}$"), ar("st","out"), loop("out","in")]),
 r"One step of a forecast with window operators. Either the last operator is kept (frozen DMD), or a network predicts the next one. In the next step, $\hat{A}_{k+1}$ and $\hat{\mathbf{z}}_{k+1}$ take the place of $\tilde{A}_k$ and $\mathbf{z}_k$."))
F.append(("snapshot",N.join([
 w("in",0,r"\textbf{Last five snapshots} $\mathbf{z}_{k-4},\dots,\mathbf{z}_k$\\ in $200$ POD coordinates"),
 w("net",-2.0,r"\textbf{Network for snapshots}\\ $\hat{\mathbf{z}}'_{k+1}\coloneqq\mathbf{z}_k+$ change predicted by a neural network","orangew"),
 w("fit",-4.1,r"\textbf{Refit}\\ add $\hat{\mathbf{z}}'_{k+1}$ to the window, drop the oldest snapshot,\\ and fit the window operator $\hat{A}_{k+1}$","bluew"),
 w("st",-6.2,r"\textbf{DMD step}\\[2pt] $\hat{\mathbf{z}}_{k+1}=\hat{A}_{k+1}\mathbf{z}_k$","gray"), w("out",-8.1,r"\textbf{Next snapshot} $\hat{\mathbf{x}}_{k+1}=U_r\hat{\mathbf{z}}_{k+1}$"),
 ar("in","net"),ar("net","fit"),ar("fit","st"),ar("st","out"), loop("net","in"), r"\draw[->,dashed] (out.east) -- node[above,lab]{next step} (6.9,0 |- out.east) |- (st.east);"]),
 r"One step of the forecast with a network for snapshots, followed by a refit. The network receives its own predictions in the next step, and the DMD step receives its own. Without the refit, $\hat{\mathbf{z}}'_{k+1}$ is the forecast."))
F.append(("learned",N.join([
 w("in",0,r"\textbf{Snapshot} $\mathbf{x}_k$ in $200$ POD coordinates $\mathbf{z}_k$"),
 two(-2.3,r"\textbf{State}\\ $\mathbf{z}_k\in\mathbb{R}^{200}$",r"\textbf{Learned features}\\ $\mathbf{g}_\theta(\mathbf{z}_k)\in\mathbb{R}^{100}$\\ from a neural network"),
 split("in",-1.05), w("st",-4.6,r"\textbf{EDMD step}\\[2pt] $\boldsymbol{\psi}_{k+1}=K\boldsymbol{\psi}_k$,\quad $\boldsymbol{\psi}_k=[\mathbf{z}_k;\,\mathbf{g}_\theta(\mathbf{z}_k)]$\\[2pt] $K$ is fitted by least squares","gray"), join("st"),
 w("out",-6.8,r"\textbf{Next snapshot} $\hat{\mathbf{x}}_{k+1}$\\ from the first $200$ entries of $\boldsymbol{\psi}_{k+1}$"), ar("st","out"),
 r"\draw[->,dashed] (st.west) -- node[above,lab]{next step} (-6.1,0 |- st.west) -- (-6.1,-5.75) -- (-2.2,-5.75) -- (-2.2,0 |- st.south);"]),
 r"One step of EDMD with a learned dictionary. The features are only computed at the start, and each further step multiplies by $K$ again. In training, the network is changed to lower the forecast error over $20$ steps, and $K$ is fitted again each time."))
F.append(("random",N.join([
 w("in",0,r"\textbf{Snapshot} $\mathbf{x}_k$ in $1000$ POD coordinates $\mathbf{z}_k$"),
 two(-2.3,r"\textbf{State}\\ $\mathbf{z}_k\in\mathbb{R}^{1000}$",r"\textbf{Random features}\\ $\tanh(G\mathbf{z}_k+\mathbf{c})\in\mathbb{R}^{120000}$\\ $G$ and $\mathbf{c}$ random and fixed"),
 split("in",-1.05), w("st",-4.6,r"\textbf{EDMD step}\\[2pt] $\hat{\mathbf{z}}_{k+1}=K\boldsymbol{\psi}(\mathbf{z}_k)$\\[2pt] $K$ is fitted by ridge regression","gray"), join("st"),
 w("cl",-6.6,r"\textbf{Keep in the training range}\\ limit each entry of $\hat{\mathbf{z}}_{k+1}$"), w("out",-8.4,r"\textbf{Next snapshot} $\hat{\mathbf{x}}_{k+1}=U_r\hat{\mathbf{z}}_{k+1}$"), ar("st","cl"),ar("cl","out"),loop("out","in")]),
 r"One step of EDMD with random features. The inputs of the features are scaled as in Section~\ref{sec:scaling}. The features are computed again at every step. The forecasts from five random draws of $G$ and $\mathbf{c}$ are averaged."))
F.append(("stochastic",N.join([
 w("in",0,r"\textbf{Snapshot} $\mathbf{x}_k$ in $200$ POD coordinates $\mathbf{z}_k$"),
 two(-2.3,r"\textbf{State}\\ $\mathbf{z}_k\in\mathbb{R}^{200}$",r"\textbf{Random features}\\ $\cos(G\mathbf{z}_k+\mathbf{c})\in\mathbb{R}^{5000}$\\ $G$ and $\mathbf{c}$ random and fixed"),
 split("in",-1.05), w("st",-4.4,r"\textbf{EDMD step}\\[2pt] $K\boldsymbol{\psi}(\mathbf{z}_k)$","gray"), join("st"),
 w("no",-6.4,r"\textbf{Add noise}\\ $\hat{\mathbf{z}}_{k+1}=K\boldsymbol{\psi}(\mathbf{z}_k)+1.5\,\mathbf{e}$,\\ $\mathbf{e}$ is a random one-step error from training","orangew"), w("out",-8.4,r"\textbf{Next snapshot of one member} $\hat{\mathbf{x}}_{k+1}$"), ar("st","no"),ar("no","out"),loop("out","in")]),
 r"One step of the stochastic forecaster. It is repeated for $20$ members, each with its own noise, which use five random draws of $G$ and $\mathbf{c}$ in turn."))
F.append(("twoscale",N.join([
 w("in",0,r"\textbf{Last two snapshots} $\mathbf{x}_{k-1},\ \mathbf{x}_k$\\ in $1000$ POD coordinates"),
 two(-2.7,r"\textbf{Large scales}\\ EDMD with random features\\ (Figure~\ref{fig:randomflow}), of which only\\ the first $200$ coordinates are kept",r"\textbf{Small scales}\\ coordinates $201$ to $1000$\\ at $t_{k-1}$ and $t_k$"),
 split("in",-1.2), r"\draw[->] (l.east) -- (r.west);",
 r"\node[gray,text width=54mm] (st) at (3.25,-5.3) {\textbf{Linear step}\\[2pt] small scales at $t_{k+1}=K_s\,\boldsymbol{\phi}_k$\\[2pt] $K_s$ is fitted by ridge regression};", ar("r","st"),
 w("out",-7.6,r"\textbf{Next snapshot} $\hat{\mathbf{x}}_{k+1}$\\ large scales $+$ small scales"), r"\draw[->] (l.south) -- (l.south |- out.north);", r"\draw[->] (st.south) -- (st.south |- out.north);", loop("out","in")]),
 r"One step of the two-scale model. The vector $\boldsymbol{\phi}_k$ contains the small scales at $t_{k-1}$ and $t_k$, $1000$ random features of the large scales at $t_k$, and a constant. The large scales affect the small scales, but not the other way around."))
F.append(("localrandom",N.join([
 w("in",0,r"\textbf{Snapshot} $\widehat{q}^{(k)}$ on a $64\times64$ grid"),
 w("pa",-1.95,r"\textbf{Local features around each point}\\ POD coordinates $\mathbf{z}\in\mathbb{R}^{40}$ of a $5\times5$ velocity patch,\\ then $4096$ random features $\tanh(G\mathbf{z}+\mathbf{c})$","orangew"),
 w("st",-4.45,r"\textbf{EDMD step}\\[2pt] $\widehat{q}^{(k+1)}_{\boldsymbol{\kappa}}\approx\widehat{q}^{(k)}_{\boldsymbol{\kappa}}+\sum_j a_{j,\boldsymbol{\kappa}}\,\widehat{\psi}^{(k)}_{j,\boldsymbol{\kappa}}$\\[2pt] $a_{j,\boldsymbol{\kappa}}$: block of $K$ for the wavenumber $\boldsymbol{\kappa}$,\\ fitted by least squares","gray"),
 w("cl",-6.85,r"\textbf{Keep in the training range}\\ limit each $|\widehat{q}^{(k+1)}_{\boldsymbol{\kappa}}|$"), w("out",-8.65,r"\textbf{Next snapshot} $\widehat{q}^{(k+1)}$"),
 ar("in","pa"),ar("pa","st"),ar("st","cl","after the last pass"),ar("cl","out"), r"\draw[->] (st.east) -- node[above,lab]{next pass} (6.4,0 |- st.east) |- (pa.east);", loop("out","in")]),
 r"One step of the local EDMD model with random features. The model uses six passes, and each pass after the first also uses patches of the change that the pass before predicts. The forecasts from five random draws of $G$ and $\mathbf{c}$ are averaged."))
F.append(("fno",N.join([
 w("in",0,r"\textbf{Last two snapshots} $\mathbf{x}_{k-1},\ \mathbf{x}_k$ on a $128\times128$ grid"),
 w("li",-1.7,r"\textbf{Lift}\\ $64$ channels at each grid point"),
 two(-4.1,r"\textbf{Low wavenumbers}\\ DFT, multiply the lowest $32$ modes\\ in each direction by learned\\ weights, inverse DFT",r"\textbf{Each grid point}\\ multiply the channels\\ by a learned matrix"),
 split("li",-2.75), w("st",-6.3,r"\textbf{Add both and apply a nonlinear function}","gray"), join("st"),
 w("pr",-8.1,r"\textbf{Project}\\ velocity change at each grid point"), w("out",-9.9,r"\textbf{Next snapshot} $\hat{\mathbf{x}}_{k+1}=\mathbf{x}_k+$ change"),
 ar("in","li"),ar("st","pr","after the fourth layer"),ar("pr","out"), r"\draw[->] (st.east) -- node[above,lab]{next layer} (6.9,0 |- st.east) |- (3.25,-2.75);", loop("out","in")]),
 r"One step of the Fourier neural operator on the $128^2$ grid with two snapshots. The nonlinear function is not applied in the fourth layer. The version on the $64^2$ grid uses one snapshot, $96$ channels and $28$ modes. The forecasts of five networks are averaged."))
F.append(("reservoir",N.join([
 w("in",0,r"\textbf{Snapshot} $\mathbf{x}_k$ in $1000$ POD coordinates $\mathbf{z}_k$"),
 two(-2.5,r"\textbf{State}\\ $\mathbf{z}_k\in\mathbb{R}^{1000}$",r"\textbf{Reservoir} of $160{,}000$ nodes\\ $\mathbf{r}_k=(1-\alpha)\mathbf{r}_{k-1}$\\ $\quad+\,\alpha\tanh(W\mathbf{r}_{k-1}+G\mathbf{z}_k+\mathbf{c})$\\ $W$, $G$ and $\mathbf{c}$ random and fixed"),
 split("in",-1.05), w("st",-4.9,r"\textbf{Linear step}\\[2pt] $\hat{\mathbf{z}}_{k+1}=K[\mathbf{r}_k;\,\mathbf{z}_k]$\\[2pt] $K$ is fitted by ridge regression","gray"), join("st"),
 w("cl",-6.9,r"\textbf{Keep in the training range}\\ limit each entry of $\hat{\mathbf{z}}_{k+1}$"), w("out",-8.7,r"\textbf{Next snapshot} $\hat{\mathbf{x}}_{k+1}=U_r\hat{\mathbf{z}}_{k+1}$"), ar("st","cl"),ar("cl","out"),loop("out","in")]),
 r"One step of the reservoir computer. Tuning chose the leak rate $\alpha=1$ and the spectral radius $0$, so $W=0$ and the final reservoir has no memory of earlier snapshots. The forecasts from five random draws are averaged."))
F.append(("diffusion",N.join([
 r"\node[blue] (l) at (-3.25,0) {\textbf{Last two snapshots}\\ $\mathbf{x}_{k-1},\ \mathbf{x}_k$ on a $128\times128$ grid};", r"\node[orange] (r) at (3.25,0) {\textbf{Random noise}\\ in place of the change};",
 w("st",-2.3,r"\textbf{Remove some noise}\\ the U-Net of Figure~\ref{fig:unetflow} estimates the change\\ from its noisy version and the snapshots","gray"), join("st"),
 w("ch",-4.6,r"\textbf{Change} from $t_k$ to $t_{k+1}$"), w("out",-6.3,r"\textbf{Next snapshot of one sample}\\ $\hat{\mathbf{x}}_{k+1}=\mathbf{x}_k+$ change"),
 ar("st","ch","after $100$ steps"),ar("ch","out"), r"\draw[->] (st.east) -- node[above,lab]{less noise} (6.7,0 |- st.east) |- (r.east);", r"\draw[->,dashed] (out.west) -- node[above,lab]{next step} (-6.9,0 |- out.west) |- (l.west);"]),
 r"One step of the conditional diffusion model. The network is trained to remove noise of random strength from the true change. The forecasts of $80$ samples are averaged, $16$ from each of five networks."))
F.append(("unet",N.join([
 w("in",0,r"\textbf{Last two snapshots} $\mathbf{x}_{k-1},\ \mathbf{x}_k$ on a $128\times128$ grid"),
 two(-2.7,r"\textbf{Down}\\ convolutions on the grids\\ $128^2$, $64^2$, $32^2$ and $16^2$",r"\textbf{Up}\\ convolutions on the grids\\ $16^2$, $32^2$, $64^2$ and $128^2$"),
 r"\draw[->] (in.south) -- (0,-1.2) -| (l.north);", r"\draw[->] (l.east |- 0,-2.45) -- (r.west |- 0,-2.45);", r"\draw[->] (l.east |- 0,-2.95) -- (r.west |- 0,-2.95);",
 w("ch",-5.0,r"\textbf{Change} from $t_k$ to $t_{k+1}$","gray"), r"\draw[->] (r.south) -- (r.south |- ch.north);", w("out",-6.8,r"\textbf{Next snapshot} $\hat{\mathbf{x}}_{k+1}=\mathbf{x}_k+$ change"), ar("ch","out"), loop("out","in")]),
 r"One step of the U-Net. The fields on each grid on the way down are also given to the same grid on the way up. On the two coarsest grids, attention layers are also used. The forecasts of five networks are averaged."))
out=B+r"tikzset{flow/.style={"+N+r"  box/.style={draw,rounded corners=2pt,align=flush center,font=\small,inner sep=5pt,minimum height=11mm,text width=54mm},"+N+r"  wide/.style={box,text width=78mm},"+N+r"  blue/.style={box,fill=blue!8},orange/.style={box,fill=orange!12},"+N+r"  bluew/.style={wide,fill=blue!8},orangew/.style={wide,fill=orange!12},gray/.style={wide,fill=black!6},"+N+r"  lab/.style={font=\footnotesize,align=center}}}"+N+N
out=out.replace("blue/.style","bluebox/.style").replace("orange/.style","orangebox/.style").replace("gray/.style","graybox/.style")
body=N.join(fig(b,c,l) for l,b,c in F)
for n in ("blue","orange","gray"): body=body.replace(rf"\node[{n}]",rf"\node[{n}box]").replace(rf"\node[{n},",rf"\node[{n}box,")
open("model_flowcharts.tex","w").write(out+body)

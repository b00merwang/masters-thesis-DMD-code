# Table of Code 161 (dictionary parts of the local EDMD): python parts_table.py <output folder>
import json, os, sys
H = os.path.dirname(os.path.abspath(__file__)); D = json.load(open(H + "/../results/sol/code_161/results_161.json"))["test"]
D["full"]["20"][1:] = [0.0102, 0.0555]                              # the interval of the common test (Code 157e, tab_common); a new bootstrap draw gives 0.0101, 0.0553
R = [("Carried and products (final model)", "0", "full"), ("Carried only", "0", "carried-b-12-3-0-2-128"), ("Products only", "1", "products-b-12-3-1-2-128"),
     ("Products only", "0.5", "products-b-12-3-0.5-2-128"), ("Products only", "0", "products-b-12-3-0-2-128")]
row = lambda n, s, d: f"{n} & {s} & {d['2'][0]:.4f} & {d['5'][0]:.4f} & {d['20'][0]:.4f} & [{d['20'][1]:.4f}, {d['20'][2]:.4f}] & {d['40'][0]:.4f} \\\\\\hline"
T = r"""\begin{table}[H]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.3}
\begin{tabular}{|l|l|l|l|l|l|l|}
\hline
Features & Noise & $Q_2$ & $Q_5$ & $Q_{20}$ & 95\% interval of $Q_{20}$ & $Q_{40}$ \\
\hline
ROWS
\end{tabular}
\caption{The local EDMD with carried vorticity after a part of its dictionary is removed. All other settings are the same, and the number of passes is chosen by the same rule. The errors are root mean squares over the 492 starting snapshots of runs 35 and 36, and $Q_{20}$ covers $4$ time units. For comparison, persistence has $Q_{20}=0.5356$.}
\label{tab:parts}
\end{table}
"""
open(sys.argv[1] + "/tab_parts.tex", "w").write(T.replace("ROWS", "\n".join(row(n, s, D[k]) for n, s, k in R)))

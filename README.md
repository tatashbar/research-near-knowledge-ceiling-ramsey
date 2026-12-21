# Research near a knowledge ceiling in a Ramsey model with rival research capital

Tohid Atashbar. Version 1.0, 16 December 2026. Not yet peer reviewed.
DOI: https://doi.org/10.5281/zenodo.25305675 (all versions). Version 1.0: https://doi.org/10.5281/zenodo.25305676

## What this is

A paper (`paper/knowledge_ceiling.pdf`, with its LaTeX source), the programs behind its examples and numerical
checks (`code/`), and their saved outputs (`results/`).

## Summary

A planner owns capital and knowledge. Capital produces goods or, if moved to a laboratory, new knowledge, so
research uses the same capital that would otherwise produce output. Knowledge can be raised only up to a ceiling
a little above its inherited level, and the planner may also not research at all and keep saving forever. Which
inherited capital stocks pay for the last ideas, and when?

- **Value of a small ceiling.** The value of a ceiling increment h, per unit of knowledge, tends to the largest
  discounted surplus M(t) of buying one unit of knowledge at some date t along the path without research: the
  value of the extra output from t on minus the output lost by moving capital into the laboratory. The formula
  holds for every research schedule, including short bursts. Near-optimal plans buy almost all the available
  knowledge, at dates close to the maximizers of M.
- **A unique cutoff stock.** The surplus at a date has the sign of a benefit-cost index Gamma of the capital stock
  at that date. Gamma is strictly increasing, from 0 to infinity, so there is a unique cutoff K_c with
  Gamma(K_c) = 1. If the path without research never has capital above K_c, the ordinary plan is the unique
  optimum for all small ceilings (also at K_c itself when research is strictly concave at zero); if it does,
  research has positive value.
- **Timing.** Knowledge is bought when capital exceeds the cutoff: at once for every stock above the cutoff when
  the cutoff lies above the steady state, and, when the cutoff lies below the steady state, only after a poor economy's
  capital has grown past it, at a purchase stock that does not depend on where the economy started.
- **Borderline.** When the steady state sits exactly at the cutoff, a bound on research capacity makes the
  ordinary plan optimal from every stock at or below the steady state for all ceilings in an explicit range.
- **Feasible explosion.** Without a ceiling, the technology of the examples allows knowledge to become infinite
  at a finite date on a feasible plan.

Limits. The results are local in the size of the ceiling (outside the borderline case the range is not
computed). Existence of an optimal plan when research is valuable, the date at which the ceiling is reached, and
the problem without a ceiling, whose answer depends on how welfare after an explosion is counted, are not
studied. The borderline case is settled only under a capacity condition. Production is Cobb-Douglas, utility is
isoelastic, and there is no labour. The three examples are constructed, not calibrated; their cutoffs and dates
are computed in double precision and not certified. The closest earlier work studies finite-time growth
explosions under given allocation rules (Aghion, Jones and Jones 2019; Nordhaus 2021; Davidson 2021; Trammell and
Korinek 2023; Jones and Tonetti 2026) and optimal versus fixed saving along a given technology path
(Fernandez-Villaverde 2026); Tsur and Zemel (2007) show a critical capital stock for the take-off of
recombinant growth when research is financed out of output, with poorer growing economies starting research
once their capital reaches a turnpike level. Here the planner chooses saving and rival research
capital together, and the question is local: the purchase of the last ideas below a ceiling.

## How to run

Python 3.11.0 with NumPy and SciPy (`requirements.txt`). From any folder:

    python3 -I code/examples.py
    python3 -I code/plan_tests.py
    python3 -I code/comparative.py

(On Windows, `py -3 -I` in place of `python3 -I`; give the path to the program.) The first gives the numbers of
the three examples and Tables 1 and 2 and writes `results/examples.out`; the second runs the checks on explicit
plans and writes `results/plan_tests.out`; the third gives Table 3 and writes `results/comparative.out`. Together
they take about ten minutes. `code/README.md` gives the output files, the run times and the statements of the
paper that each program supports. To rebuild the paper: `pdflatex knowledge_ceiling.tex`, three times, in
`paper/`; the reference list is written out in the source, so no bibliography program is needed.

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of two AI systems, Astra 6.3 (OpenAI)
and Claude Fable 5.2 (Anthropic), under the author's direction and step-by-step guidance. The author chose the
problem, directed the work at each stage, decided which results to pursue and set the standards of verification.
Under that direction the AI systems were used to derive and check the proofs, to write the programs, to run the
computations and to draft the text. The author has read the statements of the results and followed the overall
structure of the proofs, but has not checked every argument line by line. The line-by-line verification was
delegated to a second AI system, Claude Fable 5.2, which checked the arguments separately and corrected them where
needed. The author is responsible for the content and for any errors. The results have not yet been peer
reviewed.

The views expressed are those of the author and do not necessarily represent the views of the IMF, its Executive
Board, or IMF management.

## Licence

Paper, saved outputs and text: CC BY 4.0. Programs: MIT License. See `LICENSE`.

## How to cite

Atashbar, T. (2026). *Research near a knowledge ceiling in a Ramsey model with rival research capital.* Version 1.0, 16 December 2026. https://doi.org/10.5281/zenodo.25305675 (all versions); https://github.com/tatashbar/research-near-knowledge-ceiling-ramsey.

> This repository is part of the **experiments** I run in [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio) using different AI models. I choose each problem, propose an approach, and guide the work step by step. I follow the main reasoning and decide whether to accept it, reject it, or suggest an alternative. I generally review the text and code at a high level, looking more closely when needed. So if you ask me about a specific detail later, I'll probably need to revisit it to refresh my memory. Any errors are mine. The results have not yet been peer reviewed.

# Petrostates & Conflict Initiation

**Do vulnerable petrostate leaders start wars to survive at home?** A from-scratch
count-data study with an interactive dashboard, based on my own research.

> Poisson regression (IRLS) and a negative binomial (MLE) on ~5,600 country-years,
> modeling how **coup risk** and **petrostate status** drive militarized interstate
> disputes — with the petrostate × coup-risk interaction as the centerpiece.

## View it

Open **[`project-petrostates.html`](project-petrostates.html)** in a browser
(self-contained). GitHub Pages serves it via the redirect `index.html`.

## Highlights

- Coup risk (IRR ≈ 1.76) and petrostate status (IRR ≈ 2.09) both raise conflict; the
  interaction is positive — petrostates have a steeper coup-risk → conflict slope.
- 86% of country-years see zero disputes and the data are over-dispersed (α ≈ 1.5),
  so the negative binomial beats Poisson on AIC.

## Run the analysis

```bash
pip install numpy pandas matplotlib
python petro_conflict.py
```

## Data

`data/petro_panel.csv` is a calibrated simulation matched to the paper's findings.
Flip `USE_REAL_DATA` to run on the real merged panel (peacesciencer + Haber–Menaldo +
Sudduth/Belkin–Schofer coup risk).

— Ali Karimzadeh Barenji

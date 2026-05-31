# final-dissertation-ronan-BOUINIER-neoma-
Adoption of Tokenized Investment Funds Drivers and Differences across Liquidity Profiles 2026
Adoption of Tokenized Investment Funds  : Reproducible Analysis
This repository contains the Python code and survey data used for the quantitative analysis of the MSc Finance dissertation "Adoption of Tokenized Investment Funds: Drivers and Differences across Liquidity Profiles" (NEOMA Business School, 2025–2026).

It is published so that anyone can reproduce every statistic, table and figure reported in the dissertation by running the script on the data. The numbers in the dissertation are the direct output of this code.

Contents
File	Description
analyze_tokenized_funds.py	Full analysis script (loading, cleaning, reliability, regressions, ANOVA, moderation, figures, CSV export)
tokenized_funds_data.xlsx	Anonymised survey data (Qualtrics export with all personal data removed)
requirements.txt	Python dependencies

Privacy note. The data file is anonymised: IP addresses, names, e-mail addresses, exact geolocation and respondent IDs have been removed. Only the analytical columns (Q1–Q35_1) and harmless response metadata remain, so the results reproduce exactly while no respondent can be identified.


How to reproduce
# 1. install dependencies

pip install -r requirements.txt

# 2. run the analysis

python analyze_tokenized_funds.py --data tokenized_funds_data.xlsx --out outputs

The script prints all results to the console and writes:

●	outputs/results_descriptives.csv
●	outputs/results_correlations.csv
●	outputs/results_regression.csv
●	10 figures (outputs/fig*.png)


Expected key results (N = 57)
Running the script should reproduce the following values exactly:

Descriptive statistics & reliability

Construct	Mean	SD	Cronbach α
Adoption Intention	4.61	0.94	0.727
Perceived Benefits	5.12	0.60	0.556
Perceived Risks	4.80	0.79	0.757
Liquidity Differentiation	4.20	1.23	0.878
Trust in Issuer	5.64	0.71	0.586

Regression of adoption intention

Predictor	Model 1 β	Model 2 β
Perceived Benefits	+1.020 ***	+0.689 ***
Perceived Risks	−0.271 .	−0.468 **
Liquidity Differentiation	+0.151 .	−0.087 ns
Trust in Issuer	+0.246 .	+0.337 *
Blockchain Familiarity	—	+0.173 *
Experience	—	+0.348 *
R² / Adj. R²	0.514 / 0.477	0.623 / 0.578

Significance: *** p < .001, ** p < .01, * p < .05, . p < .10, ns = not significant.

Experience and liquidity preference

●	Correlation (experience × preference for liquid-fund tokenisation): r = 0.78, p < .001
●	One-way ANOVA across experience groups: F = 28.2, p < .001
●	One-sample t-test of the liquidity index vs the scale midpoint (4): t = 1.25, p = .22 (sample not significantly different from neutral)

Method summary
●	Composite indices: each construct = unweighted mean of its 7-point Likert items.
●	Reliability: Cronbach's alpha.
●	Hypothesis tests: ordinary least squares regression (two nested models).
●	Experience analysis: simple regression, one-way ANOVA, and a mean-centred interaction (moderation) term.

To adapt the script to a different questionnaire, edit the ITEMS and META_COLS dictionaries at the top of analyze_tokenized_funds.py.



Ronan BOUINIER  MSc Finance CIB APP, NEOMA Business School. Analysis in Python 3 (pandas, numpy, scipy, matplotlib).

<img width="471" height="639" alt="image" src="https://github.com/user-attachments/assets/cc1f6bc5-3dc4-449f-a8dd-d3e24dfc928d" />

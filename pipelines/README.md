# Pipelines

End-to-end run order for each model family: what executes, in what order, with the
measured cost and the traps that cost a run.

| file | model | dataset it documents |
|---|---|---|
| [scgpt.md](scgpt.md) | scGPT, scGenePT | `data/cd4_perturb_data/cd4_perturb_<cond>_v3pub` |
| [pie.md](pie.md) | PIE | `data/pie_data/cd4_perturb_wide_sorted` |
| [state.md](state.md) | STATE | `data/state_data/cd4_perturb_wide_cs` |

Conventions these share:

- **PIE eats raw counts** at the filter's own gene width; never run scGPT preprocessing for
  it. **STATE eats log-normalised counts** at a fixed gene list and never uses GEARS.
  Both read the *same* filter output.
- Every stage refuses to overwrite. `OVERWRITE=1` is always deliberate.
- Each model has its own conda env; they cannot be merged (torch and pandas pins conflict).

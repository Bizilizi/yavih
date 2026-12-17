![beijing_opera](assets/header.png)

TODO: [Paper](https://…) · [Homepage](https://…) · [Dataset](https://…) · [Licence](https://…) · [setup.md](setup.md)

<!-- yavih:glance begin (generated from benchmark.yaml: python -m yavih.doctables --glance beijing_opera --write) -->
| At a glance | Beijing Opera Percussion |
|---|---|
| **Task** | Sound classification · audio |
| **Modality** | Audio |
| **Size** | 48 fold fold00 / 47 fold fold01 / 47 fold fold02 / 47 fold fold03 / 47 fold fold04 · 4 classes |
| **Headline** | `top1_acc_mean` · chance 25 % |
| **Data** | Public download; fetched unattended · 0.069 GB of media · how: [setup.md](setup.md) |
| **Licence** | CC BY 4.0 (Zenodo record 1285212); the archive's Freesound readme names CC BY 3.0 for each stroke |
| **Protocol** | Version 1 · scorer `clf` · needs yavih >=1.2,<2 · `yavih bench fetch beijing_opera` |
<!-- yavih:glance end -->

## The task

TODO: what a model is asked to do, in human terms, for a reader deciding whether this benchmark is for them: one
example input and the answer it expects. How to write this page: https://github.com/Bizilizi/yavih/blob/main/docs/writing-a-readme.md

<!-- once rendered (python -m yavih.previews beijing_opera --suggest --write, then python -m yavih.previews beijing_opera), un-comment:
![TODO: what the figure shows](assets/preview.png)
-->

## The data

TODO: what the recordings are and where they come from, the official splits in prose, the licence in words.
(Scaffolded from `libricount`: the glance above shows `libricount`'s numbers until this benchmark's manifest replaces them.)

## How it is scored

TODO: the metric and why it fits the task; chance and the floor in words; what is not this benchmark (variants,
aliases, near-misses), one sentence each.

## Reference numbers

TODO: published numbers with their citation and why they are (not) comparable to a frozen-feature probe; or delete
this optional section.

## Citation

```bibtex
TODO: the BibTeX entry of the paper
```

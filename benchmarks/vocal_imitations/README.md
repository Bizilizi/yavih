![vocal_imitations](assets/header.png)

TODO: [Paper](https://…) · [Homepage](https://…) · [Dataset](https://…) · [Licence](https://…) · [setup.md](setup.md)

<!-- yavih:glance begin (generated from benchmark.yaml: python -m yavih.doctables --glance vocal_imitations --write) -->
| At a glance | vocal_imitations |
|---|---|
| **Task** | Sound classification · audio |
| **Modality** | Audio |
| **Size** | 195 fold fold00 / 195 fold fold01 / 194 fold fold02 / 194 fold fold03 / 194 fold fold04 · 10 classes |
| **Headline** | `top1_acc_mean` · chance 10 % |
| **Data** | Public download; fetched unattended · 0.31 GB of media · how: [setup.md](setup.md) |
| **Licence** | Creative Commons Attribution 4.0 International (CC BY 4.0); the copyright of the audio remains with the owners of the source videos (dataset page) |
| **Protocol** | Version 1 · scorer `clf` · needs yavih >=1.2,<2 · `yavih bench fetch vocal_imitations` |
<!-- yavih:glance end -->

## The task

TODO: what a model is asked to do, in human terms, for a reader deciding whether this benchmark is for them: one
example input and the answer it expects. How to write this page: https://github.com/Bizilizi/yavih/blob/main/docs/writing-a-readme.md

<!-- once rendered (python -m yavih.previews vocal_imitations --suggest --write, then python -m yavih.previews vocal_imitations), un-comment:
![TODO: what the figure shows](assets/preview.png)
-->

## The data

TODO: what the recordings are and where they come from, the official splits in prose, the licence in words.
(Scaffolded from `voxlingua107`: the glance above shows `voxlingua107`'s numbers until this benchmark's manifest replaces them.)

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

![IntPhys 2019](assets/header.png)

[Paper](https://arxiv.org/abs/1803.07616) · [Homepage](https://intphys.cognitive-ml.fr/) · [Dataset](https://intphys.cognitive-ml.fr/download.html) · [Licence](https://creativecommons.org/licenses/by/4.0/) · [Scoring code](https://github.com/facebookresearch/jepa-intuitive-physics) · [setup.md](setup.md)

<!-- yavih:glance begin (generated from benchmark.yaml: python -m yavih.doctables --glance intphys2019 --write) -->
| At a glance | IntPhys 2019 |
|---|---|
| **Task** | Training-free possible vs impossible · visual, temporal |
| **Modality** | Video |
| **Size** | 360 dev |
| **Headline** | `rel_acc` · chance 50 % |
| **Data** | Public download; fetched unattended · 2.4 GB of media · how: [setup.md](setup.md) |
| **Licence** | CC BY 4.0: the download page says "This dataset is released under the Creative Commons Attribution 4.0 International License". The starting kit's score.py (copied into intphys_score.py) states no licence; the V-JEPA evaluation code copied … |
| **Protocol** | Version 1 · scorer `intphys2019` (the folder's own) · needs yavih >=1.1,<2 · `yavih bench fetch intphys2019` |
<!-- yavih:glance end -->

## The task

Is a model surprised when the physics breaks? Each item is a quadruplet of short rendered movies of one scene: two
possible movies and two impossible ones, in which an object vanishes behind an occluder and never comes back,
changes shape while hidden, or reappears somewhere it could not have travelled to. Only the event differs between
the four movies, and every impossible movie is matched with a possible one that shows the same frames up to the
moment the physics breaks.

Nothing is trained and no labels are used. The model watches each movie on its own and reports its surprise, its
error at predicting the next frames, window by window through the movie. A pair is right when the possible movie
surprises the model less than its impossible match.

![One quadruplet of block O1: the first and the last frame of its two possible and two impossible movies](assets/preview.png)

![The impossible movie of pair b: the cube goes behind the screen, and the screen comes down on nothing](assets/clip.gif) · [mp4](assets/clip.mp4)

## The data

IntPhys 2019 (Riochet et al., TPAMI 2022) was rendered with Unreal Engine 4 by the Cognitive Machine Learning team
(CoML, ENS / Inria) for a challenge on intuitive physics. Its three blocks test three principles that infants grasp
in their first months: object permanence (O1, objects do not pop in or out of existence), shape constancy (O2,
objects keep their shape) and spatio-temporal continuity (O3, objects move along continuous paths). The scenes vary
the number of objects, their motion and whether the event happens in view or behind an occluder.

This folder scores the labelled dev set: 30 quadruplets per block, 360 movies of 100 frames (288 x 288, about seven
seconds at 15 fps). The challenge's test set, 3 240 quadruplets, keeps its labels hidden and is scored only on the
challenge server; the 15 000 training movies show possible events only and are not needed here. The dataset is
released under the Creative Commons Attribution 4.0 licence.

## How it is scored

Within each matched pair the model's surprise is averaged over its windows, and the pair is right when the possible
movie's average is strictly lower, so chance is 50 % and a tie counts as wrong. A model may report several
surprises per window (V-JEPA uses five, one per number of context frames it sees before predicting), and a
sixth, "Filtered", takes the lowest of them in every window. The headline follows V-JEPA's figures: per block the
best of these rows, then the mean over the three blocks. Because that choice is made on the same 60 pairs per block
it scores, the "Filtered" row alone, which involves no choice, is reported next to it, together with every row and
the challenge's own relative and absolute error rates. The scoring code is V-JEPA's intuitive-physics evaluation
([facebookresearch/jepa-intuitive-physics](https://github.com/facebookresearch/jepa-intuitive-physics)) and the
challenge's starting-kit scorer, both copied into the folder.

With 60 pairs per block, one pair moves a block's accuracy by 1.7 points; the authors meant the dev set for tuning
rather than for fine comparisons. Low-level change alone goes a long way: a bridge with no model at all, whose surprise is how much the frames
drift from the last one it saw, scores 78 %, so a model's number is best read against such baselines as well as
against chance.

Not this benchmark: the challenge's test-set ranking (hidden labels), the paper's split into visible and occluded
scenes (the dev archive carries no such labels), and prompting a multimodal language model to say which movie is
impossible, which V-JEPA's paper also reports but which is a different protocol.

## Reference numbers

V-JEPA's published per-row results (`data_intphys/<model>/intphys/performance.csv` in the scoring repository),
reduced as its figures are, best row per block and then the mean, in percent:

| model | relative accuracy | O1 | O2 | O3 | Filtered row only |
|---|---:|---:|---:|---:|---:|
| V-JEPA ViT-H, VideoMix2M | 98.3 | 100.0 | 100.0 | 95.0 | 96.7 |
| V-JEPA ViT-L, VideoMix2M | 95.0 | 93.3 | 95.0 | 96.7 | 89.4 |
| V-JEPA ViT-H, HowTo100M | 94.4 | 93.3 | 93.3 | 96.7 | 88.9 |
| V-JEPA ViT-L, HowTo100M | 91.7 | 95.0 | 88.3 | 91.7 | 90.0 |
| VideoMAEv2 ViT-g | 59.4 | 55.0 | 65.0 | 58.3 | 53.3 |
| V-JEPA ViT-L, untrained (20 seeds) | 50.0 to 52.2 | | | | |

This folder's scorer reproduces every per-row value of the ViT-H HowTo100M file from the raw surprises the same
repository publishes. The numbers come from V-JEPA's own preprocessing (frames 0, 2, .., 96 at 224 pixels, 16-frame
windows); another bridge for the same model can land elsewhere.

## Citation

```bibtex
@article{riochet2022intphys,
  title   = {{IntPhys} 2019: A Benchmark for Visual Intuitive Physics Understanding},
  author  = {Riochet, Ronan and Castro, Mario Ynocente and Bernard, Mathieu and Lerer, Adam and Fergus, Rob and
             Izard, V{\'e}ronique and Dupoux, Emmanuel},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
  volume  = {44},
  number  = {9},
  pages   = {5016--5025},
  year    = {2022},
  doi     = {10.1109/TPAMI.2021.3083839}
}

@article{garrido2025intuitive,
  title   = {Intuitive physics understanding emerges from self-supervised pretraining on natural videos},
  author  = {Garrido, Quentin and Ballas, Nicolas and Assran, Mahmoud and Bardes, Adrien and Najman, Laurent and
             Rabbat, Michael and Dupoux, Emmanuel and LeCun, Yann},
  journal = {arXiv preprint arXiv:2502.11831},
  year    = {2025}
}
```

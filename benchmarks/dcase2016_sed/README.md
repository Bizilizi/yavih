![DCASE 2016 task 2](assets/header.png)

[Challenge task](https://dcase.community/challenge2016/task-sound-event-detection-in-synthetic-audio) · [HEAR 2021](https://hearbenchmark.com/) · [Dataset](https://archive.org/details/dcase2016_task2_train_dev) · [Licence](https://creativecommons.org/licenses/by/4.0/) · [setup.md](setup.md)

<!-- yavih:glance begin (generated from benchmark.yaml: python -m yavih.doctables --glance dcase2016_sed --write) -->
| At a glance | DCASE 2016 task 2 |
|---|---|
| **Task** | Sound event detection, multi-label · audio, temporal |
| **Modality** | Audio |
| **Size** | 44 train / 14 valid / 14 test · 11 classes |
| **Headline** | `event_onset_200ms_fms` |
| **Data** | Public download; fetched unattended · 0.76 GB of media · how: [setup.md](setup.md) |
| **Licence** | DCASE 2016 task 2 data by the organisers (Lafay, Benetos, Lagrange): the development archive is CC BY 3.0, the public test archive CC BY 4.0 (the archive.org items' licence fields); cite the IEEE DCASE 2016 Challenge. … |
| **Protocol** | Version 1 · scorer `dcase2016_sed` (the folder's own) · needs yavih >=1.1,<2 · `yavih bench fetch dcase2016_sed` |
<!-- yavih:glance end -->

## The task

Listen to a two-minute recording of an office and mark when each sound starts: someone clears their throat at 0.5 s,
coughs at 15.5 s, turns a page at 32.4 s, speaks at 46.4 s, drops a bunch of keys at 53.1 s, laughs, types, opens a
drawer, a phone rings, a door slams, someone knocks. There are 11 such classes, and every recording holds each of
them several times, alone or, in the polyphonic recordings, overlapping another. The answer is a list of events
(class, onset, offset); an onset counts as found when it lands within 200 ms of an annotated onset of the same class.

![Five seconds of a test mixture: a throat clearing, a drawer, and a cough overlapping a door slam, over the waveform and mel spectrogram](assets/preview.png)

## The data

The DCASE 2016 challenge's task 2 (Lafay, Benetos and Lagrange) built its recordings synthetically: isolated office
sounds recorded by the organisers were mixed over office background noise at three event-to-background ratios
(-6, 0 and +6 dB), with and without overlapping events. The 72 mixtures used here are the 18 development and 54
public-test mixtures of the challenge, 120 s each, 44.1 kHz mono, with 2 376 annotated events (216 per class). They
are 24 scenes, each rendered at the three event levels, over four background recordings: the three files of a scene
hold the same events at the same times over the same background, louder or quieter. The challenge also released 220
isolated training samples; this benchmark does not use them.

The split is HEAR 2021's: the 72 mixtures are pooled and re-divided by file into 44 for training, 14 for validation
and 14 for testing. The split is by file, so it separates the three versions of a scene: 10 of the 14 test files
have their scene, at another event level, among the training files. The development data is
released under CC BY 3.0 and the test data under CC BY 4.0, both on archive.org by the organisers.

## How it is scored

The scoring is HEAR 2021's, which runs sed_eval, the reference toolbox of the DCASE challenges. The headline,
`event_onset_200ms_fms`, is the event-based F-measure on onsets: a predicted event matches an annotated event of
the same class whose onset is within 200 ms, each event matched at most once, and precision and recall are counted
over all events of the 14 test files together. The secondary score, `segment_1s_er`, is the segment-based error rate
on one-second segments (substitutions, deletions and insertions over the annotated class-segments; lower is better),
the metric the 2016 challenge ranked by. A model that predicts nothing scores an F-measure of 0 and an error rate of 1.
A diagnostic, `event_onset_200ms_fms_unseen_scenes`, gives the headline over the 4 test files whose scene is in no
training file.

The features are frozen: HEAR's frame-wise classifier, a small multi-layer perceptron, is trained on the frames of
the training files, eight of HEAR's hyper-parameter settings are tried, and the setting, training epoch and event
smoothing that score best on the validation files are kept. Frame predictions become events by HEAR's decoding:
a 250 ms median filter over the frame probabilities, a threshold at 0.5, and events shorter than 125 or 250 ms
dropped. Split, readout, decoding and scores are copied from HEAR's code ([hear-preprocess](https://github.com/hearbenchmark/hear-preprocess),
[hear-eval-kit](https://github.com/hearbenchmark/hear-eval-kit)) and sed_eval ([sed_eval](https://github.com/TUT-ARG/sed_eval))
into the folder.

Not this benchmark: the 2016 challenge's own setup (training on the isolated samples and the development mixtures,
testing on the 54 public-test mixtures, ranked by the segment error rate); DCASE 2016 task 3 (real-life recordings);
and later DCASE detection tasks scored with PSDS.

## Reference numbers

On the HEAR leaderboard ([hear-leaderboard](https://github.com/hearbenchmark/hear-leaderboard) @ `7ebc0af`), the
best `event_onset_200ms_fms` on this task is 0.925 (CP-JKU PaSST 2lvl+mel), OpenL3 reaches 0.833 and wav2vec2 0.663;
two embeddings score 0 (CVSSP PANNS, Descript/MARL Wav2CLIP). Those numbers come from the same split,
readout and scores with HEAR's own embedding API; a yavih bridge decides the tokens and their hop itself, and the
training seeds differ, so they are the closest point of comparison, not the same experiment.

## Citation

```bibtex
@inproceedings{lafay2016dcase,
  title = {Sound Event Detection in Synthetic Audio: Analysis of the {DCASE} 2016 Task Results},
  author = {Lafay, Gr{\'e}goire and Benetos, Emmanouil and Lagrange, Mathieu},
  booktitle = {IEEE Workshop on Applications of Signal Processing to Audio and Acoustics (WASPAA)},
  year = {2017}
}

@inproceedings{turian2022hear,
  title = {{HEAR}: Holistic Evaluation of Audio Representations},
  author = {Turian, Joseph and Shier, Jordie and Khan, Humair Raj and Raj, Bhiksha and Schuller, Bj{\"o}rn W. and others},
  booktitle = {Proceedings of the NeurIPS 2021 Competitions and Demonstrations Track},
  series = {Proceedings of Machine Learning Research},
  volume = {176},
  pages = {125--145},
  year = {2022}
}
```

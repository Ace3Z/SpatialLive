<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logos/spatiallive-logo-dark.svg">
  <img src="assets/logos/spatiallive-logo-light.svg" width="300" alt="SpatialLive">
</picture>

# SpatialLive: Live 3D Referring Segmentation and Tracking

[Mahbod Tajdini](https://mahbodtajdini.com/)<sup>\*</sup> · [Arda C. Demirtas](https://ardacdemirtas.com/)<sup>\*</sup> · [Atakan Topaloğlu](https://atakan-topaloglu.github.io/)<sup>\*</sup> · [Serhan Çakmak](https://serhan-cakmak.github.io/)<sup>\*</sup><br>
<sup>\*</sup>Equal contribution

Supervisor: [Dr. Dániel Béla Baráth](https://danini.github.io/)

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logos/eth-logo-dark.svg">
  <img src="assets/logos/eth-logo-light.svg" height="24" alt="ETH Zürich">
</picture>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logos/divider-dark.svg">
  <img src="assets/logos/divider-light.svg" height="40" alt="">
</picture>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
<img src="assets/logos/cvg-logo.svg" height="34" alt="CVG, Computer Vision and Geometry Lab">
</p>

![Paper: coming soon](https://img.shields.io/badge/Paper-coming_soon-b31b1b) [![Poster (PDF)](https://img.shields.io/badge/Poster-PDF-215CAF)](assets/poster/SpatialLive_poster.pdf) [![Video (MP4)](https://img.shields.io/badge/Video-MP4-FF453A)](assets/video/SpatialLive_video.mp4)

**Ask in your own words. SpatialLive finds the object you mean in 3D, stays on it as you move, and answers questions about the room around you.**

[Overview](#overview) • [Installation](#installation) • [Quick start](#quick-start) • [Quest app](#quest-app) • [Benchmarks](#benchmarks)

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/teaser/teaser_still.png">
  <img src="assets/teaser/teaser.gif" width="960" alt="Four scenes: two objects and a colour, next to, below, and by name, each with the real outline">
</picture>

</div>

## Overview

A name like *"the chair"* rarely singles out one object. People say *"the television on the wooden cabinet next to the
fireplace"*. SpatialLive takes such a sentence and the posed images and depth maps so far, and returns the 3D mask of
that one object, then tracks it frame by frame.

- **No training.** It combines released models: Qwen-3D, SAM 3 and EdgeTAM.
- **Live.** Each question is grounded once; after that EdgeTAM tracks the object frame by frame, and in the app SAM 3
  looks again only after 3 s without a shown mask.
- **Questions.** Qwen-3D also answers short questions about the room in words, such as an object's colour. On our
  headset recordings, counting and "will it fit" answers were not reliable.

## Installation

Linux x86_64 with an NVIDIA GPU and conda. Two environments, because Qwen-3D and SAM 3 + EdgeTAM need different versions
of PyTorch and transformers. Tested on an NVIDIA RTX PRO 6000 Blackwell.

```bash
git clone https://github.com/Ace3Z/SpatialLive.git && cd SpatialLive

# 1. Qwen-3D (cuda-toolkit: the CUDA 12.9 compiler for the builds below, matching its PyTorch)
conda create -y -n qwen3d -c conda-forge --override-channels python=3.12 pip cuda-toolkit=12.9.1
conda activate qwen3d
pip install -r qwen3d_turbo/requirements.txt
# built against that PyTorch, hence after it
pip install --no-build-isolation "torch-scatter==2.1.2"
pip install --no-build-isolation "detectron2 @ git+https://github.com/facebookresearch/detectron2.git@7684ebce0790bf3b8b9330b69f63c44c74a08ead"
pip install --no-build-isolation "pytorch3d @ git+https://github.com/facebookresearch/pytorch3d.git@75ebeeaea0908c5527e7b1e305fbc7681382db47"
cd qwen3d_turbo && bash scripts/init.sh && cd ..   # builds libs/pointops2

# 2. SAM 3, EdgeTAM and the server
conda create -y -n spatiallive -c conda-forge --override-channels python=3.12 pip
conda activate spatiallive
pip install -r requirements.txt
```

| Weights | Where |
|---|---|
| Qwen-3D (3B) | [katefgroup/Qwen-3D](https://huggingface.co/katefgroup/Qwen-3D), plus Qwen2.5-VL-3B (`Qwen/Qwen2.5-VL-3B-Instruct`, downloaded on first use) |
| SAM 3 | [facebook/sam3](https://huggingface.co/facebook/sam3), after accepting its terms (`HF_TOKEN`); or a local `sam3.pt` in `SAM3_CHECKPOINT` |
| EdgeTAM | [yonigozlan/EdgeTAM-hf](https://huggingface.co/yonigozlan/EdgeTAM-hf), downloaded on first use, pinned in `qwen3d_turbo/tools/track_edgetam.py` |

## Quick start

Ask for *"the chair next to the door"* on frame 770 of a recorded scene. The example uses Replica office0 as rendered by
NICE-SLAM ([their download script](https://github.com/cvg/nice-slam/blob/master/scripts/download_replica.sh) gets it; put `office0` in `Replica/` at the repository root):

```bash
# Qwen-3D's weights (7.9 GB)
hf download katefgroup/Qwen-3D qwen3d_3b.pth --local-dir weights

# ask (in the spatiallive environment)
cd qwen3d_turbo
python tools/online_chain.py ../Replica/office0 --weights ../weights/qwen3d_3b.pth \
    --qwen-python /path/to/envs/qwen3d/bin/python \
    --ask 770 "the chair next to the door" --out ../out/office0
```

Add more `--ask FRAME "..."` for more questions. Each question gets a folder in `out/office0` (the docstring of
`online_chain.py` lists its files) and prints one line with its timings.

To ask about the room instead (in the qwen3d environment; one JSON line per question):

```bash
python tools/answer_once.py ../Replica/office0 "What colour is the chair?" "Is there a plant?" \
    --frame 770 --weights ../weights/qwen3d_3b.pth
```

<details>
<summary>Options and the three steps one by one</summary>

- A raw [ARKitScenes](https://github.com/apple/ARKitScenes) scene works in place of Replica.
- `--parallel` runs Qwen-3D and SAM 3 side by side, Qwen-3D on a second GPU if one is visible, with identical results.
- Qwen-3D runs at full quality with built-in optimizations that leave its output unchanged, bit for bit (a scene's views are
  encoded once and reused across its questions, and the attention masks are vectorized): the grounding step is about 3x
  faster than in the original code when questions share a scene.
- Inference is deterministic by default (`INFERENCE.DETERMINISTIC`).

| Step | Script | Environment |
|---|---|---|
| Qwen-3D: which object | `tools/ground_once.py` | qwen3d |
| SAM 3 and Combine | `tools/sam_guided_grounding.py` | spatiallive |
| EdgeTAM | `tools/track_mask.py` | spatiallive |

Each script's docstring gives its options and files.

</details>

## Quest app

The pipeline in this repository runs on recorded RGB-D sequences. The Quest app in `unity/` runs it live: it talks to
the SAM 3 and EdgeTAM server in `server/` and to the live ask server (`qwen3d_turbo/tools/live_ask.py`), both on a GPU
machine. Open `unity/` in Unity 6000.3.25f1 and build `Assets/Scenes/CaptureDemo.unity` for Android.

<details>
<summary>Running the app</summary>

Start the two servers on the GPU machine and link the headset:

```bash
# SAM 3 (POST /v1/segment, /v1/detect) and EdgeTAM live tracking (ws /v1/track); spatiallive environment
uvicorn server.app:app --port 8000
uvicorn server.mock:app --port 8000    # the same API without a GPU (tracking echoes the first masks)

# live ask: questions about the room from the streamed walk (Qwen-3D, and SAM 3 through the server above);
# qwen3d environment (its requirements.txt pins the web server too)
cd qwen3d_turbo && PYTHONPATH=. LIVE_ASK_WEIGHTS=../weights/qwen3d_3b.pth \
    python -m uvicorn live_ask:app --app-dir tools --host 127.0.0.1 --port 8001

# on the computer the headset is plugged into
ssh -N -L 8000:127.0.0.1:8000 -L 8001:127.0.0.1:8001 <gpu machine>
adb reverse tcp:8000 tcp:8000 && adb reverse tcp:8001 tcp:8001

# or let one script keep the tunnel and the headset link up, rebuilding whichever drops: by cable (default), or
# over Wi-Fi (same network; plug in once after each headset restart) through adb (--wifi) or straight to this
# computer (--direct <app id>, smoother)
tools/quest_link.sh [--wifi | --direct com.spatiallive.app] <gpu machine>
```

The SAM 3 server also needs the colour-name table `w2c.txt` of van de Weijer et al. (2009), which names each object's
colour, in `$SEG_DATA/data/colornaming/ColorNaming/` (`SEG_DATA` is by default the folder that holds the repository):

```bash
# from the repository root
d="${SEG_DATA:-..}/data/colornaming"
mkdir -p "$d" && curl -L https://lear.inrialpes.fr/people/vandeweijer/code/ColorNaming.tar | tar xf - -C "$d"
```

How the server names a picked object with YOLOE (`yoloe-26x-seg-pf.pt`, downloaded to `$SEG_DATA/weights` on first
start) and how answers are read out by Piper are in the docstrings of `server/segment.py` and `qwen3d_turbo/tools/live_ask.py`.

The app asks for a spoken or typed question, outlines a pinched object or the ones a question names (up to three, as in
*"show me the plant and the keyboard"*), and follows up to three of them with EdgeTAM as you move. Objects out of the
camera's view stay where they were last seen; one that is gone from its place is looked for again in the background.
Pinch an object to mark it, hold the pinch to ask for an object or about the room, and turn your left palm towards you and pinch for
the menu.

`tools/live_ask_replay.py` replays a JPEG-mode recording to the live ask server as the headset streams it, to test the
server without a headset; its docstring gives the options.

</details>

<details>
<summary>Quest recordings</summary>

A walk recorded with our Quest 3 recorder (the app's `SceneRecorder` in stereo video mode: both cameras, Meta depth and
poses) becomes a `quest3-stereo-rgbd` sequence with `tools/quest_dataset.py export` (format: `tools/quest_dataset.md`).
The pipeline uses the left camera: `export_sequence.py` writes it in the layout the pipeline reads, and the walk is then
run like any other scene. These scripts call `ffmpeg` and `ffprobe`, which must be on the PATH.

```bash
# repository root, either environment
python tools/quest_dataset.py export /path/to/recording /path/to/dataset_root kitchen_coffee_01

cd qwen3d_turbo
# qwen3d environment
python tools/quest/export_sequence.py --data /path/to/dataset_root --sequence kitchen_coffee_01 --out ../out/quest
# spatiallive environment
python tools/online_chain.py ../out/quest/kitchen_coffee_01/kitchen_coffee_01 --weights ../weights/qwen3d_3b.pth \
    --qwen-python /path/to/envs/qwen3d/bin/python --ask 300 "the kettle" --out ../out/kitchen
```

Our headset experiments are `qwen3d_turbo/tools/quest_experiments.py` and the scripts in `qwen3d_turbo/tools/quest/`
(`run_all.sh`, `report.py`, `video.py` and others). They expect Qwen-3D's weights at `qwen3d_turbo/ckpts/qwen3d_3b.pth`
(a link to `weights/qwen3d_3b.pth` will do). Each script's docstring gives its options and the environment it expects.

</details>

<details>
<summary>Server evaluation</summary>

`server/export.py` runs SAM 3 over a labelled image set, and `evaluation/` scores the server: masks, the prompted
category, colour, instance ids, the annotated image, the HTTP API as the Quest app meets it, and latency. `SEG_DATA` is
the folder the server reads its data and weights from (default: the folder that holds the repository); the data goes in
`$SEG_DATA/data`:

```bash
# from the repository root, spatiallive environment
export SEG_DATA=$(dirname "$PWD")
mkdir -p $SEG_DATA/data && cd $SEG_DATA/data
wget -c -P sunrgbd https://huggingface.co/datasets/kasurashan/RGBD-Instance-Segmentation/resolve/main/SUNRGBD_kv2.zip
wget -c -P coco http://images.cocodataset.org/zips/val2017.zip
wget -c -P coco http://images.cocodataset.org/annotations/annotations_trainval2017.zip
wget -c -P coco https://homes.cs.washington.edu/~ranjay/visualgenome/data/dataset/image_data.json.zip   # Visual Genome image list
wget -c -P paco https://dl.fbaipublicfiles.com/paco/annotations/paco_lvis_v1.zip
wget -c -P ovad https://lmb.informatik.uni-freiburg.de/resources/datasets/ovad.zip
for z in */*.zip; do unzip -n -q "$z" -d "$(dirname "$z")"; done   # each archive where it is
cd -
python -m evaluation.prepare $SEG_DATA/data      # COCO-format ground truth
```

Then `python -m server.export GT_JSON IMAGE_DIR SUBSET` and `python -m evaluation.<masks|categories|colour|identifiers|annotated|interface|deployment>`;
each module's docstring gives its arguments.

</details>

## Benchmarks

`benchmarks/` runs SpatialLive and Qwen-3D on the Locate 3D validation sentences of ScanNet++ and ARKitScenes and on
live ScanNet++ walks replayed in real time, and scores them as in the paper:

- ScanNet++: box accuracy and mask accuracy at IoU 0.25 and 0.5, and mean mask IoU, on the 21 of the 50 scenes where
  Locate 3D's object ids match the v2 annotation.
- ARKitScenes: box accuracy at IoU 0.25 and 0.5.
- Live walks: J, the mean mask IoU over the frames whose ground truth shows the object, averaged over questions, each
  frame scored against the newest mask ready at its arrival; and the time to the first mask, which depends on the GPU.

<details>
<summary>Data and commands</summary>

The scripts run Qwen-3D's five best objects from its own evaluation, then SAM 3 in the same views and the combination;
live, the same on each question's frame from the views and mesh vertices seen up to it, then EdgeTAM. What you need:

- **ScanNet++ v2**, the 50 Locate 3D val scenes, which must be requested from
  [its authors](https://scannetpp.mlsg.cit.tum.de/scannetpp/) (non-commercial research and education only, under its
  Terms of Use): the raw release (`$SCANNETPP/data`) and the same scenes prepared with the
  [Qwen-3D repository](https://github.com/ll220/qwen3d)'s ScanNet++ scripts (frames, `mask3d_processed`,
  `scannetpp_val.coco.json`) in `$SCANNETPP_PREP`.
- **Locate 3D annotations** (`locate3d_data/dataset/val_scannetpp.json` and `val_arkitscenes.json` of
  [locate-3d](https://github.com/facebookresearch/locate-3d); CC BY-NC 4.0, for evaluation only). Put
  `val_scannetpp.json` in `$SCANNETPP_PREP/locate3d/`.
- **ARKitScenes** from [Apple](https://github.com/apple/ARKitScenes): `arkitscenes/fetch.py` downloads the 181 scans
  and `arkitscenes/convert.py` writes the ScanNet++ layout to `$ARKIT`, with Locate 3D's frame rules (it imports
  `locate3d_data/data_utils.py` of the same clone).

```bash
W=weights/qwen3d_3b.pth
SCENES=$(python benchmarks/common.py $SCANNETPP_PREP $SCANNETPP/data)   # the 21 scenes scored (see below)

# ScanNet++ (qwen3d environment unless marked)
bash benchmarks/qwen3d_top5.sh $SCANNETPP_PREP $W out/scannetpp/top5 ${SCENES// /,}
python benchmarks/method_b.py $SCANNETPP_PREP out/scannetpp/top5 out/scannetpp/b   # spatiallive
python benchmarks/score.py scannetpp $SCANNETPP_PREP out/scannetpp/top5 out/scannetpp/b --scannetpp $SCANNETPP/data

# ARKitScenes (fetch.py needs curl)
python benchmarks/arkitscenes/fetch.py locate-3d/locate3d_data/dataset/val_arkitscenes.json arkit_raw
python benchmarks/arkitscenes/convert.py locate-3d/locate3d_data/dataset/val_arkitscenes.json arkit_raw $ARKIT \
    --locate3d locate-3d/locate3d_data
bash benchmarks/qwen3d_top5.sh $ARKIT $W out/arkit/top5
python benchmarks/method_b.py $ARKIT out/arkit/top5 out/arkit/b   # spatiallive
python benchmarks/score.py arkitscenes $ARKIT out/arkit/top5 out/arkit/b

# Live ScanNet++ walks (spatiallive environment; prepare_walks.py needs ffmpeg)
python benchmarks/live/prepare_walks.py $SCANNETPP/data walks $SCENES
python benchmarks/live/export_gt.py $SCANNETPP_PREP walks $SCENES
python benchmarks/live/questions.py $SCANNETPP_PREP $SCANNETPP/data walks questions.json
for S in $SCENES; do
  python benchmarks/live/run.py walks/$S questions.json runs/$S --weights $W --qwen-python /path/to/envs/qwen3d/bin/python
done
python benchmarks/live/score.py questions.json walks runs
```

`score.py` prints J as `J_visible`; its `J` is the mean over all frames, where an empty mask on a frame without
the object scores 1. The scored ScanNet++ scenes are `main_scenes` in `benchmarks/common.py`. The target phrase is the
annotation's, as in Qwen-3D's own evaluation; the live questions find it with spaCy (Qwen-3D's rule), as the app does.
`qwen3d_top5.sh` and `method_b.py` can be split over GPUs by scenes; each script's docstring gives its options.

</details>

<details>
<summary>Reproducing the paper's numbers</summary>

Run the commands above with `--qwen-stream` added to `run.py` (it also streams Qwen-3D's projected answer as `V`; stream
`F` stays the same), then these runs and per-item scores:

```bash
P=$SCANNETPP_PREP; D="--scannetpp $SCANNETPP/data"; QPY=/path/to/envs/qwen3d/bin/python
# spaCy's target phrase, as in the app (qwen3d environment unless marked)
WORDS=spacy bash benchmarks/qwen3d_top5.sh $P $W out/scannetpp/top5_spacy ${SCENES// /,}
python benchmarks/method_b.py $P out/scannetpp/top5_spacy out/scannetpp/b_spacy --target-words spacy   # spatiallive
WORDS=spacy bash benchmarks/qwen3d_top5.sh $ARKIT $W out/arkit/top5_spacy
python benchmarks/method_b.py $ARKIT out/arkit/top5_spacy out/arkit/b_spacy --target-words spacy        # spatiallive
# all 50 ScanNet++ scenes, for the other 29 scenes' sentences with a scene-unique target label
bash benchmarks/qwen3d_top5.sh $P $W out/scannetpp/top5_all
python benchmarks/method_b.py $P out/scannetpp/top5_all out/scannetpp/b_all                            # spatiallive
# spatiallive environment: EdgeTAM's default memory, and the Fig. 1 walk (outside the 21 scenes)
python benchmarks/live/replay_memory.py questions.json walks runs runs_memory
python benchmarks/live/prepare_walks.py $SCANNETPP/data walks 825d228aec && python benchmarks/live/export_gt.py $P walks 825d228aec
python benchmarks/live/questions.py $P $SCANNETPP/data walks questions_fig1.json --unique-others --scenes 825d228aec
python benchmarks/live/run.py walks/825d228aec questions_fig1.json runs_fig1/825d228aec --weights $W --qwen-python $QPY --qwen-stream

S="python benchmarks/score.py scannetpp $P"; A="python benchmarks/score.py arkitscenes $ARKIT"   # qwen3d environment
$S out/scannetpp/top5 out/scannetpp/b $D --csv s.csv && $S out/scannetpp/top5 qwen3d $D --csv sq.csv
$A out/arkit/top5 out/arkit/b --csv a.csv && $A out/arkit/top5 qwen3d --csv aq.csv
$S out/scannetpp/top5_spacy out/scannetpp/b_spacy $D --csv s_spacy.csv && $S out/scannetpp/top5_spacy qwen3d $D --csv sq_spacy.csv
$A out/arkit/top5_spacy out/arkit/b_spacy --csv a_spacy.csv && $A out/arkit/top5_spacy qwen3d --csv aq_spacy.csv
$S out/scannetpp/top5_all out/scannetpp/b_all $D --unique-others --csv s_all.csv
$S out/scannetpp/top5_all qwen3d $D --unique-others --csv sq_all.csv
L="python benchmarks/live/score.py questions.json walks"                                          # spatiallive environment
$L runs --csv l.csv && $L runs --stream V --csv lq.csv
```

| Result | Command (prints it) |
|---|---|
| Tab. 1, the Qwen-3D row (ScanNet++ and ARKitScenes) | `$S out/scannetpp/top5 qwen3d $D`, `$A out/arkit/top5 qwen3d` |
| The gain over Qwen-3D on each metric | `python benchmarks/analyze.py s.csv sq.csv`, then `a.csv aq.csv` |
| The mIoU gain split by combine-rule branch (`no_qwen`, `agree`, `disagree_qwen`) and each branch's share of our misses | `python benchmarks/analyze.py s.csv sq.csv --branches out/scannetpp/b` |
| Tab. 2, ScanNet++ mIoU on unique and look-alike targets; the scenes and sentences scored | `python benchmarks/analyze.py s.csv sq.csv --data $P $D` |
| The gain with the other 29 scenes' scene-unique sentences added | `python benchmarks/analyze.py s.csv sq.csv s_all.csv sq_all.csv` (`gain change`) |
| spaCy's target phrase in place of the annotated one | `python benchmarks/analyze.py s_spacy.csv sq_spacy.csv`, then `a_spacy.csv aq_spacy.csv` |
| Live J of SpatialLive and Qwen-3D; the questions that never show a mask | `python benchmarks/live/analyze.py questions.json l.csv lq.csv` |
| Tab. 2, live J on unique and look-alike targets; the questions asked, never shown and dropped by Qwen-3D's scorer | `python benchmarks/live/analyze.py questions.json l.csv lq.csv --data $P $D --static s.csv` |
| Where SAM 3 finds nothing: tracking Qwen-3D's answer against projecting it | `python benchmarks/live/analyze.py questions.json l.csv lq.csv --runs runs` |
| EdgeTAM's default memory in place of our memory policy, at our step times | `$L runs_memory --stream FVMt` |
| Fig. 1, the 2D IoU of both methods on the shown frame | `python benchmarks/live/score.py questions_fig1.json walks runs_fig1 --iou-at 825d228aec_521@172`, then `--stream V` |
| Fig. 3, the 3D IoU of both methods on the three ScanNet++ sentences | `python benchmarks/analyze.py s.csv sq.csv --sentences 1472,438,1528` |
| Fig. 3, the 2D IoU of both methods on the two shown live frames | `$L runs --iou-at 31a2c91c43_1178@1570,31a2c91c43_1178@1712`, then `--stream V` |
| Our Qwen-3D code against the original release: top-five masks and scores bit for bit, and the speed (92 sentences of two scenes) | `bash benchmarks/check_original.sh $P $W out/original 3f15a9266d,9071e139d9` (qwen3d environment; times depend on the GPU) |
| Without the determinism switch: the top-1 answers that change between runs | `QWEN3D_DETERMINISTIC=0 bash benchmarks/qwen3d_top5.sh ...` twice, then `compare_runs.py static` (`top1_query_equal`) |
| SAM 3 and EdgeTAM repeat bit for bit | `python benchmarks/compare_runs.py static TOP5_1 TOP5_2 --b B_1 B_2` and `compare_runs.py live RUNS_1 RUNS_2` on two runs |

Tab. 1's SpatialLive and Qwen-3D rows, and SpatialLive's live J and first mask, are the commands above. The unique-target flag needs
ScanNet++'s full `segments_anno.json` of each scene (`common.unique_targets`).

</details>

## Repository layout

```
SpatialLive/
├── qwen3d_turbo/
│   ├── tools/              the SpatialLive pipeline; quest/: headset recordings; live_ask.py: the app's live ask server
│   ├── qwen3d/             Qwen-3D model, data loaders and scorers
│   ├── libs/pointops2/     compiled point-cloud operations
│   ├── scripts/init.sh     builds libs/pointops2
│   └── train.py            Qwen-3D training and benchmark evaluation
├── server/                 SAM 3 segmentation and EdgeTAM tracking server
├── evaluation/             scores the segmentation server
├── benchmarks/             reproduces our ScanNet++, ARKitScenes and live numbers
├── unity/                  Quest app
├── tools/                  headset recordings and the headset link (cable or Wi-Fi)
├── assets/                 logos, poster, video, report (to come) and teaser
└── licenses/               third-party licence texts
```

Top-level files: `LICENSE`, `THIRD_PARTY_NOTICES`, `requirements.txt`.

## Acknowledgements

SpatialLive builds on [Qwen-3D](https://github.com/ll220/qwen3d), [UniVLG](https://github.com/facebookresearch/univlg),
[SAM 3](https://github.com/facebookresearch/sam3), [EdgeTAM](https://github.com/facebookresearch/EdgeTAM) and
[Pointcept](https://github.com/Pointcept/Pointcept). Thank you for releasing your work. The ScanNet++ scenes in the teaser, on the poster and in the video come from
[ScanNet++](https://scannetpp.mlsg.cit.tum.de/scannetpp/) (Yeshwanth et al., ICCV 2023). The headset photo on the poster is
by the Assembleia Legislativa do Paraná, via Wikimedia Commons (public domain in the US).

## Licence

Our own code is under the [MIT License](LICENSE). The Qwen-3D model code in `qwen3d_turbo/` comes largely from UniVLG and
is under [CC BY-NC 4.0](qwen3d_turbo/LICENSE); the Qwen-3D repository itself publishes no licence. The whole pipeline
needs that code and non-commercial weights, so it is **for non-commercial use**. SAM 3 is used under the
[SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE). The server names objects picked by a point,
box or area with YOLOE through Ultralytics, which is under AGPL-3.0; it is on by default, and `YOLOE_NAMES=0` turns it
off. The images in `assets/` are not under the MIT License; the third-party ones are listed in the notices.
Details: [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES), [licenses/](licenses).

<div align="center">

[Back to top](#spatiallive-live-3d-referring-segmentation-and-tracking)

</div>
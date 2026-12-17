"""Records Qwen-3D's top 5 per query during its own Locate 3D evaluation (locate3d_ref_scannetpp_val_single_batched),
installed by run_eval.py before train.py runs; the model, the data loader and the evaluator run unchanged.
1. The test set is restricted to the scenes in CAPTURE_SCENES (comma list; empty: all) and sorted by scene (stable), so that
   a scene's queries come one after another (run_eval.py reuses the prepared scene between them). rows_<tag>.jsonl holds
   each query's row with json_index = its position in LOCATE3D_DATASET/val_scannetpp.json.
2. After the evaluator has scored a query, the 5 best proposals by the evaluator's score (pred_scores[:, 0]; it keeps the
   first) are recorded as binary masks on its KNN subset (sigmoid > 0.5), with their scores, the target words (Qwen-3D's
   gold span of positive-map row 0), the sentence and the views (prepared-frame indices). The subset (bool over the scene's
   points) is saved once per scene and subset (idxs/<scene>_<md5>.npy), with the instance ids on it (scenes_gt/).
3. CAPTURE_WORDS=spacy: the target words are spaCy's instead of the annotation's, as in the app: the sentence's
   tokens_positive become [online_grounding.target_spans(sentence)] and its anchors are dropped, as Qwen-3D's own
   USE_AUTO_NOUN_DETECTION path does. Each record also keeps these words ('spacy_words'), for method_b.py --target-words
   spacy (target_words stays Qwen-3D's row 0, which is empty where the target has no point in the subset).
Writes CAPTURE_OUT/queries_<tag>.jsonl, masks/<tag>_<chunk>.npz (packbits, per query k<k>), idxs/, scenes_gt/.
Env: CAPTURE_OUT, CAPTURE_TAG, CAPTURE_SCENES, LOCATE3D_DATASET, CAPTURE_WORDS (annotation, the default, or spacy).
"""
import hashlib
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

NAME = 'locate3d_ref_scannetpp_val_single_batched'
TOPK = 5
FLUSH = 200  # queries per masks file: common.top5 reads chunk k // 200
OUT, TAG = os.environ['CAPTURE_OUT'], os.environ['CAPTURE_TAG']
SPACY = os.environ.get('CAPTURE_WORDS', 'annotation') == 'spacy'


def _key(r):
    return tuple(str(r.get(k)) for k in ('scan_id', 'object_id', 'ann_id', 'description', 'primary_key'))


def _install_scenes():
    from detectron2.data import DatasetCatalog
    import qwen3d.data_video.datasets.load_locate3d as ll
    orig = DatasetCatalog[NAME]
    src = os.path.join(os.environ['LOCATE3D_DATASET'], ll._PREDEFINED_SPLITS_REF_LOCATE3D[NAME[:-len('_batched')]])
    scenes = set(filter(None, os.environ.get('CAPTURE_SCENES', '').split(',')))

    def load():
        data, scannet_scenes, s2i = orig()
        assert all(len(d) == 1 for d in data)
        data = [data[i] for i in sorted(range(len(data)), key=lambda i: (str(data[i][0]['scan_id']), i))]
        lines = {}
        for i, r in enumerate(json.load(open(src))):
            r = dict(r, scan_id=r.get('scan_id', r.get('scene_id')))
            lines.setdefault(_key(r), []).append(i)
        json_index = [lines[_key(d[0])].pop(0) for d in data]  # over all items: the same index whatever the scenes
        keep = [g for g, d in enumerate(data) if not scenes or str(d[0]['scan_id']) in scenes]
        with open(f'{OUT}/rows_{TAG}.jsonl', 'w') as f:
            for g in keep:
                f.write(json.dumps({'g': g, 'json_index': json_index[g], 'row': data[g][0]}, default=str) + '\n')
        return [data[g] for g in keep], scannet_scenes, s2i

    DatasetCatalog.remove(NAME)
    DatasetCatalog.register(NAME, load)


def _install_spacy():
    import qwen3d.data_video.dataset_mapper_language as dml
    from online_grounding import target_spans
    orig = dml.Sr3dDatasetMapper.process_scanent_lang_data

    def process_scanent_lang_data(self, dataset_dict):
        d = orig(self, dataset_dict)
        d['tokens_positive'] = [[[int(a), int(b)] for a, b in target_spans(d['utterance'].lower())]]
        d['anchor_ids'], d['anchors_types'] = [], []
        return d

    dml.Sr3dDatasetMapper.process_scanent_lang_data = process_scanent_lang_data


class _State:
    def __init__(self):
        self.k = 0
        self.idxs = set()
        self.masks = {}
        self.chunk = 0
        for d in ('masks', 'idxs', 'scenes_gt'):
            os.makedirs(f'{OUT}/{d}', exist_ok=True)
        self.f = open(f'{OUT}/queries_{TAG}.jsonl', 'w')

    def flush(self):
        if self.masks:
            np.savez_compressed(f'{OUT}/masks/{TAG}_{self.chunk:04d}.npz', **self.masks)
            self.chunk += 1
            self.masks = {}
        self.f.flush()


def _np(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def install():
    _install_scenes()
    if SPACY:
        _install_spacy()
    import qwen3d.data_video.referrential_grounding_evaluator as rge
    orig_ps, orig_ev = rge.ReferrentialGroundingEvaluator.process_single, rge.ReferrentialGroundingEvaluator.evaluate
    st = _State()

    def process_single(self, inputs, outputs):
        inp, out = inputs[0], outputs[0]['instances_3d']
        n_vertices = len(inp['scannet_coords'])  # before the evaluator subsets it in place
        orig_ps(self, inputs, outputs)
        sd = inp['sr3d_data'][0]
        idxs = out['scannet_idxs'].cpu().numpy().astype(bool)
        assert len(idxs) == n_vertices and out['pred_masks'].shape[1] == int(idxs.sum())
        md5 = hashlib.md5(np.packbits(idxs).tobytes()).hexdigest()
        scene = inp['file_name'].split('/')[-3]
        if (scene, md5) not in st.idxs:
            st.idxs.add((scene, md5))
            np.save(f'{OUT}/idxs/{scene}_{md5}.npy', idxs)
            labels = _np(inp['scannet_labels'])  # on the subset (the evaluator, in place) unless it returned before
            if len(labels) != int(idxs.sum()):
                labels = labels[idxs]
            np.save(f'{OUT}/scenes_gt/{scene}_{md5}.npy', labels[:, 1].astype(np.int32))
        scores = out['pred_scores'][:, 0]
        top = torch.argsort(scores, descending=True)[:TOPK]  # the evaluator's ranking (it keeps [:1])
        masks = (F.sigmoid(out['pred_masks'][top]) > 0.5).flatten(1).cpu().numpy()
        cap = sd['text_caption']
        tp0 = sd['tokens_positive'][0] if len(sd['tokens_positive']) else []
        if len(tp0) and not isinstance(tp0[0], (list, tuple)):
            tp0 = [tp0]
        spans = [[int(a), int(b)] for a, b in tp0]
        files = list(inp.get('file_names', []))
        rec = {
            'k': st.k, 'scene': scene, 'text_caption': cap, 'target_span': spans, 'target_words': [cap[a:b] for a, b in spans],
            'top_query': top.tolist(), 'top_score': scores[top].float().tolist(), 'n_vertices': n_vertices,
            'n_subset': int(idxs.sum()), 'idxs_md5': md5, 'frames': [int(os.path.basename(p).split('.')[0]) for p in files]}
        if SPACY:
            from online_grounding import target_spans
            rec['spacy_words'] = [cap[a:b] for a, b in target_spans(cap)]
        st.f.write(json.dumps(rec) + '\n')
        st.masks[f'k{st.k}'] = np.packbits(masks, axis=1)
        st.k += 1
        if len(st.masks) >= FLUSH:
            st.flush()

    def evaluate(self):
        st.flush()
        return orig_ev(self)

    rge.ReferrentialGroundingEvaluator.process_single = process_single
    rge.ReferrentialGroundingEvaluator.evaluate = evaluate

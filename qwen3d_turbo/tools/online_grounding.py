"""Ground referring expressions with Qwen-3D on a scan that is still growing: each grounding sees only the views and
points it is given (e.g. 24 views from the frames so far and the vertices those frames have seen).

OnlineGrounder builds the model input exactly as the Replica benchmark bundles were built for a whole scene (views already
448 x 336 with their K; any point set), prepares the visual features once (model.prepare_scene) and answers each query
on them, CUDA-synchronised wall time per step. model.append_scene is not used: it reuses the visual features only when
the earlier views stay the first ones, unchanged, and it never drops a view, while a grounding that spreads 24 views over
the frames so far changes nearly all of them each time. The ViT attends within each frame only (model.encode_images), so
a cache per source frame would be exact; that is not built here.

    g = OnlineGrounder(config_yaml, weights)
    batch, build_ms = g.build(images, depths, poses, intrinsics, coords, color, ['the sofa'])
    prepared, prepare_ms = g.prepare(batch)
    mask, score, query_ms = g.query(prepared, 0)   # top-1 proposal, bool over coords
    answer, answer_ms = g.answer(prepared, 'What colour is the sofa?')   # Qwen-3D's text answer

Import with the repo and its tools/ on sys.path (a site-packages "tools" shadows the folder), HF_HOME holding Qwen2.5-VL, HF_HUB_OFFLINE=1, one GPU visible.
"""
import copy
import time

import torch

DATASET_NAME = 'profile_ref_scannetpp_single_test'  # as the Replica benchmark bundles: mesh path, no labels
QA_DATASET_NAME = 'profile_scanqa_ref_scannetpp_single_test'  # a question with a text answer, as ScanQA


def _synchronised_ms(start):
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000


def target_spans(caption):
    """Character spans of the target in a caption: Qwen-3D's own fallback when no span is given (the root noun phrase,
    as qwen3d/data_video/dataset_mapper_language.py does), without a leading article. "the desk organizer" gives
    "desk organizer" (the span the benchmark gave "the <noun>"); "the chair next to the door" gives "chair"."""
    from qwen3d.data_video.datasets.ref_coco_utils import consolidate_spans, get_root_and_nouns

    spans = consolidate_spans(get_root_and_nouns(caption)[2], caption)
    beg, end = spans[0]
    first, _, rest = caption[beg:end].partition(' ')
    if first in ('the', 'a', 'an', 'this', 'that'):
        spans = spans[1:] if not rest else [(beg + len(first) + 1, end)] + spans[1:]
    return spans


class OnlineGrounder:
    def __init__(self, config_file, weights, output_dir='/tmp'):
        from detectron2.checkpoint import DetectionCheckpointer
        from detectron2.engine import default_argument_parser
        from transformers import AutoProcessor
        from train import Trainer, setup

        torch.cuda.set_device(0)
        cfg = setup(default_argument_parser().parse_args([
            '--config-file', str(config_file), '--eval-only', 'GENERATION', 'True', 'MODEL.WEIGHTS', str(weights),
            'USE_WANDB', 'False', 'OUTPUT_DIR', str(output_dir), 'DATASETS.TEST', repr((DATASET_NAME,)),
            'SOLVER.TEST_IMS_PER_BATCH', '1', 'DATALOADER.NUM_WORKERS', '0', 'SEED', '42']))
        self.cfg, self.dtype = cfg, getattr(torch, cfg.SOLVER.AMP.DTYPE)
        self.model = Trainer.build_model(cfg)
        DetectionCheckpointer(self.model).load(cfg.MODEL.WEIGHTS)
        self.model.eval()
        self.model.set_fast_decoder_attention(cfg.INFERENCE.FAST_DECODER_ATTENTION)
        self.processor = AutoProcessor.from_pretrained(cfg.QWEN_MODEL, min_pixels=cfg.INPUT.MIN_PIXEL, max_pixels=cfg.INPUT.MAX_PIXEL)

    def build(self, images, depths, poses, intrinsics, coords, color, captions):
        """Single-scene batch. images: CHW uint8 tensors; depths: HW float32 (m); poses: camera to world (OpenCV);
        coords V x 3 float32 and color V x 3 (0-255): the point set masks are over; captions: 'the <noun>' or a sentence, target span by target_spans."""
        from qwen3d.data_video.data_utils import get_multiview_xyz, qwen_preprocess_frames
        from qwen3d.data_video.sentence_utils import create_positive_map

        start, cfg = time.perf_counter(), self.cfg
        h, w = images[0].shape[-2:]
        multiscale, pc, xyz, grid_h, grid_w = get_multiview_xyz(
            shape=(len(images), h, w), size_divisibility=cfg.INPUT.SIZE_DIVISIBILITY,
            depths=depths, poses=poses, intrinsics=intrinsics, is_train=False,
            augment_3d=False, interpolation_method=cfg.MODEL.INTERPOLATION_METHOD,
            mask_valid=cfg.MASK_VALID, mean_center=cfg.MEAN_CENTER, do_rot_scale=False,
            scannet_pc=coords, scales=cfg.MULTIVIEW_XYZ_SCALES)
        refs, names = [], []
        for i, caption in enumerate(captions):
            spans = target_spans(caption)
            names.append(' '.join(caption[b:e] for b, e in spans))
            tokenized = self.processor.tokenizer(caption, return_tensors='pt', max_length=cfg.MODEL.MAX_SEQ_LEN, truncation=True)
            refs.append({'text_caption': caption, 'target_id': None, 'anchor_ids': [], 'anchors_names': [],
                         'target_name': names[-1], 'tokens_positive': [spans],
                         'positive_map': create_positive_map(tokenized, [spans], cfg.MODEL.MAX_SEQ_LEN),
                         'positive_map_od': None, 'annotation_id': i})
        sample = {
            'decoder_3d': True, 'actual_decoder_3d': True, 'full_scene_dataset': True,
            'images': images, 'depths': depths, 'poses': poses, 'intrinsics': intrinsics,
            'multi_scale_xyz': multiscale, 'original_xyz': xyz, 'new_h': grid_h, 'new_w': grid_w,
            'scannet_coords': pc, 'scannet_color': color,
            'scannet_labels': torch.full((len(coords), 2), -1, dtype=torch.int64),
            'scannet_segments': torch.arange(len(coords)),
            'qwen_pixel_values': None, 'qwen_grid_thw': None, 'qwen_fcs': None,
            'num_classes': len(captions), 'all_classes': dict(enumerate(names)),
            'height': h, 'width': w, 'file_name': 'online/rgb/frame.png', 'dataset_name': DATASET_NAME,
            'sr3d_data': refs,
        }
        sample['qwen_pixel_values'], sample['qwen_grid_thw'] = qwen_preprocess_frames(self.processor.image_processor, images)
        return [sample], (time.perf_counter() - start) * 1000

    @torch.inference_mode()
    def prepare(self, batch):
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.autocast('cuda', dtype=self.dtype):
            prepared = self.model.prepare_scene(batch)
        return prepared, _synchronised_ms(start)

    @torch.inference_mode()
    def query(self, prepared, index, k=None):
        """Top-1 proposal of query `index` (by pred_scores[:, 0], mask = logit > 0, as the benchmark baseline): bool mask
        over the point set (CPU), its score, and the wall time of the forward pass. With k: the k best, best first, as
        bool [k, points] and scores [k] (the benchmark's top5_masks.npy and top5_scores.npy)."""
        from profile_inference import containers_copy  # tools/ on sys.path; the harness's isolation of mutable containers

        sample = containers_copy({**prepared[0], 'sr3d_data': [copy.deepcopy(prepared[0]['sr3d_data'][index])]})
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.autocast('cuda', dtype=self.dtype):
            result = self.model([sample])
        assert isinstance(result, list), type(result)  # as tools/profile_inference.py saves it for the baseline
        instances = result[0]['instances_3d']
        scores = instances['pred_scores'][:, 0].float()
        if k:
            order = scores.argsort(descending=True)[:k]
            masks = (instances['pred_masks'][order] > 0).cpu()
            return masks, scores[order].cpu(), _synchronised_ms(start)
        best = int(scores.argmax())
        mask = (instances['pred_masks'][best] > 0).cpu()
        elapsed = _synchronised_ms(start)
        return mask, float(scores[best]), elapsed

    @torch.inference_mode()
    def answer(self, prepared, question):
        """Qwen-3D's text answer to a question about the prepared scene (its generation head, as for ScanQA and SQA3D;
        the whole question is the span) and the wall time of the generation."""
        from profile_inference import containers_copy
        from qwen3d.data_video.sentence_utils import create_positive_map

        cfg, span = self.cfg, [0, len(question)]
        tokenized = self.processor.tokenizer(question, return_tensors='pt', max_length=cfg.MODEL.MAX_SEQ_LEN, truncation=True)
        ref = {'text_caption': question, 'target_id': 0, 'anchor_ids': [], 'anchors_names': [], 'target_name': question,
               'tokens_positive': [[span]], 'positive_map': create_positive_map(tokenized, [[span]], cfg.MODEL.MAX_SEQ_LEN),
               'positive_map_od': None, 'annotation_id': 0}
        sample = containers_copy({**prepared[0], 'sr3d_data': [ref], 'dataset_name': QA_DATASET_NAME,
                                  'do_generate': True, 'generate_only': True})
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.autocast('cuda', dtype=self.dtype):
            text, _ = self.model([sample])
        return (text[0] if isinstance(text, list) else text), _synchronised_ms(start)

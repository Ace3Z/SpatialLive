"""Follow selected objects through a video with EdgeTAM, one frame at a time, in constant GPU memory.

Runs in an env with transformers >= 5 (EdgeTamVideoModel); the weights are pinned to WEIGHTS_REVISION.

    tracker = Tracker()
    tracker.start(rgb, {1: mask})       # RGB uint8 H x W x 3, bool H x W
    track = tracker.step(next_rgb)[1]   # Track: mask, score, present

An object gone for long is still remembered when it returns. The model reads the session's stores by frame number: the
conditioning frames, the masks of the 6 frames before and the object pointers of the 15 before. So between two frames the
tracker puts under these numbers what it wants read: only frames with the object on them. A memory without absent frames
finds something in any picture, so a mask only enters the memory if the backbone features
inside it look like the object did, so that a false mask seldom feeds itself. One that looks less so is not shown either, nor
is a lost object until the model has a mask for it on two frames in a row. A followed mask that has not jumped and that the model is
sure of stays whatever its look: a hand turns an object, and the object looks different.

An ID is one object: of two IDs on one object the lower score answers absent, and that frame stays out of its memory.

Tracker(default_memory=True) keeps EdgeTAM's own memory instead (the paper's ablation): every frame's output stays under its
frame number, frames without the object included, and a mask is shown whenever the model sees the object.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from transformers import EdgeTamVideoModel, Sam2VideoProcessor

WEIGHTS = "yonigozlan/EdgeTAM-hf"
WEIGHTS_REVISION = "c266ce53b3fc00f0f495b583f6a116c4e57f53bb"  # the commit every result was measured on
ONE_OBJECT_IOU = 0.5  # two masks with this IoU are one object
RECENT_FRAMES = 3  # newest frames in a row in the memory, chosen on dev videos
SPACED_STRIDE = 5  # older frames every 5th: a longer reach in the same slots
LOOK_FRAMES = 10  # masks in the memory the recent look of an object is the mean of: one bad frame moves it little
LOOK_FOLLOWING = 0.7  # cosine below which a followed mask has left the object, unless it stays: without absent frames in the memory it jumps to the next thing that stands out
LOOK_RETURNING = 0.8  # cosine a lost object must reach to enter the memory. Tuned on dev: lower lets false masks in, higher costs more swaps
STAY_IOU = 0.3  # a followed mask with this IoU with the last one kept has not jumped, whatever its look. Tuned on dev: lower lets a mask go on to another thing, higher drops objects
STAY_SCORE = 4  # and the model must be this sure of it. Tuned on dev; no wide margin
LOOK_SHOWN = 0.65  # cosine from which a mask is shown although it stays out of the memory: being wrong costs that frame only. Tuned on dev: lower shows more masks on absent frames, higher brings fewer objects back
RETURN_FRAMES = 2  # frames in a row with a mask before a lost object is believed: on dev about half of the ID swaps without it were a lost ID for one frame


@dataclass
class Track:
    mask: np.ndarray  # bool H x W, all false when absent
    score: float  # the object score logit of the model
    present: bool  # the mask is shown as this object


@dataclass
class Memory:
    """All that is kept of one object besides its first frame, which stays in the session. Bounded, so that GPU memory stays flat."""

    first_look: torch.Tensor
    last_kept: torch.Tensor  # pred_masks of the last frame that entered the memory
    looks: deque  # of the last masks that entered the memory
    recent: deque  # outputs of the newest frames that did
    spaced: deque  # outputs of those every SPACED_STRIDE frames
    lost: bool = False
    in_a_row: int = 0  # frames up to this one on which the model had a mask for it


class Tracker:
    """One model, loaded once. start() begins a new run on a frame with known masks; step() answers for the next frame."""

    def __init__(self, default_memory=False):
        self.default_memory = default_memory
        self.model = EdgeTamVideoModel.from_pretrained(WEIGHTS, revision=WEIGHTS_REVISION).to("cuda", dtype=torch.bfloat16).eval()
        self.processor = Sam2VideoProcessor.from_pretrained(WEIGHTS, revision=WEIGHTS_REVISION)
        # Besides the conditioning frames, the next frame reads the masks of the last num_maskmem - 1 frames and the
        # object pointers of the last max_object_pointers_in_encoder - 1 frames, so the longer of the two stays
        config = self.model.config
        self.window = max(config.num_maskmem, config.max_object_pointers_in_encoder) - 1

    def start(self, frame, masks):
        """Begin a new run on `frame`, an RGB uint8 H x W x 3 array, with `masks` {id: bool H x W}."""
        self.session = self.processor.init_video_session(inference_device="cuda", dtype=torch.bfloat16)
        self.frame_idx = 0
        self.memory = {}
        # All ids in one call: each call replaces the session's list of objects with new inputs, and an object that is no
        # longer on it when the frame runs has no conditioning frame and fails
        self.processor.add_inputs_to_inference_session(self.session, frame_idx=0, obj_ids=list(masks), input_masks=list(masks.values()))
        self._advance(frame)

    def step(self, frame):
        """{id: Track} for the next frame. Frames count up by one per call, whatever the camera skipped: the memory reads frames by these numbers."""
        self.frame_idx += 1
        return self._advance(frame)

    @torch.inference_mode()
    def _advance(self, frame):
        inputs = self.processor(images=frame, device="cuda", return_tensors="pt")
        out = self.model(inference_session=self.session, frame=inputs.pixel_values[0], frame_idx=self.frame_idx)
        masks = self.processor.post_process_masks([out.pred_masks], original_sizes=inputs.original_sizes, binarize=True)[0]
        ious = mask_ious(out.pred_masks[:, 0] > 0)  # asked of the GPU before the first copy from it, so it adds no wait of its own
        masks, scores, ious = masks[:, 0].cpu().numpy(), out.object_score_logits.float().cpu().numpy().ravel(), ious.cpu().numpy()
        shown = self._remember(self._one_id_per_object(ious, scores) & masks.any((1, 2)))
        return {i: Track(m if ok else np.zeros_like(m), float(s), ok) for i, m, s, ok in zip(out.object_ids, masks, scores, shown)}  # not m & ok: 0.7 ms per object at 1280 x 960

    def _one_id_per_object(self, ious, scores):
        """Which IDs the model sees. Of two IDs on one object, the lower score does not: otherwise it would go on following that object."""
        seen = scores > 0
        for a, b in zip(*np.nonzero(np.triu(ious >= ONE_OBJECT_IOU, 1))):
            if seen[a] and seen[b]:
                seen[a if scores[a] < scores[b] else b] = False
        return seen

    def _look(self, pred_masks):
        """What an object looks like in this frame: the backbone features pooled inside a mask of the model."""
        features = self.session.cache.get_vision_features(self.frame_idx)["vision_feats"][-1]  # side x side x 1 x channels
        weights = F.adaptive_avg_pool2d((pred_masks > 0).float(), int(features.shape[0] ** 0.5)).flatten()[:, None]
        return (features[:, 0].float() * weights).sum(0, keepdim=True) / weights.sum().clamp(min=1e-3)

    def _stays(self, memory, out):
        """A followed mask that has not jumped, and that the model is sure of."""
        return out["object_score_logits"].item() >= STAY_SCORE and mask_ious(torch.cat([memory.last_kept, out["pred_masks"]])[:, 0] > 0)[0, 1].item() >= STAY_IOU

    def _judge(self, memory, out, seen):
        """(shown, into the memory) for this frame's output of an object: the model must see it, and it must look like the object or stay."""
        memory.in_a_row = memory.in_a_row + 1 if seen else 0
        if not seen:
            memory.lost = True
            return False, False
        if memory.lost and memory.in_a_row < RETURN_FRAMES:
            return False, False
        look = self._look(out["pred_masks"])
        known = torch.cat([memory.first_look, torch.stack(tuple(memory.looks)).mean(0)])
        similarity = F.cosine_similarity(look, known).max().item()
        memory.lost = similarity < LOOK_RETURNING if memory.lost else similarity < LOOK_FOLLOWING and not self._stays(memory, out)
        if memory.lost:
            return similarity >= LOOK_SHOWN, False
        memory.looks.append(look)
        memory.last_kept = out["pred_masks"]
        return True, True

    def _remember(self, seen):
        """Between two frames: which frames the next frame reads, and whether this frame's output of each object is shown. `seen`: the model has a mask for it. Drops all else, for flat memory."""
        session, t = self.session, self.frame_idx
        session.processed_frames.pop(t)
        if self.default_memory:  # the model reads what it stored; only outputs older than it reads are dropped
            for outputs in session.output_dict_per_obj.values():
                outputs["non_cond_frame_outputs"].pop(t - self.window, None)
            for tracked in session.frames_tracked_per_obj.values():
                tracked.pop(t - self.window, None)
            return [True if t == 0 else bool(s) for s in seen]
        all_shown = []
        for obj_idx, outputs in session.output_dict_per_obj.items():
            if t == 0:
                first = outputs["cond_frame_outputs"][0]["pred_masks"]
                look = self._look(first)
                self.memory[obj_idx] = Memory(look, first, deque([look], maxlen=LOOK_FRAMES), deque(maxlen=RECENT_FRAMES), deque(maxlen=self.window))
                all_shown.append(True)
                continue
            memory, stored = self.memory[obj_idx], outputs["non_cond_frame_outputs"]
            out = stored.pop(t)
            shown, keep = self._judge(memory, out, seen[obj_idx])
            all_shown.append(shown)
            if keep:
                memory.recent.appendleft(out)
                if t % SPACED_STRIDE == 0:
                    memory.spaced.appendleft(out)
            kept = list(memory.recent) + [o for o in memory.spaced if not any(o is r for r in memory.recent)]
            stored.clear()
            stored.update((t - back, o) for back, o in enumerate(kept[: self.window]))
        old = t - self.window
        for tracked in session.frames_tracked_per_obj.values():
            tracked.pop(old, None)
        return all_shown


def mask_ious(masks):
    """IoU of each pair of bool masks N x H x W. On the low-resolution masks of the model it costs microseconds."""
    masks = masks.flatten(1).float()
    both = masks @ masks.T
    areas = both.diag()
    return both / (areas[None] + areas[:, None] - both).clamp(min=1)

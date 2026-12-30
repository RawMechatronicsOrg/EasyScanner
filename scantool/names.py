"""What is in a picture: its pieces, and what each may be called. For things.py.

    names = Names(home)                   # after the walk: 2.3 s a picture on an RTX 2060 SUPER, 2.9 GB
    names = Names(home, live=True)        # who has less time: 0.4 s and 2.0 GB, and fewer names are right
    masks, shares, trust, every = names(rgb)     # (h, w, 3) RGB bytes, upright, without the lens (walk.Lens, turned): 1080 x 1440 or 1440 x 1080, other sizes were not tried

EoMT says of every pixel what it may be. LLMDet draws boxes about things it is asked for, SAM a mask for each box; such a piece is called by what the detector says,
by what EoMT has under it and, after the walk, by SigLIP 2's two looks at it: as it is, and with all about it greyed. What EoMT names and no box covers is a piece too.

Needs `transformers` (5 or newer, only when a Names is made) and, in one folder, these models with their config.json and model.safetensors, all free to use:
    eomt-l/          tue-mps/ade20k_panoptic_eomt_large_640     MIT
    llmdet-b/        iSEE-Laboratory/llmdet_base                Apache 2.0, with its tokenizer
    sam-base/        facebook/sam-vit-base                      Apache 2.0
    siglip/          google/siglip2-so400m-patch16-384          Apache 2.0, with its tokenizer; not for `live`
"""

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

# each name, and what the detector is asked for it; EoMT's words for it; and how a cut may be described. The first three are the room itself, the last is all else
ASKED = {
    "wall": "wall", "floor": "wooden floor", "ceiling": "ceiling", "door": "door, door frame", "window": "window", "blind": "roller blind", "sill": "window sill", "radiator": "radiator", "shelf": "shelf, cabinet", "table": "table, desk, workbench",
    "chair": "chair", "box": "cardboard box, shoe box, package", "container": "plastic container, storage bin, basket", "toolbox": "toolbox", "panel": "cardboard sheet, bulletin board, pegboard", "paper": "paper, sticky note, poster, photograph",
    "marker board": "checkerboard", "monitor": "computer monitor", "keyboard": "computer keyboard", "computer": "computer case", "printer": "printer", "3D printer": "3d printer", "speaker": "loudspeaker", "lamp": "lamp",
    "tool": "pliers, saw, clamp, screwdriver, power drill", "cable": "cable", "bag": "backpack, plastic bag", "bottle": "bottle, spray can", "clothes": "jacket, shoe",
    "electronics": "power supply, circuit board, game controller, headphones, computer mouse, cell phone, audio amplifier, microphone", "wood": "wooden plank, wooden stick, pipe", "rug": "rug", "mechanism": "robot arm, metal frame, machine part",
    "other": "mouse pad, paper towel roll, glasses, tripod, food",
}
NAMES = list(ASKED)
ADE = {
    "wall": "wall", "floor": "floor", "ceiling": "ceiling", "door": "door, screen door", "window": "windowpane", "blind": "blind, curtain", "radiator": "radiator", "shelf": "shelf, bookcase, cabinet, wardrobe, chest of drawers, buffet",
    "table": "table, desk, counter, countertop, coffee table, kitchen island, pool table, bench", "chair": "chair, armchair, seat, swivel chair, stool, ottoman", "box": "box", "container": "basket, tray, ashcan, barrel, pot", "toolbox": "case",
    "panel": "bulletin board, signboard", "paper": "poster", "monitor": "monitor, crt screen, screen, television receiver", "lamp": "lamp, light, chandelier, sconce", "bag": "bag", "bottle": "bottle", "clothes": "apparel", "rug": "rug, blanket, towel",
    "wood": "pole", "mechanism": "sculpture",
}
# words of EoMT that are several things here, by ten pictures of a workshop
MIXED = {"computer": {"keyboard": 0.5, "computer": 0.3, "electronics": 0.2}, "book": {"box": 0.6, "paper": 0.4}, "painting": {"paper": 0.8, "panel": 0.2}}
SAID = {
    "wall": "a blank wall, a white plastered wall, a corner of a room", "floor": "a wooden floor, a laminate floor", "ceiling": "a ceiling", "door": "a door, a wooden door frame", "window": "a window, a window frame", "blind": "a roller blind, a curtain",
    "sill": "a window sill", "radiator": "a radiator on a wall", "shelf": "a shelf, a shelving unit full of things, a cabinet", "table": "a table, a desk, a workbench, a table top, a wooden table leg", "chair": "an office chair, a chair",
    "box": "a cardboard box, a shoe box, an open cardboard box, a product package", "container": "a plastic storage box, a plastic container, a storage bin, a basket", "toolbox": "a toolbox, a tool case",
    "panel": "a sheet of cardboard, a bulletin board with notes, a pegboard with tools", "paper": "a sheet of paper, a sticky note, a poster, a photograph on a wall", "marker board": "a checkerboard with markers, a calibration board",
    "monitor": "a computer monitor, a computer screen", "keyboard": "a computer keyboard", "computer": "a computer case, a pc tower", "printer": "an office printer, a flatbed scanner", "3D printer": "a 3d printer, a part of a 3d printer",
    "speaker": "a loudspeaker", "lamp": "a desk lamp, a ceiling lamp", "tool": "a hand tool, pliers, a saw, a clamp, a power tool", "cable": "cables, a tangle of wires", "bag": "a backpack, a plastic bag, a bag", "bottle": "a bottle, a spray can, a jar",
    "clothes": "clothes, a jacket, a shoe", "electronics": "an electronic device, a circuit board, a power supply, a game controller, headphones, a computer mouse, a phone, a microphone", "wood": "wooden planks, a wooden stick, pipes",
    "rug": "a rug, a floor mat", "mechanism": "a machine, a robot arm, a metal frame, a machine part", "other": "a mouse pad, a roll of paper towel, glasses, a tripod, food",
}
# what each voice weighs in the name: the detector, SigLIP's look, its look at the thing alone, EoMT; how sharp the shares are; and trust by nothing, the detector's
# score, SAM's own mark, the size. Found on ten pictures of one workshop
WEIGHTS = {"after": ((1.2298, 1.2185, 1.0313, 0.3468), 0.3074, (0.7938, 1.0974, 0.5069, -0.4238)), "live": ((1.4814, 0, 0, 0.4546), 0.4725, (0.8360, 1.2299, 0.2605, -0.1873))}
# how likely a thing's name is right after the walk, by its share: 1 / (1 + exp(-(a share + b))). Fitted to some 75 things of one walk judged by eye
CERTAIN = {"after": (3.45, -1.05), "live": (5.25, -2.21)}
SURE = 0.5  # a pixel's best name must have such a share for it to be a piece of the map
LEAST = 40, 300  # cells of 4 x 4 pixels: a piece, and one that only the map has


def split(words):
    return [w.strip() for w in words.split(",")]


def sharpness(picture):
    """Of pictures, .jpg or BGR, taken one after another the one with most of it is the sharpest: how much neighbouring pixels differ, at half the size, for its brightness."""
    if isinstance(picture, bytes):
        grey = cv2.imdecode(np.frombuffer(picture, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_2)
    else:
        grey = cv2.cvtColor(cv2.resize(picture, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return float(np.abs(cv2.Laplacian(grey, cv2.CV_32F, ksize=3)).mean() / (grey.mean() + 10))


def fit(rgb, long):
    """(3, h, w) with its longer side `long`."""
    s = long / max(rgb.shape[1:])
    return F.interpolate(rgb[None], [round(k * s) for k in rgb.shape[1:]], mode="bilinear", antialias=True, align_corners=False)[0].clamp(0, 1)


def padded(rgb, side):
    return F.pad(rgb, (0, side - rgb.shape[2], 0, side - rgb.shape[1]))[None]


def alone(same, score):
    """Which stay when of two that are the same (n, n) the better one is kept, the best first."""
    same, keep = same.cpu().numpy(), []
    for i in score.argsort(descending=True).tolist():
        if not same[i, keep].any():
            keep.append(i)
    return torch.tensor(keep, dtype=torch.long, device=score.device)


def bounds(on):
    """The boxes (n, 4) of masks (n, h, w), in their own pixels."""
    h, w = on.shape[1:]
    across, down = on.any(1).float(), on.any(2).float()
    return torch.stack([across.argmax(1), down.argmax(1), w - across.flip(1).argmax(1), h - down.flip(1).argmax(1)], 1).float()


class Names:
    def __init__(self, home, live=False, device="cuda:0"):
        from transformers import AutoTokenizer, EomtForUniversalSegmentation, MMGroundingDinoForObjectDetection, SamModel

        home, self.device, self.live = Path(home), device, live
        self.kind = torch.float16 if str(device).startswith("cuda") else torch.float32
        if not live:  # first: half of it is let go again, and then there is room for the others
            self._words(home / "siglip")
        get = lambda net, at: net.from_pretrained(home / at, dtype=self.kind).to(device).eval()  # noqa: E731
        self.eomt, self.boxes, self.sam = get(EomtForUniversalSegmentation, "eomt-l"), get(MMGroundingDinoForObjectDetection, "llmdet-b"), get(SamModel, "sam-base")
        self.voices, self.sharp, self.trust = WEIGHTS["live" if live else "after"]
        self.certain = CERTAIN["live" if live else "after"]
        self.mean, self.std = (torch.tensor(a, device=device)[:, None, None] for a in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
        # EoMT's 150 words onto ours
        of, words = {w: n for n, some in ADE.items() for w in split(some)}, self.eomt.config.id2label
        self.ours = torch.zeros((150, len(NAMES)), device=device)
        for i in range(150):
            w = words[i].strip()
            for n, share in MIXED.get(w, {of.get(w, "other"): 1.0}).items():
                self.ours[i, NAMES.index(n)] = share
        # the detector reads all its words as one sentence; which of its tokens are of which name: between two full stops
        tok = AutoTokenizer.from_pretrained(home / "llmdet-b")
        self.asked = [(w, n) for n in NAMES for w in split(ASKED[n])]
        text = tok(". ".join(w for w, _ in self.asked) + ".", return_tensors="pt")
        self.text, self.tokens = {k: v.to(device) for k, v in text.items()}, torch.zeros((len(self.asked), 256), device=device)
        word, stop = 0, tok.convert_tokens_to_ids(".")
        for j, t in enumerate(text["input_ids"][0].tolist()):
            if t == stop:
                word += 1
            elif t not in tok.all_special_ids:
                self.tokens[word, j] = 1
        self.tokens /= self.tokens.sum(1, keepdim=True)
        self.of = torch.tensor([NAMES.index(n) for _, n in self.asked], device=device)

    def _words(self, at):
        """SigLIP's picture half stays; its other half is asked once what the names look like, and let go."""
        from transformers import AutoTokenizer, SiglipModel

        net, tok = SiglipModel.from_pretrained(at, dtype=self.kind), AutoTokenizer.from_pretrained(at)
        said = [(x, i) for i, n in enumerate(NAMES) for x in split(SAID[n])]
        t = tok([s for x, _ in said for s in (f"this is a photo of {x}.", x)], padding="max_length", max_length=64, truncation=True, return_tensors="pt")["input_ids"]
        words = net.text_model.to(self.device).eval()
        with torch.inference_mode():
            e = torch.cat([F.normalize(words(a.to(self.device)).pooler_output.float(), dim=-1) for a in t.split(16)])
        self.said, self.said_of = F.normalize(e.view(-1, 2, e.shape[1]).mean(1), dim=1), torch.tensor([i for _, i in said], device=self.device)
        self.scale, self.bias, self.siglip = float(net.logit_scale.detach().float().exp()), float(net.logit_bias.detach().float()), net.vision_model.to(self.device).eval()
        del net, words
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def __call__(self, rgb):
        """-> masks of the pieces (n, h/4, w/4) bool, shares of NAMES for each (n, names), how much each is to be believed (n,) 0 to 1; and the name of every
        pixel (h/4, w/4), its number in NAMES, -1 where none is sure: as numpy has them."""
        x = torch.from_numpy(np.ascontiguousarray(rgb)).to(self.device).permute(2, 0, 1).float() / 255
        size = x.shape[1] // 4, x.shape[2] // 4
        every = self._every(x, size)
        box, score = self._boxes(x, 800 if self.live else 1067)
        soft, mark = self._masks(x, box, size)
        k = (soft > 0).flatten(1).sum(1) > LEAST[0]
        soft, mark, score = soft[k], mark[k], score[k]
        mask = soft > 0
        if len(mask):  # boxes that came to one piece are one, with the best that any said of it
            f = mask.flatten(1).float()
            both, area = f @ f.T, f.sum(1)
            same = both / (area[:, None] + area[None] - both) > 0.85
            k = alone(same, mark)
            soft, mask, mark, score = soft[k], mask[k], mark[k], torch.where(same[k][..., None], score[None], 0.0).amax(1)
        p, trust = self._called(x, soft, mark, score, every)
        *more, name = self._left(mask, p, trust, every)
        return *(torch.cat([a, b]).cpu().numpy() for a, b in zip((mask, p, trust), more)), name.to(torch.int8).cpu().numpy()

    def _net(self, x):
        return ((x - self.mean) / self.std).to(self.kind)

    def _every(self, x, size):
        """EoMT: (names, h/4, w/4) shares; what is missing to 1 is not said."""
        r = self.eomt(pixel_values=self._net(padded(fit(x, 640), 640)))  # its own rim is black, SAM's is grey
        p, m = r.class_queries_logits[0].float().softmax(-1)[:, :-1], r.masks_queries_logits[0].float()
        k = p.max(1).values > 0.02
        m = F.interpolate(m[k][None], scale_factor=max(x.shape[1:]) / 640, mode="bilinear", align_corners=False)[0, :, :size[0], :size[1]].sigmoid()
        q = torch.einsum("qc,qhw->chw", p[k] @ self.ours, m)
        q = F.pad(q, (0, size[1] - q.shape[2], 0, size[0] - q.shape[1]))
        return q / q.sum(0).clamp(min=1)

    def _boxes(self, x, long, least=0.1, most=0.7):
        """LLMDet: boxes (n, 4) in the picture's pixels, scores of all names (n, names)."""
        r = self.boxes(pixel_values=self._net(fit(x, long))[None], **self.text)
        s = r.logits[0].float().sigmoid().nan_to_num(0)[:, :256] @ self.tokens.T
        c, wh = r.pred_boxes[0].float(), torch.tensor([x.shape[2], x.shape[1]] * 2, device=self.device)
        b = (torch.cat([c[:, :2] - c[:, 2:] / 2, c[:, :2] + c[:, 2:] / 2], 1) * wh).clamp(min=0).minimum(wh)
        k = s.max(1).values > least
        b, s = b[k], s[k]
        inner = (torch.minimum(b[:, None, 2:], b[None, :, 2:]) - torch.maximum(b[:, None, :2], b[None, :, :2])).clamp(min=0).prod(2)
        area = (b[:, 2:] - b[:, :2]).prod(1)
        same = inner / (area[:, None] + area[None] - inner).clamp(min=1e-6) > most
        k = alone(same, s.max(1).values) if len(b) else torch.zeros(0, dtype=torch.long, device=self.device)
        s = torch.where(same[k][..., None], s[None], 0.0).amax(1) if len(b) else s
        return b[k], torch.zeros((len(s), len(NAMES)), device=self.device).scatter_reduce(1, self.of.expand(len(s), -1), s, "amax")

    def _masks(self, x, box, size):
        """SAM: the mask of each box as numbers about 0, over it inside, and how good it thinks that is."""
        if not len(box):
            return torch.zeros((0, *size), device=self.device), torch.zeros(0, device=self.device)
        y = self._net(fit(x, 1024))
        look, M, Q = self.sam.get_image_embeddings(padded(y, 1024)), [], []
        for b in (box * 1024 / max(x.shape[1:])).split(32):
            r = self.sam(image_embeddings=look, input_boxes=b[None].to(self.kind), multimask_output=False)
            M.append(r.pred_masks[0, :, 0].float()), Q.append(r.iou_scores[0, :, 0].float())
        m = torch.cat(M)[:, :-(-y.shape[1] // 4), :-(-y.shape[2] // 4)]
        return F.interpolate(m[None], size, mode="bilinear", align_corners=False)[0], torch.cat(Q)

    def _called(self, x, soft, mark, score, every):
        """The shares of the names for each piece, and its trust."""
        mask = soft > 0
        area = mask.flatten(1).sum(1).float()
        under = torch.einsum("nhw,chw->nc", mask.float(), every) / area[:, None].clamp(min=1)
        look = torch.zeros((2, len(mask), len(NAMES)), device=self.device)
        for i in torch.arange(len(mask), device=self.device).split(16) if not self.live else ():
            for j, cut in enumerate(self._cuts(x, soft[i])):
                e = F.normalize(self.siglip(((cut - 0.5) / 0.5).to(self.kind)).pooler_output.float(), dim=-1)
                s = e @ self.said.T * self.scale + self.bias
                look[j, i] = torch.full((len(i), len(NAMES)), -30.0, device=self.device).scatter_reduce(1, self.said_of.expand(len(i), -1), s, "amax").clamp(min=-30) * 0.2
        a, b, c, d = self.voices
        p = ((a * (score + 0.02).log() + b * look[0] + c * look[1] + d * (under + 0.02).log()) * np.exp(self.sharp)).softmax(1)
        best = score.amax(1) if len(score) else mark
        a, b, c, d = self.trust
        return p, torch.sigmoid(a + b * ((best + 0.02).log() + 1.5) + c * (mark.clamp(0.3, 1) - 0.9) * 10 + d * ((area / mask[0].numel() + 1e-4).log() + 3) if len(mask) else mark)

    @staticmethod
    def _cuts(x, soft, side=384):
        """A square about each piece, twice: as it is, and with all but the piece faded to grey. By SAM's numbers: the edge of a small piece is finer than a cell."""
        b = bounds(soft > 0) * 4
        c, s = (b[:, :2] + b[:, 2:]) / 2, (b[:, 2:] - b[:, :2]).amax(1).clamp(min=32) * 0.62
        g = (torch.arange(side, device=x.device) + 0.5) / side * 2 - 1
        v, u = torch.meshgrid(g, g, indexing="ij")
        at = torch.stack([(c[:, 0, None, None] + u * s[:, None, None]) / x.shape[2] * 2 - 1, (c[:, 1, None, None] + v * s[:, None, None]) / x.shape[1] * 2 - 1], -1)
        half = F.avg_pool2d(x[None], 2)  # a large one is not to sparkle
        a = torch.cat([F.grid_sample((x[None] if 2 * r <= 1.6 * side else half) - 0.5, t[None], align_corners=False) + 0.5 for r, t in zip(s.tolist(), at)])
        on = F.grid_sample(soft[:, None], at, align_corners=False, padding_mode="border") > 0
        return a, torch.where(on, a, 0.5 + 0.25 * (a - 0.5))

    def _left(self, mask, p, trust, every):
        """What the map names once all pieces are laid on it, the large and the doubtful first, and none of that name covers: tables, shelves, radiators that no box was drawn about.
        -> such pieces, their shares and trust; and the map itself"""
        base = (every + 1e-4) / (every + 1e-4).sum(0)
        for i in (mask.flatten(1).sum(1) / trust.clamp(min=1e-3)).argsort(descending=True).tolist():
            a = mask[i] * trust[i] * 0.998
            base = base * (1 - a) + p[i][:, None, None] * a
        sure, name = base.max(0)
        name, top, found = torch.where(sure >= SURE, name, -1), p.argmax(1), []
        for c in name.unique().tolist():
            if c < 3 or NAMES[c] == "other":
                continue
            on = ((name == c) & ~mask[top == c].any(0)).cpu().numpy().astype(np.uint8)
            n, part, stat, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(on, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), connectivity=4)
            found += [torch.from_numpy(part == i).to(self.device) for i in range(1, n) if stat[i, 4] >= LEAST[1]]
        q = [base[:, k].mean(1) for k in found]
        return (torch.stack(found) if found else mask[:0]), (torch.stack([a / a.sum() for a in q]) if q else p[:0]), (torch.stack([a.max() for a in q]) if q else trust[:0]), name

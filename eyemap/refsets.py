"""Which screens a recording is matched against. Screens made from one participant's own video (see `eyemap equate`) are only used for
that participant's recording: for everyone else they would change the look-alike weights and could pull fixations onto a stand-in."""
from __future__ import annotations

from . import checkpoint, equate
from .matcher import SiftMatcher, make_lightglue
from .references import load_references


class RefSet:
    def __init__(self, cfg: dict, exclude: frozenset):
        mcfg = cfg["matching"]
        print(f"Loading screenshots from {cfg['references_dir']}" + (f" (without {len(exclude)} screen(s) of other participants)" if exclude else "") + " ...")
        self.refs = load_references(cfg["references_dir"], mcfg, exclude)
        print(f"  {len(self.refs)} screens: {', '.join(r.name for r in self.refs)}")
        self.sift = SiftMatcher(self.refs, mcfg)
        opt = mcfg["lightglue"]
        self.lg = None
        if opt is True or str(opt).lower() == "true":
            from .matcher import LightGlueMatcher

            self.lg = LightGlueMatcher(self.refs, mcfg)       # fail loudly if explicitly requested
        elif str(opt).lower() == "auto":
            self.lg = make_lightglue(self.refs, mcfg)
        self.hash = checkpoint.screens_hash(cfg["references_dir"], exclude)
        self.extra: dict = {}


class RefSets:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.grabbed = equate.all_grabbed(cfg)
        self.by_rec = equate.grabbed_by_recording(cfg)
        self.cache: dict = {}

    def get(self, rec_name: str) -> RefSet:
        ex = frozenset(self.grabbed - self.by_rec.get(rec_name, set()))
        if ex not in self.cache:
            self.cache[ex] = RefSet(self.cfg, ex)
        return self.cache[ex]

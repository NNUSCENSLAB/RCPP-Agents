"""车位地图的布局、候选预览和视角。"""
from math import isfinite

COLORS = ("#77cf91", "#80baff", "#dfb871")


class SiteMap:
    def __init__(self):
        self.points = {}
        self.roads = []
        self.has_inventory = False
        self.screened = {}
        self.plan = []
        self.pending = []
        self.focus = None
        self.reset()

    def reset(self):
        self.zoom, self.dx, self.dy = 1., 0., 0.
        self.phase = 3
        self.focus = None

    def navigate(self, key):
        m = self
        if key in ("plus", "equals_sign", "minus"):
            z = max(1, min(64, m.zoom*(.5 if key=="minus" else 2)))
            m.dx, m.dy, m.zoom = m.dx*z/m.zoom, m.dy*z/m.zoom, z
        elif key == "0":
            m.reset()
        elif key in ("1", "2", "3"):
            m.phase = int(key)
        elif key in ("up","down","left","right"):
            m.dx += {"left":8,"right":-8}.get(key,0)
            m.dy += {"up":8,"down":-8}.get(key,0)
        else:
            return False
        return True

    def load(self, points):
        for rid, point in points.items():
            if point and len(point) == 2 and tuple(point) != (0, 0) and all(isinstance(x, (int, float)) and isfinite(x) for x in point):
                self.points[rid] = tuple(point)

    def apply(self, name, d):
        if name == "sites.loaded":
            self.__init__()
            self.load(d["points"])
            self.has_inventory = True
        elif name == "archive.clearance":
            self.screened.update(dict.fromkeys(d["clear"], "#74ca8a"))
            self.screened.update(dict.fromkeys(d["blocked"], "#ef8e88"))
        elif name == "map.roads":
            self.roads = d["lines"]
        elif name == "memory.retrieved":
            self.screened = {x: "#dc8177" for x in d["stopped"]}
            self.screened.update(dict.fromkeys(d["pending"], "#e1ac69"))
        elif name == "site.assessed":
            for rid, status, *_ in d.get("assessments", []):
                self.screened[rid] = {"unsuitable": "#dc8177", "pending_review": "#e1ac69"}.get(status, "#eeeeee")
            self.screened.update(dict.fromkeys(d["ids"], "#eeeeee"))
        elif name in ("plan.initialized", "plan.final"):
            if "points" in d:
                if not self.has_inventory:
                    self.points.clear()
                self.load(d["points"])
                if self.focus not in self.points:
                    self.focus = None
            self.plan = [set(group) for group in d["plan"]]
            self.pending = []
        elif name == "candidate.proposed":
            self.pending = d["changes"]
        elif name == "candidate.evaluated":
            if d["accepted"]:
                for ids, diff in zip(self.plan, self.pending):
                    ids.difference_update(diff["remove"])
                    ids.update(diff["add"])
            self.pending = []

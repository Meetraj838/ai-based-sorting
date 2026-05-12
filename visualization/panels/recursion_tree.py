"""
Panel 5 — Recursion Tree.

Custom tree diagram drawn with matplotlib patches and lines.
Each node represents a recursive call, labelled with depth, element
count, and bucket count.  Nodes are colour-coded by status.
"""

from __future__ import annotations

import matplotlib.patches as mpatches


class RecursionTreePanel:
    """Builds and renders the recursion tree incrementally."""

    # Colours
    ACTIVE = "#ffea00"
    COMPLETE = "#00e676"
    PENDING = "#6c757d"
    OVERFLOW = "#ff1744"
    TEXT = "#e0e0e0"
    EDGE = "#4a4e69"

    NODE_W = 0.28
    NODE_H = 0.12

    def __init__(self, ax):
        self.ax = ax
        self.nodes: dict[int, dict] = {}   # node_id → info dict
        self.children: dict[int, list[int]] = {}  # parent → [child_ids]
        self._setup()

    def _setup(self):
        ax = self.ax
        ax.set_facecolor("#0d1117")
        ax.set_title("Recursion Tree", fontsize=11, fontweight="bold",
                      color="white", pad=8, fontfamily="monospace")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    # -----------------------------------------------------------------
    # Event handlers
    # -----------------------------------------------------------------

    def on_recursion_enter(self, depth, n, num_buckets, parent_id, node_id, **_kw):
        self.nodes[node_id] = {
            "depth": depth,
            "n": n,
            "buckets": num_buckets,
            "status": "active",
            "parent_id": parent_id,
        }
        if parent_id is not None:
            self.children.setdefault(parent_id, []).append(node_id)
        self._redraw()

    def on_recursion_exit(self, node_id, **_kw):
        if node_id in self.nodes:
            self.nodes[node_id]["status"] = "complete"
            self._redraw()

    # -----------------------------------------------------------------
    # Drawing
    # -----------------------------------------------------------------

    def _redraw(self):
        ax = self.ax
        ax.clear()
        ax.set_facecolor("#0d1117")
        ax.set_title("Recursion Tree", fontsize=11, fontweight="bold",
                      color="white", pad=8, fontfamily="monospace")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        if not self.nodes:
            return

        # Layout: BFS-style positioning
        positions = self._layout()

        # Draw edges first
        for parent_id, child_ids in self.children.items():
            if parent_id not in positions:
                continue
            px, py = positions[parent_id]
            for cid in child_ids:
                if cid not in positions:
                    continue
                cx, cy = positions[cid]
                ax.plot([px, cx], [py - self.NODE_H / 2, cy + self.NODE_H / 2],
                        color=self.EDGE, linewidth=1.0, alpha=0.6, zorder=1)

        # Draw nodes
        for nid, info in self.nodes.items():
            if nid not in positions:
                continue
            x, y = positions[nid]
            status = info["status"]
            color = {
                "active": self.ACTIVE,
                "complete": self.COMPLETE,
                "pending": self.PENDING,
            }.get(status, self.PENDING)

            rect = mpatches.FancyBboxPatch(
                (x - self.NODE_W / 2, y - self.NODE_H / 2),
                self.NODE_W, self.NODE_H,
                boxstyle="round,pad=0.02",
                facecolor=color, edgecolor="#30363d",
                linewidth=1.0, alpha=0.85, zorder=2,
            )
            ax.add_patch(rect)

            label = f"d{info['depth']} n={info['n']}"
            ax.text(x, y, label, ha="center", va="center",
                    fontsize=7, fontfamily="monospace",
                    color="#0d1117" if status != "pending" else "#e0e0e0",
                    fontweight="bold", zorder=3)

    def _layout(self) -> dict[int, tuple[float, float]]:
        """Simple top-down layout by depth level."""
        # Group nodes by depth
        depth_groups: dict[int, list[int]] = {}
        for nid, info in self.nodes.items():
            depth_groups.setdefault(info["depth"], []).append(nid)

        positions = {}
        max_depth = max(depth_groups.keys()) if depth_groups else 0

        for d, nids in depth_groups.items():
            n_nodes = len(nids)
            y = 0.9 - (d / max(max_depth, 1)) * 0.8
            for i, nid in enumerate(nids):
                x = (i + 1) / (n_nodes + 1)
                positions[nid] = (x, y)

        return positions

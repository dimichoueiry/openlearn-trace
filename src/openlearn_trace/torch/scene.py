"""Manim scene generators for torch trace visualizations."""
from __future__ import annotations

from typing import Any

import numpy as np

from .types import TraceEvent, TraceRun


def _shape_str(shape: tuple[int, ...] | None) -> str:
    if not shape:
        return "?"
    return "(" + ", ".join(str(int(v)) for v in shape) + ")"


def _first_shape(shapes: list[tuple[int, ...]]) -> tuple[int, ...] | None:
    return shapes[0] if shapes else None


def _shape_role(shape: tuple[int, ...] | None) -> str:
    """Human-friendly semantic names for common tensor ranks."""
    if not shape:
        return "?"
    rank = len(shape)
    if rank == 4:
        return "N,C,H,W"
    if rank == 3:
        return "C,H,W"
    if rank == 2:
        return "N,F"
    if rank == 1:
        return "F"
    return "dims"


def architecture_scene(run: TraceRun) -> str:
    """Render the executed model as an animated shape-flow pipeline."""
    nodes: list[dict[str, str]] = []
    prev_shape = run.input_shapes[0] if run.input_shapes else None
    for event in run.events:
        out_shape = _first_shape(event.output_shapes)
        label = event.op_type
        in_role = _shape_role(prev_shape)
        out_role = _shape_role(out_shape)
        shape_in = f"in  {_shape_str(prev_shape)} [{in_role}]"
        shape_out = f"out {_shape_str(out_shape)} [{out_role}]"
        nodes.append({"name": event.name, "label": label, "in": shape_in, "out": shape_out})
        prev_shape = out_shape

    return f'''from manim import *


class TorchArchitectureScene(Scene):
    def construct(self):
        model_name = "{run.model_name}"
        nodes = {nodes}

        title = Text(f"Torch Trace: {{model_name}}", font_size=34, color=YELLOW).to_edge(UP, buff=0.3)
        legend = Text("Tensor dims: 4D=(N,C,H,W), 3D=(C,H,W), 2D=(N,F)", font_size=20, color=ORANGE).next_to(title, DOWN, buff=0.12)
        self.play(FadeIn(title))
        self.play(FadeIn(legend))

        if not nodes:
            empty = Text("No module events captured", font_size=28, color=ORANGE)
            self.play(Write(empty))
            self.wait(1.0)
            return

        boxes = VGroup()
        arrows = VGroup()

        for i, node in enumerate(nodes[:14]):
            box = RoundedRectangle(corner_radius=0.08, width=2.95, height=1.45, color=BLUE, fill_opacity=0.18)
            txt1 = Text(node["label"], font_size=20, color=WHITE).move_to(box.get_center() + UP * 0.4)
            txt2 = Text(node["in"], font_size=12, color=BLUE_C).move_to(box.get_center() + UP * 0.06)
            txt3 = Text(node["out"], font_size=12, color=GREEN).move_to(box.get_center() + DOWN * 0.24)
            grp = VGroup(box, txt1, txt2, txt3)
            boxes.add(grp)

        boxes.arrange(RIGHT, buff=0.45)
        boxes.scale_to_fit_width(min(13.2, boxes.width))
        boxes.move_to(DOWN * 0.35)

        for i in range(len(boxes) - 1):
            arr = Arrow(boxes[i].get_right(), boxes[i + 1].get_left(), buff=0.07, stroke_width=2.5, color=GRAY_B)
            arrows.add(arr)

        self.play(LaggedStart(*[FadeIn(b) for b in boxes], lag_ratio=0.08, run_time=1.2))
        if len(arrows) > 0:
            self.play(LaggedStart(*[GrowArrow(a) for a in arrows], lag_ratio=0.08, run_time=1.0))

        for b in boxes:
            self.play(b[0].animate.set_fill(YELLOW, opacity=0.28).set_color(YELLOW), run_time=0.2)
            self.play(b[0].animate.set_fill(BLUE, opacity=0.18).set_color(BLUE), run_time=0.12)

        if len(nodes) > 14:
            more = Text(f"... and {{len(nodes) - 14}} more ops", font_size=20, color=ORANGE).move_to(DOWN * 2.15)
            self.play(FadeIn(more))

        self.wait(1.0)
'''


def conv2d_scene(event: TraceEvent) -> str:
    """Render Conv2d operation with sliding kernel window animation."""
    in_shape = _first_shape(event.input_shapes)
    out_shape = _first_shape(event.output_shapes)
    params = event.params
    kernel = params.get("kernel_size", (3, 3))
    stride = params.get("stride", (1, 1))
    padding = params.get("padding", (0, 0))

    kh, kw = (int(kernel[0]), int(kernel[1])) if isinstance(kernel, tuple) else (3, 3)
    sh, sw = (int(stride[0]), int(stride[1])) if isinstance(stride, tuple) else (1, 1)
    ph, pw = (int(padding[0]), int(padding[1])) if isinstance(padding, tuple) else (0, 0)

    in_preview = event.input_preview or [[0.0, 1.0, 2.0], [1.0, 2.0, 3.0], [0.0, 1.0, 0.0]]
    in_preview = np.asarray(in_preview, dtype=float)
    if in_preview.ndim != 2:
        in_preview = in_preview.reshape(1, -1)
    in_preview = in_preview[:5, :5]

    out_preview = event.output_preview or [[0.0, 0.0], [0.0, 0.0]]
    out_preview = np.asarray(out_preview, dtype=float)
    if out_preview.ndim != 2:
        out_preview = out_preview.reshape(1, -1)
    out_preview = out_preview[:4, :4]

    kernel_preview = params.get("weight_preview")
    if kernel_preview is None:
        kernel_preview = np.ones((kh, kw), dtype=float)
    kernel_preview = np.asarray(kernel_preview, dtype=float)
    if kernel_preview.ndim != 2:
        kernel_preview = np.ones((kh, kw), dtype=float)
    kernel_preview = kernel_preview[:kh, :kw]
    if kernel_preview.shape != (kh, kw):
        fixed = np.ones((kh, kw), dtype=float)
        fixed[: kernel_preview.shape[0], : kernel_preview.shape[1]] = kernel_preview
        kernel_preview = fixed

    H = max(1, int(in_preview.shape[0]))
    W = max(1, int(in_preview.shape[1]))

    n = int(in_shape[0]) if in_shape and len(in_shape) >= 4 else 1
    cin = int(in_shape[1]) if in_shape and len(in_shape) >= 4 else 1
    hin = int(in_shape[-2]) if in_shape and len(in_shape) >= 2 else H
    win = int(in_shape[-1]) if in_shape and len(in_shape) >= 1 else W
    cout = int(out_shape[1]) if out_shape and len(out_shape) >= 4 else 1
    hout = int(out_shape[-2]) if out_shape and len(out_shape) >= 2 else max(1, H - kh + 1)
    wout = int(out_shape[-1]) if out_shape and len(out_shape) >= 1 else max(1, W - kw + 1)

    out_h = min(max(1, int(out_preview.shape[0])), 4)
    out_w = min(max(1, int(out_preview.shape[1])), 4)

    return f'''from manim import *


class TorchConv2dScene(Scene):
    def construct(self):
        in_shape = "{_shape_str(in_shape)}"
        out_shape = "{_shape_str(out_shape)}"
        n, cin, hin, win = {n}, {cin}, {hin}, {win}
        cout, hout, wout = {cout}, {hout}, {wout}
        kh, kw = {kh}, {kw}
        sh, sw = {sh}, {sw}
        ph, pw = {ph}, {pw}
        vals = {in_preview.tolist()}
        kernel_vals = {kernel_preview.tolist()}
        out_vals = {out_preview.tolist()}
        H, W = {H}, {W}
        out_h, out_w = {out_h}, {out_w}
        SHOW_IN_VALS = {H * W <= 25}

        def fmt(v):
            f = float(v)
            if abs(f) < 1e-9:
                return "0"
            s = f"{{f:.2f}}"
            return s.rstrip("0").rstrip(".")

        title = Text("Conv2d Under The Hood v2", font_size=34, color=YELLOW).to_edge(UP, buff=0.24)
        line1 = Text(f"in {{in_shape}} -> out {{out_shape}}", font_size=21, color=BLUE_C).next_to(title, DOWN, buff=0.08)
        line2 = Text(f"view n=0,c=0 | k=({{kh}},{{kw}}) s=({{sh}},{{sw}}) p=({{ph}},{{pw}})", font_size=18, color=ORANGE).next_to(line1, DOWN, buff=0.05)
        line3 = Text("H_out=(H+2p-k)/s+1, W_out=(W+2p-k)/s+1", font_size=16, color=WHITE).next_to(line2, DOWN, buff=0.04)

        cell = min(0.66, 2.4 / max(W, 1), 1.8 / max(H, 1))
        in_cells = VGroup()
        for r in range(H):
            for c in range(W):
                sq = Square(side_length=cell, color=BLUE, fill_opacity=0.25, stroke_width=2)
                if SHOW_IN_VALS:
                    txt = Text(fmt(vals[r][c]), font_size=max(11, int(16 * cell)), color=WHITE).move_to(sq.get_center())
                    in_cells.add(VGroup(sq, txt))
                else:
                    in_cells.add(sq)
        in_cells.arrange_in_grid(rows=H, cols=W, buff=0.05).move_to(LEFT * 4.0 + DOWN * 0.25)

        k_cell = min(0.58, 1.8 / max(kw, 1), 1.5 / max(kh, 1))
        k_cells = VGroup()
        for r in range(kh):
            for c in range(kw):
                sq = Square(side_length=k_cell, color=PURPLE, fill_opacity=0.3, stroke_width=2)
                txt = Text(fmt(kernel_vals[r][c]), font_size=max(11, int(16 * k_cell)), color=WHITE).move_to(sq.get_center())
                k_cells.add(VGroup(sq, txt))
        k_cells.arrange_in_grid(rows=kh, cols=kw, buff=0.04).move_to(LEFT * 0.6 + DOWN * 0.25)

        o_cell = min(0.58, 2.0 / max(out_w, 1), 1.7 / max(out_h, 1))
        out_cells = VGroup()
        out_txts = VGroup()
        for i in range(out_h * out_w):
            sq = Square(side_length=o_cell, color=GREEN, fill_opacity=0.2, stroke_width=2)
            txt = Text("·", font_size=max(12, int(18 * o_cell)), color=GREEN).move_to(sq.get_center())
            out_cells.add(VGroup(sq, txt))
            out_txts.add(txt)
        out_cells.arrange_in_grid(rows=out_h, cols=out_w, buff=0.05).move_to(RIGHT * 3.2 + DOWN * 0.25)

        in_lbl = Text(f"input map ({{H}}x{{W}})", font_size=19, color=BLUE_C).next_to(in_cells, UP, buff=0.1)
        k_lbl = Text("kernel", font_size=19, color=PURPLE).next_to(k_cells, UP, buff=0.1)
        out_lbl = Text("output preview", font_size=19, color=GREEN).next_to(out_cells, UP, buff=0.1)

        star = Text("*", font_size=44, color=WHITE).move_to((in_cells.get_right() + k_cells.get_left()) / 2)
        eq = Text("=", font_size=44, color=WHITE).move_to((k_cells.get_right() + out_cells.get_left()) / 2)
        calc_box = RoundedRectangle(corner_radius=0.1, width=12.4, height=0.8, color=GRAY_B, fill_opacity=0.08).to_edge(DOWN, buff=0.12)
        calc_txt = Text("", font_size=18, color=WHITE).move_to(calc_box.get_center())

        self.play(FadeIn(title), FadeIn(line1), FadeIn(line2), FadeIn(line3))
        self.play(FadeIn(in_cells), FadeIn(k_cells), FadeIn(out_cells), FadeIn(star), FadeIn(eq))
        self.play(Write(in_lbl), Write(k_lbl), Write(out_lbl))
        self.play(FadeIn(calc_box))

        win_r = min(kh, H)
        win_c = min(kw, W)
        r_ids = [0 * W + c for c in range(win_c)]
        win = SurroundingRectangle(VGroup(*[in_cells[i][0] for i in r_ids]), color=YELLOW, buff=0.015)
        self.play(Create(win), run_time=0.35)

        positions = []
        max_r = max(1, H - win_r + 1)
        max_c = max(1, W - win_c + 1)
        for r in range(min(max_r, out_h)):
            for c in range(min(max_c, out_w)):
                positions.append((r, c))
        positions = positions[: min(len(positions), out_h * out_w)]

        for _step_idx, (r, c) in enumerate(positions):
            ids = [(r + rr) * W + (c + cc) for rr in range(win_r) for cc in range(win_c)]
            nxt = SurroundingRectangle(VGroup(*[in_cells[i][0] for i in ids]), color=YELLOW, buff=0.015)
            self.play(Transform(win, nxt), run_time=0.28)

            out_idx = r * out_w + c
            terms = []
            val = 0.0
            for rr in range(win_r):
                for cc in range(win_c):
                    a = float(vals[r + rr][c + cc])
                    b = float(kernel_vals[rr][cc])
                    terms.append(f"{{fmt(a)}}*{{fmt(b)}}")
                    val += a * b
            if r < len(out_vals) and c < len(out_vals[r]):
                val = float(out_vals[r][c])

            expr = " + ".join(terms[:4])
            if len(terms) > 4:
                expr += " + ..."
            calc_new = Text(f"C[0,0,{{r}},{{c}}] dot(window,kernel) = {{expr}} = {{fmt(val)}}", font_size=18, color=WHITE).move_to(calc_box.get_center())
            if r == 0 and c == 0:
                self.play(Write(calc_new), run_time=0.35)
            else:
                self.play(ReplacementTransform(calc_txt, calc_new), run_time=0.28)
            calc_txt = calc_new

            new_txt = Text(fmt(val), font_size=max(12, int(18 * o_cell)), color=GREEN).move_to(out_cells[out_idx][0].get_center())
            self.play(
                out_cells[out_idx][0].animate.set_fill(GREEN, opacity=0.38),
                Transform(out_txts[out_idx], new_txt),
                run_time=0.25,
            )

        expl = Text("Slide window -> dot product -> write output cell", font_size=19, color=WHITE).move_to(DOWN * 2.05)
        self.play(Write(expl))
        self.wait(1.0)
'''


def pool2d_scene(event: TraceEvent) -> str:
    """Render MaxPool2d/AvgPool2d as moving window reduction."""
    op = event.op_type
    in_shape = _first_shape(event.input_shapes)
    out_shape = _first_shape(event.output_shapes)
    params = event.params

    kernel = params.get("kernel_size", (2, 2))
    stride = params.get("stride", kernel)
    kh, kw = (int(kernel[0]), int(kernel[1])) if isinstance(kernel, tuple) else (2, 2)
    sh, sw = (int(stride[0]), int(stride[1])) if isinstance(stride, tuple) else (2, 2)

    vals = event.input_preview or [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
    H = max(1, len(vals))
    W = max(1, len(vals[0]))
    out_h = max(1, (H - kh) // max(sh, 1) + 1)
    out_w = max(1, (W - kw) // max(sw, 1) + 1)
    out_h = min(out_h, 4)
    out_w = min(out_w, 4)

    return f'''from manim import *


class TorchPool2dScene(Scene):
    def construct(self):
        op = "{op}"
        in_shape = "{_shape_str(in_shape)}"
        out_shape = "{_shape_str(out_shape)}"
        vals = {vals}
        H, W = {H}, {W}
        kh, kw = {kh}, {kw}
        sh, sw = {sh}, {sw}
        out_h, out_w = {out_h}, {out_w}

        title = Text(f"{{op}} Under The Hood", font_size=34, color=YELLOW).to_edge(UP, buff=0.3)
        rule = "take max in each window" if "Max" in op else "take average in each window"
        spec = Text(f"window=({{kh}},{{kw}}), stride=({{sh}},{{sw}}) - {{rule}}", font_size=21, color=ORANGE).next_to(title, DOWN, buff=0.12)
        dims = Text(f"input (N,C,H,W)={{in_shape}}; showing n=0,c=0", font_size=18, color=BLUE_C).next_to(spec, DOWN, buff=0.08)
        formula = Text("H_out=floor((H-K_h)/S_h)+1, W_out=floor((W-K_w)/S_w)+1", font_size=16, color=WHITE).next_to(dims, DOWN, buff=0.06)

        cell = min(0.58, 2.8 / max(W, 1), 2.2 / max(H, 1))
        in_cells = VGroup()
        for r in range(H):
            for c in range(W):
                sq = Square(side_length=cell, color=BLUE, fill_opacity=0.25, stroke_width=2)
                txt = Text(f"{{vals[r][c]:g}}", font_size=max(11, int(18 * cell)), color=WHITE).move_to(sq.get_center())
                in_cells.add(VGroup(sq, txt))
        in_cells.arrange_in_grid(rows=H, cols=W, buff=0.04).move_to(LEFT * 3.6 + DOWN * 0.05)

        o_cell = min(0.52, 2.0 / max(out_w, 1), 1.7 / max(out_h, 1))
        out_cells = VGroup()
        out_txts = VGroup()
        for i in range(out_h * out_w):
            sq = Square(side_length=o_cell, color=GREEN, fill_opacity=0.2, stroke_width=2)
            txt = Text("?", font_size=max(11, int(18 * o_cell)), color=GREEN).move_to(sq.get_center())
            out_cells.add(VGroup(sq, txt))
            out_txts.add(txt)
        out_cells.arrange_in_grid(rows=out_h, cols=out_w, buff=0.04).move_to(RIGHT * 3.3 + DOWN * 0.05)

        arrow = Text("->", font_size=42, color=WHITE).move_to(ORIGIN)
        in_lbl = Text(f"input {{in_shape}}", font_size=20, color=BLUE_C).next_to(in_cells, DOWN, buff=0.14)
        out_lbl = Text(f"pooled {{out_shape}}", font_size=20, color=GREEN).next_to(out_cells, DOWN, buff=0.14)
        calc_box = RoundedRectangle(corner_radius=0.1, width=12.2, height=0.9, color=GRAY_B, fill_opacity=0.08).to_edge(DOWN, buff=0.2)
        calc_txt = Text("", font_size=19, color=WHITE).move_to(calc_box.get_center())

        self.play(FadeIn(title), FadeIn(spec), FadeIn(dims), FadeIn(formula))
        self.play(FadeIn(in_cells), FadeIn(out_cells), FadeIn(arrow))
        self.play(Write(in_lbl), Write(out_lbl))
        self.play(FadeIn(calc_box))

        first_ids = [rr * W + cc for rr in range(min(kh, H)) for cc in range(min(kw, W))]
        window = SurroundingRectangle(VGroup(*[in_cells[i][0] for i in first_ids]), color=YELLOW, buff=0.015)
        self.play(Create(window), run_time=0.3)

        for r in range(out_h):
            for c in range(out_w):
                r0, c0 = r * sh, c * sw
                ids = []
                vals_win = []
                for rr in range(kh):
                    for cc in range(kw):
                        rr0, cc0 = r0 + rr, c0 + cc
                        if rr0 < H and cc0 < W:
                            idx = rr0 * W + cc0
                            ids.append(idx)
                            vals_win.append(float(vals[rr0][cc0]))
                nxt = SurroundingRectangle(VGroup(*[in_cells[i][0] for i in ids]), color=YELLOW, buff=0.015)
                self.play(Transform(window, nxt), run_time=0.25)

                if "Max" in op:
                    out_v = max(vals_win)
                    calc_new = Text(f"max({{[round(v, 2) for v in vals_win]}}) = {{out_v:.2g}}", font_size=19, color=WHITE).move_to(calc_box.get_center())
                else:
                    out_v = sum(vals_win) / max(len(vals_win), 1)
                    calc_new = Text(f"mean({{[round(v, 2) for v in vals_win]}}) = {{out_v:.2g}}", font_size=19, color=WHITE).move_to(calc_box.get_center())
                if r == 0 and c == 0:
                    self.play(Write(calc_new), run_time=0.25)
                else:
                    self.play(ReplacementTransform(calc_txt, calc_new), run_time=0.2)
                calc_txt = calc_new

                out_idx = r * out_w + c
                txt = Text(f"{{out_v:.2g}}", font_size=max(11, int(18 * o_cell)), color=GREEN).move_to(out_cells[out_idx][0].get_center())
                self.play(
                    out_cells[out_idx][0].animate.set_fill(GREEN, opacity=0.35),
                    Transform(out_txts[out_idx], txt),
                    run_time=0.25,
                )

        self.wait(1.0)
'''


def activation_scene(event: TraceEvent) -> str:
    """Render element-wise activation mapping input values to outputs."""
    op = event.op_type
    in_vals_2d = event.input_preview or [[-2.0, -1.0, 0.0, 1.0, 2.0]]
    vec = [float(v) for v in np.asarray(in_vals_2d, dtype=float).reshape(-1)[:8]]
    if not vec:
        vec = [-2.0, -1.0, 0.0, 1.0, 2.0]

    def _act(v: float) -> float:
        if op == "ReLU":
            return max(0.0, v)
        if op == "Sigmoid":
            return float(1.0 / (1.0 + np.exp(-v)))
        if op == "Tanh":
            return float(np.tanh(v))
        if op == "LeakyReLU":
            return v if v >= 0 else 0.01 * v
        if op == "GELU":
            # PyTorch default GELU approximation (tanh-based) for smooth nonlinearity.
            return float(0.5 * v * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (v + 0.044715 * (v ** 3)))))
        return v

    out = [_act(v) for v in vec]
    in_shape = _first_shape(event.input_shapes)
    out_shape = _first_shape(event.output_shapes)
    formula_str = "y = max(0, x)"
    if op == "Sigmoid":
        formula_str = "y = 1 / (1 + exp(-x))"
    elif op == "Tanh":
        formula_str = "y = tanh(x)"
    elif op == "LeakyReLU":
        formula_str = "y = x if x>=0 else 0.01*x"
    elif op == "GELU":
        formula_str = "y = 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))"

    return f'''from manim import *
import numpy as np


class TorchActivationScene(Scene):
    def construct(self):
        op = "{op}"
        inp = {vec}
        out = {out}
        n = len(inp)
        in_shape = "{_shape_str(in_shape)}"
        out_shape = "{_shape_str(out_shape)}"
        formula_s = "{formula_str}"

        def f(x):
            if op == "ReLU":
                return np.maximum(0, x)
            if op == "LeakyReLU":
                return np.where(x >= 0, x, 0.01 * x)
            if op == "Sigmoid":
                return 1.0 / (1.0 + np.exp(-x))
            if op == "Tanh":
                return np.tanh(x)
            if op == "GELU":
                return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x ** 3))))
            return x

        title = Text(f"{{op}} Under The Hood", font_size=34, color=YELLOW).to_edge(UP, buff=0.26)
        dims = Text(f"shape-preserving: {{in_shape}} -> {{out_shape}}", font_size=19, color=BLUE_C).next_to(title, DOWN, buff=0.1)
        frm = Text(formula_s, font_size=20, color=WHITE).next_to(dims, DOWN, buff=0.06)

        # Left: concrete value mapping.
        cell = min(0.62, 4.4 / max(n, 1))
        in_cells = VGroup()
        out_cells = VGroup()
        out_txts = VGroup()
        for i in range(n):
            a = Square(side_length=cell, color=BLUE, fill_opacity=0.25, stroke_width=2)
            at = Text(f"{{inp[i]:.2g}}", font_size=max(11, int(16 * cell)), color=WHITE).move_to(a.get_center())
            in_cells.add(VGroup(a, at))

            b = Square(side_length=cell, color=GREEN, fill_opacity=0.2, stroke_width=2)
            bt = Text("?", font_size=max(11, int(16 * cell)), color=GREEN).move_to(b.get_center())
            out_cells.add(VGroup(b, bt))
            out_txts.add(bt)

        in_cells.arrange(RIGHT, buff=0.06).move_to(LEFT * 3.45 + UP * 0.15)
        out_cells.arrange(RIGHT, buff=0.06).move_to(LEFT * 3.45 + DOWN * 1.05)
        in_lbl = Text("input values", font_size=18, color=BLUE_C).next_to(in_cells, UP, buff=0.1)
        out_lbl = Text("activated values", font_size=18, color=GREEN).next_to(out_cells, DOWN, buff=0.1)

        # Right: function graph.
        axes = Axes(
            x_range=[-3, 3, 1],
            y_range=[-1.5, 3, 1],
            x_length=5.0,
            y_length=3.8,
            axis_config={{"include_numbers": True, "font_size": 20, "color": GRAY_B}},
            tips=False,
        ).move_to(RIGHT * 3.2 + DOWN * 0.3)
        graph = axes.plot(lambda x: f(x), x_range=[-3, 3], color=YELLOW, stroke_width=4)
        g_lbl = Text("activation curve y=f(x)", font_size=18, color=YELLOW).next_to(axes, UP, buff=0.1)

        calc_box = RoundedRectangle(corner_radius=0.1, width=12.2, height=0.85, color=GRAY_B, fill_opacity=0.08).to_edge(DOWN, buff=0.18)
        calc_txt = Text("", font_size=20, color=WHITE).move_to(calc_box.get_center())

        self.play(FadeIn(title), FadeIn(dims), FadeIn(frm))
        self.play(FadeIn(in_cells), FadeIn(out_cells), Write(in_lbl), Write(out_lbl))
        self.play(Create(axes), Create(graph), FadeIn(g_lbl))
        self.play(FadeIn(calc_box))

        active_marks = VGroup()
        for i in range(n):
            x = float(inp[i])
            y = float(out[i])

            dot = Dot(axes.c2p(x, y), color=GREEN, radius=0.05)
            vx = DashedLine(axes.c2p(x, 0), axes.c2p(x, y), color=GRAY_C, stroke_width=2)
            hy = DashedLine(axes.c2p(0, y), axes.c2p(x, y), color=GRAY_C, stroke_width=2)
            step_marks = VGroup(dot, vx, hy)

            expr = Text(f"f({{x:.2g}}) = {{y:.3g}}", font_size=20, color=WHITE).move_to(calc_box.get_center())
            if i == 0:
                self.play(Write(expr), run_time=0.28)
            else:
                self.play(ReplacementTransform(calc_txt, expr), run_time=0.22)
            calc_txt = expr

            self.play(
                in_cells[i][0].animate.set_fill(YELLOW, opacity=0.45),
                out_cells[i][0].animate.set_fill(GREEN, opacity=0.35),
                Create(step_marks),
                run_time=0.22,
            )

            nt = Text(f"{{y:.3g}}", font_size=max(11, int(16 * cell)), color=GREEN).move_to(out_cells[i][0].get_center())
            self.play(Transform(out_txts[i], nt), run_time=0.18)
            active_marks.add(step_marks)

            self.play(in_cells[i][0].animate.set_fill(BLUE, opacity=0.25), run_time=0.12)

        self.wait(0.9)
'''


def flatten_scene(event: TraceEvent) -> str:
    """Render Flatten operation from map stack into vector."""
    in_shape = _first_shape(event.input_shapes)
    out_shape = _first_shape(event.output_shapes)

    vals2d = event.input_preview or [[1, 2, 3], [4, 5, 6]]
    vals2d_arr = np.asarray(vals2d, dtype=float)
    if vals2d_arr.ndim != 2:
        vals2d_arr = vals2d_arr.reshape(1, -1)
    vals2d_arr = vals2d_arr[:5, :5]
    vals2d = vals2d_arr.tolist()
    flat = [float(v) for v in vals2d_arr.reshape(-1)[:10]]

    rows = len(vals2d)
    cols = len(vals2d[0]) if rows > 0 else 1
    n = len(flat)
    c = int(in_shape[1]) if in_shape and len(in_shape) >= 4 else 1
    h = int(in_shape[-2]) if in_shape and len(in_shape) >= 2 else rows
    w = int(in_shape[-1]) if in_shape and len(in_shape) >= 1 else cols

    return f'''from manim import *


class TorchFlattenScene(Scene):
    def construct(self):
        in_shape = "{_shape_str(in_shape)}"
        out_shape = "{_shape_str(out_shape)}"
        vals2d = {vals2d}
        flat = {flat}
        R, C, N = {rows}, {cols}, {n}
        C_in, H_in, W_in = {c}, {h}, {w}
        SHOW_VALS = {rows * cols <= 25}

        def fmt(v):
            f = float(v)
            if abs(f) < 1e-9:
                return "0"
            s = f"{{f:.2f}}"
            return s.rstrip("0").rstrip(".")

        title = Text("Flatten Under The Hood", font_size=34, color=YELLOW).to_edge(UP, buff=0.24)
        line1 = Text(f"{{in_shape}} -> {{out_shape}}", font_size=22, color=ORANGE).next_to(title, DOWN, buff=0.08)
        line2 = Text("Keep N, collapse C*H*W into feature axis F", font_size=18, color=BLUE_C).next_to(line1, DOWN, buff=0.05)
        line3 = Text(f"F = C*H*W = {{C_in}}*{{H_in}}*{{W_in}}", font_size=17, color=WHITE).next_to(line2, DOWN, buff=0.04)

        cell = min(0.72, 2.5 / max(C, 1), 1.8 / max(R, 1))
        map_cells = VGroup()
        for r in range(R):
            for c in range(C):
                sq = Square(side_length=cell, color=BLUE, fill_opacity=0.25, stroke_width=2)
                if SHOW_VALS:
                    t = Text(fmt(vals2d[r][c]), font_size=max(11, int(15 * cell)), color=WHITE).move_to(sq.get_center())
                    map_cells.add(VGroup(sq, t))
                else:
                    map_cells.add(sq)
        map_cells.arrange_in_grid(rows=R, cols=C, buff=0.06).move_to(LEFT * 3.8 + DOWN * 0.2)

        v_cell = min(0.52, 4.9 / max(N, 1))
        vec_cells = VGroup()
        vec_txt = VGroup()
        for i in range(N):
            sq = Square(side_length=v_cell, color=GREEN, fill_opacity=0.2, stroke_width=2)
            t = Text("·", font_size=max(11, int(16 * v_cell)), color=GREEN).move_to(sq.get_center())
            vec_cells.add(VGroup(sq, t))
            vec_txt.add(t)
        vec_cells.arrange(RIGHT, buff=0.05).move_to(RIGHT * 2.8 + DOWN * 0.2)

        arrow = Text("->", font_size=42, color=WHITE).move_to(ORIGIN)
        map_lbl = Text("input map preview", font_size=18, color=BLUE_C).next_to(map_cells, UP, buff=0.1)
        vec_lbl = Text("flattened vector preview", font_size=18, color=GREEN).next_to(vec_cells, UP, buff=0.1)
        calc_box = RoundedRectangle(corner_radius=0.1, width=12.2, height=0.75, color=GRAY_B, fill_opacity=0.08).to_edge(DOWN, buff=0.12)
        calc_txt = Text("", font_size=18, color=WHITE).move_to(calc_box.get_center())

        self.play(FadeIn(title), FadeIn(line1), FadeIn(line2), FadeIn(line3))
        self.play(FadeIn(map_cells), FadeIn(vec_cells), FadeIn(arrow))
        self.play(Write(map_lbl), Write(vec_lbl), FadeIn(calc_box))

        for i in range(N):
            r, c = divmod(i, C)
            src_idx = r * C + c
            tr = Text(fmt(flat[i]), font_size=max(11, int(16 * v_cell)), color=GREEN).move_to(vec_cells[i][0].get_center())
            eq = Text(f"v[{{i}}] <- map[{{r}},{{c}}] = {{fmt(flat[i])}}", font_size=18, color=WHITE).move_to(calc_box.get_center())
            if i == 0:
                self.play(Write(eq), run_time=0.2)
            else:
                self.play(ReplacementTransform(calc_txt, eq), run_time=0.16)
            calc_txt = eq
            self.play(
                map_cells[src_idx][0].animate.set_fill(YELLOW, opacity=0.42),
                Transform(vec_txt[i], tr),
                run_time=0.16,
            )
            self.play(map_cells[src_idx][0].animate.set_fill(BLUE, opacity=0.25), run_time=0.08)

        self.wait(0.9)
'''


def scene_for_event(event: TraceEvent) -> tuple[str, str] | None:
    """Return (scene_code, scene_class_name) for supported events."""
    op = event.op_type
    if op == "Conv2d":
        return conv2d_scene(event), "TorchConv2dScene"
    if op in ("MaxPool2d", "AvgPool2d"):
        return pool2d_scene(event), "TorchPool2dScene"
    if op in ("ReLU", "LeakyReLU", "Sigmoid", "Tanh", "GELU"):
        return activation_scene(event), "TorchActivationScene"
    if op == "Flatten":
        return flatten_scene(event), "TorchFlattenScene"
    return None

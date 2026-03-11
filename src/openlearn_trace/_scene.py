"""Manim scene generators for trace visualizations."""
from __future__ import annotations

import numpy as np


def mismatch_scene(A: np.ndarray, B: np.ndarray) -> str:
    """Return Python source for a matrix multiplication mismatch scene."""
    m, k = A.shape
    n, p = B.shape
    bt_rows, bt_cols = p, n
    fits_after_transpose = (k == bt_rows)

    return f'''from manim import *


class MatmulMismatchScene(Scene):
    def construct(self):
        A_ROWS, A_COLS = {m}, {k}
        B_ROWS, B_COLS = {n}, {p}
        BT_ROWS, BT_COLS = {bt_rows}, {bt_cols}
        FITS = {fits_after_transpose}

        cell_w = min(0.55, 2.8 / max(A_COLS, B_COLS, 1))
        cell_h = min(0.45, 2.2 / max(A_ROWS, B_ROWS, 1))

        title = Text("Why  A @ B  Fails", font_size=36, color=YELLOW)
        title.to_edge(UP, buff=0.3)

        a_rect = Rectangle(
            width=A_COLS * cell_w,
            height=A_ROWS * cell_h,
            color=BLUE,
            fill_opacity=0.25,
        ).move_to(LEFT * 4.2)
        b_rect = Rectangle(
            width=B_COLS * cell_w,
            height=B_ROWS * cell_h,
            color=RED,
            fill_opacity=0.25,
        ).move_to(RIGHT * 1.8)
        at_sym = Text("@", font_size=54, color=WHITE).move_to((a_rect.get_center() + b_rect.get_center()) / 2)

        a_lbl = Text("A", font_size=24, color=BLUE).next_to(a_rect, UP, buff=0.2)
        b_lbl = Text("B", font_size=24, color=RED).next_to(b_rect, UP, buff=0.2)
        a_dim = Text(f"({{A_ROWS}}x{{A_COLS}})", font_size=22, color=BLUE_C).next_to(a_rect, DOWN, buff=0.15)
        b_dim = Text(f"({{B_ROWS}}x{{B_COLS}})", font_size=22, color=RED_C).next_to(b_rect, DOWN, buff=0.15)

        k_lbl = Text(f"cols = {{A_COLS}}", font_size=30, color=YELLOW)
        n_lbl = Text(f"rows = {{B_ROWS}}", font_size=30, color=ORANGE)
        inner_row = VGroup(k_lbl, n_lbl).arrange(RIGHT, buff=1.2)
        inner_row.move_to((a_rect.get_right() + b_rect.get_left()) / 2 + DOWN * 0.15)

        neq = Text(f"{{A_COLS}} != {{B_ROWS}}", font_size=46, color=RED).move_to(DOWN * 1.55)
        must_match = Text("Inner dims must match", font_size=28, color=RED).next_to(neq, DOWN, buff=0.2)

        self.play(FadeIn(title))
        self.play(FadeIn(a_rect), FadeIn(b_rect), FadeIn(at_sym), FadeIn(a_lbl), FadeIn(b_lbl))
        self.play(Write(a_dim), Write(b_dim), Write(inner_row))
        self.play(Write(neq), Write(must_match))
        self.wait(0.4)

        fix_title = Text("Solution: Transpose B", font_size=26, color=GREEN).next_to(must_match, DOWN, buff=0.45)
        self.play(Write(fix_title))

        bt_rect = Rectangle(
            width=BT_COLS * cell_w,
            height=BT_ROWS * cell_h,
            color=GREEN,
            fill_opacity=0.25,
        ).move_to(b_rect.get_center())
        bt_lbl = Text("B.T", font_size=24, color=GREEN).next_to(bt_rect, UP, buff=0.2)
        bt_dim = Text(f"({{BT_ROWS}}x{{BT_COLS}})", font_size=22, color=GREEN_C).next_to(bt_rect, DOWN, buff=0.15)

        self.play(Transform(b_rect, bt_rect), Transform(b_lbl, bt_lbl), Transform(b_dim, bt_dim))

        if FITS:
            eq = Text(f"{{A_COLS}} = {{BT_ROWS}}", font_size=46, color=GREEN).move_to(neq.get_center())
            result_lbl = Text(
                f"A({{A_ROWS}}x{{A_COLS}}) @ B.T({{BT_ROWS}}x{{BT_COLS}}) -> ({{A_ROWS}}x{{BT_COLS}})",
                font_size=22,
                color=GREEN,
            ).next_to(must_match, DOWN, buff=0.2)
            self.play(Transform(neq, eq), FadeOut(must_match), FadeIn(result_lbl))
        else:
            no_fix = Text(
                "B.T still doesn't work - try reshape instead",
                font_size=22,
                color=ORANGE,
            ).next_to(must_match, DOWN, buff=0.2)
            self.play(FadeIn(no_fix))

        self.wait(1.2)
'''


def success_scene(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> str:
    """Return Python source for a successful matrix multiplication scene."""
    m, k = A.shape
    _k2, n = B.shape
    avals = np.asarray(A, dtype=float).tolist()
    bvals = np.asarray(B, dtype=float).tolist()
    cvals = np.asarray(C, dtype=float).tolist()
    show_math = (m <= 3 and k <= 4 and n <= 3)

    return f'''from manim import *


class MatmulScene(Scene):
    def construct(self):
        M, K, N = {m}, {k}, {n}
        A_VALS = {avals}
        B_VALS = {bvals}
        C_VALS = {cvals}
        SHOW_MATH = {show_math}

        title = Text("A @ B - Matrix Multiplication", font_size=34, color=YELLOW)
        title.to_edge(UP, buff=0.3)

        a_cell = min(0.72, 2.6 / max(K, 1), 1.9 / max(M, 1))
        b_cell = min(0.72, 2.6 / max(N, 1), 1.9 / max(K, 1))
        c_cell = min(0.72, 2.4 / max(N, 1), 1.8 / max(M, 1))

        a_cells = VGroup()
        for i in range(M):
            for j in range(K):
                sq = Square(side_length=a_cell, color=BLUE, fill_opacity=0.25, stroke_width=2)
                txt = Text(f"{{A_VALS[i][j]:g}}", font_size=max(12, int(23 * a_cell)), color=WHITE).move_to(sq.get_center())
                a_cells.add(VGroup(sq, txt))
        a_cells.arrange_in_grid(rows=M, cols=K, buff=0.05).move_to(LEFT * 4.2 + DOWN * 0.12)

        b_cells = VGroup()
        for i in range(K):
            for j in range(N):
                sq = Square(side_length=b_cell, color=RED, fill_opacity=0.25, stroke_width=2)
                txt = Text(f"{{B_VALS[i][j]:g}}", font_size=max(12, int(23 * b_cell)), color=WHITE).move_to(sq.get_center())
                b_cells.add(VGroup(sq, txt))
        b_cells.arrange_in_grid(rows=K, cols=N, buff=0.05).move_to(LEFT * 0.55 + DOWN * 0.12)

        c_cells = VGroup()
        c_text = VGroup()
        for i in range(M):
            for j in range(N):
                sq = Square(side_length=c_cell, color=YELLOW, fill_opacity=0.15, stroke_width=2)
                txt = Text("?", font_size=max(12, int(22 * c_cell)), color=YELLOW).move_to(sq.get_center())
                c_cells.add(VGroup(sq, txt))
                c_text.add(txt)
        c_cells.arrange_in_grid(rows=M, cols=N, buff=0.06).move_to(RIGHT * 3.15 + DOWN * 0.12)

        at_sym = MathTex("@", font_size=46).move_to((a_cells.get_right() + b_cells.get_left()) / 2)
        eq_sym = MathTex("=", font_size=46).move_to((b_cells.get_right() + c_cells.get_left()) / 2)

        a_dim = Text(f"(MxK) = ({{M}}x{{K}})", font_size=21, color=BLUE_C).next_to(a_cells, DOWN, buff=0.16)
        b_dim = Text(f"(KxN) = ({{K}}x{{N}})", font_size=21, color=RED_C).next_to(b_cells, DOWN, buff=0.16)
        c_dim = Text(f"(MxN) = ({{M}}x{{N}})", font_size=21, color=YELLOW_E).next_to(c_cells, DOWN, buff=0.16)

        a_lbl = Text("A", font_size=24, color=BLUE).next_to(a_cells, UP, buff=0.15)
        b_lbl = Text("B", font_size=24, color=RED).next_to(b_cells, UP, buff=0.15)
        c_lbl = Text("C", font_size=24, color=YELLOW_E).next_to(c_cells, UP, buff=0.15)

        fit_text = Text(f"inner dims: {{K}} = {{K}}", font_size=30, color=GREEN).move_to(DOWN * 1.72)
        formula_box = RoundedRectangle(corner_radius=0.12, width=12.0, height=0.9, color=GRAY_B, fill_opacity=0.08).to_edge(DOWN, buff=0.25)
        formula_txt = Text("", font_size=22, color=WHITE).move_to(formula_box.get_center())

        self.play(FadeIn(title))
        self.play(FadeIn(a_cells), FadeIn(b_cells), FadeIn(c_cells), FadeIn(at_sym), FadeIn(eq_sym))
        self.play(Write(a_lbl), Write(b_lbl), Write(c_lbl), Write(a_dim), Write(b_dim), Write(c_dim), Write(fit_text))

        result_text = Text(f"Result shape: ({{M}}x{{N}})", font_size=24, color=GREEN).next_to(c_cells, UP, buff=0.16)
        self.play(Write(result_text))

        if SHOW_MATH:
            self.play(FadeIn(formula_box))
            for i in range(M):
                for j in range(N):
                    row_ids = [i * K + t for t in range(K)]
                    col_ids = [t * N + j for t in range(K)]
                    self.play(
                        *[a_cells[idx][0].animate.set_fill(BLUE_E, opacity=0.55).set_color(YELLOW) for idx in row_ids],
                        *[b_cells[idx][0].animate.set_fill(RED_E, opacity=0.55).set_color(YELLOW) for idx in col_ids],
                        run_time=0.35,
                    )

                    parts = [f"{{A_VALS[i][t]:g}}*{{B_VALS[t][j]:g}}" for t in range(K)]
                    ftxt = Text(f"C[{{i}},{{j}}] = " + " + ".join(parts) + f" = {{C_VALS[i][j]:g}}", font_size=21, color=WHITE)
                    ftxt.move_to(formula_box.get_center())
                    if i == 0 and j == 0:
                        self.play(Write(ftxt), run_time=0.45)
                    else:
                        self.play(ReplacementTransform(formula_txt, ftxt), run_time=0.35)
                    formula_txt = ftxt

                    out_idx = i * N + j
                    num = Text(f"{{C_VALS[i][j]:g}}", font_size=max(12, int(22 * c_cell)), color=YELLOW_E).move_to(c_cells[out_idx][0].get_center())
                    self.play(Transform(c_text[out_idx], num), c_cells[out_idx][0].animate.set_fill(YELLOW, opacity=0.35), run_time=0.35)

                    self.play(
                        *[a_cells[idx][0].animate.set_fill(BLUE, opacity=0.25).set_color(BLUE) for idx in row_ids],
                        *[b_cells[idx][0].animate.set_fill(RED, opacity=0.25).set_color(RED) for idx in col_ids],
                        run_time=0.22,
                    )
        else:
            note = Text("Full numeric dot-product animation shown for small matrices", font_size=20, color=WHITE).move_to(DOWN * 2.15)
            self.play(Write(note))
        self.wait(1.0)
'''


def transpose_scene(A: np.ndarray, AT: np.ndarray) -> str:
    """Return Python source for a transpose visualization scene."""
    m, n = A.shape
    tm, tn = AT.shape

    return f'''from manim import *


class TransposeScene(Scene):
    def construct(self):
        M, N = {m}, {n}
        TM, TN = {tm}, {tn}
        SHOW_LABELS = {m * n <= 16}

        cell = min(
            0.62,
            2.6 / max(N, TN, 1),
            2.0 / max(M, TM, 1),
        )

        title = Text("Transpose - Rows Become Columns", font_size=34, color=YELLOW)
        title.to_edge(UP, buff=0.3)

        old_cells = VGroup()
        for idx in range(M * N):
            sq = Square(side_length=cell, color=BLUE, fill_opacity=0.25, stroke_width=2)
            if SHOW_LABELS:
                lbl = Text(str(idx), font_size=16, color=WHITE)
                lbl.move_to(sq.get_center())
                old_cells.add(VGroup(sq, lbl))
            else:
                old_cells.add(sq)
        old_cells.arrange_in_grid(rows=M, cols=N, buff=0.06)
        old_cells.move_to(LEFT * 3.0)

        target_cells = VGroup()
        for idx in range(TM * TN):
            sq = Square(side_length=cell, color=GREEN, fill_opacity=0.25, stroke_width=2)
            if SHOW_LABELS:
                lbl = Text(str(idx), font_size=16, color=WHITE)
                lbl.move_to(sq.get_center())
                target_cells.add(VGroup(sq, lbl))
            else:
                target_cells.add(sq)
        target_cells.arrange_in_grid(rows=TM, cols=TN, buff=0.06)
        target_cells.move_to(RIGHT * 3.0)

        arrow = Text("->", font_size=44, color=WHITE).move_to(ORIGIN)

        a_lbl = Text("A", font_size=24, color=BLUE).next_to(old_cells, UP, buff=0.2)
        t_lbl = Text("A.T", font_size=24, color=GREEN).next_to(target_cells, UP, buff=0.2)
        a_dim = Text(f"({{M}}x{{N}})", font_size=24, color=BLUE_C).next_to(old_cells, DOWN, buff=0.15)
        t_dim = Text(f"({{TM}}x{{TN}})", font_size=24, color=GREEN_C).next_to(target_cells, DOWN, buff=0.15)

        expl = Text("transpose swaps axes: (m x n) -> (n x m)", font_size=26, color=WHITE).move_to(DOWN * 2.2)

        self.play(FadeIn(title))
        self.play(FadeIn(old_cells), FadeIn(arrow))
        self.play(Write(a_lbl), Write(a_dim))
        self.play(Transform(old_cells, target_cells), Transform(a_lbl, t_lbl), Transform(a_dim, t_dim), run_time=1.6)
        self.play(Write(expl))
        self.wait(1.2)
'''


def reshape_scene(A: np.ndarray, new_shape: tuple[int, ...], R: np.ndarray) -> str:
    """Return Python source for a reshape visualization scene."""
    old_shape = tuple(A.shape)
    out_shape = tuple(R.shape)
    elems = int(A.size)
    requested = tuple(new_shape)
    old_ndim = len(old_shape)

    # Source preview layout.
    if old_ndim == 1:
        old_rows_vis = 1
        old_cols_vis = min(int(old_shape[0]), 12)
        source_count = max(1, old_cols_vis)
        source_trunc = int(old_shape[0]) > old_cols_vis
    elif old_ndim == 2:
        if elems <= 36 and old_shape[0] <= 6 and old_shape[1] <= 6:
            old_rows_vis, old_cols_vis = int(old_shape[0]), int(old_shape[1])
            source_count = elems
            source_trunc = False
        else:
            old_rows_vis = min(int(old_shape[0]), 6)
            old_cols_vis = min(int(old_shape[1]), 6)
            source_count = max(1, old_rows_vis * old_cols_vis)
            source_trunc = source_count < elems
    else:
        old_rows_vis, old_cols_vis = 3, 4
        source_count = min(max(elems, 1), old_rows_vis * old_cols_vis)
        source_trunc = source_count < elems

    is_2d_out = len(out_shape) == 2
    out_rows = int(out_shape[0]) if is_2d_out else -1
    out_cols = int(out_shape[1]) if is_2d_out else -1
    if is_2d_out:
        if elems <= 42 and out_rows <= 7 and out_cols <= 7:
            new_rows_vis, new_cols_vis = out_rows, out_cols
            target_count = elems
            target_trunc = False
        else:
            new_rows_vis = min(out_rows, 7)
            new_cols_vis = min(out_cols, 7)
            target_count = max(1, new_rows_vis * new_cols_vis)
            target_trunc = target_count < elems
    else:
        new_rows_vis, new_cols_vis = -1, -1
        target_count = 0
        target_trunc = False

    detailed = (
        is_2d_out
        and old_ndim == 2
        and (source_count == elems)
        and (target_count == elems)
        and elems <= 30
    )
    show_labels = elems <= 16 and detailed

    return f'''from manim import *


class ReshapeScene(Scene):
    def construct(self):
        old_shape = {old_shape}
        new_shape = {out_shape}
        requested_shape = {requested}
        total = {elems}
        OLD_NDIM = {old_ndim}
        OLD_ROWS_VIS, OLD_COLS_VIS = {old_rows_vis}, {old_cols_vis}
        SOURCE_COUNT = {source_count}
        SOURCE_TRUNC = {source_trunc}
        NEW_ROWS, NEW_COLS = {out_rows}, {out_cols}
        NEW_ROWS_VIS, NEW_COLS_VIS = {new_rows_vis}, {new_cols_vis}
        TARGET_COUNT = {target_count}
        TARGET_TRUNC = {target_trunc}
        IS_2D_OUT = {is_2d_out}
        DETAILED = {detailed}
        SHOW_LABELS = {show_labels}

        title = Text("Reshape - Same Elements, New Layout", font_size=34, color=YELLOW)
        title.to_edge(UP, buff=0.3)

        self.play(FadeIn(title))

        if IS_2D_OUT:
            cell = min(
                0.72,
                2.8 / max(OLD_COLS_VIS, NEW_COLS_VIS, 1),
                2.2 / max(OLD_ROWS_VIS, NEW_ROWS_VIS, 1),
            )

            old_cells = VGroup()
            for idx in range(SOURCE_COUNT):
                sq = Square(side_length=cell, color=BLUE, fill_opacity=0.25, stroke_width=2)
                if SHOW_LABELS:
                    lbl = Text(str(idx), font_size=16, color=WHITE)
                    lbl.move_to(sq.get_center())
                    old_cells.add(VGroup(sq, lbl))
                else:
                    old_cells.add(sq)

            old_cells.arrange_in_grid(rows=OLD_ROWS_VIS, cols=OLD_COLS_VIS, buff=0.06)
            old_cells.move_to(LEFT * 3.1)
            old_more = Text("...", font_size=26, color=BLUE_C).next_to(old_cells, RIGHT, buff=0.12) if SOURCE_TRUNC else VGroup()

            target_cells = VGroup()
            for idx in range(TARGET_COUNT):
                sq = Square(side_length=cell, color=GREEN, fill_opacity=0.25, stroke_width=2)
                if SHOW_LABELS:
                    lbl = Text(str(idx), font_size=16, color=WHITE)
                    lbl.move_to(sq.get_center())
                    target_cells.add(VGroup(sq, lbl))
                else:
                    target_cells.add(sq)

            target_cells.arrange_in_grid(rows=NEW_ROWS_VIS, cols=NEW_COLS_VIS, buff=0.06)
            target_cells.move_to(RIGHT * 3.1)
            tgt_more = Text("...", font_size=26, color=GREEN).next_to(target_cells, RIGHT, buff=0.12) if TARGET_TRUNC else VGroup()

            old_label = "vector" if OLD_NDIM == 1 else ("matrix" if OLD_NDIM == 2 else "tensor")
            old_dim = Text(f"A shape: {{old_shape}} ({{old_label}})", font_size=23, color=BLUE_C).next_to(old_cells, DOWN, buff=0.2)
            new_dim = Text(f"reshaped: ({{NEW_ROWS}}x{{NEW_COLS}})", font_size=24, color=GREEN_C).next_to(target_cells, DOWN, buff=0.2)
            arrow = Text("->", font_size=44, color=WHITE).move_to(ORIGIN)
            rule = Text(f"same element count: {{total}}", font_size=26, color=WHITE).move_to(DOWN * 2.0)

            self.play(FadeIn(old_cells), FadeIn(old_more), Write(old_dim), FadeIn(arrow))
            if DETAILED:
                self.play(Transform(old_cells, target_cells), Transform(old_dim, new_dim), run_time=1.4)
            else:
                self.play(FadeIn(target_cells), FadeIn(tgt_more), Write(new_dim), run_time=0.9)
                self.play(Indicate(old_cells, color=YELLOW), Indicate(target_cells, color=YELLOW), run_time=0.6)
            self.play(Write(rule))
            if SOURCE_TRUNC or TARGET_TRUNC:
                note = Text("preview only (not every element is drawn)", font_size=20, color=ORANGE).move_to(DOWN * 2.45)
                self.play(Write(note))
        else:
            left = RoundedRectangle(corner_radius=0.15, width=4.6, height=1.6, color=BLUE, fill_opacity=0.18).move_to(LEFT * 3.1)
            right = RoundedRectangle(corner_radius=0.15, width=4.6, height=1.6, color=GREEN, fill_opacity=0.18).move_to(RIGHT * 3.1)
            arrow = Text("->", font_size=44, color=WHITE).move_to(ORIGIN)

            left_txt = Text(f"A shape: {{old_shape}}", font_size=24, color=BLUE_C).move_to(left.get_center())
            right_txt = Text(f"reshaped: {{new_shape}}", font_size=24, color=GREEN_C).move_to(right.get_center())
            rule = Text(f"element count stays constant: {{total}}", font_size=26, color=WHITE).move_to(DOWN * 1.3)
            req = Text(f"requested: {{requested_shape}}", font_size=24, color=GREY_B).move_to(DOWN * 2.0)

            self.play(FadeIn(left), FadeIn(right), FadeIn(arrow))
            self.play(Write(left_txt), Write(right_txt))
            self.play(Write(rule), Write(req))

        self.wait(1.2)
'''


def reshape_mismatch_scene(A: np.ndarray, requested_shape: tuple[int, ...]) -> str:
    """Return Python source for a reshape mismatch explanation scene."""
    old_shape = tuple(A.shape)
    old_size = int(A.size)
    req = tuple(requested_shape)
    has_unknown = any(dim == -1 for dim in req)
    requested_size = -1 if has_unknown else int(np.prod(req, dtype=int))

    return f'''from manim import *


class ReshapeMismatchScene(Scene):
    def construct(self):
        old_shape = {old_shape}
        old_size = {old_size}
        requested_shape = {req}
        requested_size = {requested_size}

        title = Text("Reshape Mismatch", font_size=42, color=YELLOW)
        title.to_edge(UP, buff=0.35)

        subtitle = Text("Element counts must match", font_size=28, color=GREY_B)
        subtitle.next_to(title, DOWN, buff=0.2)

        left_box = RoundedRectangle(corner_radius=0.18, width=3.8, height=2.2, color=BLUE, fill_opacity=0.2).move_to(LEFT * 3.2 + DOWN * 0.1)
        right_box = RoundedRectangle(corner_radius=0.18, width=3.8, height=2.2, color=RED, fill_opacity=0.2).move_to(RIGHT * 3.2 + DOWN * 0.1)

        left_top = Text("Current", font_size=24, color=BLUE_C).next_to(left_box, UP, buff=0.2)
        right_top = Text("Requested", font_size=24, color=RED_C).next_to(right_box, UP, buff=0.2)

        left_shape = Text(f"shape {{old_shape}}", font_size=24, color=BLUE_C).move_to(left_box.get_center() + UP * 0.45)
        left_count = Text(f"elements: {{old_size}}", font_size=34, color=BLUE_B).move_to(left_box.get_center() + DOWN * 0.45)

        right_shape = Text(f"shape {{requested_shape}}", font_size=24, color=RED_C).move_to(right_box.get_center() + UP * 0.45)
        if requested_size >= 0:
            right_count = Text(f"elements: {{requested_size}}", font_size=34, color=RED_B).move_to(right_box.get_center() + DOWN * 0.45)
        else:
            right_count = Text("elements: inferred", font_size=30, color=ORANGE).move_to(right_box.get_center() + DOWN * 0.45)

        neq = Text("!=", font_size=56, color=WHITE).move_to(ORIGIN + DOWN * 0.1)

        self.play(FadeIn(title), FadeIn(subtitle))
        self.play(FadeIn(left_box), FadeIn(right_box), FadeIn(neq))
        self.play(Write(left_top), Write(right_top))
        self.play(Write(left_shape), Write(left_count), Write(right_shape), Write(right_count))

        if requested_size >= 0:
            explain = Text(f"{{old_size}} and {{requested_size}} are different", font_size=32, color=RED).move_to(DOWN * 1.9)
        else:
            explain = Text("NumPy infers -1, but total still must match", font_size=29, color=ORANGE).move_to(DOWN * 1.9)
        self.play(Write(explain))

        tip = Text("Try shapes like (6,), (3,2), (1,6)", font_size=26, color=GREEN).move_to(DOWN * 2.45)
        self.play(Write(tip))
        self.wait(1.2)
'''


def concatenate_scene(arrays: list[np.ndarray], axis: int, out: np.ndarray) -> str:
    """Return Python source for a concatenate visualization scene."""
    in_shapes = [tuple(a.shape) for a in arrays]
    out_shape = tuple(out.shape)
    n_arrays = len(arrays)
    axis_name = f"axis {axis}"

    return f'''from manim import *


class ConcatenateScene(Scene):
    def construct(self):
        input_shapes = {in_shapes}
        output_shape = {out_shape}
        num_inputs = {n_arrays}
        axis_name = "{axis_name}"
        AXIS = {axis}

        title = Text("Concatenate - Join Along One Axis", font_size=34, color=YELLOW)
        title.to_edge(UP, buff=0.3)

        rows_out, cols_out = output_shape
        cell = min(0.62, 2.7 / max(cols_out, 1), 2.0 / max(rows_out, 1))
        palette = [BLUE, RED, PURPLE, ORANGE, TEAL, PINK]

        source_groups = VGroup()
        source_labels = VGroup()
        for i, (r, c) in enumerate(input_shapes):
            color = palette[i % len(palette)]
            g = VGroup()
            for _ in range(r * c):
                g.add(Square(side_length=cell, color=color, fill_opacity=0.25, stroke_width=2))
            g.arrange_in_grid(rows=r, cols=c, buff=0.05)
            source_groups.add(g)
            source_labels.add(Text(f"A{{i}} {{r}}x{{c}}", font_size=20, color=color).next_to(g, UP, buff=0.15))

        source_groups.arrange(DOWN, buff=0.35, aligned_edge=LEFT)
        source_groups.move_to(LEFT * 4.0 + DOWN * 0.2)
        for i in range(len(source_groups)):
            source_labels[i].next_to(source_groups[i], UP, buff=0.12)

        plus = Text("+", font_size=40, color=WHITE).move_to(LEFT * 1.5)
        arrow = Text("->", font_size=44, color=WHITE).move_to(LEFT * 0.4)

        out_cells = VGroup()
        source_targets = []

        if AXIS == 0:
            row_cursor = 0
            for i, (r, c) in enumerate(input_shapes):
                color = palette[i % len(palette)]
                tg = VGroup()
                for rr in range(r):
                    for cc in range(c):
                        sq = Square(side_length=cell, color=color, fill_opacity=0.25, stroke_width=2)
                        x = cc * (cell + 0.05)
                        y = -rr * (cell + 0.05)
                        sq.move_to(RIGHT * x + UP * y)
                        tg.add(sq)
                block_w = c * cell + (c - 1) * 0.05
                block_h = r * cell + (r - 1) * 0.05
                left_x = -((cols_out - 1) * (cell + 0.05)) / 2
                top_y = ((rows_out - 1) * (cell + 0.05)) / 2
                offset = RIGHT * left_x + UP * (top_y - row_cursor * (cell + 0.05))
                tg.shift(offset)
                source_targets.append(tg)
                row_cursor += r
                out_cells.add(*tg)
        else:
            col_cursor = 0
            for i, (r, c) in enumerate(input_shapes):
                color = palette[i % len(palette)]
                tg = VGroup()
                for rr in range(r):
                    for cc in range(c):
                        sq = Square(side_length=cell, color=color, fill_opacity=0.25, stroke_width=2)
                        x = cc * (cell + 0.05)
                        y = -rr * (cell + 0.05)
                        sq.move_to(RIGHT * x + UP * y)
                        tg.add(sq)
                left_x = -((cols_out - 1) * (cell + 0.05)) / 2
                top_y = ((rows_out - 1) * (cell + 0.05)) / 2
                offset = RIGHT * (left_x + col_cursor * (cell + 0.05)) + UP * top_y
                tg.shift(offset)
                source_targets.append(tg)
                col_cursor += c
                out_cells.add(*tg)

        out_cells.move_to(RIGHT * 3.1 + DOWN * 0.15)
        out_box = SurroundingRectangle(out_cells, color=GREEN, buff=0.2, corner_radius=0.12)
        out_lbl = Text(f"out {{output_shape}}", font_size=24, color=GREEN).next_to(out_box, UP, buff=0.2)
        axis_txt = Text(f"joined on {{axis_name}}", font_size=26, color=WHITE).move_to(DOWN * 2.0)
        if AXIS == 0:
            axis_help = Text("axis=0 means add ROWS (vertical stack)", font_size=24, color=GREEN).move_to(DOWN * 2.45)
        else:
            axis_help = Text("axis=1 means add COLUMNS (horizontal stack)", font_size=24, color=GREEN).move_to(DOWN * 2.45)

        self.play(FadeIn(title))
        self.play(FadeIn(source_groups), FadeIn(source_labels), FadeIn(plus), FadeIn(arrow))
        self.play(FadeIn(out_box), Write(out_lbl))

        moves = []
        for i in range(len(source_groups)):
            moves.append(TransformFromCopy(source_groups[i], source_targets[i]))
        self.play(*moves, run_time=1.8)

        self.play(Write(axis_txt), Write(axis_help))
        self.wait(1.2)
'''


def dot_scene(a: np.ndarray, b: np.ndarray, result: float) -> str:
    """Return Python source for a dot product visualization scene."""
    n = a.shape[0]
    terms = " + ".join(f"{float(x):g}*{float(y):g}" for x, y in zip(a.tolist(), b.tolist()))
    if not terms:
        terms = "0"

    return f'''from manim import *


class DotScene(Scene):
    def construct(self):
        N = {n}
        result = {float(result):g}
        expr = "{terms}"

        title = Text("Dot Product", font_size=40, color=YELLOW).to_edge(UP, buff=0.35)

        cell = min(0.75, 5.2 / max(N, 1))
        row = VGroup(*[Square(side_length=cell, color=BLUE, fill_opacity=0.25) for _ in range(N)]).arrange(RIGHT, buff=0.06)
        col = VGroup(*[Square(side_length=cell, color=RED, fill_opacity=0.25) for _ in range(N)]).arrange(DOWN, buff=0.06)
        row.move_to(LEFT * 2.6 + UP * 0.6)
        col.move_to(RIGHT * 2.6 + UP * 0.6)

        row_lbl = Text("a (1D)", font_size=24, color=BLUE_C).next_to(row, UP, buff=0.15)
        col_lbl = Text("b (1D)", font_size=24, color=RED_C).next_to(col, UP, buff=0.15)
        dot_lbl = Text("dot", font_size=30, color=WHITE).move_to(UP * 0.6)

        eq = Text(f"a·b = {{expr}} = {{result:g}}", font_size=30, color=GREEN).move_to(DOWN * 1.5)

        self.play(FadeIn(title))
        self.play(FadeIn(row), FadeIn(col), FadeIn(dot_lbl))
        self.play(Write(row_lbl), Write(col_lbl))
        self.play(Write(eq))
        self.wait(1.2)
'''


def add_scene(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> str:
    """Return Python source for an element-wise add visualization scene."""
    r, c = A.shape
    _ = C

    return f'''from manim import *


class AddScene(Scene):
    def construct(self):
        R, C = {r}, {c}
        title = Text("Element-wise Addition", font_size=36, color=YELLOW).to_edge(UP, buff=0.35)

        cell = min(0.62, 2.6 / max(C, 1), 1.9 / max(R, 1))
        a_cells = VGroup(*[Square(side_length=cell, color=BLUE, fill_opacity=0.25) for _ in range(R * C)])
        b_cells = VGroup(*[Square(side_length=cell, color=RED, fill_opacity=0.25) for _ in range(R * C)])
        o_cells = VGroup(*[Square(side_length=cell, color=GREEN, fill_opacity=0.25) for _ in range(R * C)])

        a_cells.arrange_in_grid(rows=R, cols=C, buff=0.05).move_to(LEFT * 4.0)
        b_cells.arrange_in_grid(rows=R, cols=C, buff=0.05).move_to(LEFT * 1.1)
        o_cells.arrange_in_grid(rows=R, cols=C, buff=0.05).move_to(RIGHT * 3.0)

        plus = Text("+", font_size=44, color=WHITE).move_to(LEFT * 2.55)
        eq = Text("=", font_size=44, color=WHITE).move_to(RIGHT * 0.95)

        a_lbl = Text("A", font_size=22, color=BLUE_C).next_to(a_cells, UP, buff=0.15)
        b_lbl = Text("B", font_size=22, color=RED_C).next_to(b_cells, UP, buff=0.15)
        o_lbl = Text("A + B", font_size=22, color=GREEN).next_to(o_cells, UP, buff=0.15)
        dim = Text(f"shape: ({{R}}x{{C}})", font_size=24, color=WHITE).move_to(DOWN * 2.1)

        self.play(FadeIn(title))
        self.play(FadeIn(a_cells), FadeIn(b_cells), FadeIn(plus), FadeIn(eq))
        self.play(Write(a_lbl), Write(b_lbl))
        self.play(TransformFromCopy(a_cells, o_cells), run_time=1.0)
        self.play(TransformFromCopy(b_cells, o_cells), run_time=1.0)
        self.play(Write(o_lbl), Write(dim))
        self.wait(1.2)
'''


def add_mismatch_scene(A: np.ndarray, B: np.ndarray) -> str:
    """Return Python source for add shape mismatch scene."""
    return f'''from manim import *


class AddMismatchScene(Scene):
    def construct(self):
        a_shape = {tuple(A.shape)}
        b_shape = {tuple(B.shape)}

        title = Text("Why A + B fails", font_size=38, color=YELLOW).to_edge(UP, buff=0.35)
        left = RoundedRectangle(corner_radius=0.15, width=4.2, height=1.8, color=BLUE, fill_opacity=0.2).move_to(LEFT * 3.1)
        right = RoundedRectangle(corner_radius=0.15, width=4.2, height=1.8, color=RED, fill_opacity=0.2).move_to(RIGHT * 3.1)
        op = Text("+", font_size=44, color=WHITE).move_to(ORIGIN)

        ltxt = Text(f"A shape: {{a_shape}}", font_size=26, color=BLUE_C).move_to(left.get_center())
        rtxt = Text(f"B shape: {{b_shape}}", font_size=26, color=RED_C).move_to(right.get_center())
        hint = Text("For now, trace.add needs same 2D shape", font_size=28, color=ORANGE).move_to(DOWN * 1.9)

        self.play(FadeIn(title))
        self.play(FadeIn(left), FadeIn(right), FadeIn(op))
        self.play(Write(ltxt), Write(rtxt))
        self.play(Write(hint))
        self.wait(1.2)
'''


def binary_elementwise_scene(
    A: np.ndarray, B: np.ndarray, C: np.ndarray, op_name: str, symbol: str
) -> str:
    """Return Python source for a generic 2-D element-wise binary op scene."""
    r, c = A.shape
    _ = C
    return f'''from manim import *


class BinaryElementwiseScene(Scene):
    def construct(self):
        R, C = {r}, {c}
        op_name = "{op_name}"
        symbol = "{symbol}"
        title = Text(f"Element-wise {{op_name}}", font_size=36, color=YELLOW).to_edge(UP, buff=0.35)

        cell = min(0.62, 2.6 / max(C, 1), 1.9 / max(R, 1))
        a_cells = VGroup(*[Square(side_length=cell, color=BLUE, fill_opacity=0.25) for _ in range(R * C)])
        b_cells = VGroup(*[Square(side_length=cell, color=RED, fill_opacity=0.25) for _ in range(R * C)])
        o_cells = VGroup(*[Square(side_length=cell, color=GREEN, fill_opacity=0.25) for _ in range(R * C)])

        a_cells.arrange_in_grid(rows=R, cols=C, buff=0.05).move_to(LEFT * 4.0)
        b_cells.arrange_in_grid(rows=R, cols=C, buff=0.05).move_to(LEFT * 1.1)
        o_cells.arrange_in_grid(rows=R, cols=C, buff=0.05).move_to(RIGHT * 3.0)

        op = Text(symbol, font_size=44, color=WHITE).move_to(LEFT * 2.55)
        eq = Text("=", font_size=44, color=WHITE).move_to(RIGHT * 0.95)

        a_lbl = Text("A", font_size=22, color=BLUE_C).next_to(a_cells, UP, buff=0.15)
        b_lbl = Text("B", font_size=22, color=RED_C).next_to(b_cells, UP, buff=0.15)
        o_lbl = Text(f"A {{symbol}} B", font_size=22, color=GREEN).next_to(o_cells, UP, buff=0.15)
        dim = Text(f"shape: ({{R}}x{{C}})", font_size=24, color=WHITE).move_to(DOWN * 2.1)

        self.play(FadeIn(title))
        self.play(FadeIn(a_cells), FadeIn(b_cells), FadeIn(op), FadeIn(eq))
        self.play(Write(a_lbl), Write(b_lbl))
        self.play(TransformFromCopy(a_cells, o_cells), run_time=1.0)
        self.play(TransformFromCopy(b_cells, o_cells), run_time=1.0)
        self.play(Write(o_lbl), Write(dim))
        self.wait(1.2)
'''


def binary_mismatch_scene(A: np.ndarray, B: np.ndarray, symbol: str) -> str:
    """Return Python source for binary shape mismatch scene."""
    return f'''from manim import *


class BinaryMismatchScene(Scene):
    def construct(self):
        a_shape = {tuple(A.shape)}
        b_shape = {tuple(B.shape)}
        symbol = "{symbol}"

        title = Text(f"Why A {{symbol}} B fails", font_size=38, color=YELLOW).to_edge(UP, buff=0.35)
        left = RoundedRectangle(corner_radius=0.15, width=4.2, height=1.8, color=BLUE, fill_opacity=0.2).move_to(LEFT * 3.1)
        right = RoundedRectangle(corner_radius=0.15, width=4.2, height=1.8, color=RED, fill_opacity=0.2).move_to(RIGHT * 3.1)
        op = Text(symbol, font_size=44, color=WHITE).move_to(ORIGIN)

        ltxt = Text(f"A shape: {{a_shape}}", font_size=26, color=BLUE_C).move_to(left.get_center())
        rtxt = Text(f"B shape: {{b_shape}}", font_size=26, color=RED_C).move_to(right.get_center())
        hint = Text("For now, shapes must match in trace", font_size=28, color=ORANGE).move_to(DOWN * 1.9)

        self.play(FadeIn(title))
        self.play(FadeIn(left), FadeIn(right), FadeIn(op))
        self.play(Write(ltxt), Write(rtxt))
        self.play(Write(hint))
        self.wait(1.2)
'''


def unary_vectorized_scene(A: np.ndarray, B: np.ndarray, op_name: str) -> str:
    """Return Python source for vectorized unary op visualization."""
    r, c = A.shape

    return f'''from manim import *


class UnaryVectorizedScene(Scene):
    def construct(self):
        R, C = {r}, {c}
        op_name = "{op_name}"

        title = Text(f"Vectorized {{op_name}}", font_size=38, color=YELLOW).to_edge(UP, buff=0.35)
        cell = min(0.62, 2.6 / max(C, 1), 1.9 / max(R, 1))

        in_cells = VGroup(*[Square(side_length=cell, color=BLUE, fill_opacity=0.25) for _ in range(R * C)])
        out_cells = VGroup(*[Square(side_length=cell, color=GREEN, fill_opacity=0.25) for _ in range(R * C)])
        in_cells.arrange_in_grid(rows=R, cols=C, buff=0.05).move_to(LEFT * 3.0)
        out_cells.arrange_in_grid(rows=R, cols=C, buff=0.05).move_to(RIGHT * 3.0)

        arrow = Text("->", font_size=44, color=WHITE).move_to(ORIGIN)
        in_lbl = Text("input", font_size=24, color=BLUE_C).next_to(in_cells, UP, buff=0.15)
        out_lbl = Text(f"{{op_name}}(input)", font_size=24, color=GREEN).next_to(out_cells, UP, buff=0.15)
        same = Text("applied element-wise, shape unchanged", font_size=26, color=WHITE).move_to(DOWN * 2.1)

        self.play(FadeIn(title))
        self.play(FadeIn(in_cells), FadeIn(arrow))
        self.play(Write(in_lbl))
        self.play(TransformFromCopy(in_cells, out_cells), run_time=1.2)
        self.play(Write(out_lbl), Write(same))
        self.wait(1.2)
'''


def array_scene(arr: np.ndarray) -> str:
    """Return Python source for np.array creation visualization."""
    shape = tuple(arr.shape)
    size = int(arr.size)
    values = arr.reshape(-1).tolist() if size > 0 else []

    if arr.ndim <= 2:
        is_2d = arr.ndim == 2
        rows = shape[0] if arr.ndim >= 1 else 1
        cols = shape[1] if is_2d else (shape[0] if arr.ndim == 1 else 1)

        return f'''from manim import *


class ArrayCreateScene(Scene):
    def construct(self):
        SHAPE = {shape}
        SIZE = {size}
        ROWS, COLS = {rows}, {cols}
        values = {values}
        SHOW_VALS = {size <= 24}

        title = Text("np.array - Build Array", font_size=38, color=YELLOW).to_edge(UP, buff=0.35)
        cell = min(0.62, 2.8 / max(COLS, 1), 2.0 / max(ROWS, 1))

        cells = VGroup()
        for i in range(max(SIZE, 1)):
            sq = Square(side_length=cell, color=BLUE, fill_opacity=0.25, stroke_width=2)
            if SHOW_VALS and SIZE > 0:
                lbl = Text(f"{{values[i]:g}}", font_size=16, color=WHITE).move_to(sq.get_center())
                cells.add(VGroup(sq, lbl))
            else:
                cells.add(sq)

        cells.arrange_in_grid(rows=ROWS, cols=COLS, buff=0.05)
        cells.move_to(DOWN * 0.1)
        dim = Text(f"shape: {{SHAPE}}", font_size=28, color=BLUE_C).next_to(cells, DOWN, buff=0.25)
        src = Text("from Python list -> ndarray", font_size=26, color=WHITE).move_to(DOWN * 2.2)

        self.play(FadeIn(title))
        self.play(LaggedStart(*[FadeIn(c) for c in cells], lag_ratio=0.04, run_time=1.2))
        self.play(Write(dim), Write(src))
        self.wait(1.0)
'''

    if arr.ndim == 3:
        depth, rows, cols = shape
        vals3d = arr.tolist()
        preview_d = min(depth, 6)

        return f'''from manim import *


class ArrayCreateScene(Scene):
    def construct(self):
        SHAPE = {shape}
        D, R, C = {depth}, {rows}, {cols}
        PREVIEW_D = {preview_d}
        vals3d = {vals3d}
        SHOW_VALS = {rows * cols <= 25}

        title = Text("np.array - 3D Tensor", font_size=38, color=YELLOW).to_edge(UP, buff=0.35)
        dim = Text(f"shape: {{SHAPE}} = (depth, rows, cols)", font_size=26, color=BLUE_C).next_to(title, DOWN, buff=0.15)
        info = Text("stacked layers along axis 0", font_size=23, color=GREEN).next_to(dim, DOWN, buff=0.12)

        cell = min(0.58, 2.8 / max(C, 1), 1.9 / max(R, 1))
        layer_offset = RIGHT * 0.62 + UP * 0.34
        base_shift = -layer_offset * ((PREVIEW_D - 1) / 2) + DOWN * 0.5

        layers = VGroup()
        z_labels = VGroup()

        for z in range(PREVIEW_D):
            tone = interpolate_color(BLUE_D, TEAL_C, z / max(PREVIEW_D - 1, 1))
            cells = VGroup()
            for r in range(R):
                for c in range(C):
                    sq = Square(side_length=cell, color=tone, fill_opacity=0.3, stroke_width=2.2)
                    item = VGroup(sq)
                    if SHOW_VALS:
                        v = vals3d[z][r][c]
                        txt = Text(f"{{v:g}}", font_size=max(13, int(22 * cell)), color=WHITE).move_to(sq.get_center())
                        item.add(txt)
                    cells.add(item)
            cells.arrange_in_grid(rows=R, cols=C, buff=0.04)
            cells.shift(base_shift + z * layer_offset)
            layers.add(cells)

            zl = Text(f"z={{z}}", font_size=18, color=tone).next_to(cells, LEFT, buff=0.18)
            z_labels.add(zl)

        self.play(FadeIn(title), FadeIn(dim), FadeIn(info))
        self.play(LaggedStart(*[FadeIn(l) for l in layers], lag_ratio=0.16, run_time=1.4))
        self.play(LaggedStart(*[FadeIn(t) for t in z_labels], lag_ratio=0.08, run_time=0.8))

        if D > PREVIEW_D:
            more = Text(f"... plus {{D - PREVIEW_D}} more layers", font_size=22, color=ORANGE).move_to(DOWN * 2.2)
            self.play(FadeIn(more))

        axis_note = Text("axis 0 chooses layer, axis 1 row, axis 2 col", font_size=20, color=WHITE).move_to(DOWN * 2.2)
        self.play(Write(axis_note))
        self.wait(1.0)
'''

    if arr.ndim == 4:
        bdim, depth, rows, cols = shape
        vals4d = arr.tolist()
        preview_b = min(bdim, 4)
        preview_d = min(depth, 4)

        return f'''from manim import *


class ArrayCreateScene(Scene):
    def construct(self):
        SHAPE = {shape}
        B, D, R, C = {bdim}, {depth}, {rows}, {cols}
        PREVIEW_B = {preview_b}
        PREVIEW_D = {preview_d}
        vals4d = {vals4d}
        SHOW_VALS = {rows * cols <= 16}

        title = Text("np.array - 4D Tensor", font_size=38, color=YELLOW).to_edge(UP, buff=0.35)
        dim = Text(f"shape: {{SHAPE}} = (batch, depth, rows, cols)", font_size=24, color=BLUE_C).next_to(title, DOWN, buff=0.14)
        axes = Text("A[b,d,r,c]: b=block, d=layer, r=row, c=col", font_size=20, color=GREEN).next_to(dim, DOWN, buff=0.12)

        cell = min(0.42, 1.8 / max(C, 1), 1.35 / max(R, 1))
        layer_offset = RIGHT * 0.24 + UP * 0.15
        block_offset = RIGHT * 2.7
        base_x = -block_offset * ((PREVIEW_B - 1) / 2)
        base_y = DOWN * 0.6

        blocks = VGroup()
        block_tags = VGroup()

        for b in range(PREVIEW_B):
            block_layers = VGroup()
            for z in range(PREVIEW_D):
                tone = interpolate_color(BLUE_D, TEAL_C, z / max(PREVIEW_D - 1, 1))
                layer = VGroup()
                for r in range(R):
                    for c in range(C):
                        sq = Square(side_length=cell, color=tone, fill_opacity=0.30, stroke_width=1.8)
                        item = VGroup(sq)
                        if SHOW_VALS:
                            v = vals4d[b][z][r][c]
                            txt = Text(f"{{v:g}}", font_size=max(10, int(16 * cell)), color=WHITE).move_to(sq.get_center())
                            item.add(txt)
                        layer.add(item)
                layer.arrange_in_grid(rows=R, cols=C, buff=0.03)
                layer.shift(base_y + base_x + b * block_offset + z * layer_offset)
                block_layers.add(layer)
            blocks.add(block_layers)
            tag = Text(f"b={{b}}", font_size=18, color=YELLOW_E).next_to(block_layers, DOWN, buff=0.08)
            block_tags.add(tag)

        focus = SurroundingRectangle(blocks[0], color=YELLOW, buff=0.12, stroke_width=2.2)
        d_note = Text("inside one block: d indexes stacked layers", font_size=18, color=ORANGE).move_to(DOWN * 2.15)

        self.play(FadeIn(title), FadeIn(dim), FadeIn(axes))
        self.play(LaggedStart(*[FadeIn(bl) for bl in blocks], lag_ratio=0.22, run_time=1.5))
        self.play(LaggedStart(*[FadeIn(t) for t in block_tags], lag_ratio=0.08, run_time=0.6))
        self.play(Create(focus), Write(d_note), run_time=0.7)

        if PREVIEW_B > 1:
            for b in range(1, PREVIEW_B):
                new_focus = SurroundingRectangle(blocks[b], color=YELLOW, buff=0.12, stroke_width=2.2)
                self.play(Transform(focus, new_focus), run_time=0.35)

        if B > PREVIEW_B:
            more_b = Text(f"... plus {{B - PREVIEW_B}} more blocks on axis 0", font_size=18, color=ORANGE)
            more_b.next_to(d_note, UP, buff=0.08)
            self.play(FadeIn(more_b))
        if D > PREVIEW_D:
            more_d = Text(f"each block also has {{D - PREVIEW_D}} more depth layers", font_size=18, color=ORANGE)
            more_d.next_to(d_note, DOWN, buff=0.08)
            self.play(FadeIn(more_d))

        self.wait(1.0)
'''

    # Tensor mode (5-D+): grouped-slice fallback.
    lead_shape = shape[:-2]
    rows, cols = shape[-2], shape[-1]
    slice_count = int(np.prod(lead_shape)) if lead_shape else 1
    preview_n = min(4, slice_count)
    slices = arr.reshape(slice_count, rows, cols)
    preview_vals = [slices[i].reshape(-1).tolist() for i in range(preview_n)]
    slice_labels = [str(tuple(np.unravel_index(i, lead_shape))) for i in range(preview_n)]

    return f'''from manim import *


class ArrayCreateScene(Scene):
    def construct(self):
        SHAPE = {shape}
        SIZE = {size}
        ROWS, COLS = {rows}, {cols}
        SLICE_COUNT = {slice_count}
        PREVIEW_N = {preview_n}
        preview_vals = {preview_vals}
        slice_labels = {slice_labels}
        SHOW_VALS = {rows * cols <= 24}

        title = Text("np.array - Tensor (grouped slices)", font_size=36, color=YELLOW).to_edge(UP, buff=0.35)
        cell = min(0.62, 2.8 / max(COLS, 1), 2.0 / max(ROWS, 1))

        boxes = VGroup(*[Square(side_length=cell, color=BLUE, fill_opacity=0.25, stroke_width=2) for _ in range(max(ROWS * COLS, 1))])
        boxes.arrange_in_grid(rows=ROWS, cols=COLS, buff=0.05).move_to(DOWN * 0.05)

        dim = Text(f"shape: {{SHAPE}}", font_size=28, color=BLUE_C).next_to(boxes, DOWN, buff=0.25)
        src = Text("showing 2-D slices of last two axes", font_size=24, color=WHITE).move_to(DOWN * 2.2)
        layer = Text("", font_size=24, color=GREEN).next_to(title, DOWN, buff=0.2)

        def make_labels(vals):
            g = VGroup()
            if not SHOW_VALS:
                return g
            for i, v in enumerate(vals):
                t = Text(f"{{v:g}}", font_size=15, color=WHITE).move_to(boxes[i].get_center())
                g.add(t)
            return g

        self.play(FadeIn(title))
        self.play(LaggedStart(*[FadeIn(b) for b in boxes], lag_ratio=0.03, run_time=0.8))
        self.play(Write(dim), Write(src))

        labels = VGroup()
        if PREVIEW_N > 0:
            first = make_labels(preview_vals[0])
            self.play(Write(first), run_time=0.5)
            labels = first
            first_layer = Text(f"slice {{slice_labels[0]}} along leading axes", font_size=24, color=GREEN).move_to(layer.get_center())
            self.play(Transform(layer, first_layer), run_time=0.35)

            for i in range(1, PREVIEW_N):
                nxt = make_labels(preview_vals[i])
                nxt_layer = Text(f"slice {{slice_labels[i]}} along leading axes", font_size=24, color=GREEN).move_to(layer.get_center())
                if SHOW_VALS:
                    self.play(ReplacementTransform(labels, nxt), Transform(layer, nxt_layer), run_time=0.55)
                else:
                    self.play(*[b.animate.set_fill(YELLOW, opacity=0.4) for b in boxes], Transform(layer, nxt_layer), run_time=0.35)
                    self.play(*[b.animate.set_fill(BLUE, opacity=0.25) for b in boxes], run_time=0.25)
                labels = nxt

        if SLICE_COUNT > PREVIEW_N:
            more = Text(f"... and {{SLICE_COUNT - PREVIEW_N}} more slices", font_size=22, color=ORANGE).next_to(src, UP, buff=0.12)
            self.play(FadeIn(more))

        self.wait(1.0)
'''


def zeros_scene(shape: tuple[int, ...], arr: np.ndarray) -> str:
    """Return Python source for np.zeros creation visualization."""
    out_shape = tuple(arr.shape)
    size = int(arr.size)
    rows = out_shape[0] if arr.ndim >= 1 else 1
    cols = out_shape[1] if arr.ndim == 2 else (out_shape[0] if arr.ndim == 1 else 1)

    return f'''from manim import *


class ZerosScene(Scene):
    def construct(self):
        SHAPE = {out_shape}
        ROWS, COLS = {rows}, {cols}
        SIZE = {size}
        title = Text("np.zeros - Allocate Zeros", font_size=38, color=YELLOW).to_edge(UP, buff=0.35)
        cell = min(0.62, 2.8 / max(COLS, 1), 2.0 / max(ROWS, 1))

        cells = VGroup(*[Square(side_length=cell, color=BLUE, fill_opacity=0.08, stroke_width=2) for _ in range(max(SIZE, 1))])
        cells.arrange_in_grid(rows=ROWS, cols=COLS, buff=0.05).move_to(DOWN * 0.05)

        zeros_lbl = VGroup(*[Text("0", font_size=18, color=GREEN).move_to(c.get_center()) for c in cells[:SIZE]])
        dim = Text(f"shape: {{SHAPE}}", font_size=28, color=BLUE_C).next_to(cells, DOWN, buff=0.25)

        self.play(FadeIn(title))
        self.play(FadeIn(cells))
        self.play(*[c.animate.set_fill(color=BLUE, opacity=0.25) for c in cells], run_time=0.7)
        if SIZE > 0:
            self.play(LaggedStart(*[Write(z) for z in zeros_lbl], lag_ratio=0.04, run_time=1.0))
        self.play(Write(dim))
        self.wait(1.0)
'''


def ones_scene(shape: tuple[int, ...], arr: np.ndarray) -> str:
    """Return Python source for np.ones creation visualization."""
    out_shape = tuple(arr.shape)
    size = int(arr.size)
    rows = out_shape[0] if arr.ndim >= 1 else 1
    cols = out_shape[1] if arr.ndim == 2 else (out_shape[0] if arr.ndim == 1 else 1)

    return f'''from manim import *


class OnesScene(Scene):
    def construct(self):
        SHAPE = {out_shape}
        ROWS, COLS = {rows}, {cols}
        SIZE = {size}
        title = Text("np.ones - Fill With Ones", font_size=38, color=YELLOW).to_edge(UP, buff=0.35)
        cell = min(0.62, 2.8 / max(COLS, 1), 2.0 / max(ROWS, 1))

        cells = VGroup(*[Square(side_length=cell, color=BLUE, fill_opacity=0.08, stroke_width=2) for _ in range(max(SIZE, 1))])
        cells.arrange_in_grid(rows=ROWS, cols=COLS, buff=0.05).move_to(DOWN * 0.05)

        ones_lbl = VGroup(*[Text("1", font_size=18, color=GREEN).move_to(c.get_center()) for c in cells[:SIZE]])
        dim = Text(f"shape: {{SHAPE}}", font_size=28, color=BLUE_C).next_to(cells, DOWN, buff=0.25)

        self.play(FadeIn(title))
        self.play(FadeIn(cells))
        self.play(*[c.animate.set_fill(color=BLUE, opacity=0.25) for c in cells], run_time=0.7)
        if SIZE > 0:
            self.play(LaggedStart(*[Write(z) for z in ones_lbl], lag_ratio=0.04, run_time=1.0))
        self.play(Write(dim))
        self.wait(1.0)
'''


def full_scene(shape: tuple[int, ...], fill_value: float, arr: np.ndarray) -> str:
    """Return Python source for np.full creation visualization."""
    out_shape = tuple(arr.shape)
    size = int(arr.size)
    rows = out_shape[0] if arr.ndim >= 1 else 1
    cols = out_shape[1] if arr.ndim == 2 else (out_shape[0] if arr.ndim == 1 else 1)

    return f'''from manim import *


class FullScene(Scene):
    def construct(self):
        SHAPE = {out_shape}
        FILL = {float(fill_value):g}
        ROWS, COLS = {rows}, {cols}
        SIZE = {size}
        title = Text("np.full - Fill With Constant", font_size=38, color=YELLOW).to_edge(UP, buff=0.35)
        cell = min(0.62, 2.8 / max(COLS, 1), 2.0 / max(ROWS, 1))

        cells = VGroup(*[Square(side_length=cell, color=BLUE, fill_opacity=0.08, stroke_width=2) for _ in range(max(SIZE, 1))])
        cells.arrange_in_grid(rows=ROWS, cols=COLS, buff=0.05).move_to(DOWN * 0.05)

        vals = VGroup(*[Text(f"{{FILL:g}}", font_size=18, color=GREEN).move_to(c.get_center()) for c in cells[:SIZE]])
        dim = Text(f"shape: {{SHAPE}}", font_size=28, color=BLUE_C).next_to(cells, DOWN, buff=0.25)

        self.play(FadeIn(title))
        self.play(FadeIn(cells))
        self.play(*[c.animate.set_fill(color=BLUE, opacity=0.25) for c in cells], run_time=0.7)
        if SIZE > 0:
            self.play(LaggedStart(*[Write(t) for t in vals], lag_ratio=0.04, run_time=1.0))
        self.play(Write(dim))
        self.wait(1.0)
'''


def eye_scene(n: int, arr: np.ndarray) -> str:
    """Return Python source for np.eye visualization."""
    size = int(arr.size)
    return f'''from manim import *


class EyeScene(Scene):
    def construct(self):
        N = {int(n)}
        title = Text("np.eye - Identity Matrix", font_size=38, color=YELLOW).to_edge(UP, buff=0.35)
        cell = min(0.62, 2.8 / max(N, 1), 2.0 / max(N, 1))

        cells = VGroup()
        for r in range(N):
            for c in range(N):
                col = GREEN if r == c else BLUE
                op = 0.28 if r == c else 0.12
                sq = Square(side_length=cell, color=col, fill_opacity=op, stroke_width=2)
                txt = Text("1" if r == c else "0", font_size=16, color=WHITE).move_to(sq.get_center())
                cells.add(VGroup(sq, txt))

        cells.arrange_in_grid(rows=N, cols=N, buff=0.05).move_to(DOWN * 0.05)
        dim = Text(f"shape: ({{N}}, {{N}})", font_size=28, color=BLUE_C).next_to(cells, DOWN, buff=0.25)

        self.play(FadeIn(title))
        self.play(LaggedStart(*[FadeIn(c) for c in cells], lag_ratio=0.03, run_time=1.2))
        self.play(Write(dim))
        self.wait(1.0)
'''


def diag_scene(diag_vals: np.ndarray, arr: np.ndarray) -> str:
    """Return Python source for np.diag visualization."""
    vals = np.asarray(diag_vals).reshape(-1).tolist()
    n = len(vals)
    return f'''from manim import *


class DiagScene(Scene):
    def construct(self):
        vals = {vals}
        N = {n}
        title = Text("np.diag - Place Values On Diagonal", font_size=36, color=YELLOW).to_edge(UP, buff=0.35)
        cell = min(0.62, 2.8 / max(N, 1), 2.0 / max(N, 1))

        src = VGroup(*[Square(side_length=cell, color=BLUE, fill_opacity=0.2, stroke_width=2) for _ in range(N)])
        src.arrange(RIGHT, buff=0.05).move_to(LEFT * 3.1)
        src_txt = VGroup(*[Text(f"{{v:g}}", font_size=16, color=WHITE).move_to(s.get_center()) for s, v in zip(src, vals)])
        src_lbl = Text("input vector", font_size=22, color=BLUE_C).next_to(src, UP, buff=0.15)

        tgt = VGroup()
        for r in range(N):
            for c in range(N):
                sq = Square(side_length=cell, color=GREEN if r == c else BLUE, fill_opacity=0.2 if r == c else 0.1, stroke_width=2)
                if r == c:
                    txt = Text(f"{{vals[r]:g}}", font_size=16, color=WHITE).move_to(sq.get_center())
                    tgt.add(VGroup(sq, txt))
                else:
                    txt = Text("0", font_size=14, color=GREY_B).move_to(sq.get_center())
                    tgt.add(VGroup(sq, txt))
        tgt.arrange_in_grid(rows=N, cols=N, buff=0.05).move_to(RIGHT * 3.1)
        tgt_lbl = Text("diagonal matrix", font_size=22, color=GREEN).next_to(tgt, UP, buff=0.15)
        arrow = Text("->", font_size=44, color=WHITE).move_to(ORIGIN)

        self.play(FadeIn(title))
        self.play(FadeIn(src), FadeIn(src_txt), Write(src_lbl), FadeIn(arrow))
        self.play(FadeIn(tgt), Write(tgt_lbl), run_time=1.2)
        self.wait(1.0)
'''


def arange_scene(start: float, stop: float, step: float, arr: np.ndarray) -> str:
    """Return Python source for np.arange visualization."""
    vals = [float(v) for v in arr.tolist()]
    total = len(vals)
    if total <= 14:
        head_vals = vals
        tail_vals: list[float] = []
        truncated = False
    else:
        head_vals = vals[:6]
        tail_vals = vals[-4:]
        truncated = True

    return f'''from manim import *


class ArangeScene(Scene):
    def construct(self):
        start, stop, step = {float(start):g}, {float(stop):g}, {float(step):g}
        head_vals = {head_vals}
        tail_vals = {tail_vals}
        total = {total}
        truncated = {truncated}
        title = Text("np.arange - Step Sequence", font_size=38, color=YELLOW).to_edge(UP, buff=0.35)

        def make_boxes(vs):
            grp = VGroup()
            for v in vs:
                sq = Square(side_length=0.58, color=BLUE, fill_opacity=0.2, stroke_width=2)
                txt = Text(f"{{v:g}}", font_size=16, color=WHITE).move_to(sq.get_center())
                grp.add(VGroup(sq, txt))
            if len(grp) > 0:
                grp.arrange(RIGHT, buff=0.06)
            return grp

        head = make_boxes(head_vals)
        tail = make_boxes(tail_vals)
        seq = VGroup()
        dots = Text("...", font_size=30, color=WHITE)

        if truncated:
            head.move_to(LEFT * 2.7 + DOWN * 0.1)
            tail.next_to(head, RIGHT, buff=1.0)
            dots.move_to((head.get_right() + tail.get_left()) / 2)
            seq = VGroup(head, tail, dots)
        else:
            seq = head
            if len(seq) > 0:
                seq.move_to(DOWN * 0.1)

        # Keep layout readable for long values.
        if len(seq) > 0 and seq.width > 12.4:
            seq.scale_to_fit_width(12.4)

        info = Text(f"start={{start:g}}, stop={{stop:g}}, step={{step:g}}", font_size=25, color=BLUE_C).move_to(DOWN * 1.65)
        count = Text(f"count={{total}}", font_size=24, color=WHITE).move_to(DOWN * 2.15)
        if truncated:
            note = Text("preview: first 6 and last 4 values", font_size=20, color=ORANGE).move_to(DOWN * 2.55)
        else:
            note = Text("all values shown", font_size=20, color=GREEN).move_to(DOWN * 2.55)

        self.play(FadeIn(title))
        if len(head) > 0:
            self.play(LaggedStart(*[FadeIn(b) for b in head], lag_ratio=0.05, run_time=0.8))
        if truncated:
            self.play(FadeIn(dots), run_time=0.2)
            if len(tail) > 0:
                self.play(LaggedStart(*[FadeIn(b) for b in tail], lag_ratio=0.08, run_time=0.6))
        self.play(Write(info), Write(count), Write(note))
        self.wait(1.0)
'''


def empty_scene(shape: tuple[int, ...], arr: np.ndarray) -> str:
    """Return Python source for np.empty visualization."""
    out_shape = tuple(arr.shape)
    size = int(arr.size)
    rows = out_shape[0] if arr.ndim >= 1 else 1
    cols = out_shape[1] if arr.ndim == 2 else (out_shape[0] if arr.ndim == 1 else 1)

    return f'''from manim import *


class EmptyScene(Scene):
    def construct(self):
        SHAPE = {out_shape}
        ROWS, COLS = {rows}, {cols}
        SIZE = {size}
        title = Text("np.empty - Allocate Uninitialized Buffer", font_size=34, color=YELLOW).to_edge(UP, buff=0.35)
        cell = min(0.62, 2.8 / max(COLS, 1), 2.0 / max(ROWS, 1))

        cells = VGroup(*[Square(side_length=cell, color=ORANGE, fill_opacity=0.15, stroke_width=2) for _ in range(max(SIZE, 1))])
        cells.arrange_in_grid(rows=ROWS, cols=COLS, buff=0.05).move_to(DOWN * 0.05)
        q = VGroup(*[Text("?", font_size=18, color=ORANGE).move_to(c.get_center()) for c in cells[:SIZE]])
        dim = Text(f"shape: {{SHAPE}}", font_size=28, color=ORANGE).next_to(cells, DOWN, buff=0.25)
        note = Text("values are unspecified until written", font_size=24, color=WHITE).move_to(DOWN * 2.1)

        self.play(FadeIn(title))
        self.play(FadeIn(cells))
        if SIZE > 0:
            self.play(LaggedStart(*[Write(t) for t in q], lag_ratio=0.04, run_time=0.9))
        self.play(Write(dim), Write(note))
        self.wait(1.0)
'''


def linspace_scene(start: float, stop: float, num: int, arr: np.ndarray) -> str:
    """Return Python source for np.linspace visualization."""
    values = [float(v) for v in arr.tolist()]
    min_v = float(min(values)) if values else float(start)
    max_v = float(max(values)) if values else float(stop)

    return f'''from manim import *


class LinspaceScene(Scene):
    def construct(self):
        start = {float(start):g}
        stop = {float(stop):g}
        num = {int(num)}
        vals = {values}

        title = Text("np.linspace - Evenly Spaced Values", font_size=36, color=YELLOW).to_edge(UP, buff=0.35)
        line = NumberLine(x_range=[{min_v:g}, {max_v:g}, max((({max_v:g} - {min_v:g})/5), 1e-6)], length=9.0, include_numbers=True)
        line.move_to(DOWN * 0.2)

        dots = VGroup(*[Dot(point=line.n2p(v), radius=0.06, color=GREEN) for v in vals])
        labels = VGroup()
        show_labels = len(vals) <= 10
        if show_labels:
            for v in vals:
                labels.add(Text(f"{{v:g}}", font_size=18, color=WHITE).next_to(line.n2p(v), UP, buff=0.12))

        info = Text(f"start={{start:g}}, stop={{stop:g}}, num={{num}}", font_size=26, color=BLUE_C).move_to(DOWN * 2.0)

        self.play(FadeIn(title))
        self.play(Create(line))
        self.play(LaggedStart(*[FadeIn(d) for d in dots], lag_ratio=0.06, run_time=1.0))
        if show_labels:
            self.play(LaggedStart(*[Write(t) for t in labels], lag_ratio=0.06, run_time=1.0))
        self.play(Write(info))
        self.wait(1.0)
'''


def randn_scene(shape: tuple[int, ...], arr: np.ndarray) -> str:
    """Return Python source for np.random.randn visualization."""
    out_shape = tuple(arr.shape)
    size = int(arr.size)
    rows = out_shape[0] if arr.ndim >= 1 else 1
    cols = out_shape[1] if arr.ndim == 2 else (out_shape[0] if arr.ndim == 1 else 1)

    return f'''from manim import *


class RandnScene(Scene):
    def construct(self):
        SHAPE = {out_shape}
        ROWS, COLS = {rows}, {cols}
        SIZE = {size}
        SHOW_VALS = {size <= 16}

        title = Text("np.random.randn - Sample Normal Noise", font_size=36, color=YELLOW).to_edge(UP, buff=0.35)
        cell = min(0.62, 2.8 / max(COLS, 1), 2.0 / max(ROWS, 1))

        cells = VGroup(*[Square(side_length=cell, color=PURPLE, fill_opacity=0.1, stroke_width=2) for _ in range(max(SIZE, 1))])
        cells.arrange_in_grid(rows=ROWS, cols=COLS, buff=0.05).move_to(DOWN * 0.05)

        vals = {arr.flatten().tolist()}
        value_text = VGroup()
        if SHOW_VALS:
            for i, c in enumerate(cells[:SIZE]):
                value_text.add(Text(f"{{vals[i]:.2f}}", font_size=15, color=WHITE).move_to(c.get_center()))

        shape_txt = Text(f"shape: {{SHAPE}}", font_size=28, color=PURPLE_B).next_to(cells, DOWN, buff=0.25)
        note = Text("each cell is a random N(0,1) sample", font_size=24, color=WHITE).move_to(DOWN * 2.15)

        self.play(FadeIn(title))
        self.play(FadeIn(cells))
        self.play(*[c.animate.set_fill(color=PURPLE, opacity=0.28) for c in cells], run_time=0.8)
        if SHOW_VALS and SIZE > 0:
            self.play(LaggedStart(*[Write(t) for t in value_text], lag_ratio=0.04, run_time=1.2))
        self.play(Write(shape_txt), Write(note))
        self.wait(1.0)
'''


def rand_scene(shape: tuple[int, ...], arr: np.ndarray) -> str:
    """Return Python source for np.random.rand visualization."""
    out_shape = tuple(arr.shape)
    size = int(arr.size)
    rows = out_shape[0] if arr.ndim >= 1 else 1
    cols = out_shape[1] if arr.ndim == 2 else (out_shape[0] if arr.ndim == 1 else 1)

    return f'''from manim import *


class RandScene(Scene):
    def construct(self):
        SHAPE = {out_shape}
        ROWS, COLS = {rows}, {cols}
        SIZE = {size}
        SHOW_VALS = {size <= 16}

        title = Text("np.random.rand - Uniform [0,1)", font_size=36, color=YELLOW).to_edge(UP, buff=0.35)
        cell = min(0.62, 2.8 / max(COLS, 1), 2.0 / max(ROWS, 1))

        cells = VGroup(*[Square(side_length=cell, color=TEAL, fill_opacity=0.1, stroke_width=2) for _ in range(max(SIZE, 1))])
        cells.arrange_in_grid(rows=ROWS, cols=COLS, buff=0.05).move_to(DOWN * 0.05)

        vals = {arr.flatten().tolist()}
        value_text = VGroup()
        if SHOW_VALS:
            for i, c in enumerate(cells[:SIZE]):
                value_text.add(Text(f"{{vals[i]:.2f}}", font_size=15, color=WHITE).move_to(c.get_center()))

        shape_txt = Text(f"shape: {{SHAPE}}", font_size=28, color=TEAL_B).next_to(cells, DOWN, buff=0.25)
        note = Text("each cell sampled uniformly from [0,1)", font_size=24, color=WHITE).move_to(DOWN * 2.15)

        self.play(FadeIn(title))
        self.play(FadeIn(cells))
        self.play(*[c.animate.set_fill(color=TEAL, opacity=0.28) for c in cells], run_time=0.8)
        if SHOW_VALS and SIZE > 0:
            self.play(LaggedStart(*[Write(t) for t in value_text], lag_ratio=0.04, run_time=1.2))
        self.play(Write(shape_txt), Write(note))
        self.wait(1.0)
'''


def randint_scene(low: int, high: int, size, arr: np.ndarray) -> str:
    """Return Python source for np.random.randint visualization."""
    out_shape = tuple(arr.shape) if isinstance(arr, np.ndarray) else ()
    size_n = int(arr.size) if isinstance(arr, np.ndarray) else 1
    rows = out_shape[0] if len(out_shape) >= 1 else 1
    cols = out_shape[1] if len(out_shape) == 2 else (out_shape[0] if len(out_shape) == 1 else 1)
    vals = arr.flatten().tolist() if isinstance(arr, np.ndarray) else [int(arr)]

    return f'''from manim import *


class RandIntScene(Scene):
    def construct(self):
        LOW, HIGH = {int(low)}, {int(high)}
        SHAPE = {out_shape}
        ROWS, COLS = {rows}, {cols}
        SIZE = {size_n}
        vals = {vals}

        title = Text("np.random.randint", font_size=38, color=YELLOW).to_edge(UP, buff=0.35)
        info = Text(f"integers in [{{LOW}}, {{HIGH}})", font_size=26, color=WHITE).next_to(title, DOWN, buff=0.18)
        cell = min(0.62, 2.8 / max(COLS, 1), 2.0 / max(ROWS, 1))

        cells = VGroup(*[Square(side_length=cell, color=ORANGE, fill_opacity=0.15, stroke_width=2) for _ in range(max(SIZE, 1))])
        cells.arrange_in_grid(rows=ROWS, cols=COLS, buff=0.05).move_to(DOWN * 0.05)
        txt = VGroup(*[Text(str(int(v)), font_size=16, color=WHITE).move_to(c.get_center()) for c, v in zip(cells, vals)])
        shape_txt = Text(f"shape: {{SHAPE}}", font_size=26, color=ORANGE).next_to(cells, DOWN, buff=0.25)

        self.play(FadeIn(title), FadeIn(info))
        self.play(FadeIn(cells))
        self.play(LaggedStart(*[Write(t) for t in txt], lag_ratio=0.05, run_time=1.1))
        self.play(Write(shape_txt))
        self.wait(1.0)
'''


def choice_scene(options: list, size, out: np.ndarray) -> str:
    """Return Python source for np.random.choice visualization."""
    out_vals = np.asarray(out).reshape(-1).tolist()
    out_shape = tuple(np.asarray(out).shape)

    return f'''from manim import *


class ChoiceScene(Scene):
    def construct(self):
        opts = {options}
        out_vals = {out_vals}
        out_shape = {out_shape}

        title = Text("np.random.choice", font_size=38, color=YELLOW).to_edge(UP, buff=0.35)
        src = Text(f"options: {{opts}}", font_size=26, color=BLUE_C).move_to(UP * 1.2)

        boxes = VGroup()
        for v in out_vals:
            sq = Square(side_length=0.62, color=GREEN, fill_opacity=0.2, stroke_width=2)
            txt = Text(str(v), font_size=16, color=WHITE).move_to(sq.get_center())
            boxes.add(VGroup(sq, txt))
        if len(boxes) > 0:
            boxes.arrange(RIGHT, buff=0.06).move_to(DOWN * 0.2)

        shape_txt = Text(f"output shape: {{out_shape}}", font_size=24, color=GREEN).move_to(DOWN * 1.9)
        self.play(FadeIn(title), Write(src))
        if len(boxes) > 0:
            self.play(LaggedStart(*[FadeIn(b) for b in boxes], lag_ratio=0.05, run_time=1.0))
        self.play(Write(shape_txt))
        self.wait(1.0)
'''


def shuffle_scene(before: np.ndarray, after: np.ndarray) -> str:
    """Return Python source for np.random.shuffle visualization."""
    b = np.asarray(before).reshape(-1).tolist()
    a = np.asarray(after).reshape(-1).tolist()

    return f'''from manim import *


class ShuffleScene(Scene):
    def construct(self):
        before = {b}
        after = {a}
        title = Text("np.random.shuffle", font_size=38, color=YELLOW).to_edge(UP, buff=0.35)

        left = VGroup()
        right = VGroup()
        for v in before:
            sq = Square(side_length=0.58, color=BLUE, fill_opacity=0.2, stroke_width=2)
            txt = Text(str(v), font_size=15, color=WHITE).move_to(sq.get_center())
            left.add(VGroup(sq, txt))
        for v in after:
            sq = Square(side_length=0.58, color=GREEN, fill_opacity=0.2, stroke_width=2)
            txt = Text(str(v), font_size=15, color=WHITE).move_to(sq.get_center())
            right.add(VGroup(sq, txt))

        if len(left) > 0:
            left.arrange(RIGHT, buff=0.05).move_to(LEFT * 3.0 + DOWN * 0.2)
            right.arrange(RIGHT, buff=0.05).move_to(RIGHT * 3.0 + DOWN * 0.2)

        arrow = Text("->", font_size=44, color=WHITE).move_to(ORIGIN + DOWN * 0.2)
        ltxt = Text("before", font_size=22, color=BLUE_C).next_to(left, UP, buff=0.15)
        rtxt = Text("after", font_size=22, color=GREEN).next_to(right, UP, buff=0.15)

        self.play(FadeIn(title))
        if len(left) > 0:
            self.play(FadeIn(left), FadeIn(arrow), Write(ltxt))
            self.play(TransformFromCopy(left, right), Write(rtxt), run_time=1.1)
        self.wait(1.0)
'''


def permutation_scene(inp_repr: str, out: np.ndarray) -> str:
    """Return Python source for np.random.permutation visualization."""
    vals = np.asarray(out).reshape(-1).tolist()
    return f'''from manim import *


class PermutationScene(Scene):
    def construct(self):
        inp = {inp_repr!r}
        vals = {vals}
        title = Text("np.random.permutation", font_size=36, color=YELLOW).to_edge(UP, buff=0.35)
        src = Text(f"input: {{inp}}", font_size=25, color=BLUE_C).move_to(UP * 1.3)

        boxes = VGroup()
        for v in vals:
            sq = Square(side_length=0.58, color=GREEN, fill_opacity=0.22, stroke_width=2)
            txt = Text(str(v), font_size=15, color=WHITE).move_to(sq.get_center())
            boxes.add(VGroup(sq, txt))
        if len(boxes) > 0:
            boxes.arrange(RIGHT, buff=0.05).move_to(DOWN * 0.1)

        lbl = Text("permuted output", font_size=24, color=GREEN).move_to(DOWN * 1.8)
        self.play(FadeIn(title), Write(src))
        if len(boxes) > 0:
            self.play(LaggedStart(*[FadeIn(b) for b in boxes], lag_ratio=0.05, run_time=1.0))
        self.play(Write(lbl))
        self.wait(1.0)
'''


def flatten_scene(A: np.ndarray, out: np.ndarray, op_name: str) -> str:
    """Return Python source for flatten/ravel visualization."""
    in_shape = tuple(A.shape)
    out_shape = tuple(out.shape)
    size = int(A.size)
    in_rows = in_shape[0] if A.ndim >= 1 else 1
    in_cols = in_shape[1] if A.ndim == 2 else in_shape[0]

    return f'''from manim import *


class FlattenScene(Scene):
    def construct(self):
        in_shape = {in_shape}
        out_shape = {out_shape}
        N = {size}
        IN_ROWS, IN_COLS = {in_rows}, {in_cols}
        op_name = "{op_name}"
        SHOW_VALS = {size <= 16}

        title = Text(f"{{op_name}} - Collapse To 1D", font_size=36, color=YELLOW).to_edge(UP, buff=0.35)
        cell = min(0.62, 2.8 / max(IN_COLS, N, 1), 2.0 / max(IN_ROWS, 1))

        src = VGroup()
        for i in range(max(N, 1)):
            sq = Square(side_length=cell, color=BLUE, fill_opacity=0.25, stroke_width=2)
            if SHOW_VALS and N > 0:
                txt = Text(str(i), font_size=14, color=WHITE).move_to(sq.get_center())
                src.add(VGroup(sq, txt))
            else:
                src.add(sq)
        src.arrange_in_grid(rows=IN_ROWS, cols=IN_COLS, buff=0.05).move_to(LEFT * 3.2)

        tgt = VGroup()
        for i in range(max(N, 1)):
            sq = Square(side_length=cell, color=GREEN, fill_opacity=0.25, stroke_width=2)
            if SHOW_VALS and N > 0:
                txt = Text(str(i), font_size=14, color=WHITE).move_to(sq.get_center())
                tgt.add(VGroup(sq, txt))
            else:
                tgt.add(sq)
        tgt.arrange(RIGHT, buff=0.05).move_to(RIGHT * 3.2)

        arrow = Text("->", font_size=44, color=WHITE).move_to(ORIGIN)
        in_lbl = Text(f"input {{in_shape}}", font_size=23, color=BLUE_C).next_to(src, DOWN, buff=0.2)
        out_lbl = Text(f"output {{out_shape}}", font_size=23, color=GREEN).next_to(tgt, DOWN, buff=0.2)

        self.play(FadeIn(title))
        self.play(FadeIn(src), FadeIn(arrow), Write(in_lbl))
        self.play(TransformFromCopy(src, tgt), run_time=1.2)
        self.play(Write(out_lbl))
        self.wait(1.0)
'''


def expand_dims_scene(A: np.ndarray, axis: int, out: np.ndarray) -> str:
    """Return Python source for np.expand_dims visualization."""
    in_shape = tuple(A.shape)
    out_shape = tuple(out.shape)

    return f'''from manim import *


class ExpandDimsScene(Scene):
    def construct(self):
        in_shape = {in_shape}
        out_shape = {out_shape}
        axis = {axis}
        title = Text("np.expand_dims", font_size=38, color=YELLOW).to_edge(UP, buff=0.35)

        left = RoundedRectangle(corner_radius=0.15, width=4.6, height=1.8, color=BLUE, fill_opacity=0.2).move_to(LEFT * 3.0)
        right = RoundedRectangle(corner_radius=0.15, width=4.6, height=1.8, color=GREEN, fill_opacity=0.2).move_to(RIGHT * 3.0)
        arrow = Text("->", font_size=44, color=WHITE).move_to(ORIGIN)

        ltxt = Text(f"input shape: {{in_shape}}", font_size=25, color=BLUE_C).move_to(left.get_center())
        rtxt = Text(f"output shape: {{out_shape}}", font_size=25, color=GREEN).move_to(right.get_center())
        note = Text(f"insert axis at position {{axis}}", font_size=25, color=WHITE).move_to(DOWN * 1.9)

        self.play(FadeIn(title))
        self.play(FadeIn(left), FadeIn(right), FadeIn(arrow))
        self.play(Write(ltxt))
        self.play(TransformFromCopy(ltxt, rtxt))
        self.play(Write(note))
        self.wait(1.0)
'''


def squeeze_scene(A: np.ndarray, axis, out: np.ndarray) -> str:
    """Return Python source for np.squeeze visualization."""
    in_shape = tuple(A.shape)
    out_shape = tuple(out.shape)

    return f'''from manim import *


class SqueezeScene(Scene):
    def construct(self):
        in_shape = {in_shape}
        out_shape = {out_shape}
        axis = {repr(axis)}
        title = Text("np.squeeze", font_size=38, color=YELLOW).to_edge(UP, buff=0.35)

        left = RoundedRectangle(corner_radius=0.15, width=4.6, height=1.8, color=BLUE, fill_opacity=0.2).move_to(LEFT * 3.0)
        right = RoundedRectangle(corner_radius=0.15, width=4.6, height=1.8, color=GREEN, fill_opacity=0.2).move_to(RIGHT * 3.0)
        arrow = Text("->", font_size=44, color=WHITE).move_to(ORIGIN)

        ltxt = Text(f"input shape: {{in_shape}}", font_size=25, color=BLUE_C).move_to(left.get_center())
        rtxt = Text(f"output shape: {{out_shape}}", font_size=25, color=GREEN).move_to(right.get_center())
        note = Text(f"remove length-1 axes (axis={{axis}})", font_size=24, color=WHITE).move_to(DOWN * 1.9)

        self.play(FadeIn(title))
        self.play(FadeIn(left), FadeIn(right), FadeIn(arrow))
        self.play(Write(ltxt))
        self.play(TransformFromCopy(ltxt, rtxt))
        self.play(Write(note))
        self.wait(1.0)
'''


def getitem_scene(A: np.ndarray, key, out: np.ndarray | float | int | bool, scene_class: str = "GetItemScene") -> str:
    """Return Python source for indexing/slicing visualization."""
    shape = tuple(A.shape)
    out_shape = tuple(out.shape) if isinstance(out, np.ndarray) else ()
    is_scalar = not isinstance(out, np.ndarray)
    def _slice_to_str(s):
        if isinstance(s, slice):
            start = "" if s.start is None else s.start
            stop = "" if s.stop is None else s.stop
            step = "" if s.step is None else s.step
            if s.step is None:
                return f"{start}:{stop}"
            return f"{start}:{stop}:{step}"
        return str(s)

    if isinstance(key, tuple):
        key_text = "[" + ", ".join(_slice_to_str(k) for k in key) + "]"
    elif isinstance(key, slice):
        key_text = "[" + _slice_to_str(key) + "]"
    else:
        key_text = f"[{key}]"
    if A.ndim == 2:
        id_grid = np.arange(A.size).reshape(A.shape)
        selected = np.asarray(id_grid[key], dtype=int).reshape(-1).tolist()
        rows, cols = A.shape
    else:
        id_grid = np.arange(A.size)
        selected = np.asarray(id_grid[key], dtype=int).reshape(-1).tolist()
        rows, cols = 1, A.shape[0]
    values = np.asarray(A).reshape(-1).tolist()
    out_vals = (
        [float(out)] if is_scalar else np.asarray(out).reshape(-1).tolist()
    )

    return f'''from manim import *


class {scene_class}(Scene):
    def construct(self):
        a_shape = {shape}
        out_shape = {out_shape}
        key_text = {key_text!r}
        is_scalar = {is_scalar}
        ROWS, COLS = {rows}, {cols}
        selected_ids = {selected}
        values = {values}
        out_vals = {out_vals}
        SHOW_VALS = {A.size <= 16}

        title = Text("Indexing / Slicing", font_size=38, color=YELLOW).to_edge(UP, buff=0.35)
        cell = min(0.62, 2.8 / max(COLS, 1), 1.9 / max(ROWS, 1))

        src_cells = VGroup()
        for i in range(ROWS * COLS):
            sq = Square(side_length=cell, color=BLUE, fill_opacity=0.2, stroke_width=2)
            if SHOW_VALS:
                txt = Text(f"{{values[i]:g}}", font_size=14, color=WHITE).move_to(sq.get_center())
                src_cells.add(VGroup(sq, txt))
            else:
                src_cells.add(sq)
        src_cells.arrange_in_grid(rows=ROWS, cols=COLS, buff=0.05).move_to(LEFT * 3.4)

        src_lbl = Text(f"A shape: {{a_shape}}", font_size=24, color=BLUE_C).next_to(src_cells, DOWN, buff=0.2)
        key_lbl = Text(f"key: {{key_text}}", font_size=24, color=WHITE).move_to(DOWN * 2.2)
        arrow = Text("->", font_size=44, color=WHITE).move_to(LEFT * 0.3)

        if is_scalar:
            out_box = RoundedRectangle(corner_radius=0.12, width=2.4, height=1.4, color=GREEN, fill_opacity=0.2).move_to(RIGHT * 3.0)
            out_lbl = Text("scalar", font_size=22, color=GREEN).next_to(out_box, UP, buff=0.15)
            val_text = Text(f"{{out_vals[0]:g}}", font_size=30, color=GREEN).move_to(out_box.get_center())
        else:
            out_rows = out_shape[0] if len(out_shape) >= 1 else 1
            out_cols = out_shape[1] if len(out_shape) == 2 else out_shape[0]
            if len(out_vals) == 0:
                out_box = RoundedRectangle(corner_radius=0.12, width=3.2, height=1.4, color=ORANGE, fill_opacity=0.18).move_to(RIGHT * 3.0)
                out_empty = Text("empty selection", font_size=24, color=ORANGE).move_to(out_box.get_center())
                out_lbl = Text(f"output shape: {{out_shape}}", font_size=22, color=GREEN).next_to(out_box, DOWN, buff=0.2)
            else:
                out_cells = VGroup()
                for i in range(len(out_vals)):
                    sq = Square(side_length=cell, color=GREEN, fill_opacity=0.22, stroke_width=2)
                    if SHOW_VALS:
                        txt = Text(f"{{out_vals[i]:g}}", font_size=14, color=WHITE).move_to(sq.get_center())
                        out_cells.add(VGroup(sq, txt))
                    else:
                        out_cells.add(sq)
                out_cells.arrange_in_grid(rows=max(out_rows, 1), cols=max(out_cols, 1), buff=0.05).move_to(RIGHT * 3.0)
                out_lbl = Text(f"output shape: {{out_shape}}", font_size=22, color=GREEN).next_to(out_cells, DOWN, buff=0.2)

        self.play(FadeIn(title))
        self.play(FadeIn(src_cells), FadeIn(arrow))
        self.play(Write(src_lbl), Write(key_lbl))

        if selected_ids:
            self.play(*[src_cells[i].animate.set_color(YELLOW) for i in selected_ids], run_time=0.8)

        if is_scalar:
            self.play(FadeIn(out_box), Write(out_lbl))
            if selected_ids:
                self.play(TransformFromCopy(src_cells[selected_ids[0]], val_text), run_time=0.9)
            else:
                self.play(Write(val_text))
        else:
            if len(out_vals) == 0:
                self.play(FadeIn(out_box), Write(out_empty))
            else:
                self.play(FadeIn(out_cells))
                moves = []
                for j, sid in enumerate(selected_ids[: len(out_cells)]):
                    moves.append(TransformFromCopy(src_cells[sid], out_cells[j]))
                if moves:
                    self.play(*moves, run_time=1.2)
            self.play(Write(out_lbl))
            if len(selected_ids) == 0:
                self.play(Write(Text("selection is empty", font_size=24, color=ORANGE).move_to(DOWN * 1.8)))

        self.wait(1.0)
'''


def compare_scene(A: np.ndarray, op: str, rhs_repr: str, mask: np.ndarray) -> str:
    """Return Python source for comparison->mask visualization."""
    shape = tuple(A.shape)
    true_count = int(np.count_nonzero(mask))
    total = int(mask.size)

    return f'''from manim import *


class CompareScene(Scene):
    def construct(self):
        shape = {shape}
        op = "{op}"
        rhs = "{rhs_repr}"
        true_count = {true_count}
        total = {total}

        title = Text("Comparison -> Boolean Mask", font_size=36, color=YELLOW).to_edge(UP, buff=0.35)
        left = RoundedRectangle(corner_radius=0.15, width=4.8, height=2.0, color=BLUE, fill_opacity=0.2).move_to(LEFT * 3.2)
        right = RoundedRectangle(corner_radius=0.15, width=4.8, height=2.0, color=GREEN, fill_opacity=0.2).move_to(RIGHT * 3.2)
        arrow = Text("->", font_size=44, color=WHITE).move_to(ORIGIN)

        left_txt = Text(f"A shape: {{shape}}", font_size=26, color=BLUE_C).move_to(left.get_center() + UP * 0.35)
        expr = Text(f"A {{op}} {{rhs}}", font_size=30, color=WHITE).move_to(ORIGIN + DOWN * 0.15)
        right_txt = Text(f"mask True: {{true_count}} / {{total}}", font_size=26, color=GREEN).move_to(right.get_center())

        self.play(FadeIn(title))
        self.play(FadeIn(left), FadeIn(right), FadeIn(arrow))
        self.play(Write(left_txt), Write(expr))
        self.play(Write(right_txt))
        self.wait(1.0)
'''


def where_scene(cond: np.ndarray, x, y, out: np.ndarray) -> str:
    """Return Python source for np.where visualization."""
    cond_shape = tuple(cond.shape)
    out_shape = tuple(out.shape)
    true_count = int(np.count_nonzero(cond))

    return f'''from manim import *


class WhereScene(Scene):
    def construct(self):
        cond_shape = {cond_shape}
        out_shape = {out_shape}
        true_count = {true_count}
        total = {int(cond.size)}

        title = Text("np.where(cond, x, y)", font_size=36, color=YELLOW).to_edge(UP, buff=0.35)
        cond_box = RoundedRectangle(corner_radius=0.15, width=4.6, height=1.8, color=BLUE, fill_opacity=0.2).move_to(LEFT * 3.2)
        out_box = RoundedRectangle(corner_radius=0.15, width=4.6, height=1.8, color=GREEN, fill_opacity=0.2).move_to(RIGHT * 3.2)
        arrow = Text("->", font_size=44, color=WHITE).move_to(ORIGIN)

        c_txt = Text(f"cond shape: {{cond_shape}}", font_size=24, color=BLUE_C).move_to(cond_box.get_center() + UP * 0.2)
        c_stat = Text(f"True count: {{true_count}} / {{total}}", font_size=22, color=BLUE_B).move_to(cond_box.get_center() + DOWN * 0.35)
        o_txt = Text(f"output shape: {{out_shape}}", font_size=24, color=GREEN).move_to(out_box.get_center())
        rule = Text("True -> x, False -> y (element-wise)", font_size=26, color=WHITE).move_to(DOWN * 2.0)

        self.play(FadeIn(title))
        self.play(FadeIn(cond_box), FadeIn(out_box), FadeIn(arrow))
        self.play(Write(c_txt), Write(c_stat))
        self.play(Write(o_txt), Write(rule))
        self.wait(1.0)
'''


def syntax_error_scene(
    message: str,
    line_text: str,
    lineno: int | None,
    offset: int | None,
    hint: str | None = None,
) -> str:
    """Return Python source for a syntax-error explanation scene."""
    line_clean = line_text.replace("\\", "\\\\").replace('"', '\\"')
    msg_clean = message.replace("\\", "\\\\").replace('"', '\\"')
    hint_clean = (hint or "").replace("\\", "\\\\").replace('"', '\\"')
    line_no = lineno if lineno is not None else -1
    col_no = offset if offset is not None else -1

    return f'''from manim import *


class SyntaxErrorScene(Scene):
    def construct(self):
        msg = "{msg_clean}"
        code_line = "{line_clean}"
        line_no = {line_no}
        col_no = {col_no}
        hint = "{hint_clean}"

        title = Text("Python Syntax Error", font_size=42, color=YELLOW).to_edge(UP, buff=0.35)
        loc = Text(f"line {{line_no}}, column {{col_no}}", font_size=24, color=ORANGE).next_to(title, DOWN, buff=0.2)

        code_box = RoundedRectangle(corner_radius=0.12, width=11.4, height=1.7, color=RED, fill_opacity=0.15).move_to(UP * 0.2)
        code_txt = Text(code_line, font_size=28, color=WHITE).move_to(code_box.get_center() + UP * 0.1)
        ptr = Text("^", font_size=36, color=RED).move_to(code_box.get_left() + RIGHT * (0.35 + max(col_no, 1) * 0.15) + DOWN * 0.45)

        msg_txt = Text(msg, font_size=28, color=RED).move_to(DOWN * 1.15)
        hint_txt = Text(hint if hint else "Fix syntax first, then rerun.", font_size=24, color=GREEN).move_to(DOWN * 2.0)

        self.play(FadeIn(title), Write(loc))
        self.play(FadeIn(code_box), Write(code_txt), FadeIn(ptr))
        self.play(Write(msg_txt), Write(hint_txt))
        self.wait(1.2)
'''


def split_scene(A: np.ndarray, sections: int, parts: list[np.ndarray]) -> str:
    """Return Python source for np.split visualization."""
    in_shape = tuple(A.shape)
    part_shapes = [tuple(p.shape) for p in parts]
    count = len(parts)

    return f'''from manim import *


class SplitScene(Scene):
    def construct(self):
        in_shape = {in_shape}
        part_shapes = {part_shapes}
        sections = {sections}
        count = {count}

        title = Text("np.split - Split Into Parts", font_size=36, color=YELLOW).to_edge(UP, buff=0.35)
        left = RoundedRectangle(corner_radius=0.15, width=4.8, height=1.8, color=BLUE, fill_opacity=0.2).move_to(LEFT * 3.3)
        right = RoundedRectangle(corner_radius=0.15, width=5.6, height=2.4, color=GREEN, fill_opacity=0.15).move_to(RIGHT * 2.6)
        arrow = Text("->", font_size=44, color=WHITE).move_to(LEFT * 0.2)

        ltxt = Text(f"input shape: {{in_shape}}", font_size=24, color=BLUE_C).move_to(left.get_center())
        rtxt = Text(f"parts: {{count}}", font_size=24, color=GREEN).move_to(right.get_center() + UP * 0.7)
        ptxt = Text(f"part shapes: {{part_shapes}}", font_size=20, color=WHITE).move_to(right.get_center() + DOWN * 0.15)
        note = Text(f"sections={{sections}}", font_size=24, color=WHITE).move_to(DOWN * 2.05)

        self.play(FadeIn(title))
        self.play(FadeIn(left), FadeIn(right), FadeIn(arrow))
        self.play(Write(ltxt))
        self.play(Write(rtxt), Write(ptxt))
        self.play(Write(note))
        self.wait(1.0)
'''


def reduction_scene(
    A: np.ndarray,
    result: np.ndarray | float,
    op_name: str,
    axis,
) -> str:
    """Return Python source for reduction/statistics visualization with computation steps."""
    arr = np.asarray(A, dtype=float)
    in_shape = tuple(arr.shape)

    def _fmt(val: float) -> str:
        v = float(val)
        if abs(v - round(v)) < 1e-9:
            return str(int(round(v)))
        return f"{v:.3g}"

    def _fmt_list(values: list[float]) -> str:
        return "[" + ", ".join(_fmt(v) for v in values) + "]"

    # Build a 2-D proxy grid for visualization.
    # For >2-D arrays (or axis outside 2-D patterns), we show grouped reductions
    # using a flattened-by-group layout so the operation still visualizes clearly.
    groups: list[list[int]] = []
    if arr.ndim == 0:
        rows, cols = 1, 1
        flat_vals = [float(arr)]
        groups = [[0]]
        out_rows, out_cols = 1, 1
    elif axis is None:
        rows, cols = 1, int(arr.size)
        flat_vals = arr.reshape(-1).tolist()
        groups = [list(range(cols))]
        out_rows, out_cols = 1, 1
    elif arr.ndim == 2 and axis == 0:
        rows, cols = arr.shape
        flat_vals = arr.reshape(-1).tolist()
        groups = [[r * cols + c for r in range(rows)] for c in range(cols)]
        out_rows, out_cols = 1, len(groups)
    elif arr.ndim == 2 and axis == 1:
        rows, cols = arr.shape
        flat_vals = arr.reshape(-1).tolist()
        groups = [[r * cols + c for c in range(cols)] for r in range(rows)]
        out_rows, out_cols = len(groups), 1
    elif arr.ndim == 1 and axis == 0:
        rows, cols = 1, int(arr.shape[0])
        flat_vals = arr.reshape(-1).tolist()
        groups = [list(range(cols))]
        out_rows, out_cols = 1, 1
    else:
        moved = np.moveaxis(arr, int(axis), -1)
        rows, cols = int(np.prod(moved.shape[:-1])), int(moved.shape[-1])
        proxy = moved.reshape(rows, cols)
        flat_vals = proxy.reshape(-1).tolist()
        groups = [[r * cols + c for c in range(cols)] for r in range(rows)]
        out_rows, out_cols = 1, len(groups)

    out_array = np.asarray(result, dtype=float)
    if out_array.ndim == 0:
        out_vals = [float(out_array)]
    else:
        out_vals = out_array.reshape(-1).tolist()

    axis_hint = f"axis=None on shape {in_shape} (reduce all elements)"
    if axis is not None:
        if arr.ndim == 2 and axis == 0:
            axis_hint = "axis=0 (reduce rows, keep columns)"
        elif arr.ndim == 2 and axis == 1:
            axis_hint = "axis=1 (reduce columns, keep rows)"
        elif arr.ndim == 1 and axis == 0:
            axis_hint = "axis=0 on 1-D (reduce all elements)"
        else:
            axis_hint = f"axis={axis} on shape {in_shape} (grouped view)"

    formulas: list[str] = []
    winner_idx: list[int] = []
    for g, out_v in zip(groups, out_vals):
        vals = [flat_vals[i] for i in g]
        if op_name == "sum":
            expr = " + ".join(_fmt(v) for v in vals)
            formulas.append(f"{expr} = {_fmt(out_v)}")
            winner_idx.append(-1)
        elif op_name == "mean":
            expr = " + ".join(_fmt(v) for v in vals)
            formulas.append(f"mean = ({expr}) / {len(vals)} = {_fmt(out_v)}")
            winner_idx.append(-1)
        elif op_name == "median":
            sorted_vals = sorted(vals)
            n = len(sorted_vals)
            if n % 2 == 1:
                mid = sorted_vals[n // 2]
                formulas.append(f"sorted {_fmt_list(sorted_vals)} -> middle = {_fmt(mid)}")
            else:
                a = sorted_vals[n // 2 - 1]
                b = sorted_vals[n // 2]
                formulas.append(f"sorted {_fmt_list(sorted_vals)} -> ({_fmt(a)} + {_fmt(b)})/2 = {_fmt(out_v)}")
            winner_idx.append(-1)
        elif op_name in ("var", "std"):
            mu = float(np.mean(vals))
            sq = [(float(v) - mu) ** 2 for v in vals]
            sq_expr = " + ".join(_fmt(v) for v in sq)
            var_v = float(np.mean(sq))
            if op_name == "var":
                formulas.append(f"mu={_fmt(mu)}; var = ({sq_expr})/{len(vals)} = {_fmt(var_v)}")
            else:
                formulas.append(f"mu={_fmt(mu)}; var={_fmt(var_v)}; std=sqrt(var)={_fmt(out_v)}")
            winner_idx.append(-1)
        elif op_name == "min":
            local_idx = int(np.argmin(vals))
            winner_idx.append(g[local_idx])
            formulas.append(f"min{_fmt_list(vals)} = {_fmt(out_v)}")
        elif op_name == "max":
            local_idx = int(np.argmax(vals))
            winner_idx.append(g[local_idx])
            formulas.append(f"max{_fmt_list(vals)} = {_fmt(out_v)}")
        else:
            formulas.append(f"result = {_fmt(out_v)}")
            winner_idx.append(-1)

    out_shape = tuple(out_array.shape)
    if out_rows * out_cols != len(out_vals):
        out_rows, out_cols = 1, max(1, len(out_vals))

    return f'''from manim import *


class ReductionScene(Scene):
    def construct(self):
        flat_vals = {flat_vals}
        in_shape = {in_shape}
        rows, cols = {rows}, {cols}
        op_name = "{op_name}"
        axis_hint = "{axis_hint}"
        groups = {groups}
        out_vals = {out_vals}
        out_rows, out_cols = {out_rows}, {out_cols}
        out_shape = {out_shape}
        formulas = {formulas}
        winner_idx = {winner_idx}

        def fmt_num(v):
            f = float(v)
            if abs(f - round(f)) < 1e-9:
                return str(int(round(f)))
            return f"{{f:.3g}}"

        title = Text(f"np.{{op_name}} - How it is computed", font_size=36, color=YELLOW).to_edge(UP, buff=0.3)
        axis_txt = Text(axis_hint, font_size=24, color=ORANGE).next_to(title, DOWN, buff=0.15)

        cell = min(0.78, 3.2 / max(cols, 1), 2.2 / max(rows, 1))
        in_cells = VGroup()
        for i in range(rows * cols):
            sq = Square(side_length=cell, color=BLUE, fill_opacity=0.23, stroke_width=2.2)
            num = Text(fmt_num(flat_vals[i]), font_size=max(14, int(26 * cell)), color=WHITE).move_to(sq.get_center())
            in_cells.add(VGroup(sq, num))
        in_cells.arrange_in_grid(rows=rows, cols=cols, buff=0.06).move_to(LEFT * 3.4 + DOWN * 0.15)
        in_lbl = Text(f"A shape: {{in_shape}}", font_size=24, color=BLUE_C).next_to(in_cells, DOWN, buff=0.2)

        out_cell = min(0.68, 2.4 / max(out_cols, 1), 2.2 / max(out_rows, 1))
        out_cells = VGroup()
        out_text = VGroup()
        for i in range(max(1, len(out_vals))):
            sq = Square(side_length=out_cell, color=GREEN, fill_opacity=0.2, stroke_width=2.2)
            txt = Text("?", font_size=max(14, int(24 * out_cell)), color=GREEN)
            txt.move_to(sq.get_center())
            out_cells.add(VGroup(sq, txt))
            out_text.add(txt)
        out_cells.arrange_in_grid(rows=out_rows, cols=out_cols, buff=0.08).move_to(RIGHT * 3.4 + DOWN * 0.15)
        out_lbl = Text(f"out shape: {{out_shape}}", font_size=24, color=GREEN).next_to(out_cells, DOWN, buff=0.2)

        arrow = Text("->", font_size=44, color=WHITE).move_to((in_cells.get_right() + out_cells.get_left()) / 2)
        formula_box = RoundedRectangle(corner_radius=0.12, width=12.2, height=1.1, color=GRAY_B, fill_opacity=0.08)
        formula_box.to_edge(DOWN, buff=0.22)
        formula_txt = Text("", font_size=22, color=WHITE).move_to(formula_box.get_center())

        self.play(FadeIn(title), FadeIn(axis_txt))
        self.play(FadeIn(in_cells), FadeIn(in_lbl), FadeIn(out_cells), FadeIn(out_lbl), FadeIn(arrow))
        self.play(FadeIn(formula_box))

        for i, g in enumerate(groups):
            targets = [in_cells[j][0] for j in g]
            self.play(*[t.animate.set_fill(YELLOW, opacity=0.45).set_color(YELLOW) for t in targets], run_time=0.4)

            if winner_idx[i] >= 0:
                win = in_cells[winner_idx[i]][0]
                self.play(win.animate.set_fill(RED, opacity=0.6).set_color(RED), run_time=0.25)

            next_formula = Text(formulas[i], font_size=22, color=WHITE).move_to(formula_box.get_center())
            if i == 0:
                self.play(Write(next_formula), run_time=0.5)
            else:
                self.play(ReplacementTransform(formula_txt, next_formula), run_time=0.45)
            formula_txt = next_formula

            out_num = Text(fmt_num(out_vals[i]), font_size=max(14, int(24 * out_cell)), color=GREEN).move_to(out_cells[i][0].get_center())
            self.play(Transform(out_text[i], out_num), run_time=0.4)

            self.play(*[t.animate.set_fill(BLUE_E, opacity=0.23).set_color(BLUE) for t in targets], run_time=0.28)

        self.wait(1.0)
'''


def argextreme_scene(
    A: np.ndarray,
    idx: int,
    value: float,
    op_name: str,
) -> str:
    """Return Python source for argmin/argmax visualization."""
    shape = tuple(np.asarray(A).shape)
    rows, cols = (shape if len(shape) == 2 else (1, shape[0]))
    flat_values = np.asarray(A).reshape(-1).tolist()

    return f'''from manim import *


class ArgExtremeScene(Scene):
    def construct(self):
        shape = {shape}
        rows, cols = {rows}, {cols}
        idx = {int(idx)}
        value = {float(value):g}
        vals = {flat_values}
        op_name = "{op_name}"

        title = Text(f"np.{{op_name}}", font_size=40, color=YELLOW).to_edge(UP, buff=0.35)
        cell = min(0.62, 2.8 / max(cols, 1), 2.0 / max(rows, 1))
        cells = VGroup()
        for i in range(rows * cols):
            sq = Square(side_length=cell, color=BLUE, fill_opacity=0.2, stroke_width=2)
            txt = Text(f"{{vals[i]:g}}", font_size=14, color=WHITE).move_to(sq.get_center())
            cells.add(VGroup(sq, txt))
        cells.arrange_in_grid(rows=rows, cols=cols, buff=0.05).move_to(LEFT * 2.8 + DOWN * 0.1)
        sel = cells[idx]

        out = RoundedRectangle(corner_radius=0.12, width=4.2, height=1.8, color=GREEN, fill_opacity=0.2).move_to(RIGHT * 3.1)
        out_txt = Text(f"index={{idx}}\\\\nvalue={{value:g}}", font_size=24, color=GREEN).move_to(out.get_center())
        arrow = Text("->", font_size=44, color=WHITE).move_to(ORIGIN)

        self.play(FadeIn(title))
        self.play(FadeIn(cells), FadeIn(arrow), FadeIn(out))
        self.play(sel.animate.set_color(YELLOW), run_time=0.7)
        self.play(TransformFromCopy(sel, out_txt), run_time=0.9)
        self.wait(1.0)
'''

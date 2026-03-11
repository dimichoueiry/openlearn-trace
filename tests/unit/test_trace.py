from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

import openlearn_trace as olt
import openlearn_trace.numpy as tnp
from openlearn_trace._launch import launch_scene
from openlearn_trace._scene import (
    add_mismatch_scene,
    add_scene,
    arange_scene,
    array_scene,
    choice_scene,
    compare_scene,
    concatenate_scene,
    diag_scene,
    dot_scene,
    empty_scene,
    eye_scene,
    expand_dims_scene,
    flatten_scene,
    full_scene,
    getitem_scene,
    linspace_scene,
    mismatch_scene,
    ones_scene,
    permutation_scene,
    rand_scene,
    randint_scene,
    randn_scene,
    reduction_scene,
    reshape_mismatch_scene,
    reshape_scene,
    argextreme_scene,
    shuffle_scene,
    squeeze_scene,
    split_scene,
    success_scene,
    transpose_scene,
    unary_vectorized_scene,
    where_scene,
    zeros_scene,
)


class TestMatmulBehaviour:
    def test_mismatch_raises_value_error(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("output/scenes/trace/MatmulMismatchScene.py"))
        A = np.ones((2, 3))
        B = np.ones((2, 3))

        with pytest.raises(ValueError) as exc:
            olt.matmul(A, B)

        msg = str(exc.value)
        assert "matmul: A(2x3) @ B(2x3) failed" in msg
        assert "inner dims don't match: 3 != 2" in msg

    def test_error_mentions_bt_tip(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("output/scenes/trace/MatmulMismatchScene.py"))
        with pytest.raises(ValueError) as exc:
            olt.matmul(np.ones((2, 3)), np.ones((2, 3)))
        assert "Try B.T (shape 3x2)" in str(exc.value)

    def test_error_mentions_visualization_path(self, monkeypatch):
        fake_path = Path("output/scenes/trace/MatmulMismatchScene.py")
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: fake_path)
        with pytest.raises(ValueError) as exc:
            olt.matmul(np.ones((2, 3)), np.ones((2, 3)))
        assert f"Visualization: {fake_path}" in str(exc.value)

    def test_success_returns_correct_ndarray(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        A = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)
        B = np.array([[1, 4], [2, 5], [3, 6]], dtype=float)

        result = olt.matmul(A, B)
        assert isinstance(result, np.ndarray)
        np.testing.assert_allclose(result, A @ B)

    def test_result_values_match_numpy(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        A = np.array([[2, 1], [0, -1]], dtype=float)
        B = np.array([[3, 4], [5, 6]], dtype=float)
        np.testing.assert_allclose(olt.matmul(A, B), np.matmul(A, B))

    def test_1d_arrays_raise(self):
        with pytest.raises(ValueError, match="requires 2-D arrays"):
            olt.matmul(np.array([1, 2, 3]), np.array([1, 2, 3]))

    def test_square_matrices_work(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        A = np.array([[1, 2], [3, 4]], dtype=float)
        B = np.array([[5, 6], [7, 8]], dtype=float)
        np.testing.assert_allclose(olt.matmul(A, B), np.array([[19, 22], [43, 50]], dtype=float))


class TestMismatchScene:
    def test_is_valid_python(self):
        code = mismatch_scene(np.ones((2, 3)), np.ones((2, 3)))
        ast.parse(code)

    def test_contains_scene_class(self):
        code = mismatch_scene(np.ones((2, 3)), np.ones((2, 3)))
        assert "class MatmulMismatchScene(Scene):" in code

    def test_contains_shape_strings(self):
        code = mismatch_scene(np.ones((2, 3)), np.ones((2, 3)))
        assert "A_ROWS, A_COLS = 2, 3" in code
        assert "B_ROWS, B_COLS = 2, 3" in code

    def test_contains_neq_indicator(self):
        code = mismatch_scene(np.ones((2, 3)), np.ones((2, 3)))
        assert "neq" in code or "\\neq" in code

    def test_fits_true_when_transpose_matches(self):
        code = mismatch_scene(np.ones((2, 3)), np.ones((2, 3)))
        assert "FITS = True" in code

    def test_fits_false_when_transpose_still_fails(self):
        code = mismatch_scene(np.ones((2, 4)), np.ones((2, 3)))
        assert "FITS = False" in code


class TestSuccessScene:
    def test_is_valid_python(self):
        A = np.array([[1, 2], [3, 4]], dtype=float)
        B = np.array([[5, 6], [7, 8]], dtype=float)
        C = A @ B
        ast.parse(success_scene(A, B, C))

    def test_contains_scene_class(self):
        code = success_scene(np.ones((2, 2)), np.ones((2, 2)), np.ones((2, 2)))
        assert "class MatmulScene(Scene):" in code

    def test_contains_dimension_bindings(self):
        code = success_scene(np.ones((3, 3)), np.ones((3, 3)), np.ones((3, 3)))
        assert "M, K, N = 3, 3, 3" in code

    def test_contains_result_shape_string(self):
        code = success_scene(np.ones((2, 3)), np.ones((3, 2)), np.ones((2, 2)))
        assert "Result shape: ({M}x{N})" in code

    def test_contains_inner_dims_text(self):
        code = success_scene(np.ones((2, 3)), np.ones((3, 2)), np.ones((2, 2)))
        assert "inner dims: {K} = {K}" in code


class TestTranspose:
    def test_transpose_returns_expected(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        A = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)
        np.testing.assert_allclose(olt.transpose(A), A.T)

    def test_transpose_rejects_non_2d(self):
        with pytest.raises(ValueError, match="requires a 2-D array"):
            olt.transpose(np.array([1, 2, 3]))

    def test_transpose_scene_valid_python(self):
        A = np.ones((2, 3), dtype=float)
        ast.parse(transpose_scene(A, A.T))

    def test_transpose_scene_has_class_name(self):
        code = transpose_scene(np.ones((2, 3)), np.ones((3, 2)))
        assert "class TransposeScene(Scene):" in code


class TestReshape:
    def test_reshape_returns_expected(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        A = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)
        out = olt.reshape(A, (3, 2))
        np.testing.assert_allclose(out, np.reshape(A, (3, 2)))

    def test_reshape_accepts_int_shape(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        A = np.array([[1, 2], [3, 4]], dtype=float)
        out = olt.reshape(A, 4)
        np.testing.assert_allclose(out, np.reshape(A, 4))

    def test_reshape_accepts_1d_input(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        A = np.array([1, 2, 3, 4, 5, 6], dtype=float)
        out = olt.reshape(A, (3, 2))
        np.testing.assert_allclose(out, np.reshape(A, (3, 2)))

    def test_reshape_raises_with_clear_message(self, monkeypatch):
        fake_path = Path("output/scenes/trace/ReshapeMismatchScene.py")
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: fake_path)
        A = np.ones((2, 3), dtype=float)
        with pytest.raises(ValueError) as exc:
            olt.reshape(A, 3)
        assert "cannot reshape from (2, 3) to (3,)" in str(exc.value)
        assert f"Visualization: {fake_path}" in str(exc.value)

    def test_reshape_scene_valid_python(self):
        A = np.ones((2, 3), dtype=float)
        R = np.reshape(A, (3, 2))
        ast.parse(reshape_scene(A, (3, 2), R))

    def test_reshape_scene_has_class_name(self):
        A = np.ones((2, 3), dtype=float)
        R = np.reshape(A, (3, 2))
        code = reshape_scene(A, (3, 2), R)
        assert "class ReshapeScene(Scene):" in code

    def test_reshape_mismatch_scene_valid_python(self):
        A = np.ones((2, 3), dtype=float)
        ast.parse(reshape_mismatch_scene(A, (3,)))

    def test_reshape_mismatch_scene_has_class_name(self):
        A = np.ones((2, 3), dtype=float)
        code = reshape_mismatch_scene(A, (3,))
        assert "class ReshapeMismatchScene(Scene):" in code


class TestConcatenate:
    def test_concatenate_axis0_returns_expected(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        A = np.ones((2, 3), dtype=float)
        B = np.zeros((1, 3), dtype=float)
        out = olt.concatenate([A, B], axis=0)
        np.testing.assert_allclose(out, np.concatenate([A, B], axis=0))

    def test_concatenate_axis1_returns_expected(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        A = np.ones((2, 2), dtype=float)
        B = np.zeros((2, 1), dtype=float)
        out = olt.concatenate([A, B], axis=1)
        np.testing.assert_allclose(out, np.concatenate([A, B], axis=1))

    def test_concatenate_rejects_too_few_arrays(self):
        with pytest.raises(ValueError, match="at least two arrays"):
            olt.concatenate([np.ones((2, 2))], axis=0)

    def test_concatenate_rejects_non_2d(self):
        with pytest.raises(ValueError, match="only 2-D arrays"):
            olt.concatenate([np.ones((2, 2)), np.ones((2, 2, 1))], axis=0)

    def test_concatenate_rejects_axis_out_of_scope(self):
        with pytest.raises(ValueError, match="axis=0 or axis=1"):
            olt.concatenate([np.ones((2, 2)), np.ones((2, 2))], axis=2)

    def test_concatenate_raises_clear_shape_message(self):
        with pytest.raises(ValueError) as exc:
            olt.concatenate([np.ones((2, 3)), np.ones((4, 2))], axis=0)
        assert "all non-concatenation dimensions must match" in str(exc.value)

    def test_concatenate_scene_valid_python(self):
        arrays = [np.ones((2, 3), dtype=float), np.zeros((1, 3), dtype=float)]
        out = np.concatenate(arrays, axis=0)
        ast.parse(concatenate_scene(arrays, 0, out))

    def test_concatenate_scene_has_class_name(self):
        arrays = [np.ones((2, 3), dtype=float), np.zeros((1, 3), dtype=float)]
        out = np.concatenate(arrays, axis=0)
        code = concatenate_scene(arrays, 0, out)
        assert "class ConcatenateScene(Scene):" in code


class TestStackSplit:
    def test_vstack_returns_expected(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        A = np.ones((2, 3), dtype=float)
        B = np.zeros((1, 3), dtype=float)
        out = olt.vstack([A, B])
        np.testing.assert_allclose(out, np.vstack([A, B]))

    def test_hstack_returns_expected(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        A = np.ones((2, 2), dtype=float)
        B = np.zeros((2, 1), dtype=float)
        out = olt.hstack([A, B])
        np.testing.assert_allclose(out, np.hstack([A, B]))

    def test_split_returns_expected(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        arr = np.arange(10, dtype=float)
        parts = olt.split(arr, 2)
        assert len(parts) == 2
        np.testing.assert_allclose(parts[0], np.array([0, 1, 2, 3, 4], dtype=float))
        np.testing.assert_allclose(parts[1], np.array([5, 6, 7, 8, 9], dtype=float))

    def test_split_scene_valid_python(self):
        arr = np.arange(10, dtype=float)
        parts = np.split(arr, 2)
        ast.parse(split_scene(arr, 2, parts))


class TestReductions:
    def test_reduction_values_match_numpy(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        A = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)
        assert tnp.sum(A) == pytest.approx(np.sum(A))
        assert tnp.mean(A) == pytest.approx(np.mean(A))
        assert tnp.median(A) == pytest.approx(np.median(A))
        assert tnp.std(A) == pytest.approx(np.std(A))
        assert tnp.var(A) == pytest.approx(np.var(A))
        assert tnp.min(A) == pytest.approx(np.min(A))
        assert tnp.max(A) == pytest.approx(np.max(A))

    def test_sum_axis_values(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        A = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)
        np.testing.assert_allclose(tnp.sum(A, axis=0), np.array([5, 7, 9], dtype=float))
        np.testing.assert_allclose(tnp.sum(A, axis=1), np.array([6, 15], dtype=float))

    def test_argmin_argmax_values(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        A = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)
        assert tnp.argmin(A) == int(np.argmin(A))
        assert tnp.argmax(A) == int(np.argmax(A))

    def test_reduction_scene_valid_python(self):
        A = np.array([[1, 2], [3, 4]], dtype=float)
        ast.parse(reduction_scene(A, np.sum(A, axis=0), "sum", 0))
        ast.parse(reduction_scene(A, float(np.mean(A)), "mean", None))

    def test_argextreme_scene_valid_python(self):
        A = np.array([[1, 2], [3, 4]], dtype=float)
        ast.parse(argextreme_scene(A, 3, 4.0, "argmax"))


class TestDot:
    def test_dot_returns_scalar(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        out = olt.dot(np.array([1, 2, 3]), np.array([4, 5, 6]))
        assert out == pytest.approx(32.0)

    def test_dot_rejects_non_1d(self):
        with pytest.raises(ValueError, match="supports 1-D vectors"):
            olt.dot(np.ones((2, 2)), np.ones((2, 2)))

    def test_dot_rejects_length_mismatch(self):
        with pytest.raises(ValueError, match="same length"):
            olt.dot(np.array([1, 2]), np.array([1, 2, 3]))

    def test_dot_scene_valid_python(self):
        code = dot_scene(np.array([1, 2]), np.array([3, 4]), 11.0)
        ast.parse(code)


class TestAdd:
    def test_add_returns_expected(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        A = np.array([[1, 2], [3, 4]], dtype=float)
        B = np.array([[5, 6], [7, 8]], dtype=float)
        np.testing.assert_allclose(olt.add(A, B), A + B)

    def test_add_rejects_non_2d(self):
        with pytest.raises(ValueError, match="only 2-D arrays"):
            olt.add(np.array([1, 2]), np.array([3, 4]))

    def test_add_mismatch_launches_and_raises(self, monkeypatch):
        fake_path = Path("output/scenes/trace/AddMismatchScene.py")
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: fake_path)
        with pytest.raises(ValueError) as exc:
            olt.add(np.ones((2, 2)), np.ones((2, 3)))
        assert "shape mismatch" in str(exc.value)
        assert f"Visualization: {fake_path}" in str(exc.value)

    def test_add_scene_valid_python(self):
        A = np.ones((2, 2), dtype=float)
        B = np.ones((2, 2), dtype=float)
        C = A + B
        ast.parse(add_scene(A, B, C))

    def test_add_mismatch_scene_valid_python(self):
        ast.parse(add_mismatch_scene(np.ones((2, 2)), np.ones((2, 3))))


class TestVectorizedUnary:
    def test_sin_matches_numpy(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        A = np.array([[0.0, 1.0]], dtype=float)
        np.testing.assert_allclose(olt.sin(A), np.sin(A))

    def test_exp_matches_numpy(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        A = np.array([[0.0, 1.0]], dtype=float)
        np.testing.assert_allclose(olt.exp(A), np.exp(A))

    def test_log_matches_numpy(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        A = np.array([[1.0, np.e]], dtype=float)
        np.testing.assert_allclose(olt.log(A), np.log(A))

    def test_unary_accepts_1d(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        out = olt.sin(np.array([0.0, 1.0]))
        np.testing.assert_allclose(out, np.array([0.0, np.sin(1.0)]))

    def test_unary_rejects_3d(self):
        with pytest.raises(ValueError, match="supports scalar, 1-D, or 2-D arrays"):
            olt.sin(np.ones((1, 1, 1)))

    def test_unary_scene_valid_python(self):
        A = np.ones((2, 2), dtype=float)
        B = np.sin(A)
        ast.parse(unary_vectorized_scene(A, B, "sin"))

    def test_sqrt_scalar_supported(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        out = olt.sqrt(9)
        assert float(out) == pytest.approx(3.0)


class TestLaunch:
    def test_writes_file_to_trace_dir(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)

        class DummyPopen:
            def __init__(self, *args, **kwargs):
                self.args = args
                self.kwargs = kwargs

        monkeypatch.setattr("subprocess.Popen", DummyPopen)
        path = launch_scene("class X: pass\n", "MatmulScene")

        assert path.exists()
        assert str(path).endswith("output/scenes/trace/MatmulScene.py")

    def test_popen_called_with_render_and_preview(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        called = {}

        class DummyPopen:
            def __init__(self, args, **kwargs):
                called["args"] = args
                called["kwargs"] = kwargs

        monkeypatch.setattr("subprocess.Popen", DummyPopen)
        launch_scene("class X: pass\n", "MatmulScene")

        args = called["args"]
        assert "render" in args
        assert "-p" in args
        assert "-ql" in args

    def test_returns_scene_file_path(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)

        class DummyPopen:
            def __init__(self, *args, **kwargs):
                pass

        monkeypatch.setattr("subprocess.Popen", DummyPopen)
        path = launch_scene("class X: pass\n", "MatmulMismatchScene")
        assert path.name == "MatmulMismatchScene.py"

    def test_non_blocking_via_popen(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        called = {"count": 0}

        class DummyPopen:
            def __init__(self, *args, **kwargs):
                called["count"] += 1

        monkeypatch.setattr("subprocess.Popen", DummyPopen)
        launch_scene("class X: pass\n", "MatmulScene")
        assert called["count"] == 1


class TestNumpyShim:
    def test_matmul_name_routes_to_trace(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        A = tnp.array([[1, 2], [3, 4]])
        B = tnp.array([[5, 6], [7, 8]])
        out = tnp.matmul(A, B)
        np.testing.assert_allclose(np.asarray(out), np.array([[19, 22], [43, 50]]))

    def test_reshape_name_routes_to_trace(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        A = tnp.array([[1, 2], [3, 4]])
        out = tnp.reshape(A, (4,))
        np.testing.assert_allclose(np.asarray(out), np.array([1, 2, 3, 4]))

    def test_dot_name_routes_to_trace(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        assert tnp.dot(np.array([1, 2]), np.array([3, 4])) == pytest.approx(11.0)

    def test_add_name_routes_to_trace(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        out = tnp.add(np.array([[1, 2]]), np.array([[3, 4]]))
        np.testing.assert_allclose(np.asarray(out), np.array([[4, 6]]))

    def test_mod_name_routes_to_trace(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        out = tnp.mod(np.array([[5, 7], [9, 11]]), 4)
        np.testing.assert_allclose(np.asarray(out), np.array([[1, 3], [1, 3]]))

    def test_sin_name_routes_to_trace(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        out = tnp.sin(np.array([[0.0, 1.0]]))
        np.testing.assert_allclose(np.asarray(out), np.sin(np.array([[0.0, 1.0]])))

    def test_sqrt_scalar_routes_to_trace(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        out = tnp.sqrt(9)
        assert float(out) == pytest.approx(3.0)

    def test_abs_sqrt_min_max_routes(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        A = tnp.array([[1.0, 4.0], [9.0, 16.0]])
        B = tnp.array([[2.0, 3.0], [8.0, 20.0]])
        np.testing.assert_allclose(np.asarray(tnp.abs(tnp.array([[-1.0, 2.0]]))), np.array([[1.0, 2.0]]))
        np.testing.assert_allclose(np.asarray(tnp.sqrt(A)), np.array([[1.0, 2.0], [3.0, 4.0]]))
        np.testing.assert_allclose(np.asarray(tnp.minimum(A, B)), np.minimum(np.asarray(A), np.asarray(B)))
        np.testing.assert_allclose(np.asarray(tnp.maximum(A, B)), np.maximum(np.asarray(A), np.asarray(B)))

    def test_array_name_routes_to_trace(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        arr = tnp.array([[1, 2]])
        np.testing.assert_allclose(np.asarray(arr), np.array([[1, 2]]))

    def test_zeros_name_routes_to_trace(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        arr = tnp.zeros((1, 2))
        np.testing.assert_allclose(np.asarray(arr), np.zeros((1, 2)))

    def test_ones_name_routes_to_trace(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        arr = tnp.ones((1, 2))
        np.testing.assert_allclose(np.asarray(arr), np.ones((1, 2)))

    def test_full_name_routes_to_trace(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        arr = tnp.full((1, 2), 7)
        np.testing.assert_allclose(np.asarray(arr), np.full((1, 2), 7))

    def test_eye_name_routes_to_trace(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        arr = tnp.eye(3)
        np.testing.assert_allclose(np.asarray(arr), np.eye(3))

    def test_diag_name_routes_to_trace(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        arr = tnp.diag([1, 2, 3])
        np.testing.assert_allclose(np.asarray(arr), np.diag([1, 2, 3]))

    def test_arange_name_routes_to_trace(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        arr = tnp.arange(0, 10, 2)
        np.testing.assert_allclose(np.asarray(arr), np.arange(0, 10, 2))

    def test_linspace_name_routes_to_trace(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        arr = tnp.linspace(0.0, 1.0, 3)
        np.testing.assert_allclose(np.asarray(arr), np.array([0.0, 0.5, 1.0]))

    def test_vstack_hstack_split_routes_to_trace(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        A = tnp.array([[1, 2], [3, 4]])
        B = tnp.array([[5, 6], [7, 8]])
        v = tnp.vstack([A, B])
        h = tnp.hstack([A, B])
        parts = tnp.split(tnp.arange(10), 2)

        np.testing.assert_allclose(np.asarray(v), np.vstack([np.asarray(A), np.asarray(B)]))
        np.testing.assert_allclose(np.asarray(h), np.hstack([np.asarray(A), np.asarray(B)]))
        assert len(parts) == 2
        np.testing.assert_allclose(np.asarray(parts[0]), np.array([0, 1, 2, 3, 4]))
        np.testing.assert_allclose(np.asarray(parts[1]), np.array([5, 6, 7, 8, 9]))

    def test_empty_name_routes_to_trace(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        arr = tnp.empty((2, 2))
        assert np.asarray(arr).shape == (2, 2)

    def test_expand_dims_name_routes_to_trace(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        v = tnp.array([1, 2, 3])
        out = tnp.expand_dims(v, axis=0)
        assert np.asarray(out).shape == (1, 3)

    def test_squeeze_name_routes_to_trace(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        v = tnp.array([[1, 2, 3]])
        out = tnp.squeeze(v)
        assert np.asarray(out).shape == (3,)

    def test_random_randn_routes_to_trace(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        arr = tnp.random.randn(2, 2)
        assert np.asarray(arr).shape == (2, 2)

    def test_random_rand_routes_to_trace(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        arr = tnp.random.rand(3, 2)
        assert np.asarray(arr).shape == (3, 2)
        assert np.all((np.asarray(arr) >= 0.0) & (np.asarray(arr) < 1.0))

    def test_random_randint_routes_to_trace(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        arr = tnp.random.randint(0, 10, size=(2, 3))
        assert np.asarray(arr).shape == (2, 3)
        assert np.all((np.asarray(arr) >= 0) & (np.asarray(arr) < 10))

    def test_random_choice_routes_to_trace(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        arr = tnp.random.choice([1, 2, 3], size=5)
        assert np.asarray(arr).shape == (5,)
        assert set(np.asarray(arr).tolist()).issubset({1, 2, 3})

    def test_random_permutation_routes_to_trace(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        perm = tnp.random.permutation(5)
        assert sorted(np.asarray(perm).tolist()) == [0, 1, 2, 3, 4]

    def test_random_shuffle_routes_to_trace(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        v = tnp.array([1, 2, 3, 4, 5])
        before = np.asarray(v).copy()
        tnp.random.shuffle(v)
        after = np.asarray(v)
        assert sorted(after.tolist()) == sorted(before.tolist())

    def test_random_seed_deterministic(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        tnp.random.seed(42)
        a = np.asarray(tnp.random.rand(3))
        tnp.random.seed(42)
        b = np.asarray(tnp.random.rand(3))
        np.testing.assert_allclose(a, b)

    def test_unwrapped_name_falls_back_to_numpy(self):
        out = tnp.mean(np.array([1.0, 2.0, 3.0]))
        assert out == pytest.approx(2.0)

    def test_array_constructor_matches_numpy(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        arr = tnp.array([[1, 2], [3, 4]])
        assert hasattr(arr, "__array__")
        assert np.asarray(arr).shape == (2, 2)


class TestCreationOps:
    def test_array_returns_numpy_array(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        arr = olt.array([[1, 2, 3], [4, 5, 6]])
        assert isinstance(arr, np.ndarray)
        assert arr.shape == (2, 3)

    def test_zeros_returns_expected(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        arr = olt.zeros((2, 3))
        np.testing.assert_allclose(arr, np.zeros((2, 3)))

    def test_linspace_returns_expected(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        arr = olt.linspace(0.0, 1.0, 5)
        np.testing.assert_allclose(arr, np.linspace(0.0, 1.0, 5))

    def test_ones_returns_expected(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        arr = olt.ones((2, 3))
        np.testing.assert_allclose(arr, np.ones((2, 3)))

    def test_full_returns_expected(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        arr = olt.full((2, 3), 7)
        np.testing.assert_allclose(arr, np.full((2, 3), 7))

    def test_eye_returns_expected(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        arr = olt.eye(3)
        np.testing.assert_allclose(arr, np.eye(3))

    def test_diag_returns_expected(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        arr = olt.diag([1, 2, 3])
        np.testing.assert_allclose(arr, np.diag([1, 2, 3]))

    def test_arange_returns_expected(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        arr = olt.arange(0, 10, 2)
        np.testing.assert_allclose(arr, np.arange(0, 10, 2))

    def test_empty_shape(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        arr = olt.empty((2, 2))
        assert arr.shape == (2, 2)

    def test_rand_returns_expected_range(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        arr = olt.rand(3, 2)
        assert arr.shape == (3, 2)
        assert np.all((arr >= 0.0) & (arr < 1.0))

    def test_randint_returns_expected_range(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        arr = olt.randint(0, 10, size=(2, 3))
        assert arr.shape == (2, 3)
        assert np.all((arr >= 0) & (arr < 10))

    def test_choice_returns_expected_values(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        arr = np.asarray(olt.choice([1, 2, 3], size=5))
        assert arr.shape == (5,)
        assert set(arr.tolist()).issubset({1, 2, 3})

    def test_permutation_returns_expected_values(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        arr = np.asarray(olt.permutation(5))
        assert sorted(arr.tolist()) == [0, 1, 2, 3, 4]

    def test_shuffle_in_place(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        arr = np.array([1, 2, 3, 4, 5], dtype=float)
        before = arr.copy()
        out = olt.shuffle(arr)
        assert out is None
        assert sorted(arr.tolist()) == sorted(before.tolist())

    def test_seed_reproducible(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        olt.seed(42)
        a = olt.rand(3)
        olt.seed(42)
        b = olt.rand(3)
        np.testing.assert_allclose(a, b)

    def test_flatten_returns_1d(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        A = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)
        out = olt.flatten(A)
        np.testing.assert_allclose(out, np.array([1, 2, 3, 4, 5, 6], dtype=float))

    def test_ravel_returns_1d(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        A = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)
        out = olt.ravel(A)
        np.testing.assert_allclose(out, np.array([1, 2, 3, 4, 5, 6], dtype=float))

    def test_expand_dims_returns_expected(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        v = np.array([1, 2, 3], dtype=float)
        out = olt.expand_dims(v, axis=0)
        np.testing.assert_allclose(out, np.array([[1, 2, 3]], dtype=float))

    def test_squeeze_returns_expected(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        E = np.array([[1, 2, 3]], dtype=float)
        out = olt.squeeze(E)
        np.testing.assert_allclose(out, np.array([1, 2, 3], dtype=float))

    def test_randn_shape(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        arr = olt.randn(2, 3)
        assert arr.shape == (2, 3)

    def test_array_scene_valid_python(self):
        ast.parse(array_scene(np.array([[1, 2], [3, 4]])))

    def test_zeros_scene_valid_python(self):
        arr = np.zeros((2, 2))
        ast.parse(zeros_scene((2, 2), arr))

    def test_ones_scene_valid_python(self):
        arr = np.ones((2, 2))
        ast.parse(ones_scene((2, 2), arr))

    def test_full_scene_valid_python(self):
        arr = np.full((2, 2), 7)
        ast.parse(full_scene((2, 2), 7, arr))

    def test_eye_scene_valid_python(self):
        arr = np.eye(3)
        ast.parse(eye_scene(3, arr))

    def test_diag_scene_valid_python(self):
        vals = np.array([1, 2, 3])
        arr = np.diag(vals)
        ast.parse(diag_scene(vals, arr))

    def test_arange_scene_valid_python(self):
        arr = np.arange(0, 10, 2)
        ast.parse(arange_scene(0, 10, 2, arr.astype(float)))

    def test_linspace_scene_valid_python(self):
        arr = np.linspace(0.0, 1.0, 4)
        ast.parse(linspace_scene(0.0, 1.0, 4, arr))

    def test_empty_scene_valid_python(self):
        arr = np.empty((2, 2))
        ast.parse(empty_scene((2, 2), arr.astype(float)))

    def test_randn_scene_valid_python(self):
        arr = np.random.randn(2, 2)
        ast.parse(randn_scene((2, 2), arr))

    def test_rand_scene_valid_python(self):
        arr = np.random.rand(2, 2)
        ast.parse(rand_scene((2, 2), arr))

    def test_randint_scene_valid_python(self):
        arr = np.random.randint(0, 10, size=(2, 2))
        ast.parse(randint_scene(0, 10, (2, 2), arr))

    def test_choice_scene_valid_python(self):
        arr = np.random.choice([1, 2, 3], size=5)
        ast.parse(choice_scene([1, 2, 3], 5, arr))

    def test_shuffle_scene_valid_python(self):
        before = np.array([1, 2, 3, 4])
        after = before.copy()
        np.random.shuffle(after)
        ast.parse(shuffle_scene(before, after))

    def test_permutation_scene_valid_python(self):
        arr = np.random.permutation(5)
        ast.parse(permutation_scene("5", arr))

    def test_flatten_scene_valid_python(self):
        A = np.array([[1, 2], [3, 4]], dtype=float)
        ast.parse(flatten_scene(A, A.flatten(), "flatten"))

    def test_expand_dims_scene_valid_python(self):
        v = np.array([1, 2, 3], dtype=float)
        out = np.expand_dims(v, axis=0)
        ast.parse(expand_dims_scene(v, 0, out))

    def test_squeeze_scene_valid_python(self):
        E = np.array([[1, 2, 3]], dtype=float)
        out = np.squeeze(E)
        ast.parse(squeeze_scene(E, None, out))

    def test_getitem_scene_valid_python(self):
        A = np.array([[1, 2], [3, 4]])
        ast.parse(getitem_scene(A, (slice(None), 1), A[:, 1]))

    def test_compare_scene_valid_python(self):
        A = np.array([[1, 2], [3, 4]])
        ast.parse(compare_scene(A, ">", "2", A > 2))

    def test_where_scene_valid_python(self):
        cond = np.array([[True, False], [False, True]])
        out = np.where(cond, 1, 0)
        ast.parse(where_scene(cond, 1, 0, out))


class TestTracedArraySyntax:
    def test_examples_from_user(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        A = tnp.array([[1, 2, 3], [4, 5, 6]])

        x = A[0, 1]
        row = A[0]
        col = A[:, 1]
        sub = A[:, 1:]
        mask = A > 2
        filtered = A[A > 2]
        idx = tnp.where(A > 2, 1, 0)

        assert x == 2
        np.testing.assert_allclose(np.asarray(row), np.array([1, 2, 3]))
        np.testing.assert_allclose(np.asarray(col), np.array([2, 5]))
        np.testing.assert_allclose(np.asarray(sub), np.array([[2, 3], [5, 6]]))
        np.testing.assert_array_equal(np.asarray(mask), np.array([[False, False, True], [True, True, True]]))
        np.testing.assert_allclose(np.asarray(filtered), np.array([3, 4, 5, 6]))
        np.testing.assert_allclose(np.asarray(idx), np.array([[0, 0, 1], [1, 1, 1]]))

    def test_shape_ops_from_user(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        A = tnp.array([[1, 2, 3], [4, 5, 6]])

        s = A.shape
        n = A.ndim
        m = A.size
        R = A.reshape(3, 2)
        F = A.flatten()
        Rv = A.ravel()
        T = A.T
        T2 = tnp.transpose(A)
        v = tnp.array([1, 2, 3])
        E = tnp.expand_dims(v, axis=0)
        S = tnp.squeeze(E)

        assert s == (2, 3)
        assert n == 2
        assert m == 6
        np.testing.assert_allclose(np.asarray(R), np.array([[1, 2], [3, 4], [5, 6]]))
        np.testing.assert_allclose(np.asarray(F), np.array([1, 2, 3, 4, 5, 6]))
        np.testing.assert_allclose(np.asarray(Rv), np.array([1, 2, 3, 4, 5, 6]))
        np.testing.assert_allclose(np.asarray(T), np.array([[1, 4], [2, 5], [3, 6]]))
        np.testing.assert_allclose(np.asarray(T2), np.array([[1, 4], [2, 5], [3, 6]]))
        np.testing.assert_allclose(np.asarray(E), np.array([[1, 2, 3]]))
        np.testing.assert_allclose(np.asarray(S), np.array([1, 2, 3]))

    def test_arithmetic_and_ufuncs_from_user(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        A = tnp.array([[1.0, 2.0], [3.0, 4.0]])
        B = tnp.array([[5.0, 6.0], [7.0, 8.0]])

        C = A + B
        D = A - B
        E = A * B
        F = A / B
        P = A ** 2
        M = P % 3

        abs_vals = tnp.abs([-1, -2, 3])
        sq = tnp.sqrt(A)
        ex = tnp.exp(A)
        lg = tnp.log(A)

        mn = tnp.minimum(A, B)
        mx = tnp.maximum(A, B)

        np.testing.assert_allclose(np.asarray(C), np.array([[6.0, 8.0], [10.0, 12.0]]))
        np.testing.assert_allclose(np.asarray(D), np.array([[-4.0, -4.0], [-4.0, -4.0]]))
        np.testing.assert_allclose(np.asarray(E), np.array([[5.0, 12.0], [21.0, 32.0]]))
        np.testing.assert_allclose(np.asarray(F), np.array([[0.2, 2.0 / 6.0], [3.0 / 7.0, 0.5]]))
        np.testing.assert_allclose(np.asarray(P), np.array([[1.0, 4.0], [9.0, 16.0]]))
        np.testing.assert_allclose(np.asarray(M), np.array([[1.0, 1.0], [0.0, 1.0]]))
        np.testing.assert_allclose(np.asarray(abs_vals), np.array([1.0, 2.0, 3.0]))
        np.testing.assert_allclose(np.asarray(sq), np.array([[1.0, np.sqrt(2)], [np.sqrt(3), 2.0]]))
        np.testing.assert_allclose(np.asarray(ex), np.exp(np.array([[1.0, 2.0], [3.0, 4.0]])))
        np.testing.assert_allclose(np.asarray(lg), np.log(np.array([[1.0, 2.0], [3.0, 4.0]])))
        np.testing.assert_allclose(np.asarray(mn), np.minimum(np.asarray(A), np.asarray(B)))
        np.testing.assert_allclose(np.asarray(mx), np.maximum(np.asarray(A), np.asarray(B)))

    def test_reduction_snippet_from_user(self, monkeypatch):
        monkeypatch.setattr("openlearn_trace.launch_scene", lambda *_, **__: Path("unused.py"))
        A = tnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

        s = tnp.sum(A)
        m = tnp.mean(A)
        med = tnp.median(A)
        std = tnp.std(A)
        var = tnp.var(A)
        mn = tnp.min(A)
        mx = tnp.max(A)
        s0 = tnp.sum(A, axis=0)
        s1 = tnp.sum(A, axis=1)
        argmn = tnp.argmin(A)
        argmx = tnp.argmax(A)

        assert s == pytest.approx(21.0)
        assert m == pytest.approx(3.5)
        assert med == pytest.approx(3.5)
        assert std == pytest.approx(np.std(np.asarray(A)))
        assert var == pytest.approx(np.var(np.asarray(A)))
        assert mn == pytest.approx(1.0)
        assert mx == pytest.approx(6.0)
        np.testing.assert_allclose(s0, np.array([5.0, 7.0, 9.0]))
        np.testing.assert_allclose(s1, np.array([6.0, 15.0]))
        assert argmn == 0
        assert argmx == 5

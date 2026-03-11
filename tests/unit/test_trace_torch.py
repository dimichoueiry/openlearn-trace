from __future__ import annotations

import ast
import builtins

import pytest

import openlearn_trace.torch as ttrace
from openlearn_trace.torch.capture import capture_trace
from openlearn_trace.torch.scene import (
    activation_scene,
    architecture_scene,
    conv2d_scene,
    flatten_scene,
    pool2d_scene,
    scene_for_event,
)
from openlearn_trace.torch.types import TraceEvent, TraceRun


class TestTorchScenes:
    def test_architecture_scene_valid_python(self):
        run = TraceRun(
            model_name="TinyCNN",
            input_shapes=[(1, 1, 28, 28)],
            events=[
                TraceEvent(
                    name="conv1",
                    op_type="Conv2d",
                    input_shapes=[(1, 1, 28, 28)],
                    output_shapes=[(1, 8, 26, 26)],
                ),
                TraceEvent(
                    name="relu1",
                    op_type="ReLU",
                    input_shapes=[(1, 8, 26, 26)],
                    output_shapes=[(1, 8, 26, 26)],
                ),
            ],
        )
        ast.parse(architecture_scene(run))

    def test_conv_scene_valid_python(self):
        ev = TraceEvent(
            name="conv1",
            op_type="Conv2d",
            input_shapes=[(1, 3, 8, 8)],
            output_shapes=[(1, 8, 6, 6)],
            params={"kernel_size": (3, 3), "stride": (1, 1), "padding": (0, 0)},
            input_preview=[[1, 2, 0], [0, 1, 2], [3, 1, 0]],
        )
        code = conv2d_scene(ev)
        ast.parse(code)
        assert "TorchConv2dScene" in code

    def test_pool_scene_valid_python(self):
        ev = TraceEvent(
            name="pool1",
            op_type="MaxPool2d",
            input_shapes=[(1, 8, 8, 8)],
            output_shapes=[(1, 8, 4, 4)],
            params={"kernel_size": (2, 2), "stride": (2, 2)},
            input_preview=[[1, 2, 0, 3], [4, 1, 2, 2], [1, 1, 0, 2], [0, 3, 2, 1]],
        )
        code = pool2d_scene(ev)
        ast.parse(code)
        assert "TorchPool2dScene" in code

    def test_activation_scene_valid_python(self):
        ev = TraceEvent(
            name="relu",
            op_type="ReLU",
            input_shapes=[(1, 8)],
            output_shapes=[(1, 8)],
            input_preview=[[-2, -1, 0, 1, 2]],
        )
        code = activation_scene(ev)
        ast.parse(code)
        assert "TorchActivationScene" in code

    def test_flatten_scene_valid_python(self):
        ev = TraceEvent(
            name="flat",
            op_type="Flatten",
            input_shapes=[(1, 8, 4, 4)],
            output_shapes=[(1, 128)],
            input_preview=[[1, 2, 3], [4, 5, 6]],
        )
        code = flatten_scene(ev)
        ast.parse(code)
        assert "TorchFlattenScene" in code

    def test_scene_dispatch(self):
        ev = TraceEvent(name="conv", op_type="Conv2d", input_shapes=[], output_shapes=[])
        resolved = scene_for_event(ev)
        assert resolved is not None
        assert resolved[1] == "TorchConv2dScene"

    def test_scene_dispatch_supports_gelu(self):
        ev = TraceEvent(name="gelu", op_type="GELU", input_shapes=[], output_shapes=[])
        resolved = scene_for_event(ev)
        assert resolved is not None
        assert resolved[1] == "TorchActivationScene"


class TestTorchAPI:
    def test_trace_model_raises_if_torch_missing(self):
        orig_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "torch":
                raise ModuleNotFoundError("No module named 'torch'")
            return orig_import(name, *args, **kwargs)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(builtins, "__import__", fake_import)
            with pytest.raises(ModuleNotFoundError, match="requires PyTorch"):
                capture_trace(object(), object())

    def test_render_trace_run_dispatches_supported_ops(self, monkeypatch):
        launched: list[str] = []
        monkeypatch.setattr("openlearn_trace.torch.launch_scene", lambda code, scene_class, **kwargs: launched.append(scene_class))

        run = TraceRun(
            model_name="Tiny",
            input_shapes=[(1, 1, 8, 8)],
            events=[
                TraceEvent(name="conv", op_type="Conv2d", input_shapes=[], output_shapes=[]),
                TraceEvent(name="relu", op_type="ReLU", input_shapes=[], output_shapes=[]),
                TraceEvent(name="noop", op_type="BatchNorm2d", input_shapes=[], output_shapes=[]),
            ],
        )

        ttrace.render_trace_run(run, max_ops=10, blocking=False)
        assert "TorchArchitectureScene" in launched
        assert "TorchConv2dScene" in launched
        assert "TorchActivationScene" in launched

    def test_render_op_renders_targeted_sigmoid(self, monkeypatch):
        launched: list[str] = []
        monkeypatch.setattr("openlearn_trace.torch.launch_scene", lambda code, scene_class, **kwargs: launched.append(scene_class))
        run = TraceRun(
            model_name="Tiny",
            input_shapes=[(1, 1, 8, 8)],
            events=[
                TraceEvent(name="conv", op_type="Conv2d", input_shapes=[], output_shapes=[]),
                TraceEvent(name="sig", op_type="Sigmoid", input_shapes=[], output_shapes=[]),
            ],
        )
        ok = ttrace.render_op(run, "Sigmoid", blocking=False)
        assert ok is True
        assert launched == ["TorchActivationScene"]

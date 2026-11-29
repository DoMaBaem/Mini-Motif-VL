import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from data.teacher import Teacher


class TeacherMemoryRecovery(unittest.TestCase):
    def test_retry_preserves_inputs_and_removes_hooks(self):
        class Inputs(dict):
            def to(self, device):
                return self

        inputs = Inputs(input_ids=torch.tensor([[10]]))
        layer = torch.nn.Identity()
        layers = torch.nn.ModuleList([layer])
        layers.cpu = Mock()
        layers.cuda = Mock()
        layer.cuda = Mock()
        layer.cpu = Mock()
        options = []
        def generate(**kwargs):
            options.append(kwargs)
            if len(options) == 1:
                raise torch.cuda.OutOfMemoryError("fixture")
            layer(torch.tensor([1]))
            layers.cpu.assert_called_once()
            layer.cuda.assert_called_once()
            layer.cpu.assert_called_once()
            return torch.tensor([[10, 2]])

        teacher = Teacher.__new__(Teacher)
        teacher.stops = [2]
        teacher.processor = Mock()
        teacher.processor.apply_chat_template.return_value = inputs
        teacher.processor.batch_decode.return_value = ["answer"]
        teacher.model = SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(layers=layers)),
                                        generate=generate)
        self.assertEqual(teacher.answer(None, "prompt"), ("answer", 1, True))
        self.assertIs(options[0]["input_ids"], options[1]["input_ids"])
        self.assertEqual(options[0], options[1])
        layer.cuda.reset_mock()
        layer.cpu.reset_mock()
        layer(torch.tensor([1]))
        layer.cuda.assert_not_called()
        layer.cpu.assert_not_called()

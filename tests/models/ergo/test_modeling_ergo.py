# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Testing suite for the PyTorch Ergo model."""

import tempfile
import unittest
from unittest.mock import patch

from parameterized import parameterized

from transformers import is_torch_available
from transformers.testing_utils import (
    is_fsdp_test,
    require_accelerate,
    require_torch,
    require_torch_greater_or_equal,
    torch_device,
)

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester
from ...distributed_testing_utils import _get_rank_device, run_distributed
from ...unittest_compat import UnittestCompatMixin


if is_torch_available():
    import torch

    from transformers import ErgoConfig, ErgoForCausalLM, ErgoModel
    from transformers.distributed import DistributedConfig


def _test_fsdp2_mixed_dtype_training(rank, checkpoint_dir, input_ids, skip_logits=False):
    device = _get_rank_device(rank)
    input_ids = input_ids.to(device)
    reference = ErgoForCausalLM.from_pretrained(checkpoint_dir, dtype=torch.bfloat16, attn_implementation="sdpa").to(
        device
    )
    model = ErgoForCausalLM.from_pretrained(
        checkpoint_dir,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        distributed_config=DistributedConfig(fsdp_size=2, fsdp_cpu_offload=False),
    )
    reference.train()
    model.train()
    expected = reference(input_ids, labels=input_ids, use_cache=False)
    actual = model(input_ids, labels=input_ids, use_cache=False, skip_logits=skip_logits)
    if skip_logits:
        assert actual.logits is None
    torch.testing.assert_close(actual.loss, expected.loss)
    expected.loss.backward()
    actual.loss.backward()
    reference_parameters = dict(reference.named_parameters())
    for name, parameter in model.named_parameters():
        expected_parameter = reference_parameters[name]
        assert parameter.dtype == expected_parameter.dtype, name
        actual_gradient = parameter.grad.full_tensor()
        if skip_logits:
            # Use the same norm bound as the unsharded loss test: BF16 rounding can amplify near-zero relative errors.
            reference_gradient = expected_parameter.grad.float()
            difference = actual_gradient.float() - reference_gradient
            assert torch.isfinite(actual_gradient).all(), name
            assert difference.norm() <= 0.005 * reference_gradient.norm() + 1e-7, name
        else:
            torch.testing.assert_close(actual_gradient, expected_parameter.grad, rtol=2e-2, atol=1e-5)


class ErgoModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = ErgoModel

    small_config_overrides = {
        "hidden_size": 64,
        "num_attention_heads": 4,
        "first_dense_intermediate_size": 48,
        "shared_intermediate_size": 24,
        "moe_intermediate_size": 64,  # DeepGEMM requires a multiple of 64 for the down projection's input.
        # The first layer attends to a window and has a dense MLP, the second one attends to the whole context and has
        # experts
        "global_attention_every_n_layers": 2,
    }


@require_torch
class ErgoModelTest(CausalLMModelTest, UnittestCompatMixin):
    model_tester_class = ErgoModelTester
    model_split_percents = [0.5, 0.85, 0.9]  # it tries to offload everything with the default value

    @unittest.skip("Ergo introduced its forward API with the `cache` argument.")
    def test_bc_cache_name_forward(self):
        pass

    def test_reverse_loading_mapping(self, check_keys_were_modified=True):
        # Checkpoints have no base model prefix, so the names of the base model alone are not all mapped back
        super().test_reverse_loading_mapping(check_keys_were_modified, skip_base_model=True)

    def test_residual_stream_stays_in_float32(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        with tempfile.TemporaryDirectory() as checkpoint_dir:
            model = ErgoForCausalLM(config)
            expected_router_weight = model.model.layers[1].mlp.gate.linear.weight.detach().to(torch_device)
            model.save_pretrained(checkpoint_dir)
            model = ErgoForCausalLM.from_pretrained(checkpoint_dir, dtype=torch.bfloat16).to(torch_device).eval()

        torch.testing.assert_close(
            model.model.layers[1].mlp.gate.linear.weight, expected_router_weight, rtol=0, atol=0
        )
        self.assertEqual(model.model.layers[1].mlp.experts.up_proj.dtype, torch.bfloat16)
        with torch.no_grad():
            outputs = model(**inputs_dict, output_hidden_states=True)
        self.assertEqual({hidden_states.dtype for hidden_states in outputs.hidden_states}, {torch.float32})
        self.assertEqual(outputs.logits.dtype, torch.float32)

    @parameterized.expand([("default", False), ("short", True)])
    @require_torch_greater_or_equal("2.14")
    def test_chunked_loss_and_gradients(self, _, short):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        if short:
            inputs_dict = {name: value[:1, :2] for name, value in inputs_dict.items()}
        with tempfile.TemporaryDirectory() as checkpoint_dir:
            model = ErgoForCausalLM(config)
            # Exercise gradients through the decoder, rather than zero-initialized residual gates.
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    if "residual_gate" in name:
                        parameter.fill_(0.5)
            model.save_pretrained(checkpoint_dir)
            model = (
                ErgoForCausalLM.from_pretrained(checkpoint_dir, dtype=torch.bfloat16, attn_implementation="sdpa")
                .to(torch_device)
                .train()
            )

        labels = inputs_dict["input_ids"].clone()
        labels[:, ::3] = -100
        for trainable_head in (False, True):
            model.lm_head.requires_grad_(trainable_head)
            for explicit_shift in (False, True):
                with self.subTest(trainable_head=trainable_head, explicit_shift=explicit_shift):
                    loss_kwargs = {}
                    if explicit_shift:
                        shifted = torch.nn.functional.pad(labels, (0, 1), value=-100)[..., 1:].contiguous()
                        loss_kwargs = {"shift_labels": shifted, "num_items_in_batch": (shifted != -100).sum() * 2}
                    model.zero_grad(set_to_none=True)
                    expected = model(**inputs_dict, labels=labels, use_cache=False, **loss_kwargs)
                    expected.loss.backward()
                    gradients = {
                        name: parameter.grad.detach().clone()
                        for name, parameter in model.named_parameters()
                        if parameter.grad is not None
                    }
                    model.zero_grad(set_to_none=True)
                    actual = model(**inputs_dict, labels=labels, use_cache=False, skip_logits=True, **loss_kwargs)
                    self.assertIsNone(actual.logits)
                    torch.testing.assert_close(actual.loss, expected.loss, rtol=0, atol=2e-5)
                    actual.loss.backward()
                    for name, parameter in model.named_parameters():
                        if name in gradients:
                            reference = gradients[name].float()
                            difference = parameter.grad.float() - reference
                            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                            self.assertLessEqual(
                                difference.norm().item(), 0.005 * reference.norm().item() + 1e-7, name
                            )

        ignored = torch.full_like(labels, -100)
        for denominator in (None, 7):
            for skip_logits in (False, True):
                model.zero_grad(set_to_none=True)
                loss = model(
                    **inputs_dict,
                    labels=ignored,
                    use_cache=False,
                    skip_logits=skip_logits,
                    num_items_in_batch=denominator,
                ).loss
                self.assertTrue(torch.isnan(loss) if denominator is None else loss == 0)
                loss.backward()
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        self.assertEqual(torch.count_nonzero(parameter.grad), 0)

    @require_torch_greater_or_equal("2.14")
    def test_chunked_loss_retained_graph(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = ErgoForCausalLM(config).to(torch_device).train()
        loss = model(**inputs_dict, labels=inputs_dict["input_ids"], use_cache=False, skip_logits=True).loss
        gradient = torch.autograd.grad(loss, model.lm_head.weight, retain_graph=True)[0]
        scaled_gradient = torch.autograd.grad(2 * loss, model.lm_head.weight)[0]
        self.assertGreater(torch.count_nonzero(gradient), 0)
        torch.testing.assert_close(scaled_gradient, 2 * gradient)

    @require_accelerate
    @require_torch_greater_or_equal("2.14")
    def test_trainer_loss_only_contracts(self):
        from transformers import Trainer, TrainingArguments

        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = ErgoForCausalLM(config).to(torch_device).train()
        inputs = {**inputs, "labels": inputs["input_ids"].clone(), "use_cache": False}
        with tempfile.TemporaryDirectory() as root:
            trainer = Trainer(model=model, args=TrainingArguments(output_dir=root, report_to="none"))
            original = {key: value.clone() if torch.is_tensor(value) else value for key, value in inputs.items()}
            with patch(
                "torch.nn.functional.linear_cross_entropy", wraps=torch.nn.functional.linear_cross_entropy
            ) as op:
                expected = trainer.compute_loss(model, {**inputs, "skip_logits": False})
                op.assert_not_called()
                actual = trainer.compute_loss(model, inputs)
                op.assert_called_once()
                torch.testing.assert_close(actual, expected, rtol=0, atol=2e-5)
                op.reset_mock()
                _, output = trainer.compute_loss(model, inputs, return_outputs=True)
                op.assert_not_called()
                self.assertIsNotNone(output.logits)
                with patch(
                    "torch.nn.functional.linear_cross_entropy", side_effect=RuntimeError("loss failed")
                ) as loss:
                    with self.assertRaisesRegex(RuntimeError, "loss failed"):
                        trainer.compute_loss(model, inputs)
                    self.assertEqual(loss.call_count, 1)
                trainer.args.use_loss_only = False
                trainer.compute_loss(model, inputs)
                op.assert_not_called()
            self.assertEqual(inputs.keys(), original.keys())
            for key, value in original.items():
                if torch.is_tensor(value):
                    torch.testing.assert_close(inputs[key], value, rtol=0, atol=0)
                else:
                    self.assertEqual(inputs[key], value)
            self.assertIsNotNone(model(**inputs).logits)

    @require_torch_greater_or_equal("2.14")
    def test_loss_only_capability_tracks_runtime_and_head(self):
        from transformers.models.ergo import modeling_ergo

        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = ErgoForCausalLM(config)
        self.assertTrue(model.supports_loss_only)
        with patch.object(modeling_ergo, "is_torch_greater_or_equal", return_value=False):
            self.assertFalse(model.supports_loss_only)
        model._tp_size = 2
        self.assertFalse(model.supports_loss_only)
        model._tp_size = 1
        model.is_quantized = True
        self.assertFalse(model.supports_loss_only)
        model.is_quantized = False
        model.loss_function = lambda logits, **kwargs: logits.square().mean()
        self.assertFalse(model.supports_loss_only)
        del model._loss_function
        model.lm_head = torch.nn.Linear(config.hidden_size, config.vocab_size)
        self.assertFalse(model.supports_loss_only)

    @require_accelerate
    @require_torch_greater_or_equal("2.14")
    def test_trainer_loss_only_fallbacks(self):
        from transformers import Trainer, TrainingArguments

        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = ErgoForCausalLM(config).to(torch_device).train()
        inputs = {**inputs, "labels": inputs["input_ids"].clone(), "use_cache": False}
        with (
            tempfile.TemporaryDirectory() as root,
            patch("torch.nn.functional.linear_cross_entropy", wraps=torch.nn.functional.linear_cross_entropy) as op,
        ):
            trainer = Trainer(model=model, args=TrainingArguments(output_dir=root, report_to="none"))
            for method in ("get_tp_size", "get_cp_size", "get_sp_size"):
                with self.subTest(method=method), patch.object(trainer, method, return_value=2):
                    trainer.compute_loss(model, inputs.copy())
                    op.assert_not_called()
            for owner, attribute in ((trainer.args, "use_liger_kernel"), (trainer, "is_deepspeed_enabled")):
                with self.subTest(attribute=attribute), patch.object(owner, attribute, True):
                    trainer.compute_loss(model, inputs.copy())
                    op.assert_not_called()
            for smoother, custom in ((True, False), (False, True)):
                with self.subTest(smoother=smoother, custom=custom):
                    args = TrainingArguments(
                        output_dir=root, report_to="none", label_smoothing_factor=0.1 if smoother else 0
                    )

                    def custom_loss(outputs, labels, **kwargs):
                        self.assertIsNotNone(outputs.logits)
                        return outputs.logits.square().mean()

                    trainer = Trainer(model=model, args=args, compute_loss_func=custom_loss if custom else None)
                    loss = trainer.compute_loss(model, inputs.copy())
                    self.assertTrue(torch.isfinite(loss))
                    op.assert_not_called()

            # A subclass that consumes logits after calling super().forward must retain them.
            class LogitConsumer(ErgoForCausalLM):
                def forward(self, *args, **kwargs):
                    output = super().forward(*args, **kwargs)
                    output.loss = output.loss + output.logits.square().mean()
                    return output

            consumer = LogitConsumer(config).to(torch_device)
            trainer = Trainer(model=consumer, args=TrainingArguments(output_dir=root, report_to="none"))
            self.assertTrue(torch.isfinite(trainer.compute_loss(consumer, inputs)))
            op.assert_not_called()

    @parameterized.expand(["suffix", "positions", "per_sample", "ragged", "empty"])
    @require_torch_greater_or_equal("2.14")
    def test_chunked_loss_selected_targets(self, selection):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        inputs_dict = {name: value[:2] for name, value in inputs_dict.items()}
        model = ErgoForCausalLM(config).to(torch_device).eval()
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if "residual_gate" in name:
                    parameter.fill_(0.5)
        labels = inputs_dict["input_ids"].clone()
        labels[0, 1] = -100
        targets = torch.nn.functional.pad(labels, (0, 1), value=-100)[..., 1:]
        if selection == "suffix":
            selector, selected_targets = 2, targets[:, -2:]
        elif selection == "positions":
            # Reordering and duplicates must retain their target alignment and multiplicity.
            selector = torch.tensor([2, 0, 2], device=torch_device)
            selected_targets = targets[:, selector]
        elif selection == "per_sample":
            selector = torch.tensor([[2, 0], [1, 2]], device=torch_device)
            selected_targets = targets.gather(1, selector)
        elif selection == "ragged":
            selector = torch.zeros_like(labels, dtype=torch.bool)
            selector[0, 0] = True
            selector[1, 1:3] = True
            selected_targets = targets[selector]
        else:
            selector = torch.empty((2, 0), dtype=torch.long, device=torch_device)
            selected_targets = targets[:, :0]

        for trainable_head in (False, True):
            model.lm_head.requires_grad_(trainable_head)
            model.zero_grad(set_to_none=True)
            expected = model(
                **inputs_dict,
                labels=labels,
                use_cache=False,
                logits_to_keep=selector,
                shift_labels=selected_targets.contiguous(),
                num_items_in_batch=11,
            )
            expected.loss.backward()
            gradients = {
                name: parameter.grad.clone()
                for name, parameter in model.named_parameters()
                if parameter.grad is not None
            }
            for explicit_shift in (False, True):
                with self.subTest(trainable_head=trainable_head, explicit_shift=explicit_shift):
                    model.zero_grad(set_to_none=True)
                    kwargs = {"shift_labels": selected_targets} if explicit_shift else {}
                    actual = model(
                        **inputs_dict,
                        labels=labels,
                        use_cache=False,
                        skip_logits=True,
                        logits_to_keep=selector,
                        num_items_in_batch=11,
                        **kwargs,
                    )
                    self.assertIsNone(actual.logits)
                    torch.testing.assert_close(actual.loss, expected.loss, rtol=0, atol=2e-5)
                    actual.loss.backward()
                    for name, parameter in model.named_parameters():
                        if name in gradients:
                            torch.testing.assert_close(parameter.grad, gradients[name], rtol=2e-4, atol=2e-6)
                        else:
                            self.assertIsNone(parameter.grad, name)

    @require_torch_greater_or_equal("2.14")
    def test_chunked_loss_skips_ignored_projection(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = ErgoForCausalLM(config).to(torch_device).train()
        labels = torch.full_like(inputs_dict["input_ids"], -7)
        labels[0, 2] = inputs_dict["input_ids"][0, 2]
        with patch(
            "transformers.models.ergo.modeling_ergo.F.linear_cross_entropy",
            wraps=torch.nn.functional.linear_cross_entropy,
        ) as projection:
            loss = model(**inputs_dict, labels=labels, use_cache=False, skip_logits=True, ignore_index=-7).loss
        self.assertEqual(projection.call_args.args[0].shape[0], 1)
        self.assertEqual(projection.call_args.args[2].tolist(), [labels[0, 2].item()])
        loss.backward()
        self.assertTrue(torch.isfinite(model.lm_head.weight.grad).all())

    @require_torch_greater_or_equal("2.14")
    def test_small_trainable_loss_does_not_retain_precomputed_weight_gradient(self):
        from transformers.models.ergo.modeling_ergo import ErgoLinearWithFP32Output

        torch.manual_seed(0)
        head = ErgoLinearWithFP32Output(128, 1024).to(torch_device)
        hidden = torch.randn(48, 128, device=torch_device, requires_grad=True)
        labels = torch.randint(1024, (48,), device=torch_device)
        expected = torch.nn.functional.cross_entropy(head(hidden), labels, reduction="sum")
        expected_gradients = torch.autograd.grad(expected, (hidden, head.weight))
        actual = head(hidden, labels=labels)
        pending, seen = [actual.grad_fn], set()
        while pending:
            node = pending.pop()
            if node is None or node in seen:
                continue
            seen.add(node)
            self.assertIsNone(getattr(node, "_gw", None))
            pending.extend(parent for parent, _ in node.next_functions)
        actual_gradients = torch.autograd.grad(actual, (hidden, head.weight))
        torch.testing.assert_close(actual, expected)
        for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
            torch.testing.assert_close(actual_gradient, expected_gradient)

    @require_torch_greater_or_equal("2.14")
    def test_chunked_loss_requires_supported_head_and_loss(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = ErgoForCausalLM(config).to(torch_device)
        labels = inputs_dict["input_ids"]
        with self.assertRaisesRegex(ValueError, "requires labels"):
            model(**inputs_dict, skip_logits=True)
        with self.assertRaisesRegex(ValueError, "selected hidden-state"):
            model(**inputs_dict, labels=labels, skip_logits=True, logits_to_keep=1, shift_labels=labels)
        with (
            patch("transformers.models.ergo.modeling_ergo.is_torch_greater_or_equal", return_value=False),
            self.assertRaisesRegex(ImportError, "PyTorch 2.14"),
        ):
            model(**inputs_dict, labels=labels, skip_logits=True)
        model._tp_size = 2
        with self.assertRaisesRegex(ValueError, "without tensor parallelism"):
            model(**inputs_dict, labels=labels, skip_logits=True)
        model._tp_size = None
        model.loss_function = lambda logits, **kwargs: logits.sum()
        self.assertIsNotNone(model(**inputs_dict, labels=labels).logits)
        with self.assertRaisesRegex(ValueError, "default causal"):
            model(**inputs_dict, labels=labels, skip_logits=True)
        del model._loss_function
        model.lm_head = torch.nn.Linear(config.hidden_size, config.vocab_size).to(torch_device)
        with self.assertRaisesRegex(ValueError, "unwrapped output head"):
            model(**inputs_dict, labels=labels, skip_logits=True)

    @require_torch_greater_or_equal("2.14")
    @is_fsdp_test
    def test_fsdp2_chunked_loss(self):
        self._skip_if_mps()
        self._skip_if_single_process_device()
        self._skip_if_insufficient_devices(2)
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        with tempfile.TemporaryDirectory() as checkpoint_dir:
            model = ErgoForCausalLM(config)
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    if "residual_gate" in name:
                        parameter.fill_(0.5)
            model.save_pretrained(checkpoint_dir, save_original_format=False)
            run_distributed(2)(_test_fsdp2_mixed_dtype_training)(checkpoint_dir, inputs_dict["input_ids"].cpu(), True)

    @require_torch_greater_or_equal("2.8")
    @is_fsdp_test
    def test_fsdp2_mixed_dtype_training(self):
        self._skip_if_mps()
        self._skip_if_single_process_device()
        self._skip_if_insufficient_devices(2)
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        with tempfile.TemporaryDirectory() as checkpoint_dir:
            # Isolate FSDP grouping from the original checkpoint format's transposed weights.
            ErgoForCausalLM(config).save_pretrained(checkpoint_dir, save_original_format=False)
            run_distributed(2)(_test_fsdp2_mixed_dtype_training)(checkpoint_dir, inputs_dict["input_ids"].cpu())


@require_torch
class ErgoIntegrationTest(unittest.TestCase):
    def test_sdpa_logits_match_reference_model(self):
        config = ErgoConfig(
            vocab_size=32,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            first_dense_intermediate_size=24,
            shared_intermediate_size=16,
            moe_intermediate_size=8,
            num_experts=4,
            num_experts_per_tok=2,
            moe_routed_scaling_factor=2**0.5,
            sliding_window=4,
            global_attention_every_n_layers=2,
            global_attention_scale=1.5,
            initializer_range=0.25,
            pad_token_id=None,
        )
        model = ErgoForCausalLM(config)
        # Recreate the reference checkpoint independently of the model's initialization and module registration order.
        generator = torch.Generator().manual_seed(0)
        for name, tensor in sorted(model.state_dict().items()):
            tensor.normal_(mean=1.0 if "norm" in name else 0.0, std=config.initializer_range, generator=generator)

        with tempfile.TemporaryDirectory() as checkpoint_dir:
            model.save_pretrained(checkpoint_dir)
            model = ErgoForCausalLM.from_pretrained(checkpoint_dir, dtype=torch.bfloat16, attn_implementation="sdpa")
        model.to(torch_device)
        input_ids = torch.tensor([[27, 20, 16, 8, 9, 1, 2, 0]], device=torch_device)
        with torch.no_grad():
            logits = model(input_ids).logits[0].cpu()

        # The reference model produced these final-token logits in bf16 with the same weights and input IDs.
        expected_logits = torch.tensor(
            [
                2.37302, 0.77111, -0.70923, 1.24813, -0.11512, 1.59470, -1.37151, 2.76350,
                -0.76743, 1.19207, -2.48953, -2.19324, -0.22080, 0.88164, 1.24095, -0.58366,
                3.19297, -0.00008, -1.52792, 1.51696, 2.59393, -1.66312, -1.51730, 2.53036,
                -0.66511, 0.35579, -1.13868, -0.11314, 0.35275, -0.87769, 0.91574, 2.75441,
            ]
        )  # fmt: skip
        atol = 0.02
        torch.testing.assert_close(logits[-1], expected_logits, rtol=0, atol=atol)
        expected_across_positions = torch.tensor(
            [1.33998, 1.13097, 1.67545, 1.44971, 0.07750, 2.00424, 1.21753, 1.59470]
        )
        torch.testing.assert_close(logits[:, 5], expected_across_positions, rtol=0, atol=atol)

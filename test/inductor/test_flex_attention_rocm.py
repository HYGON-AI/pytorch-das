# Owner(s): ["module: inductor"]
"""The policy tests need no accelerator. Check generated code on supported GPUs."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import sympy

import torch
import torch._inductor.lowering
from torch._inductor import config
from torch._inductor.graph import GraphLowering
from torch._inductor.kernel.flex import flex_attention as lowering
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
from torch.testing._internal.common_utils import run_tests, TestCase


def _tensor(shape=(2, 8, 512, 128), dtype=torch.bfloat16, device="cuda:1"):
    return SimpleNamespace(
        get_size=lambda: shape,
        get_device=lambda: torch.device(device),
        get_dtype=lambda: dtype,
    )


class TestFlexROCmPolicy(TestCase):
    def test_device_and_shape_guards(self):
        q = _tensor()
        policy = lowering._rocm_flex_policy
        with (
            config.patch(
                {"rocm.flex_attention_policy": "optimized", "deterministic": False}
            ),
            patch.object(torch.version, "hip", "test"),
            patch.object(torch.cuda, "get_device_properties") as props,
        ):
            props.return_value = SimpleNamespace(gcnArchName="gfx936:sramecc+")
            self.assertEqual(policy(q, q, q, 128, 128), "auto")
            props.assert_called_once_with(torch.device("cuda:1"))
            for other in (
                _tensor((2, 8, 513, 128)),
                _tensor((2, 8, sympy.Symbol("s", integer=True), 128)),
                _tensor((2, 8, 512, 64)),
                _tensor((2, 8, 1048576, 128)),
                _tensor(dtype=torch.float16),
                _tensor(device="cpu"),
            ):
                self.assertEqual(policy(other, other, other, 128, 128), "off")
            grouped = _tensor((2, 2, 512, 128))
            self.assertEqual(policy(q, grouped, grouped, 128, 128), "off")
            self.assertEqual(policy(q, q, q, 64, 128), "off")
            self.assertEqual(policy(q, q, q, 128, 256), "off")
            with config.patch(deterministic=True):
                self.assertEqual(policy(q, q, q, 128, 128), "off")
            with patch.object(torch.version, "hip", None):
                self.assertEqual(policy(q, q, q, 128, 128), "off")
            for arch in ("gfx9360", "gfx9380", "gfx942", "gfx950", ""):
                props.return_value = SimpleNamespace(gcnArchName=arch)
                self.assertEqual(policy(q, q, q, 128, 128), "off")

    def test_shared_default(self):
        from torch._inductor.template_heuristics import triton as heuristics

        q = _tensor()
        self.assertEqual(config.rocm.flex_attention_policy, "auto")
        with (
            config.patch(deterministic=False, max_autotune_flex_search_space="DEFAULT"),
            patch.object(torch.version, "hip", "test"),
            patch.object(torch.cuda, "get_device_properties") as props,
            patch.object(heuristics, "get_default_kpack", return_value=1),
        ):
            policy = lowering._rocm_flex_policy
            for arch in ("gfx936", "gfx938:sramecc+:xnack-"):
                props.return_value = SimpleNamespace(gcnArchName=arch)
                for full in (False, True):
                    with config.patch(max_autotune=full):
                        self.assertEqual(policy(q, q, q, 128, 128), "auto")
                        with config.patch({"rocm.flex_attention_policy": "off"}):
                            self.assertEqual(policy(q, q, q, 128, 128), "off")
                        with config.patch({"rocm.flex_attention_policy": "optimized"}):
                            self.assertEqual(policy(q, q, q, 128, 128), "auto")
                        self._check_candidates(full)

    def _check_candidates(self, full):
        native = object()
        for bwd in (False, True):
            choices = lowering._flex_schedules([native], "auto", {}, backward=bwd)
            self.assertEqual(choices[0], (native, False, 0))
            if bwd:
                self.assertEqual(len(choices), 6 if full else 3)
                self.assertEqual(
                    [c.block_m1 for c, first, depth in choices[1:] if first and depth],
                    [16, 32],
                )
                pinned = lowering._flex_schedules(
                    [native], "auto", {"bwd_BLOCK_M1": 16}, backward=True
                )
                self.assertTrue(all(c.block_m1 == 16 for c, _, _ in pinned[1:]))
            else:
                self.assertEqual(len(choices), 2)
                tile, first, depth = choices[1]
                self.assertEqual((tile.block_m, tile.block_n), (128, 128))
                self.assertEqual((first, depth), (True, 0))

    def test_native_wins_ties_and_slower_candidates(self):
        from unittest.mock import Mock

        from torch._inductor import select_algorithm
        from torch._inductor.template_heuristics import triton as heuristics

        selector = select_algorithm.AlgorithmSelectorCache()
        with (
            config.patch(deterministic=False, autotune_in_subproc=False),
            patch.object(heuristics, "get_default_kpack", return_value=1),
            patch.object(select_algorithm, "create_inputs_key", return_value="test"),
            patch.object(selector, "make_precompile_fn"),
            patch.object(selector, "do_autotuning") as measure,
        ):
            for full in (False, True):
                with config.patch(max_autotune=full):
                    for bwd in (False, True):
                        schedules = lowering._flex_schedules(
                            [object()], "auto", {}, backward=bwd
                        )
                        choices = [Mock() for _ in schedules]
                        for new_time, winner in ((2.0, 0), (1.0, 0), (0.5, 1)):
                            measure.return_value = dict.fromkeys(choices, new_time)
                            measure.return_value[choices[0]] = 1.0
                            _, selected = selector(
                                "flex_attention", choices, [], Mock(), input_gen_fns={}
                            )
                            self.assertIs(selected, choices[winner])

    def test_native_choices_preserved(self):
        from torch._inductor.template_heuristics import triton as heuristics

        native = [object(), object()]
        with (
            patch.object(heuristics, "get_default_kpack", return_value=1),
            config.patch(max_autotune=True, max_autotune_flex_search_space="DEFAULT"),
        ):
            for bwd in (True, False):
                choices = lowering._flex_schedules(native, "auto", {}, backward=bwd)
                self.assertEqual(choices[:2], [(n, False, 0) for n in native])
                self.assertEqual(len(choices), 7 if bwd else 3)
                for override in (
                    {"USE_TMA": True},
                    {"BLOCKS_ARE_CONTIGUOUS": True},
                    {"num_warps": 8},
                    {"IS_DIVISIBLE": False},
                    {"bwd_BLOCK_M1": 64} if bwd else {"fwd_BLOCK_M": 64},
                ):
                    self.assertEqual(
                        lowering._flex_schedules(
                            native, "auto", override, backward=bwd
                        ),
                        choices[:2],
                    )
            with config.patch(max_autotune_flex_search_space="EXHAUSTIVE"):
                variants = lowering._flex_schedules(native, "auto", {}, backward=True)
                self.assertEqual([s for _, _, s in variants[2:]], [0, 1, 1, 1, 1, 3])

    def test_internal_options_are_not_user_overrides(self):
        opts = {"ROCM_HEAD_FIRST": True, "ROCM_DKDV_STAGES": 5, "BLOCK_M": 64}
        lowering._set_flex_schedule(opts, False, 0)
        self.assertEqual(opts, {"BLOCK_M": 64})

    def test_grid_mapping(self):
        m = {"BLOCK_M": 128, "BLOCK_M2": 64, "BLOCK_N1": 64}
        for first in (False, True):
            m["ROCM_HEAD_FIRST"] = first
            fwd = lowering.flex_attention_grid(2, 8, 512, 128, m)
            bwd = lowering.flex_attention_backward_grid(2, 8, 512, 128, 8, 256, m)
            self.assertEqual(fwd, (8, 2, 4) if first else (4, 2, 8))
            self.assertEqual(bwd, (8, 2, 12) if first else (12, 2, 8))


def _is_supported_gpu():
    return bool(
        torch.version.hip
        and torch.cuda.is_available()
        and getattr(
            torch.cuda.get_device_properties(torch.cuda.current_device()),
            "gcnArchName",
            "",
        ).partition(":")[0]
        in ("gfx936", "gfx938")
    )


@unittest.skipUnless(_is_supported_gpu(), "requires gfx936 or gfx938")
class TestFlexROCmKernels(TestCase):
    def test_forward_backward(self):
        torch.manual_seed(123)
        for n, kv, hit in ((512, 512, True), (512, 256, True), (513, 513, False)):
            with self.subTest(q=n, kv=kv):
                self._case(n, kv, hit)

    def _case(self, n, kv, hit):
        b, h, d = 2, 4, 128

        def sample(size):
            return (
                torch.randn(b, size, h, d, device="cuda", dtype=torch.bfloat16)
                .transpose(1, 2)
                .requires_grad_()
            )

        tensors = (sample(n), sample(kv), sample(kv))
        g = torch.randn_like(tensors[0])

        def mask(b, h, q, k):
            return (
                (q >= 128) & (q + b * 8 + h * 4 >= k) & ((q // 128 + k // 128) % 3 != 0)
            )

        block_mask = create_block_mask(mask, b, h, n, kv, device="cuda")

        def op(q, k, v):
            return flex_attention(
                q, k, v, block_mask=block_mask, kernel_options={"BACKEND": "TRITON"}
            )

        results = []
        for policy in ("off", config.rocm.flex_attention_policy):
            torch._dynamo.reset()
            generated = []
            with (
                config.patch(
                    {
                        "fx_graph_cache": False,
                        "max_autotune": False,
                        "deterministic": False,
                        "rocm.flex_attention_policy": policy,
                    }
                ),
                patch.object(GraphLowering, "save_output_code", generated.append),
                patch.object(
                    lowering,
                    "autotune_select_algorithm",
                    wraps=lowering.autotune_select_algorithm,
                ) as select,
            ):
                y = torch.compile(op, fullgraph=True, dynamic=False)(*tensors)
                results.append((y.detach(), *torch.autograd.grad(y, tensors, g)))
            source = "\n".join(generated)
            active = hit and policy != "off"
            self.assertIn("triton", source)
            counts = {call.args[0]: len(call.args[1]) for call in select.call_args_list}
            self.assertEqual(counts["flex_attention"], 2 if active else 1)
            self.assertEqual(counts["flex_attention_backward"], 3 if active else 1)
            if not active:
                self.assertNotIn("ROCM_HEAD_FIRST : tl.constexpr = True", source)
                self.assertNotIn("ROCM_DKDV_STAGES : tl.constexpr = 1", source)
        # Independent FP32 reference, including rows with no allowed keys.
        idx = [torch.arange(size, device="cuda") for size in (b, h, n, kv)]
        allowed = mask(*torch.meshgrid(*idx, indexing="ij"))
        q, k, v = (x.detach().float().requires_grad_() for x in tensors)
        scores = ((q @ k.transpose(-1, -2)) * (d**-0.5)).masked_fill(
            ~allowed, -float("inf")
        )
        safe = torch.where(allowed.any(-1, keepdim=True), scores, 0.0)
        ref = safe.softmax(dim=-1).masked_fill(~allowed, 0.0) @ v
        gold = (ref, *torch.autograd.grad(ref, (q, k, v), g.float()))
        for outputs in results:
            for output, target in zip(outputs, gold):
                rel = (output.float() - target).norm() / target.norm().clamp_min(1e-8)
                self.assertLess(rel.item(), 0.01)
        for result, expected in zip(results[1], results[0]):
            self.assertTrue(torch.isfinite(result).all().item())
            torch.testing.assert_close(
                result, expected, atol=0.02 if hit else 0, rtol=0.02 if hit else 0
            )
        self.assertEqual(results[1][0][:, :, :128].count_nonzero().item(), 0)


if __name__ == "__main__":
    run_tests()

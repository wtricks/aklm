"""Architecture invariants and end-to-end numerical gradient checks."""

import unittest

import numpy as np

from aklm.config import ModelConfig
from aklm.model.gpt import GPT
from aklm.nn.functional import cross_entropy
from aklm.nn.layers import GELU


def small_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=8,
        context_length=4,
        embedding_dim=4,
        num_heads=2,
        num_layers=2,
        feedforward_dim=8,
        dtype="float64",
    )


class ModelTests(unittest.TestCase):
    def test_invalid_config(self) -> None:
        with self.assertRaises(ValueError):
            ModelConfig(embedding_dim=7, num_heads=2)

    def test_shapes_dtype_and_seed(self) -> None:
        config = ModelConfig()
        inputs = np.array([[1, 2, 3], [4, 5, 6]])
        model = GPT(config, seed=3)
        output = model.forward(inputs)
        self.assertEqual(output.shape, (2, 3, 256))
        self.assertEqual(output.dtype, np.float32)
        np.testing.assert_array_equal(output, GPT(config, seed=3).forward(inputs))
        self.assertEqual(model.parameter_count(), 34_816)

    def test_no_future_token_leakage(self) -> None:
        model = GPT(small_config())
        first = model.forward(np.array([[1, 2, 3, 4]]))
        second = model.forward(np.array([[1, 2, 5, 6]]))
        np.testing.assert_allclose(first[:, :2], second[:, :2], atol=1e-12)

    def test_gradient_finite_differences(self) -> None:
        model = GPT(small_config(), seed=17)
        inputs = np.array([[1, 2, 1], [3, 2, 4]])
        targets = np.array([[2, 1, 5], [2, 4, 6]])
        _, gradient = cross_entropy(model.forward(inputs, training=True), targets)
        model.backward(gradient)
        epsilon = 1e-5
        rng = np.random.default_rng(19)
        # Sample each parameter, including each block's attention and feed-forward.
        for name, parameter in model.named_parameters():
            indices = [np.unravel_index(np.argmax(np.abs(parameter.grad)), parameter.grad.shape)]
            indices.extend(
                np.unravel_index(int(rng.integers(parameter.value.size)), parameter.value.shape)
                for _ in range(2)
            )
            for index in indices:
                with self.subTest(parameter=name, index=index):
                    original = parameter.value[index]
                    parameter.value[index] = original + epsilon
                    plus, _ = cross_entropy(model.forward(inputs), targets)
                    parameter.value[index] = original - epsilon
                    minus, _ = cross_entropy(model.forward(inputs), targets)
                    parameter.value[index] = original
                    numerical = (plus - minus) / (2 * epsilon)
                    np.testing.assert_allclose(
                        parameter.grad[index], numerical, atol=2e-7, rtol=2e-4
                    )

    def test_training_lifecycle(self) -> None:
        model = GPT(small_config())
        inputs = np.array([[1, 2]])
        logits = model.forward(inputs, training=True)
        with self.assertRaises(RuntimeError):
            model.forward(inputs, training=True)
        model.forward(np.array([[3, 4]]))
        model.backward(np.ones_like(logits))
        with self.assertRaises(ValueError):
            model.backward(np.ones_like(logits))

    def test_invalid_tokens(self) -> None:
        model = GPT(small_config())
        for inputs in (np.array([[8]]), np.array([[1.0]]), np.array([[1] * 5])):
            with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                model.forward(inputs)

    def test_gelu_cache_lifecycle(self) -> None:
        gelu = GELU()
        ref = GELU()
        x = np.array([[-1.5, -0.2, 0.3, 1.4]], dtype=np.float64)
        grad = np.array([[0.5, -1.0, 2.0, -0.25]], dtype=np.float64)

        # Inference alone must not populate the cache.
        gelu.forward(x, training=False)
        with self.assertRaises(RuntimeError):
            gelu.backward(grad)

        # Inference between training forward and backward must preserve the pending cache.
        ref.forward(x, training=True)
        expected = ref.backward(grad)
        gelu.forward(x, training=True)
        gelu.forward(x + 10.0, training=False)
        actual = gelu.backward(grad)
        np.testing.assert_array_equal(actual, expected)

        # Cache is cleared after backward, so a second backward must fail.
        with self.assertRaises(RuntimeError):
            gelu.backward(grad)


if __name__ == "__main__":
    unittest.main()

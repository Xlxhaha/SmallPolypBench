import unittest

from smallpolyp.registry import Registry


class RegistryTest(unittest.TestCase):
    def test_register_and_build(self):
        registry = Registry("example")

        @registry.register("adder")
        class Adder:
            def __init__(self, value):
                self.value = value

        self.assertEqual(registry.build("adder", 3).value, 3)
        self.assertEqual(registry.names(), ["adder"])

    def test_duplicate_registration_fails(self):
        registry = Registry("example")
        registry.register("item")(object)
        with self.assertRaises(KeyError):
            registry.register("item")(object)


if __name__ == "__main__":
    unittest.main()

import unittest
from decimal import Decimal
from fractions import Fraction

import pytest

from growthbook import GrowthBook
from growthbook.core import evalCondition


class TestNumericAttributeTypes(unittest.TestCase):
    def test_decimal_and_fraction_compare_like_numbers(self):
        for value in (Decimal("5"), Fraction(5)):
            with self.subTest(value=value):
                self.assertTrue(evalCondition({"age": value}, {"age": {"$gt": 3}}))
                self.assertTrue(evalCondition({"age": value}, {"age": {"$lte": 5}}))
                self.assertFalse(evalCondition({"age": value}, {"age": {"$lt": 3}}))
                self.assertTrue(evalCondition({"age": value}, {"age": 5}))
                self.assertTrue(evalCondition({"age": value}, {"age": {"$eq": 5}}))
                self.assertTrue(evalCondition({"age": value}, {"age": {"$in": [5]}}))
                self.assertTrue(evalCondition({"age": value}, {"age": {"$type": "number"}}))

    def test_decimal_nan_is_unordered(self):
        nan = Decimal("NaN")
        self.assertFalse(evalCondition({"age": nan}, {"age": {"$gt": 3}}))
        self.assertFalse(evalCondition({"age": nan}, {"age": {"$lte": 3}}))
        self.assertFalse(evalCondition({"age": nan}, {"age": {"$eq": 3}}))

    def test_non_integer_values_compare_as_doubles(self):
        for value, number in (
            (Decimal("0.1"), 0.1),
            (Decimal("19.99"), 19.99),
            (Fraction(1, 10), 0.1),
        ):
            with self.subTest(value=value):
                for condition in (
                    number,
                    {"$eq": number},
                    {"$gte": number},
                    {"$lte": number},
                    {"$in": [number]},
                    {"$ini": [number]},
                ):
                    self.assertTrue(evalCondition({"p": value}, {"p": condition}), condition)
                self.assertTrue(evalCondition({"p": [value]}, {"p": [number]}))
                self.assertTrue(evalCondition({"p": [value]}, {"p": {"$in": [number]}}))
                self.assertTrue(evalCondition({"p": {"a": [value]}}, {"p": {"a": [number]}}))

    def test_signaling_nan_does_not_raise(self):
        nan = Decimal("sNaN")
        for condition, expected in (
            ({"$gt": 3}, False),
            ({"$lte": 3}, False),
            ({"$eq": 3}, False),
            (3, False),
            ({"$ne": 3}, True),
            ({"$ini": [3]}, False),
            ({"$veq": 1}, False),
        ):
            with self.subTest(condition=condition):
                self.assertIs(evalCondition({"p": nan}, {"p": condition}), expected)
        self.assertFalse(evalCondition({"p": [nan]}, {"p": {"$in": [3]}}))
        self.assertTrue(evalCondition({"p": [nan]}, {"p": {"$nin": [3]}}))
        self.assertFalse(evalCondition({"p": [nan]}, {"p": {"$elemMatch": {"$gt": 1}}}))
        self.assertFalse(evalCondition({"p": [nan]}, {"p": [3]}))

    def test_signaling_nan_in_feature_evaluation(self):
        gb = GrowthBook(
            attributes={"p": Decimal("sNaN"), "id": Decimal("sNaN")},
            features={"f": {"defaultValue": "off", "rules": [{"condition": {"p": {"$gt": 3}}, "force": "on"}]}},
        )
        self.assertEqual(gb.get_feature_value("f", "fallback"), "off")

    def test_decimal_id_is_hashed_like_a_number(self):
        features = {"f": {"defaultValue": "off", "rules": [{"variations": ["a", "b"]}]}}
        expected = GrowthBook(attributes={"id": 123}, features=features).eval_feature("f")
        result = GrowthBook(attributes={"id": Decimal("123")}, features=features).eval_feature("f")
        self.assertEqual(result.source, "experiment")
        self.assertEqual(result.value, expected.value)
        self.assertEqual(result.experimentResult.hashValue, 123)
        self.assertIsInstance(result.experimentResult.hashValue, float)

    def test_nested_array_values(self):
        nested = {"$elemMatch": {"$elemMatch": {"$gt": 1}}}
        self.assertFalse(evalCondition({"a": [[Decimal("sNaN")]]}, {"a": nested}))
        self.assertTrue(evalCondition({"a": [[Decimal("0.1")]]},
                                      {"a": {"$elemMatch": {"$elemMatch": {"$eq": 0.1}}}}))

    def test_numpy_scalars(self):
        np = pytest.importorskip("numpy")
        for value in (np.int64(5), np.float32(5)):
            with self.subTest(value=value):
                self.assertTrue(evalCondition({"p": value}, {"p": 5}))
                self.assertTrue(evalCondition({"p": value}, {"p": {"$gt": 3}}))

    def test_bool_and_complex_are_not_numbers(self):
        self.assertFalse(evalCondition({"age": True}, {"age": {"$gt": 0}}))
        self.assertFalse(evalCondition({"age": 5 + 0j}, {"age": {"$gt": 3}}))
        self.assertTrue(evalCondition({"age": 5 + 0j}, {"age": {"$type": "unknown"}}))


if __name__ == "__main__":
    unittest.main()

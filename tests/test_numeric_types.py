import unittest
from decimal import Decimal
from fractions import Fraction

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

    def test_bool_and_complex_are_not_numbers(self):
        self.assertFalse(evalCondition({"age": True}, {"age": {"$gt": 0}}))
        self.assertFalse(evalCondition({"age": 5 + 0j}, {"age": {"$gt": 3}}))
        self.assertTrue(evalCondition({"age": 5 + 0j}, {"age": {"$type": "unknown"}}))


if __name__ == "__main__":
    unittest.main()

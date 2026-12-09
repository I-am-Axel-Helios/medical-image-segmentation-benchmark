import unittest

from src.utils.union_find import UnionFind

class TestUnionFind(unittest.TestCase):

    def test_initialization(self):
        elements = ["A", "B", "C"]
        uf = UnionFind(elements)

        self.assertEqual(uf.parent, {"A": "A", "B": "B", "C": "C"})
        self.assertEqual(uf.size, {"A": 1, "B": 1, "C": 1})


    def test_find_root(self):
        uf = UnionFind(["A", "B", "C", "D", "E"])

        uf.parent["B"] = "A"
        uf.parent["C"] = "B"
        uf.parent["D"] = "C"

        self.assertEqual(uf.find("D"), "A")
        self.assertEqual(uf.find("C"), "A")
        self.assertEqual(uf.find("B"), "A")
        self.assertEqual(uf.find("A"), "A")
        self.assertEqual(uf.find("E"), "E")


    def test_path_compression(self):
        uf = UnionFind(["A", "B", "C", "D"])

        uf.parent["B"] = "A"
        uf.parent["C"] = "B"
        uf.parent["D"] = "C"

        uf.find("D")

        self.assertEqual(uf.parent, {"A": "A", "B": "A", "C": "A", "D": "A"})


    def test_simple_union(self):
        uf = UnionFind(["A", "B", "C"])

        uf.union("A", "B")

        root = uf.find("A")

        self.assertEqual(root, uf.find("B"))
        self.assertEqual(uf.size[root], 2)
        self.assertNotEqual(root, uf.find("C"))
        self.assertEqual(uf.size[uf.find("C")], 1)


    def test_union_by_size(self):
        uf = UnionFind(["A", "B", "C", "D", "E"])

        uf.union("A", "B")
        uf.union("C", "D")
        uf.union("C", "E")

        small_root = uf.find("A")
        large_root = uf.find("C")

        self.assertEqual(uf.size[small_root], 2)
        self.assertEqual(uf.size[large_root], 3)

        uf.union("A", "C")

        self.assertEqual(uf.parent[small_root], large_root)
        self.assertEqual(uf.find("A"), large_root)
        self.assertEqual(uf.find("C"), large_root)
        self.assertEqual(uf.size[large_root], 5)


    def test_redundant_union(self):
        uf = UnionFind(["A", "B", "C"])

        uf.union("A", "B")
        uf.union("B", "C")

        root_before = uf.find("A")
        size_before = uf.size[root_before]

        self.assertEqual(size_before, 3)

        uf.union("A", "C")

        self.assertEqual(uf.find("A"), root_before)
        self.assertEqual(uf.find("B"), root_before)
        self.assertEqual(uf.find("C"), root_before)
        self.assertEqual(uf.size[root_before], size_before)


    def test_transitive_union(self):
        uf = UnionFind(["A", "B", "C", "D", "E"])

        uf.union("A", "B")
        uf.union("C", "D")

        self.assertNotEqual(uf.find("A"), uf.find("D"))

        uf.union("B", "C")

        root = uf.find("A")

        self.assertEqual(uf.find("B"), root)
        self.assertEqual(uf.find("C"), root)
        self.assertEqual(uf.find("D"), root)
        self.assertEqual(uf.size[root], 4)
        self.assertNotEqual(uf.find("E"), root)
        self.assertEqual(uf.size[uf.find("E")], 1)


    def test_groups(self):
        uf = UnionFind(["A", "B", "C", "D", "E", "F"])

        uf.union("A", "B")
        uf.union("B", "C")
        uf.union("D", "E")

        groups = uf.get_groups()

        actual_groups = {frozenset(members) for members in groups.values()}

        expected_groups = {
            frozenset(["A", "B", "C"]),
            frozenset(["D", "E"]),
            frozenset(["F"])
        }

        self.assertEqual(len(groups), 3)
        self.assertEqual(actual_groups, expected_groups)
        self.assertEqual(sum(len(members) for members in groups.values()), 6)


    def test_singleton_preservation(self):
        uf = UnionFind(["A", "B", "C", "D", "E"])

        uf.union("A", "B")
        uf.union("B", "C")

        groups = uf.get_groups()

        self.assertIn("D", groups)
        self.assertIn("E", groups)

        self.assertEqual(groups["D"], ["D"])
        self.assertEqual(groups["E"], ["E"])

        self.assertEqual(uf.size["D"], 1)
        self.assertEqual(uf.size["E"], 1)

        self.assertEqual(len(groups), 3)
        self.assertEqual(sum(len(members) for members in groups.values()), 5)


    def test_empty_structure(self):
        uf = UnionFind([])

        self.assertEqual(uf.parent, {})
        self.assertEqual(uf.size, {})

        groups = uf.get_groups()

        self.assertEqual(groups, {})
        self.assertEqual(len(groups), 0)
        self.assertEqual(sum(len(members) for members in groups.values()), 0)

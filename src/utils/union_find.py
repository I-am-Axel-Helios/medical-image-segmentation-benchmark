class UnionFind:
    def __init__(self, elements):
        self.parent = {element: element for element in elements}
        self.size = {element: 1 for element in self.parent}

    def find(self, element):
        if self.parent[element] != element:
            self.parent[element] = self.find(self.parent[element])

        return self.parent[element]

    def union(self, element_a, element_b):
        root_a = self.find(element_a)
        root_b = self.find(element_b)

        if root_a == root_b:
            return

        if self.size[root_a] < self.size[root_b]:
            root_a, root_b = root_b, root_a

        self.parent[root_b] = root_a
        self.size[root_a] += self.size[root_b]

    def get_groups(self):
        groups = {}

        for element in self.parent:
            root = self.find(element)

            if root not in groups:
                groups[root] = []

            groups[root].append(element)

        return groups

import unittest
from cube_env import SOLVED, PERMUTATIONS, Cube

CLOCKWISE_STRIPS = (((36, 37, 38), (18, 19, 20), (45, 46, 47), (27, 28, 29)), ((42, 43, 44), (33, 34, 35), (51, 52, 53), (24, 25, 26)), ((0, 3, 6), (36, 39, 42), (9, 12, 15), (53, 50, 47)), ((2, 5, 8), (51, 48, 45), (11, 14, 17), (38, 41, 44)), ((6, 7, 8), (27, 30, 33), (11, 10, 9), (26, 23, 20)), ((0, 1, 2), (24, 21, 18), (17, 16, 15), (29, 32, 35)))

CORNER_FACELETS = ((8, 27, 38), (6, 36, 20), (0, 18, 47), (2, 45, 29), (11, 44, 33), (9, 26, 42), (15, 53, 24), (17, 35, 51))

EDGE_FACELETS = ((5, 28), (7, 37), (3, 19), (1, 46), (14, 34), (10, 43), (12, 25), (16, 52), (41, 30), (39, 23), (50, 21), (48, 32))

def parity(permutation):
    return sum((permutation[i] > permutation[j] for i in range(len(permutation)) for j in range(i + 1, len(permutation)))) % 2

class CubieValidation(unittest.TestCase):

    def test_all_six_independent_clockwise_strip_cycles(self):
        for face, strips in enumerate(CLOCKWISE_STRIPS):
            with self.subTest(face=face):
                for i, strip in enumerate(strips):
                    for source, target in zip(strip, strips[(i + 1) % 4]):
                        self.assertEqual(PERMUTATIONS[face * 2][source], target)

    def test_cubie_orientation_and_parity_invariants(self):
        corners = [tuple((SOLVED[i] for i in facelets)) for facelets in CORNER_FACELETS]
        edges = [tuple((SOLVED[i] for i in facelets)) for facelets in EDGE_FACELETS]
        for seed in range(40):
            cube = Cube()
            cube.scramble(60, seed=seed)
            cp, ep, co, eo = ([], [], [], [])
            for facelets in CORNER_FACELETS:
                colors = tuple((cube.state[i] for i in facelets))
                ori = next((i for i, color in enumerate(colors) if color in (0, 1)))
                cp.append(corners.index(colors[ori:] + colors[:ori]))
                co.append(ori)
            for facelets in EDGE_FACELETS:
                colors = tuple((cube.state[i] for i in facelets))
                if colors in edges:
                    ep.append(edges.index(colors))
                    eo.append(0)
                else:
                    ep.append(edges.index(colors[::-1]))
                    eo.append(1)
            self.assertEqual(sorted(cp), list(range(8)))
            self.assertEqual(sorted(ep), list(range(12)))
            self.assertEqual(sum(co) % 3, 0)
            self.assertEqual(sum(eo) % 2, 0)
            self.assertEqual(parity(cp), parity(ep))

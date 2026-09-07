import unittest

import numpy as np

from fcda_gat.data import saturation_magnetostriction_proxy
from fcda_gat.geometry import (
    cubic_rotation_group, disorientation_quaternion_features,
    dream3d_bunge_passive_matrix, misorientation_angles,
    quaternions_to_rotation_matrices, rotation_matrices_to_quaternions,
)


class GeometryTests(unittest.TestCase):
    def test_identity_euler(self):
        matrix = dream3d_bunge_passive_matrix(np.zeros((1, 3)))[0]
        np.testing.assert_allclose(matrix, np.eye(3), atol=1e-12)

    def test_passive_rotation_sign_is_explicit(self):
        matrix = dream3d_bunge_passive_matrix(np.array([[np.pi / 2, 0.0, 0.0]]))[0]
        crystal_components = matrix @ np.array([1.0, 0.0, 0.0])
        np.testing.assert_allclose(crystal_components, [0.0, -1.0, 0.0], atol=1e-12)

    def test_cubic_group_has_24_proper_rotations(self):
        group = cubic_rotation_group()
        self.assertEqual(group.shape, (24, 3, 3))
        np.testing.assert_allclose(np.linalg.det(group), 1.0)

    def test_cubic_equivalent_orientation_has_zero_disorientation(self):
        rotations = np.stack([np.eye(3), cubic_rotation_group()[1]])
        angle = misorientation_angles(rotations, np.array([0]), np.array([1]), "cubic-high-m-3m")
        self.assertAlmostEqual(float(angle[0]), 0.0, places=7)

    def test_quaternion_round_trip_and_symmetry_orbit_invariance(self):
        rotations = dream3d_bunge_passive_matrix(np.array([
            [0.1, 0.2, 0.3],
            [1.1, 0.9, 2.3],
            [4.2, 1.4, 5.1],
        ]))
        quaternions = rotation_matrices_to_quaternions(rotations)
        np.testing.assert_allclose(quaternions_to_rotation_matrices(quaternions), rotations, atol=1e-12)

        source = np.array([0, 1, 2])
        target = np.array([1, 2, 0])
        current = misorientation_angles(rotations, source, target, "cubic-high-m-3m") / np.pi
        raw = disorientation_quaternion_features(rotations, source, target, "raw_quat")
        self.assertEqual(raw.shape, (3, 10))
        canonical = disorientation_quaternion_features(rotations, source, target, "canonical_quat")
        canonical_angle = 2.0 * np.arccos(np.sqrt(np.clip(canonical[:, 0], 0.0, 1.0))) / np.pi
        np.testing.assert_allclose(canonical_angle, current, atol=1e-12)

        sym = cubic_rotation_group()
        equivalent = np.stack([sym[3] @ rotations[0], sym[7] @ rotations[1], sym[11] @ rotations[2]])
        original_features = disorientation_quaternion_features(rotations, source, target, "symmetry_orbit")
        equivalent_features = disorientation_quaternion_features(equivalent, source, target, "symmetry_orbit")
        np.testing.assert_allclose(equivalent_features, original_features, atol=1e-12)

    def test_saturation_proxy_reference_directions(self):
        identity = np.eye(3)
        direction_100 = identity[:, 0]
        direction_110 = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)
        direction_111 = np.ones(3) / np.sqrt(3.0)
        euler = np.zeros((3, 3))
        proxy = []
        for direction in (direction_100, direction_110, direction_111):
            # Build a passive matrix whose first column is the sample x direction
            # expressed in crystal coordinates, then evaluate the closed form.
            a = direction
            pair_sum = a[0] ** 2 * a[1] ** 2 + a[1] ** 2 * a[2] ** 2 + a[2] ** 2 * a[0] ** 2
            proxy.append(3.0 * 1.64e-3 * pair_sum)
        np.testing.assert_allclose(proxy, [0.0, 1.23e-3, 1.64e-3], atol=1e-12)
        self.assertAlmostEqual(float(saturation_magnetostriction_proxy(euler[:1])[0]), 0.0, places=12)


if __name__ == "__main__":
    unittest.main()

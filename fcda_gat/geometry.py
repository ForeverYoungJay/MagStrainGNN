from __future__ import annotations

from functools import lru_cache
from itertools import permutations, product

import numpy as np


def validate_bunge_radian_ranges(euler: np.ndarray, atol: float = 1e-8) -> None:
    """Validate the conventional Bunge fundamental-zone angle ranges."""
    angles = np.asarray(euler)
    lower_ok = np.all(angles >= -atol)
    upper = np.array([2 * np.pi, np.pi, 2 * np.pi]) + atol
    if not lower_ok or not np.all(angles <= upper):
        raise ValueError("Expected Bunge radian ranges: phi1/phi2 in [0, 2pi], Phi in [0, pi]")


def dream3d_bunge_passive_matrix(euler: np.ndarray) -> np.ndarray:
    """DREAM.3D/Bunge passive orientation matrix ``g``.

    Input is ``(phi1, Phi, phi2)`` in radians using the Bunge Z-X-Z
    parameterization. The returned matrix maps sample-frame vector components
    into crystal-frame components: ``v_crystal = g @ v_sample``.
    """
    angles = np.asarray(euler, dtype=np.float64)
    if angles.shape[-1] != 3:
        raise ValueError("Euler angles must have shape (..., 3)")
    validate_bunge_radian_ranges(angles)
    phi1, phi, phi2 = np.moveaxis(angles, -1, 0)
    c1, s1 = np.cos(phi1), np.sin(phi1)
    c, s = np.cos(phi), np.sin(phi)
    c2, s2 = np.cos(phi2), np.sin(phi2)
    out = np.empty(angles.shape[:-1] + (3, 3), dtype=np.float64)
    out[..., 0, 0] = c1 * c2 - s1 * s2 * c
    out[..., 0, 1] = s1 * c2 + c1 * s2 * c
    out[..., 0, 2] = s2 * s
    out[..., 1, 0] = -c1 * s2 - s1 * c2 * c
    out[..., 1, 1] = -s1 * s2 + c1 * c2 * c
    out[..., 1, 2] = c2 * s
    out[..., 2, 0] = s1 * s
    out[..., 2, 1] = -c1 * s
    out[..., 2, 2] = c
    return out


# Backwards-compatible public name. The explicit name above is preferred in all
# new code because active/passive ambiguity is unacceptable for disorientation.
bunge_euler_to_matrix = dream3d_bunge_passive_matrix


@lru_cache(maxsize=1)
def cubic_rotation_group() -> np.ndarray:
    """Return the 24 proper rotations of the cubic point group."""
    rotations: list[np.ndarray] = []
    eye = np.eye(3, dtype=np.float64)
    for perm in permutations(range(3)):
        base = eye[:, perm]
        for signs in product((-1.0, 1.0), repeat=3):
            candidate = base * np.asarray(signs)[None, :]
            if np.linalg.det(candidate) > 0.5:
                rotations.append(candidate)
    return np.stack(rotations)


def rotation_matrices_to_quaternions(rotations: np.ndarray) -> np.ndarray:
    """Convert proper rotation matrices to unit quaternions ``(w, x, y, z)``."""
    matrices = np.asarray(rotations, dtype=np.float64)
    flat = matrices.reshape(-1, 3, 3)
    quaternions = np.empty((flat.shape[0], 4), dtype=np.float64)
    for index, matrix in enumerate(flat):
        trace = float(np.trace(matrix))
        if trace > 0.0:
            scale = np.sqrt(trace + 1.0) * 2.0
            quaternions[index] = [
                0.25 * scale,
                (matrix[2, 1] - matrix[1, 2]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
            ]
        else:
            axis = int(np.argmax(np.diag(matrix)))
            if axis == 0:
                scale = np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
                quaternions[index] = [
                    (matrix[2, 1] - matrix[1, 2]) / scale,
                    0.25 * scale,
                    (matrix[0, 1] + matrix[1, 0]) / scale,
                    (matrix[0, 2] + matrix[2, 0]) / scale,
                ]
            elif axis == 1:
                scale = np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
                quaternions[index] = [
                    (matrix[0, 2] - matrix[2, 0]) / scale,
                    (matrix[0, 1] + matrix[1, 0]) / scale,
                    0.25 * scale,
                    (matrix[1, 2] + matrix[2, 1]) / scale,
                ]
            else:
                scale = np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
                quaternions[index] = [
                    (matrix[1, 0] - matrix[0, 1]) / scale,
                    (matrix[0, 2] + matrix[2, 0]) / scale,
                    (matrix[1, 2] + matrix[2, 1]) / scale,
                    0.25 * scale,
                ]
    quaternions /= np.linalg.norm(quaternions, axis=1, keepdims=True)
    return quaternions.reshape(matrices.shape[:-2] + (4,))


def quaternions_to_rotation_matrices(quaternions: np.ndarray) -> np.ndarray:
    """Convert unit quaternions ``(w, x, y, z)`` to rotation matrices."""
    q = np.asarray(quaternions, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    matrices = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    matrices[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    matrices[..., 0, 1] = 2.0 * (x * y - z * w)
    matrices[..., 0, 2] = 2.0 * (x * z + y * w)
    matrices[..., 1, 0] = 2.0 * (x * y + z * w)
    matrices[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    matrices[..., 1, 2] = 2.0 * (y * z - x * w)
    matrices[..., 2, 0] = 2.0 * (x * z - y * w)
    matrices[..., 2, 1] = 2.0 * (y * z + x * w)
    matrices[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return matrices


def quaternion_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Hamilton product for quaternions in ``(w, x, y, z)`` order."""
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], axis=-1)


def quaternion_conjugate(quaternions: np.ndarray) -> np.ndarray:
    q = np.array(quaternions, dtype=np.float64, copy=True)
    q[..., 1:] *= -1.0
    return q


def quaternion_outer_upper(quaternions: np.ndarray) -> np.ndarray:
    """Sign-invariant ``vech(q q^T)`` features for quaternions."""
    q = np.asarray(quaternions, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    outer = q[..., :, None] * q[..., None, :]
    rows, columns = np.triu_indices(4)
    return outer[..., rows, columns]


def disorientation_quaternion_features(
    rotations: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    mode: str,
) -> np.ndarray:
    """Additional relative-orientation edge features.

    ``raw_quat`` returns sign-invariant features of the unreduced relative
    rotation. ``canonical_quat`` returns sign-invariant features of the
    minimum-angle double-coset representative. ``symmetry_orbit`` returns
    angle-weighted mean and standard deviation of the full sign-invariant
    orbit, including grain exchange via the inverse relative rotation.
    """
    if mode == "none":
        return np.empty((source.size, 0), dtype=np.float64)
    if mode not in {"raw_quat", "canonical_quat", "symmetry_orbit"}:
        raise ValueError(f"Unsupported edge orientation feature mode: {mode}")
    relative = rotations[target] @ np.swapaxes(rotations[source], -1, -2)
    relative_quaternions = rotation_matrices_to_quaternions(relative)
    if mode == "raw_quat":
        return quaternion_outer_upper(relative_quaternions)
    sym_quaternions = rotation_matrices_to_quaternions(cubic_rotation_group())
    sym_inverse = quaternion_conjugate(sym_quaternions)
    result_dim = 10 if mode == "canonical_quat" else 20
    result = np.empty((source.size, result_dim), dtype=np.float64)
    chunk_size = 2048
    for start in range(0, source.size, chunk_size):
        stop = min(start + chunk_size, source.size)
        q = relative_quaternions[start:stop]
        # Full cubic-cubic double-coset orbit: s_left * q * s_right^{-1}.
        left = quaternion_multiply(sym_quaternions[None, :, None, :], q[:, None, None, :])
        orbit = quaternion_multiply(left, sym_inverse[None, None, :, :]).reshape(stop - start, -1, 4)
        # The boundary is physically undirected without grain-boundary normals,
        # so include q^{-1} representatives as the grain-exchanged orbit.
        orbit = np.concatenate([orbit, quaternion_conjugate(orbit)], axis=1)
        orbit /= np.linalg.norm(orbit, axis=-1, keepdims=True)
        order = np.argsort(-np.abs(orbit[..., 0]), axis=1)
        if mode == "canonical_quat":
            best = np.take_along_axis(orbit, order[:, :1, None], axis=1)[:, 0]
            result[start:stop] = quaternion_outer_upper(best)
            continue
        features = quaternion_outer_upper(orbit)
        logits = 32.0 * np.abs(orbit[..., 0])
        logits = logits - logits.max(axis=1, keepdims=True)
        weights = np.exp(logits)
        weights = weights / weights.sum(axis=1, keepdims=True)
        mean = np.sum(weights[..., None] * features, axis=1)
        variance = np.sum(weights[..., None] * (features - mean[:, None, :]) ** 2, axis=1)
        result[start:stop] = np.concatenate([mean, np.sqrt(np.maximum(variance, 0.0))], axis=1)
    return result


def misorientation_angles(
    rotations: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    symmetry: str = "cubic-high-m-3m",
) -> np.ndarray:
    """Compute edge disorientation angles in radians.

    ``rotations`` are passive sample-to-crystal matrices. For a directed edge
    source -> target, ``delta_g = g_target @ g_source.T`` maps source-crystal
    components into target-crystal components. Cubic-high m-3m reduction
    minimizes the angle over the 24 proper rotations (the inversion part of
    m-3m does not add distinct rotations for orientation disorientation).
    """
    relative = rotations[target] @ np.swapaxes(rotations[source], -1, -2)
    if symmetry == "none":
        traces = np.trace(relative, axis1=-2, axis2=-1)
        cosines = np.clip((traces - 1.0) / 2.0, -1.0, 1.0)
        return np.arccos(cosines)
    if symmetry != "cubic-high-m-3m":
        raise ValueError(f"Unsupported crystal symmetry: {symmetry}")
    sym = cubic_rotation_group()
    # trace(S @ R) for every edge and symmetry operation.
    traces = np.einsum("sij,eji->es", sym, relative)
    cosines = np.clip((traces - 1.0) / 2.0, -1.0, 1.0)
    return np.arccos(cosines).min(axis=1)

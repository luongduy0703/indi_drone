#!/usr/bin/env python3
"""Write a low-poly sphere (icosphere) STL used as the ball's collision shape.

DART has no rolling friction, so a perfect sphere nudged by the gripper rolls forever. Flat facets make
the ball stop after a short roll in any orientation, like a real ball on a table; the visual stays round.

Usage: python3 scripts/generate_ball_collision.py   (run from the package root)
"""
import os
import struct

import numpy as np

RADIUS = 0.025       # m, circumscribed radius (vertices on the 50 mm ball)
SUBDIVISIONS = 1     # 20 * 4**n faces: 1 -> 80 faces


def icosphere(subdivisions):
    t = (1 + 5 ** 0.5) / 2
    verts = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
             (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    verts = [np.array(v) / np.linalg.norm(v) for v in verts]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
             (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5),
             (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(subdivisions):
        cache, new_faces = {}, []

        def mid(a, b):
            key = tuple(sorted((a, b)))
            if key not in cache:
                m = verts[a] + verts[b]
                verts.append(m / np.linalg.norm(m))
                cache[key] = len(verts) - 1
            return cache[key]
        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new_faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new_faces
    return np.array(verts), faces


def main():
    verts, faces = icosphere(SUBDIVISIONS)
    verts *= RADIUS
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models', 'lowpoly_ball', 'meshes')
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'ball_collision.stl'), 'wb') as f:
        f.write(b'assarm low-poly ball collision'.ljust(80, b' '))
        f.write(struct.pack('<I', len(faces)))
        for a, b, c in faces:
            n = np.cross(verts[b] - verts[a], verts[c] - verts[a])
            n /= np.linalg.norm(n)
            f.write(struct.pack('<12fH', *n, *verts[a], *verts[b], *verts[c], 0))
    inscribed = min(abs(np.dot(np.cross(verts[b] - verts[a], verts[c] - verts[a]) /
                               np.linalg.norm(np.cross(verts[b] - verts[a], verts[c] - verts[a])), verts[a]))
                    for a, b, c in faces)
    print(f'{len(faces)} faces, resting height {inscribed * 1000:.2f} mm')


if __name__ == '__main__':
    main()

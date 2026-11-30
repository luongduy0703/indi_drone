#!/usr/bin/env python3
"""Generate Gazebo models (and printable PNGs) for the ArUco markers used on the table.

Usage: python3 scripts/generate_aruco_models.py   (run from the package root)
"""
import os

import cv2
import numpy as np

DICTIONARY = cv2.aruco.DICT_4X4_50
MARKER_IDS = [0, 1, 2, 3]
MARKER_SIZE = 0.05      # m, black square side (what the detector must be told)
TILE_SIZE = 0.0625      # m, including the white quiet zone
PIXELS = 400            # texture resolution of the black square

MODEL_CONFIG = """<?xml version="1.0"?>
<model>
  <name>aruco_marker_{id}</name>
  <version>1.0</version>
  <sdf version="1.8">model.sdf</sdf>
  <description>ArUco DICT_4X4_50 id {id}, {marker_mm:.0f} mm marker on a {tile_mm:.0f} mm tile.</description>
</model>
"""

MODEL_SDF = """<?xml version="1.0"?>
<sdf version="1.8">
  <model name="aruco_marker_{id}">
    <static>true</static>
    <link name="link">
      <visual name="visual">
        <pose>0 0 0.00025 0 0 0</pose>
        <geometry><box><size>{tile} {tile} 0.0005</size></box></geometry>
        <material>
          <diffuse>1 1 1 1</diffuse>
          <specular>0 0 0 1</specular>
          <pbr><metal>
            <albedo_map>model://aruco_marker_{id}/materials/textures/aruco_{id}.png</albedo_map>
            <roughness>1.0</roughness>
            <metalness>0.0</metalness>
          </metal></pbr>
        </material>
      </visual>
    </link>
  </model>
</sdf>
"""


def main():
    models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models')
    dictionary = cv2.aruco.getPredefinedDictionary(DICTIONARY)
    border = int(round(PIXELS * (TILE_SIZE - MARKER_SIZE) / MARKER_SIZE / 2))

    for marker_id in MARKER_IDS:
        marker = cv2.aruco.generateImageMarker(dictionary, marker_id, PIXELS)
        tile = cv2.copyMakeBorder(marker, border, border, border, border,
                                  cv2.BORDER_CONSTANT, value=255)
        tex_dir = os.path.join(models_dir, f'aruco_marker_{marker_id}', 'materials', 'textures')
        os.makedirs(tex_dir, exist_ok=True)
        cv2.imwrite(os.path.join(tex_dir, f'aruco_{marker_id}.png'),
                    cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR))

        model_dir = os.path.join(models_dir, f'aruco_marker_{marker_id}')
        with open(os.path.join(model_dir, 'model.config'), 'w') as f:
            f.write(MODEL_CONFIG.format(id=marker_id, marker_mm=MARKER_SIZE * 1000,
                                        tile_mm=TILE_SIZE * 1000))
        with open(os.path.join(model_dir, 'model.sdf'), 'w') as f:
            f.write(MODEL_SDF.format(id=marker_id, tile=TILE_SIZE))
        assert np.array_equal(cv2.imread(os.path.join(tex_dir, f'aruco_{marker_id}.png'),
                                         cv2.IMREAD_GRAYSCALE).shape, tile.shape)
        print(f'aruco_marker_{marker_id}: {tile.shape[0]} px tile')


if __name__ == '__main__':
    main()

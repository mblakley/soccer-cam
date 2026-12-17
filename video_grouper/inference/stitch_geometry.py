"""One measuring scale for every panorama, whatever camera recorded it.

The crossing finder and the echo matcher are tuned in pixels on a 7680-wide
picture. Every recording is measured at that width and the resulting map is
divided back to its own pixels, so no step needs to know the camera.
"""

from dataclasses import dataclass

import cv2
import numpy as np

WORKING_WIDTH = 7680

# Where the two halves meet, for the frame sizes where it has been measured. Any
# other recording starts from its centre column, which is only a guess.
_KNOWN_SEAMS = {(7680, 2160): 3838.5}


@dataclass(frozen=True)
class StitchGeometry:
    width: int
    height: int

    @property
    def scale(self) -> float:
        """Working pixels for each source pixel."""
        return WORKING_WIDTH / self.width

    @property
    def size(self) -> tuple[int, int]:
        return WORKING_WIDTH, round(self.height * self.scale)

    @property
    def expected_seam(self) -> float:
        """The first column to test, in working pixels."""
        known = _KNOWN_SEAMS.get((self.width, self.height))
        return (WORKING_WIDTH - 1) / 2 if known is None else known * self.scale

    @property
    def seam_is_known(self) -> bool:
        return (self.width, self.height) in _KNOWN_SEAMS

    def to_working(self, column: float) -> float:
        """Express a source column at the working scale. Both count pixel centres."""
        return (column + 0.5) * self.scale - 0.5

    def crop(self, image, bounds) -> np.ndarray:
        """Cut working-pixel ``bounds`` out of a decoded source frame."""
        x0, y0, x1, y1 = bounds
        if self.scale == 1:
            return image[y0:y1, x0:x1].copy()
        # Resample only this region, on the grid a whole-frame resize would use.
        half = 0.5 / self.scale - 0.5
        to_source = np.array(
            [[1 / self.scale, 0, x0 / self.scale + half]]
            + [[0, 1 / self.scale, y0 / self.scale + half]]
        )
        left = max(0, int(to_source[0, 2]) - 4)
        top = max(0, int(to_source[1, 2]) - 4)
        right = int(np.ceil(x1 / self.scale)) + 5
        bottom = int(np.ceil(y1 / self.scale)) + 5
        to_source[:, 2] -= left, top
        return cv2.warpAffine(
            image[top:bottom, left:right],
            to_source,
            (x1 - x0, y1 - y0),
            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def source_map(self, row_map: dict) -> dict:
        """Express a map fitted at the working scale in source pixels."""
        if self.scale == 1:
            return row_map
        k = self.scale

        def to_source(position):
            # Pixel centres, as in ``crop``.
            return (position + 0.5) / k - 0.5

        top = int(np.ceil(to_source(row_map["rows"][0])))
        bottom = int(np.floor(to_source(row_map["rows"][1] - 1))) + 1
        y, dx, dy = np.asarray(row_map["right_minus_left_px"], dtype=float).T
        return {
            "seam_x": to_source(row_map["seam_x"]),
            "half_width": row_map["half_width"] / k,
            "join_width": row_map["join_width"] / k,
            "rows": [top, bottom],
            "edge_taper": [taper / k for taper in row_map["edge_taper"]],
            "right_minus_left_px": [
                [
                    row,
                    round(float(np.interp((row + 0.5) * k - 0.5, y, dx)) / k, 4),
                    round(float(np.interp((row + 0.5) * k - 0.5, y, dy)) / k, 4),
                ]
                for row in (top, bottom - 1)
            ],
        }

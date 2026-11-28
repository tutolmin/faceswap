#!/usr/bin/env python3
""" Alignments tool job for reporting alignments statistics and face resolutions """
from __future__ import annotations

import logging
import typing as T

from argparse import Namespace
import numpy as np

from lib.align.aligned_face import AlignedFace
from lib.logger import parse_class_init
from lib.utils import get_module_objects

if T.TYPE_CHECKING:
    from .media import AlignmentData
    from lib.align.objects import FileAlignments

logger = logging.getLogger(__name__)


class Stats:
    """ Output statistics about an alignments file, including face resolution metrics,
    mask summaries, and frame counts.

    Parameters
    ----------
    alignments: :class:`~tools.alignments.media.AlignmentData`
        The loaded alignments data
    arguments: :class:`argparse.Namespace`
        The command line arguments that called this job
    """
    def __init__(self, alignments: AlignmentData, arguments: Namespace) -> None:
        logger.debug(parse_class_init(locals()))
        self._alignments = alignments
        self._arguments = arguments
        logger.debug("Initialized %s", self.__class__.__name__)

    def process(self) -> None:
        """ Compile and output the statistics for the alignments file. """
        stats = self.compile_stats()
        self.output_stats(stats)

    @staticmethod
    def _process_face_mask(face: FileAlignments,
                           mask_counts: dict[str, int],
                           mask_details: dict[str, dict[str, T.Any]]) -> bool:
        """ Extract mask details from a face. Returns True if face has at least one mask. """
        if not face.mask:
            return False
        for name, mask_obj in face.mask.items():
            mask_counts[name] = mask_counts.get(name, 0) + 1
            if name not in mask_details:
                stored_size = getattr(mask_obj, "stored_size", None)
                centering = getattr(mask_obj, "stored_centering", None)
                if centering is not None and hasattr(centering, "value"):
                    centering_str = centering.value
                elif centering is not None:
                    centering_str = str(centering)
                else:
                    centering_str = "unknown"
                mask_details[name] = {
                    "stored_size": stored_size,
                    "centering": centering_str
                }
        return True

    @staticmethod
    def _process_face_size(face: FileAlignments) -> tuple[int, float]:
        """ Compute detector bounding box size and aligned extraction ROI size for a face. """
        bbox = max(face.w, face.h)
        roi_size = float(bbox)
        if face.landmarks_xy is not None and len(face.landmarks_xy) >= 68:
            try:
                aligned = AlignedFace(face.landmarks_xy)
                roi = aligned.original_roi
                calc_size = float(((roi[1][0] - roi[0][0]) ** 2 +
                                   (roi[1][1] - roi[0][1]) ** 2) ** 0.5)
                if not np.isnan(calc_size) and calc_size > 0:
                    roi_size = calc_size
            except Exception as err:
                logger.trace("Error computing AlignedFace ROI: %s", err)  # type:ignore
        return int(bbox), roi_size

    @staticmethod
    def _compile_mask_summary(mask_counts: dict[str, int],
                              mask_details: dict[str, dict[str, T.Any]],
                              faces_count: int) -> dict[str, dict[str, T.Any]]:
        """ Build the mask summary dictionary. """
        summary = {}
        for name, count in sorted(mask_counts.items()):
            percent = (count / faces_count * 100.0) if faces_count > 0 else 0.0
            details = mask_details.get(name, {})
            summary[name] = {
                "count": count,
                "percent": round(percent, 1),
                "stored_size": details.get("stored_size"),
                "centering": details.get("centering")
            }
        return summary

    @staticmethod
    def _get_recommendation(p75: float, p95: float) -> str:
        """ Generate training model resolution recommendation based on percentiles. """
        if p75 <= 280 and p95 <= 350:
            return ("Predominantly small/distant faces (<= 280px at 75th percentile). "
                    "A 256x256 model (e.g. Villain, Lightweight, Original) is well-suited. "
                    "Faces will retain sharpness with minimal upscaling needed.")
        if p75 <= 400 or p95 <= 460:
            return ("Moderate to large faces detected (up to ~400px at 75th percentile). "
                    "A 384x384 or 448x448 model (e.g. CLIPv_farl) is recommended to preserve "
                    "fine facial features and avoid upscaler temporal flickering.")
        return ("Frequent large close-up faces detected (> 450px). "
                "A high-resolution model (448x448 CLIPv_farl, DFL-SAEHD 512) is strongly "
                "recommended for crisp facial texture and avoiding loss of detail.")

    def _compile_size_stats(self,
                            roi_sizes: list[float],
                            bbox_sizes: list[int],
                            faces_count: int) -> dict[str, T.Any]:
        """ Compute distribution metrics and resolution buckets. """
        if faces_count == 0 or not roi_sizes:
            return {}

        roi_arr = np.array(roi_sizes)
        bbox_arr = np.array(bbox_sizes)

        b_under_256 = int(np.sum(roi_arr < 256))
        b_256_384 = int(np.sum((roi_arr >= 256) & (roi_arr < 384)))
        b_384_512 = int(np.sum((roi_arr >= 384) & (roi_arr <= 512)))
        b_over_512 = int(np.sum(roi_arr > 512))

        p75 = round(float(np.percentile(roi_arr, 75)), 1)
        p95 = round(float(np.percentile(roi_arr, 95)), 1)

        return {
            "roi": {
                "min": round(float(np.min(roi_arr)), 1),
                "p25": round(float(np.percentile(roi_arr, 25)), 1),
                "median": round(float(np.median(roi_arr)), 1),
                "p75": p75,
                "p95": p95,
                "max": round(float(np.max(roi_arr)), 1),
                "mean": round(float(np.mean(roi_arr)), 1)
            },
            "bbox": {
                "min": int(np.min(bbox_arr)),
                "p25": int(np.percentile(bbox_arr, 25)),
                "median": int(np.median(bbox_arr)),
                "p75": int(np.percentile(bbox_arr, 75)),
                "p95": int(np.percentile(bbox_arr, 95)),
                "max": int(np.max(bbox_arr)),
                "mean": round(float(np.mean(bbox_arr)), 1)
            },
            "buckets": {
                "< 256": {"count": b_under_256,
                          "percent": round(b_under_256 / faces_count * 100.0, 1)},
                "256 - 384": {"count": b_256_384,
                              "percent": round(b_256_384 / faces_count * 100.0, 1)},
                "384 - 512": {"count": b_384_512,
                              "percent": round(b_384_512 / faces_count * 100.0, 1)},
                "> 512": {"count": b_over_512,
                          "percent": round(b_over_512 / faces_count * 100.0, 1)}
            },
            "recommendation": self._get_recommendation(p75, p95)
        }

    def compile_stats(self) -> dict[str, T.Any]:
        """ Compile frame counts, mask inventory, and face resolution statistics.

        Returns
        -------
        dict
            Dictionary containing compiled alignments statistics
        """
        frames_count = self._alignments.frames_count
        faces_count = self._alignments.faces_count

        no_faces = sum(1 for val in self._alignments.data.values() if not val.faces)
        single_face = sum(1 for val in self._alignments.data.values() if len(val.faces) == 1)
        multi_faces = sum(1 for val in self._alignments.data.values() if len(val.faces) > 1)
        max_faces = max((len(val.faces) for val in self._alignments.data.values()), default=0)

        mask_counts: dict[str, int] = {}
        mask_details: dict[str, dict[str, T.Any]] = {}
        no_mask_count = 0

        roi_sizes: list[float] = []
        bbox_sizes: list[int] = []

        for val in self._alignments.data.values():
            for face in val.faces:
                has_mask = self._process_face_mask(face, mask_counts, mask_details)
                if not has_mask:
                    no_mask_count += 1
                bbox, roi_size = self._process_face_size(face)
                bbox_sizes.append(bbox)
                roi_sizes.append(roi_size)

        mask_summary = self._compile_mask_summary(mask_counts, mask_details, faces_count)
        size_stats = self._compile_size_stats(roi_sizes, bbox_sizes, faces_count)

        return {
            "file": self._alignments.file,
            "version": getattr(self._alignments, "version", 2.4),
            "frames": {
                "total": frames_count,
                "no_faces": no_faces,
                "single_face": single_face,
                "multi_faces": multi_faces,
                "max_faces_in_frame": max_faces
            },
            "faces": {
                "total": faces_count,
                "no_mask_count": no_mask_count
            },
            "masks": mask_summary,
            "sizes": size_stats
        }

    @staticmethod
    def _output_masks(stats: dict[str, T.Any]) -> None:
        """ Format and log mask inventory. """
        if not stats["masks"]:
            logger.info("No masks present in alignments file.")
            return
        for name, m_info in stats["masks"].items():
            size_str = f"{m_info['stored_size']}px" if m_info["stored_size"] else "N/A"
            cent_str = m_info["centering"] if m_info["centering"] else "N/A"
            logger.info("  - %-14s: %s faces (%s%%) | size: %s | centering: %s",
                        name, f"{m_info['count']:,}", m_info["percent"], size_str, cent_str)
        if stats["faces"]["no_mask_count"] > 0:
            logger.info("  - (without masks): %s faces", f"{stats['faces']['no_mask_count']:,}")

    @staticmethod
    def _output_sizes(sizes: dict[str, T.Any], sub_sep: str) -> None:
        """ Format and log face resolution metrics and buckets. """
        roi = sizes["roi"]
        bbox = sizes["bbox"]
        logger.info("  %-20s %-16s %-14s", "Metric", "Aligned Crop ROI", "Bounding Box")
        logger.info("  %-20s %13.1f px %11d px", "Min:", roi["min"], bbox["min"])
        logger.info("  %-20s %13.1f px %11d px", "25th Percentile:", roi["p25"], bbox["p25"])
        logger.info("  %-20s %13.1f px %11d px", "Median (50th):", roi["median"], bbox["median"])
        logger.info("  %-20s %13.1f px %11d px", "75th Percentile:", roi["p75"], bbox["p75"])
        logger.info("  %-20s %13.1f px %11d px", "95th Percentile:", roi["p95"], bbox["p95"])
        logger.info("  %-20s %13.1f px %11d px", "Max:", roi["max"], bbox["max"])
        logger.info("  %-20s %13.1f px %13.1f px", "Mean:", roi["mean"], bbox["mean"])

        logger.info(sub_sep)
        logger.info("RESOLUTION DISTRIBUTION (ALIGNED CROP)")
        logger.info(sub_sep)
        buckets = sizes["buckets"]
        for b_name, label in (("< 256", "Small / Distant"),
                              ("256 - 384", "Medium"),
                              ("384 - 512", "Large / Close-up"),
                              ("> 512", "Extreme Close-up")):
            b_data = buckets[b_name]
            b_title = f"{b_name} px:"
            logger.info("  %-14s %s faces (%5.1f%%)  [%s]",
                        b_title, f"{b_data['count']:,}", b_data["percent"], label)

        logger.info(sub_sep)
        logger.info("RECOMMENDATION:")
        logger.info("  75%% of faces are <= %.1fpx; 95%% are <= %.1fpx.",
                    roi["p75"], roi["p95"])
        logger.info("  %s", sizes["recommendation"])

    def output_stats(self, stats: dict[str, T.Any]) -> None:
        """ Format and print the compiled statistics to the logger/console.

        Parameters
        ----------
        stats: dict
            Dictionary of compiled alignments statistics from :meth:`compile_stats`
        """
        sep = "=" * 56
        sub_sep = "-" * 56

        logger.info(sep)
        logger.info("                 ALIGNMENTS STATISTICS")
        logger.info(sep)
        logger.info("Alignments File:    %s", stats["file"])
        logger.info("File Version:       %s", stats["version"])
        logger.info(sub_sep)
        logger.info("FRAMES & FACES")
        logger.info(sub_sep)

        frames = stats["frames"]
        faces = stats["faces"]
        f_total = frames["total"]
        logger.info("Total Frames:       %s", f"{f_total:,}")
        logger.info("Total Faces:        %s", f"{faces['total']:,}")

        if f_total > 0:
            pct_0 = frames["no_faces"] / f_total * 100.0
            pct_1 = frames["single_face"] / f_total * 100.0
            pct_m = frames["multi_faces"] / f_total * 100.0
            logger.info("Frames with 0 faces: %s (%s%%)",
                        f"{frames['no_faces']:,}", f"{pct_0:.1f}")
            logger.info("Frames with 1 face:  %s (%s%%)",
                        f"{frames['single_face']:,}", f"{pct_1:.1f}")
            logger.info("Frames with 2+ faces: %s (%s%%)",
                        f"{frames['multi_faces']:,}", f"{pct_m:.1f}")
            logger.info("Max faces in frame:  %s", frames["max_faces_in_frame"])

        logger.info(sub_sep)
        logger.info("MASK INVENTORY")
        logger.info(sub_sep)
        self._output_masks(stats)

        logger.info(sub_sep)
        logger.info("FACE RESOLUTION (SOURCE PIXELS)")
        logger.info(sub_sep)
        sizes = stats.get("sizes", {})
        if not sizes or "roi" not in sizes:
            logger.info("No face resolution data available (no faces detected).")
        else:
            self._output_sizes(sizes, sub_sep)

        logger.info(sep)


__all__ = get_module_objects(__name__)

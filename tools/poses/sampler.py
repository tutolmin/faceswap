#!/usr/bin/env python3
"""Sampling of face pose from the landmarks held in a FaceSwap alignments file"""
from __future__ import annotations

import logging
import os
import typing as T

from dataclasses import dataclass

import cv2
import numpy as np
from tqdm import tqdm

from lib.align import AlignedFace, Alignments, LandmarkType
from lib.utils import FaceswapError, get_module_objects

if T.TYPE_CHECKING:
    from collections.abc import Iterator

    import numpy.typing as npt

    from lib.align.objects import FileAlignments

logger = logging.getLogger(__name__)

_SOLVABLE_LANDMARKS = (LandmarkType.LM_2D_68, LandmarkType.LM_2D_98)
"""The landmark types that :class:`lib.align.pose.PoseEstimate` is able to solve a pose for"""


@dataclass
class PoseData:
    """Vectorised pose results for every usable face in an alignments file.

    Parameters
    ----------
    yaw
        The yaw of each sampled face
    pitch
        The pitch of each sampled face
    roll
        The roll of each sampled face
    frames
        The full path of the frame that each sample was taken from. Parallel to the
        :attr:`yaw`, :attr:`pitch` and :attr:`roll` arrays
    faces_total
        The total number of faces that exist in the alignments file
    faces_skipped
        The number of faces that were skipped for not holding 68 or 98 point landmarks,
        or for holding a degenerate landmark set
    """
    yaw: npt.NDArray[np.float32]
    pitch: npt.NDArray[np.float32]
    roll: npt.NDArray[np.float32]
    frames: list[str]
    faces_total: int
    faces_skipped: int

    @property
    def faces_used(self) -> int:
        """int: The number of faces that a pose was successfully solved for"""
        retval = len(self.yaw)
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval


class PoseSampler:
    """Samples the yaw, pitch and roll of every usable face in a FaceSwap alignments file.

    Faces are read from the alignments file's stored landmarks. No frames are decoded and
    no :class:`lib.align.AlignedFace` images are created, which is what allows a multi-hundred
    thousand face scan to complete quickly.

    Parameters
    ----------
    alignments_file
        The path to the ``.fsa`` alignments file to sample poses from

    Raises
    ------
    :class:`lib.utils.FaceswapError`
        If the given file does not exist, or does not contain any frames
    """
    def __init__(self, alignments_file: str) -> None:
        logger.debug("Initializing %s: (alignments_file: '%s')",
                     self.__class__.__name__, alignments_file)
        if not os.path.isfile(alignments_file):
            raise FaceswapError(f"Alignments file does not exist: '{alignments_file}'")
        folder, filename = os.path.split(alignments_file)
        self._alignments = Alignments(folder, filename=os.path.splitext(filename)[0])
        if not self._alignments.frames_count:
            raise FaceswapError(f"Alignments file contains no frames: '{alignments_file}'")
        self._faces_total = 0
        self._faces_skipped = 0
        self._warned = False
        logger.debug("Initialized %s", self.__class__.__name__)  # type:ignore[attr-defined]

    # << PROPERTIES >> #

    @property
    def alignments(self) -> Alignments:
        """The alignments file that poses are being sampled from."""
        return self._alignments

    # << PUBLIC METHODS >> #

    def sample(self) -> PoseData:
        """Obtain the poses of every usable face in the alignments file

        Returns
        -------
        :class:`tools.poses.sampler.PoseData`
            The vectorised poses of every face that could be sampled
        """
        self._faces_total = 0
        self._faces_skipped = 0
        self._warned = False
        samples = list(tqdm(self.sample_iter(), desc="Calculating poses"))
        frames = [item[0] for item in samples]
        faces_used = len(samples)
        self._log_skipped()
        retval = PoseData(
            yaw=np.array([item[2] for item in samples], dtype="float32"),
            pitch=np.array([item[3] for item in samples], dtype="float32"),
            roll=np.array([item[4] for item in samples], dtype="float32"),
            frames=frames,
            faces_total=self._faces_total,
            faces_skipped=self._faces_skipped)
        logger.debug("Sampled %s poses from %s faces (%s skipped)",  # type:ignore[attr-defined]
                     faces_used, retval.faces_total, retval.faces_skipped)
        return retval

    def sample_iter(self) -> Iterator[tuple[str, int, float, float, float]]:
        """Generate the pose of every usable face in the alignments file

        Yields
        ------
        frame_fullname
            The full path of the frame that the face was sampled from
        face_index
            The index of the face within its frame
        yaw
            The yaw of the face in Euler angles
        pitch
            The pitch of the face in Euler angles
        roll
            The roll of the face in Euler angles
        """
        for _, faces, face_count, frame_fullname in self._alignments.yield_faces():
            self._faces_total += face_count
            for face_index, alignment in enumerate(faces):
                pose = self._face_pose(alignment)
                if pose is None:
                    self._faces_skipped += 1
                    continue
                yaw, pitch, roll = pose
                yield frame_fullname, face_index, yaw, pitch, roll

    # << PRIVATE METHODS >> #

    def _face_pose(self, alignment: FileAlignments) -> tuple[float, float, float] | None:
        """Obtain the pose for a single face

        Parameters
        ----------
        alignment
            The alignments of the face to obtain the pose for

        Returns
        -------
        tuple
            The face's (yaw, pitch, roll) in Euler angles. ``None`` if the face does not hold
            68 or 98 point landmarks, or holds a landmark set that cannot be solved for
        """
        if self._get_landmark_type(alignment) not in _SOLVABLE_LANDMARKS:
            logger.trace("Skipping face: %s landmarks",  # type:ignore[attr-defined]
                         alignment.landmarks_xy.shape)
            return None
        try:
            pose = AlignedFace(alignment.landmarks_xy).pose
            retval = (pose.yaw, pose.pitch, pose.roll)
        except (cv2.error, ValueError) as err:
            logger.trace("Skipping face: %s", str(err))  # type:ignore[attr-defined]
            return None
        logger.trace("Sampled face: (yaw: %s, pitch: %s, roll: %s)",  # type:ignore[attr-defined]
                     *retval)
        return retval

    def _get_landmark_type(self, alignment: FileAlignments) -> LandmarkType:
        """Obtain the landmark type of the given face

        Any shape that :class:`lib.align.constants.LandmarkType` does not recognise is
        reported as :attr:`lib.align.constants.LandmarkType.LM_2D_4`, so that the face is
        skipped rather than raising

        Parameters
        ----------
        alignment
            The alignments of the face to obtain the landmark type for

        Returns
        -------
        :class:`lib.align.constants.LandmarkType`
            The landmark type of the face
        """
        try:
            retval = LandmarkType.from_shape(alignment.landmarks_xy.shape)
        except ValueError:
            logger.debug("Unrecognised landmark shape: %s",  # type:ignore[attr-defined]
                         alignment.landmarks_xy.shape)
            retval = LandmarkType.LM_2D_4
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    def _log_skipped(self) -> None:
        """Log the number of skipped faces at warning level, but only once per sample"""
        if not self._faces_skipped or self._warned:
            return
        logger.warning("%s faces were skipped for not holding 68 or 98 point landmarks, or "
                       "for holding a degenerate landmark set. Poses have been calculated "
                       "for the remaining %s faces", self._faces_skipped,
                       self._faces_total - self._faces_skipped)
        self._warned = True

    def __repr__(self) -> str:
        """String representation of the class.

        Returns
        -------
        str
            The string representation
        """
        return f"{self.__class__.__name__}(alignments: '{self._alignments.file}')"


__all__ = get_module_objects(__name__)

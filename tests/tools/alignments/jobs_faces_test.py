#!/usr/bin python3
""" Pytest unit tests for :mod:`tools.alignments.jobs_faces` """
from __future__ import annotations

import pytest

from lib.align.objects import PNGSource
from lib.logger import log_setup
# Need to setup logging to avoid trace/verbose errors
log_setup("DEBUG", f"{__name__}.log", "PyTest, False")

# pylint:disable=wrong-import-position
from tools.alignments.jobs_faces import FromFaces  # noqa:E402


def _source(filename: str, is_video: bool) -> PNGSource:
    """ Generate a :class:`~lib.align.objects.PNGSource` for testing.

    Parameters
    ----------
    filename
        The source filename to record on the PNG source
    is_video
        ``True`` if the source is a video, ``False`` if it is a still image

    Returns
    -------
    The PNG source information for a face
    """
    return PNGSource(alignments_version=2.4,
                     original_filename=filename,
                     face_index=0,
                     source_filename=filename,
                     source_is_video=is_video,
                     source_frame_dims=(1080, 1920))


@pytest.mark.parametrize(("source_filename", "source_is_video", "aggregate", "expected"), [
    pytest.param("movie_0001.png", True, True, "alignments.fsa", id="aggregate-video"),
    pytest.param("image_01.png", False, True, "alignments.fsa", id="aggregate-image"),
    pytest.param("movie_0001.png", True, False, "movie_alignments.fsa", id="default-video"),
    pytest.param("image_01.png", False, False, "alignments.fsa", id="default-image"),
])
def test_get_alignments_filename(source_filename: str,
                                 source_is_video: bool,
                                 aggregate: bool,
                                 expected: str) -> None:
    """ Test :meth:`tools.alignments.jobs_faces.FromFaces._get_alignments_filename`.

    Parameters
    ----------
    source_filename
        The source filename to record on the generated PNG source
    source_is_video
        ``True`` if the source is a video, ``False`` if it is a still image
    aggregate
        The value to pass to the ``aggregate`` parameter
    expected
        The expected alignments filename
    """
    source = _source(source_filename, source_is_video)
    assert FromFaces._get_alignments_filename(source, aggregate) == expected

***************
extract package
***************

The Extract Package handles the various plugins available for extracting face sets in Faceswap.

.. _pose-filter:

Pose Filter
===========

During extraction the align stage can discard faces whose orientation (yaw/pitch) falls
outside a coverage document produced by the ``poses`` tool. This is useful when extracting
from a source that only shows certain angles: faces at unseen orientations are dropped
rather than kept.

Workflow:

#. Build a pose document for the target alignments file:

   .. code-block:: bash

      python tools.py poses -a "/path/to/target_alignments.fsa" -o "/path/to/target_pose.json"

   Tune which orientations are kept with the poses tool's ``--bin-size``, ``--yaw-range``,
   ``--pitch-range`` and ``--region`` options. Run ``python tools.py poses --help`` for the
   full list, or open the tool from the GUI under **Tools → Poses**.

#. Run extraction with the align filter enabled and the document supplied:

   .. code-block:: bash

      python faceswap.py extract -i "/path/to/target" -o "/path/to/faces" \
          --align-filters --pose "/path/to/target_pose.json"

   Faces are dropped in the align stage, and the run log reports how many, e.g.
   ``[Align filter] Pose: 12``. The ``--pose`` option is long-only so that it never
   collides with ``--alignments`` (``-p``).

#. A missing or corrupt document never aborts a run: only the pose filter is disabled and
   a warning is logged. The same path can be set per-run from the CLI or as the
   ``pose_filter`` option in the Extract config.

.. contents:: Contents
   :local:
   :depth: 2

.. automodapi:: plugins.extract.base
   :include-all-objects:

|

align package
=============

.. automodapi:: plugins.extract.align.cv2_dnn
   :include-all-objects:

|
.. automodapi:: plugins.extract.align.dark_decoder
   :include-all-objects:

|
.. automodapi:: plugins.extract.align.fan
   :include-all-objects:

|
.. automodapi:: plugins.extract.align.hrnet
   :include-all-objects:

detect package
==============

.. automodapi:: plugins.extract.detect.cv2_dnn
   :include-all-objects:

|
.. automodapi:: plugins.extract.detect.mtcnn
   :include-all-objects:

|
.. automodapi:: plugins.extract.detect.retinaface
   :include-all-objects:

|
.. automodapi:: plugins.extract.detect.s3fd
   :include-all-objects:

mask package
============

.. automodapi:: plugins.extract.mask.bisenet_fp
   :include-all-objects:

|
.. automodapi:: plugins.extract.mask.custom
   :include-all-objects:

|
.. automodapi:: plugins.extract.mask.unet_dfl
   :include-all-objects:

|
.. automodapi:: plugins.extract.mask.vgg_clear
   :include-all-objects:

|
.. automodapi:: plugins.extract.mask.vgg_obstructed
   :include-all-objects:

identity package
================

.. automodapi:: plugins.extract.identity.vggface2
   :include-all-objects:

|
.. automodapi:: plugins.extract.identity.t_face
   :include-all-objects:

extract package
===============

.. automodapi:: plugins.extract.extract_config
   :include-all-objects:
   :no-inheritance-diagram:

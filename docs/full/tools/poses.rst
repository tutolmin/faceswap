*************
poses package
*************

The Poses tool calculates the yaw/pitch pose of every face in an alignments file and writes
a document describing which orientations were actually observed. The document can then be
used by the :ref:`extract pose filter <pose-filter>` to discard faces at orientations the
source never showed.

Workflow
========

#. Build a pose document from the target alignments file:

   .. code-block:: bash

      python tools.py poses -a "/path/to/target_alignments.fsa"

   By default this writes ``<alignments file>_pose.json`` alongside the alignments file.
#. Extract with the filter enabled:

   .. code-block:: bash

      python faceswap.py extract -i "/path/to/target" -o "/path/to/faces" \
          --align-filters --pose "/path/to/target_alignments_pose.json"

The GUI equivalent is available under **Tools → Poses**.

.. contents:: Contents
   :local:
   :depth: 2

.. automodapi:: tools.poses.cli
   :include-all-objects:

|
.. automodapi:: tools.poses.grid
   :include-all-objects:

|
.. automodapi:: tools.poses.plot
   :include-all-objects:

|
.. automodapi:: tools.poses.poses
   :include-all-objects:
   :no-inheritance-diagram:

|
.. automodapi:: tools.poses.sampler
   :include-all-objects:

|
.. automodapi:: tools.poses.store
   :include-all-objects:
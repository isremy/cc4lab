"""LLM judges for failure attribution: given the log of a stretch of an episode, name the agent and step at fault.

* ``planting``  plant a known mistake into an episode and measure its harm by replay
* ``textlog``   render a recorded episode as text
* ``cases``     a case = one log window + (if planted) the ground-truth agent and step; JSON on disk
* ``methods``   the judging methods and the baselines
* ``clients``   provider clients behind one call, and a dry-run client
* ``scoring``   agent accuracy, step accuracy within a tolerance, chance levels

Only ``planting``, ``textlog`` and ``cases.build_*`` import JAX.
"""

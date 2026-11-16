"""ROSpider training layer on top of Isaac Lab 2.3.1.

Subpackages:
  compat      run third_party/rospider-rl unmodified (paths, measured URDF, RS_* settings)
  export      checkpoint -> policy.onnx + policy_meta.json
  evaluation  compare training-sim and deployment-sim results in one table
"""

# Industrial arms

FANUC CRX-10iA (cobot, offset wrist), FANUC LR Mate 200iD, ABB IRB 1200-5/0.9, KUKA KR 6 R900 sixx, Universal Robots UR5e and Franka FR3 in one world,
each in the same task pose. Open it with `studio serve examples/industrial_arms`, then the Kinematics tab: "Arm
design" shows one arm's joint-axis geometry and what it means for its inverse kinematics, "Compare arms" runs the same
IK benchmark on all six. Results and the discussion: docs/design.md, section 3.13.

The robots are in the shared library `examples/robots` (`asset: lib://NAME`). Each entry holds the expanded URDF, only the meshes it uses, the license and SOURCE.md (repository, commit),
made with `tools/vendor_model.py`. The industrial support packages (ROS-Industrial) carry kinematics and geometry but
no inertia: the Checks tab says so.

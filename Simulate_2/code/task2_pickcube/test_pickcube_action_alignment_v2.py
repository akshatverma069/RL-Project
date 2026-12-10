import gym
import mani_skill2.envs
import numpy as np


def model_to_env_action(action):
    """
    Convert Meta-World-compatible model actions to ManiSkill2 actions.

    XYZ: same world-coordinate convention.
    Gripper: invert sign because ManiSkill2 uses negative to close.
    """
    action = np.asarray(action, dtype=np.float32).copy()
    action[3] *= -1.0
    return action


env = gym.make(
    "PickCube-v0",
    obs_mode="state",
    control_mode="pd_ee_delta_pos",
)

try:
    base = env.unwrapped
    arm = base.agent.controller.controllers["arm"]

    print("\n========== APPLY CORRECTED CONTROLLER ==========")

    # Set the coordinate frame.
    arm.config.frame = "base"

    # Set the normalized action's physical displacement range.
    arm.config.lower = -0.01
    arm.config.upper = 0.01

    # IMPORTANT: update the internal physical action space itself.
    # Changing config.lower/upper alone is insufficient after construction.
    arm._action_space = gym.spaces.Box(
        low=np.full(3, -0.01, dtype=np.float32),
        high=np.full(3, 0.01, dtype=np.float32),
        dtype=np.float32,
    )

    print("Frame:", arm.config.frame)
    print("Normalized action space:", arm.action_space)
    print("Physical action bounds:", arm._action_space.low,
          arm._action_space.high)

    assert arm.config.frame == "base"
    assert np.allclose(arm._action_space.low, -0.01)
    assert np.allclose(arm._action_space.high, 0.01)

    print("\n========== TEST WORLD-COORDINATE MOVEMENT ==========")

    tests = {
        "positive_x": ([0.5, 0, 0, 0], 0),
        "positive_y": ([0, 0.5, 0, 0], 1),
        "positive_z": ([0, 0, 0.5, 0], 2),
    }

    for name, (model_action, axis) in tests.items():

        env.seed(123)
        env.reset()

        before = base.tcp.pose.p.copy()

        for _ in range(3):
            env.step(model_to_env_action(model_action))

        after = base.tcp.pose.p.copy()
        displacement = after - before

        print(f"\n{name}")
        print("Model action:", model_action)
        print("TCP before:", before)
        print("TCP after:", after)
        print("World displacement:", displacement)

        assert displacement[axis] > 0, (
            f"{name}: expected positive world displacement "
            f"on axis {axis}"
        )

    print("\n========== TEST GRIPPER CONVERSION ==========")

    env.seed(123)
    env.reset()

    qpos_before = base.agent.robot.get_qpos()[-2:].copy()

    # Positive model gripper action should close the gripper.
    close_action = model_to_env_action([0, 0, 0, 1.0])

    for _ in range(5):
        env.step(close_action)

    qpos_closed = base.agent.robot.get_qpos()[-2:].copy()

    print("Before closing:", qpos_before)
    print("After closing:", qpos_closed)

    assert np.all(qpos_closed < qpos_before), (
        "Positive model gripper action did not close the gripper."
    )

    # Negative model gripper action should open the gripper.
    open_action = model_to_env_action([0, 0, 0, -1.0])

    for _ in range(5):
        env.step(open_action)

    qpos_open = base.agent.robot.get_qpos()[-2:].copy()

    print("After opening:", qpos_open)

    assert np.all(qpos_open > qpos_closed), (
        "Negative model gripper action did not open the gripper."
    )

    print("\n========== ALL ACTION TESTS PASSED ==========")

finally:
    env.close()

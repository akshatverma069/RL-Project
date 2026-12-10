from types import SimpleNamespace

import numpy as np

from envs.maniskill import make_env


env = make_env(
    SimpleNamespace(
        task="pick-cube",
        obs="state",
    )
)

try:
    base = env.unwrapped

    # Timeout wraps ManiSkillWrapper.
    wrapper = env.env

    print("\n========== RESET TEST ==========")

    obs0 = env.reset()

    print("Observation shape:", obs0.shape)
    print("Observation dtype:", obs0.dtype)

    assert obs0.shape == (39,)
    assert obs0.dtype == np.float32

    # Reset frames must be identical.
    np.testing.assert_allclose(
        obs0[:18],
        obs0[18:36],
        atol=1e-6,
    )

    print("Reset frame initialization: PASSED")

    # Internal history should now be the zero-action warm-up frame.
    warmup_frame = wrapper._last_reset_warmup_frame.copy()

    assert warmup_frame.shape == (18,)

    print("Reset warm-up step: PASSED")
    print("Warm-up TCP:", warmup_frame[:3])

    print("\n========== TRANSITION / HISTORY TEST ==========")

    tcp_before = base.tcp.pose.p.copy()

    action = np.array(
        [0.5, 0.0, 0.0, 0.0],
        dtype=np.float32,
    )

    obs1, reward, done, info = env.step(action)

    tcp_after = base.tcp.pose.p.copy()
    displacement = tcp_after - tcp_before

    print("Observation shape:", obs1.shape)
    print("Reward:", reward)
    print("Done:", done)
    print("Info:", info)
    print("TCP displacement:", displacement)

    assert obs1.shape == (39,)
    assert len(wrapper._last_substep_frames) == 2

    # The returned previous frame must be the first substep's
    # current frame, not the frame from before the action.
    np.testing.assert_allclose(
        obs1[18:36],
        wrapper._last_substep_frames[0],
        atol=1e-6,
    )

    np.testing.assert_allclose(
        obs1[:18],
        wrapper._last_substep_frames[1],
        atol=1e-6,
    )

    print("Per-simulator-step history: PASSED")

    assert displacement[0] > 0
    print("Positive world-X movement: PASSED")

    print("\n========== COORDINATE / QUATERNION TEST ==========")

    expected_tcp = base.tcp.pose.p.copy()
    expected_tcp[1] += wrapper.Y_OFFSET

    np.testing.assert_allclose(
        obs1[:3],
        expected_tcp,
        atol=1e-5,
    )

    raw_object_position = base.obj.pose.p.copy()
    raw_object_position[1] += wrapper.Y_OFFSET

    np.testing.assert_allclose(
        obs1[4:7],
        raw_object_position,
        atol=1e-5,
    )

    raw_quat = np.asarray(
        base.obj.pose.q,
        dtype=np.float32,
    )

    expected_quat = raw_quat[[1, 2, 3, 0]]

    np.testing.assert_allclose(
        obs1[7:11],
        expected_quat,
        atol=1e-5,
    )

    print("Y translation: PASSED")
    print("Quaternion ordering: PASSED")

    print("\n========== GRIPPER TEST ==========")

    qpos = base.agent.robot.get_qpos()

    expected_gripper = np.clip(
        (qpos[-2] + qpos[-1]) / 0.1,
        0.0,
        1.0,
    )

    np.testing.assert_allclose(
        obs1[3],
        expected_gripper,
        atol=1e-5,
    )

    qpos_before = qpos[-2:].copy()

    env.step(
        np.array(
            [0.0, 0.0, 0.0, 1.0],
            dtype=np.float32,
        )
    )

    qpos_closed = base.agent.robot.get_qpos()[-2:].copy()

    assert np.all(qpos_closed < qpos_before)

    env.step(
        np.array(
            [0.0, 0.0, 0.0, -1.0],
            dtype=np.float32,
        )
    )

    qpos_open = base.agent.robot.get_qpos()[-2:].copy()

    assert np.all(qpos_open > qpos_closed)

    print("Gripper feature: PASSED")
    print("Gripper action conversion: PASSED")

    print("\n========== ALL TESTS PASSED ==========")

finally:
    env.close()

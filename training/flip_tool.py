"""Fixed closed 2F-85 for the FLIP F simulation. No ROS or robot configuration changes."""
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

PREFIX = "gripper0_right_"
ANGLE = 0.7895196676254272  # bag 0010, finger_joint
JOINTS = ("finger_joint", "left_inner_finger_joint", "left_inner_knuckle_joint",
          "right_outer_knuckle_joint", "right_inner_finger_joint", "right_inner_knuckle_joint")
CLOSED = ANGLE * np.array([1., -1., 1.] * 2)
SIDES = ("left", "right")


def vector(x):
    return " ".join(map(str, x))


def bake_closed_tool(model, damping):
    """Compile the measured configuration into the link transforms, preserving inertias."""
    world = model.worldbody
    for name in ("finger1_12_cpl", "finger2_12_cpl"):
        tendon = model.tendon.find(f"fixed[@name='{PREFIX}{name}']")
        if tendon is None:
            raise ValueError(f"Missing Robotiq tendon {name}")
        model.tendon.remove(tendon)
    for name, angle in zip(JOINTS, CLOSED):
        joint = world.find(f".//joint[@name='{PREFIX}{name}']")
        body = world.find(f".//joint[@name='{PREFIX}{name}']/..")
        if (body is None or joint.get("pos") != "0 0 0" or joint.get("axis") != "1 0 0"
                or joint.get("type", "hinge") != "hinge"):
            raise ValueError(f"Incompatible Robotiq hinge {name}")
        quat = np.fromstring(body.get("quat", "1 0 0 0"), sep=" ")
        local = np.array([np.cos(angle/2), np.sin(angle/2), 0., 0.])
        baked = np.empty(4)
        mj.mju_mulQuat(baked, quat, local)
        body.set("quat", vector(baked))
        body.remove(joint)
        # robosuite indexes six positions and two actuators even for the constant
        # observation block. Isolate these channels from the robot and all contacts.
        channel = ET.SubElement(world, "body", name=PREFIX+name+"_channel")
        ET.SubElement(channel, "inertial", pos="0 0 0", mass="0.001", diaginertia="1e-6 1e-6 1e-6")
        channel.append(joint)
    for name in ("finger_joint", "right_outer_knuckle_joint"):
        actuator = model.actuator.find(f"position[@joint='{PREFIX}{name}']")
        actuator.set("kp", "0")

    # The unmodified pad boxes leave a 2.055 mm gap at the encoder angle.
    # Extend only their inward face to the centre plane (closed-pad assumption).
    for side in SIDES:
        pad = world.find(f".//geom[@name='{PREFIX}{side}_fingerpad_collision']")
        pos = np.fromstring(pad.get("pos"), sep=" ")
        size = np.fromstring(pad.get("size"), sep=" ")
        half_gap = .0306011 + .0376*np.cos(ANGLE) - .043*np.sin(ANGLE) + pos[1] - size[1]
        if not .001 < half_gap < .0011:
            raise ValueError("Unexpected pad dimensions")
        pos[1] -= half_gap/2
        size[1] += half_gap/2
        pad.attrib.update(pos=vector(pos), size=vector(size))
        for geom in world.iter("geom"):
            if geom.get("name", "").startswith(PREFIX+side+"_") and geom.get("solref") is not None:
                geom.set("solref", f"0.01 {damping}")


def reset_channels(board):
    m, d = board.sim.model._model, board.sim.data._data
    ids = [m.joint(PREFIX+j).id for j in JOINTS]
    d.qpos[m.jnt_qposadr[ids]] = CLOSED
    d.qvel[m.jnt_dofadr[ids]] = 0.
    board.sim.forward()


def check_tool(board):
    """Check both FK and collision geometry in the live training wrapper."""
    m, d = board.sim.model._model, board.sim.data._data
    site = board.robots[0].eef_site_id["right"]
    R = d.site_xmat[site].reshape(3, 3)
    weld = m.body_weldid[m.site_bodyid[site]]
    for geom in range(m.ngeom):
        if m.geom(geom).name.startswith(PREFIX):
            assert m.body_weldid[m.geom_bodyid[geom]] == weld
    assert m.ntendon == 0
    q = [d.qpos[m.jnt_qposadr[m.joint(PREFIX+j).id]] for j in JOINTS]
    np.testing.assert_allclose(q, CLOSED, atol=1e-10, rtol=0.)
    tips = []
    for side in SIDES:
        tip = m.geom(f"{PREFIX}{side}_fingertip_collision").id
        pad = m.geom(f"{PREFIX}{side}_fingerpad_collision").id
        tips.append(1000 * (R.T @ (d.geom_xpos[tip] - d.site_xpos[site])))
        offset = abs((R.T @ (d.geom_xpos[pad] - d.site_xpos[site]))[0])
        assert abs(offset - m.geom_size[pad, 1]) < 1e-8
        assert m.geom_contype[pad] and m.geom_contype[tip]
    np.testing.assert_allclose(tips, [[4.528, 0., -.699], [-4.528, 0., -.699]], atol=.002)
    return tips

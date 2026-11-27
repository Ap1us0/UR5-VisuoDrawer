"""Build the complete MuJoCo MJCF scene combining UR5e, parallel gripper, dual RGB cameras, drawer cabinet, and free cube."""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET


PROJECT_ROOT = Path(__file__).resolve().parent.parent
UR5E_XML_PATH = PROJECT_ROOT / "assets" / "ur5e" / "ur5e.xml"
GENERATED_SCENE_PATH = PROJECT_ROOT / "assets" / "ur5e_drawer_scene.xml"


GRIPPER_XML = """
<body name="gripper_mount" pos="0 0.1 0" quat="-1 1 0 0">
  <inertial mass="0.35" pos="0 0 0.04" diaginertia="0.0005 0.0005 0.0004"/>
  <!-- Palm / base of parallel gripper (chamfered industrial silhouette) -->
  <geom name="gripper_flange_vis" type="cylinder" pos="0 0 0.008" size="0.034 0.008" rgba="0.18 0.20 0.24 1" contype="0" conaffinity="0" group="2"/>
  <geom name="gripper_palm_vis" type="box" pos="0 0 0.028" size="0.048 0.022 0.020" rgba="0.15 0.17 0.20 1" contype="0" conaffinity="0" group="2"/>
  <geom name="gripper_palm_trim" type="box" pos="0 0 0.048" size="0.050 0.016 0.004" rgba="0.48 0.65 0.78 1" contype="0" conaffinity="0" group="2"/>
  <geom name="gripper_palm_col" type="box" pos="0 0 0.025" size="0.046 0.022 0.023" rgba="0.16 0.18 0.21 0" group="3"/>

  <!-- Wrist RGB camera mounted on the -Y side of palm looking directly at the fingertips (+Z) -->
  <camera name="wrist_cam" pos="0.0 -0.065 0.025" xyaxes="1 0 0 0 -0.879 0.476" fovy="60"/>

  <!-- TCP site right between fingertip pads -->
  <site name="tcp_site" pos="0 0 0.132" size="0.004" rgba="0.1 0.9 0.2 0.5" group="4"/>

  <!-- Left finger (slides along +X) -->
  <body name="left_finger" pos="0.008 0 0.050">
    <inertial mass="0.08" pos="0 0 0.045" diaginertia="0.00005 0.00005 0.00002"/>
    <joint name="left_finger_joint" type="slide" axis="1 0 0" range="0.0 0.040" damping="1.5" armature="0.01"/>
    <geom name="left_finger_arm" type="box" pos="0.006 0 0.038" size="0.006 0.012 0.042" rgba="0.24 0.27 0.31 1" condim="4" friction="1.4 0.02 0.002" solref="0.01 1" solimp="0.95 0.99 0.001"/>
    <geom name="left_finger_pad" type="box" pos="0.001 0 0.082" size="0.004 0.013 0.018" rgba="0.88 0.36 0.18 1" condim="4" friction="1.6 0.02 0.002" solref="0.01 1" solimp="0.95 0.99 0.001"/>
  </body>

  <!-- Right finger (slides along -X) -->
  <body name="right_finger" pos="-0.008 0 0.050">
    <inertial mass="0.08" pos="0 0 0.045" diaginertia="0.00005 0.00005 0.00002"/>
    <joint name="right_finger_joint" type="slide" axis="-1 0 0" range="0.0 0.040" damping="1.5" armature="0.01"/>
    <geom name="right_finger_arm" type="box" pos="-0.006 0 0.038" size="0.006 0.012 0.042" rgba="0.24 0.27 0.31 1" condim="4" friction="1.4 0.02 0.002" solref="0.01 1" solimp="0.95 0.99 0.001"/>
    <geom name="right_finger_pad" type="box" pos="-0.001 0 0.082" size="0.004 0.013 0.018" rgba="0.88 0.36 0.18 1" condim="4" friction="1.6 0.02 0.002" solref="0.01 1" solimp="0.95 0.99 0.001"/>
  </body>
</body>
"""

SCENE_WORLD_EXTRAS_XML = """
<extras>
  <light name="main_light" pos="0.35 -0.25 1.45" dir="-0.15 0.18 -1.0" diffuse="0.62 0.62 0.64" specular="0.22 0.22 0.24" directional="false" castshadow="true"/>
  <light name="fill_light" pos="-0.35 0.60 1.15" dir="0.35 -0.35 -0.85" diffuse="0.28 0.30 0.34" specular="0.08 0.08 0.10" directional="false" castshadow="false"/>

  <!-- Third-person cameras -->
  <camera name="front_cam" pos="0.14 0.62 0.56" xyaxes="-0.92 -0.38 0.0 0.24 -0.58 0.78" fovy="46"/>
  <camera name="overview_cam" pos="0.95 0.68 0.66" xyaxes="-0.58 0.81 0.0 -0.45 -0.32 0.83" fovy="46"/>

  <!-- Floor & table -->
  <geom name="floor" type="plane" pos="0 0 -0.75" size="2.5 2.5 0.1" material="floor_mat"/>
  <body name="table" pos="0.38 0.0 -0.025">
    <geom name="table_top" type="box" size="0.58 0.52 0.025" material="table_mat" condim="4" friction="0.9 0.01 0.001"/>
  </body>

  <!-- Drawer cabinet placed in front-right workspace, opening toward -X -->
  <body name="cabinet" pos="0.65 -0.14 0.0">
    <!-- Outer shell (open on -X side, recessed slightly behind handle for clean top-down grasp) -->
    <geom name="cab_bottom" type="box" pos="0.008 0.0 0.005" size="0.107 0.110 0.005" material="cabinet_mat"/>
    <geom name="cab_top" type="box" pos="0.012 0.0 0.132" size="0.103 0.110 0.008" material="cabinet_mat"/>
    <geom name="cab_back" type="box" pos="0.107 0.0 0.068" size="0.008 0.110 0.062" material="cabinet_mat"/>
    <geom name="cab_left" type="box" pos="0.008 0.102 0.068" size="0.107 0.008 0.062" material="cabinet_mat"/>
    <geom name="cab_right" type="box" pos="0.008 -0.102 0.068" size="0.107 0.008 0.062" material="cabinet_mat"/>

    <!-- Sliding drawer tray (slides along -X from 0.0 to 0.16 m) -->
    <body name="drawer" pos="0.0 0.0 0.012">
      <inertial mass="0.45" pos="0.0 0.0 0.04" diaginertia="0.002 0.002 0.003"/>
      <joint name="drawer_slide" type="slide" axis="-1 0 0" range="0.0 0.165" damping="4.5" frictionloss="0.6" armature="0.02"/>

      <!-- Drawer box walls (open top so cube drops inside) -->
      <geom name="drawer_floor" type="box" pos="0.0 0.0 0.005" size="0.095 0.088 0.005" material="drawer_mat" condim="4" friction="1.0 0.01 0.001"/>
      <geom name="drawer_front" type="box" pos="-0.098 0.0 0.052" size="0.008 0.090 0.052" material="drawer_front_mat" condim="4" friction="0.8 0.01 0.001"/>
      <geom name="drawer_back" type="box" pos="0.090 0.0 0.044" size="0.006 0.088 0.040" material="drawer_mat"/>
      <geom name="drawer_left" type="box" pos="0.0 0.084 0.044" size="0.094 0.006 0.040" material="drawer_mat"/>
      <geom name="drawer_right" type="box" pos="0.0 -0.084 0.044" size="0.094 0.006 0.040" material="drawer_mat"/>

      <!-- Drawer handle bar (along Y axis) + standoffs -->
      <geom name="handle_post_l" type="box" pos="-0.124 0.036 0.066" size="0.020 0.006 0.006" material="handle_mat"/>
      <geom name="handle_post_r" type="box" pos="-0.124 -0.036 0.066" size="0.020 0.006 0.006" material="handle_mat"/>
      <geom name="drawer_handle" type="box" pos="-0.144 0.0 0.066" size="0.007 0.044 0.008" material="handle_mat" condim="4" friction="1.5 0.02 0.002"/>
      <site name="handle_site" pos="-0.144 0.0 0.066" size="0.004" rgba="1 0.8 0.1 0.5" group="4"/>
      <site name="drawer_center_site" pos="-0.010 0.0 0.045" size="0.005" rgba="0.2 0.8 1.0 0.5" group="4"/>
    </body>
  </body>

  <!-- Free rigid-body target cube on the table (no weld/attachment cheats) -->
  <body name="target_cube" pos="0.42 0.15 0.022">
    <freejoint name="cube_freejoint"/>
    <inertial mass="0.09" pos="0 0 0" diaginertia="0.000027 0.000027 0.000027"/>
    <geom name="cube_geom" type="box" size="0.021 0.021 0.021" material="cube_mat" condim="4" friction="1.2 0.01 0.001" solref="0.01 1" solimp="0.95 0.99 0.001"/>
  </body>
</extras>
"""


def build_scene_xml(output_path: Path | None = None) -> Path:
    """Parse official UR5e MJCF and inject gripper, cameras, table, drawer cabinet, and target cube."""
    out = output_path or GENERATED_SCENE_PATH
    tree = ET.parse(UR5E_XML_PATH)
    root = tree.getroot()
    root.attrib["model"] = "ur5e_visuodrawer"

    # Fix meshdir relative to assets/ur5e_drawer_scene.xml
    compiler = root.find("compiler")
    if compiler is not None:
        compiler.attrib["meshdir"] = "ur5e/assets"

    # Simulation option: 2 ms timestep with implicitfast + noslip iterations for crisp grasping
    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.attrib["timestep"] = "0.002"
    option.attrib["integrator"] = "implicitfast"
    option.attrib["noslip_iterations"] = "3"

    # Studio-grade offscreen visual quality: 4x MSAA, 4K soft shadows, subtle haze
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="960")
    ET.SubElement(visual, "quality", shadowsize="4096", offsamples="4")
    ET.SubElement(visual, "headlight", ambient="0.24 0.25 0.27", diffuse="0.26 0.26 0.28", specular="0.10 0.10 0.12")
    ET.SubElement(visual, "rgba", haze="0.18 0.24 0.32 1")

    # Add studio skybox, materials & textures to <asset>
    asset = root.find("asset")
    assert asset is not None
    ET.SubElement(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1="0.80 0.86 0.93",
        rgb2="0.42 0.50 0.60",
        width="512",
        height="512",
    )
    ET.SubElement(
        asset,
        "texture",
        name="grid_tex",
        type="2d",
        builtin="checker",
        rgb1="0.84 0.86 0.89",
        rgb2="0.77 0.80 0.84",
        width="512",
        height="512",
    )
    ET.SubElement(asset, "material", name="table_mat", texture="grid_tex", texrepeat="10 10", reflectance="0.03", specular="0.12", shininess="0.2")
    ET.SubElement(asset, "material", name="floor_mat", rgba="0.18 0.20 0.23 1", specular="0.05")
    ET.SubElement(asset, "material", name="cabinet_mat", rgba="0.30 0.36 0.44 1", specular="0.2")
    ET.SubElement(asset, "material", name="drawer_mat", rgba="0.72 0.62 0.48 1", specular="0.15")
    ET.SubElement(asset, "material", name="drawer_front_mat", rgba="0.58 0.48 0.36 1", specular="0.15")
    ET.SubElement(asset, "material", name="handle_mat", rgba="0.92 0.72 0.16 1", specular="0.4")
    ET.SubElement(asset, "material", name="cube_mat", rgba="0.86 0.20 0.20 1", specular="0.25")

    # Attach gripper to wrist_3_link and orient UR5e base so q0=0 faces +X workspace cleanly
    worldbody = root.find("worldbody")
    assert worldbody is not None
    base_body = worldbody.find("./body[@name='base']")
    if base_body is not None:
        base_body.attrib["quat"] = "1 0 0 0"
    wrist3 = worldbody.find(".//body[@name='wrist_3_link']")
    assert wrist3 is not None, "Could not find wrist_3_link in ur5e.xml"
    wrist3.append(ET.fromstring(GRIPPER_XML))

    # Append lights, cameras, table, drawer cabinet, and target cube
    extras = ET.fromstring(SCENE_WORLD_EXTRAS_XML)
    for elem in list(extras):
        worldbody.append(elem)

    # Couple left and right finger symmetrically via equality constraint
    equality = ET.SubElement(root, "equality")
    ET.SubElement(equality, "joint", joint1="left_finger_joint", joint2="right_finger_joint", polycoef="0 1 0 0 0")

    # Add gripper actuator
    actuator = root.find("actuator")
    assert actuator is not None
    ET.SubElement(
        actuator,
        "position",
        name="gripper_act",
        joint="left_finger_joint",
        ctrlrange="0.0 0.040",
        kp="120",
        kv="12",
        forcerange="-45 45",
    )

    # Remove original 6-DoF keyframe (since qpos now has 6 arm + 2 finger + 1 drawer + 7 freejoint = 16 DoF)
    keyframe = root.find("keyframe")
    if keyframe is not None:
        root.remove(keyframe)

    out.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree, space="  ")
    tree.write(out, encoding="utf-8", xml_declaration=False)
    return out


if __name__ == "__main__":
    path = build_scene_xml()
    print(f"Generated scene XML at: {path}")

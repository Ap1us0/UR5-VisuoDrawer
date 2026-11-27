"""Build Stage-2 MuJoCo scene: UR5e + dual RGB cameras + drawer + 3 distinct objects (red cube, blue cube, green cylinder)."""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

from .scene_builder import GRIPPER_XML, PROJECT_ROOT, UR5E_XML_PATH


GENERATED_LANG_SCENE_PATH = PROJECT_ROOT / "assets" / "ur5e_lang_drawer_scene.xml"


LANG_SCENE_WORLD_EXTRAS_XML = """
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
    <geom name="cab_bottom" type="box" pos="0.008 0.0 0.005" size="0.107 0.110 0.005" material="cabinet_mat"/>
    <geom name="cab_top" type="box" pos="0.012 0.0 0.132" size="0.103 0.110 0.008" material="cabinet_mat"/>
    <geom name="cab_back" type="box" pos="0.107 0.0 0.068" size="0.008 0.110 0.062" material="cabinet_mat"/>
    <geom name="cab_left" type="box" pos="0.008 0.102 0.068" size="0.107 0.008 0.062" material="cabinet_mat"/>
    <geom name="cab_right" type="box" pos="0.008 -0.102 0.068" size="0.107 0.008 0.062" material="cabinet_mat"/>

    <body name="drawer" pos="0.0 0.0 0.012">
      <inertial mass="0.45" pos="0.0 0.0 0.04" diaginertia="0.002 0.002 0.003"/>
      <joint name="drawer_slide" type="slide" axis="-1 0 0" range="0.0 0.165" damping="4.5" frictionloss="0.6" armature="0.02"/>

      <geom name="drawer_floor" type="box" pos="0.0 0.0 0.005" size="0.095 0.088 0.005" material="drawer_mat" condim="4" friction="1.0 0.01 0.001"/>
      <geom name="drawer_front" type="box" pos="-0.098 0.0 0.052" size="0.008 0.090 0.052" material="drawer_front_mat" condim="4" friction="0.8 0.01 0.001"/>
      <geom name="drawer_back" type="box" pos="0.090 0.0 0.044" size="0.006 0.088 0.040" material="drawer_mat"/>
      <geom name="drawer_left" type="box" pos="0.0 0.084 0.044" size="0.094 0.006 0.040" material="drawer_mat"/>
      <geom name="drawer_right" type="box" pos="0.0 -0.084 0.044" size="0.094 0.006 0.040" material="drawer_mat"/>

      <geom name="handle_post_l" type="box" pos="-0.124 0.036 0.066" size="0.020 0.006 0.006" material="handle_mat"/>
      <geom name="handle_post_r" type="box" pos="-0.124 -0.036 0.066" size="0.020 0.006 0.006" material="handle_mat"/>
      <geom name="drawer_handle" type="box" pos="-0.144 0.0 0.066" size="0.007 0.044 0.008" material="handle_mat" condim="4" friction="1.5 0.02 0.002"/>
      <site name="handle_site" pos="-0.144 0.0 0.066" size="0.004" rgba="1 0.8 0.1 0.5" group="4"/>
      <site name="drawer_center_site" pos="-0.010 0.0 0.045" size="0.005" rgba="0.2 0.8 1.0 0.5" group="4"/>
    </body>
  </body>

  <!-- 3 free rigid-body objects on the table (randomly permuted across workspace slots on reset) -->
  <body name="red_cube" pos="0.38 0.10 0.022">
    <freejoint name="red_cube_jnt"/>
    <inertial mass="0.09" pos="0 0 0" diaginertia="0.000027 0.000027 0.000027"/>
    <geom name="red_cube_geom" type="box" size="0.021 0.021 0.021" material="red_cube_mat" condim="4" friction="1.2 0.01 0.001" solref="0.01 1" solimp="0.95 0.99 0.001"/>
  </body>

  <body name="blue_cube" pos="0.48 0.10 0.022">
    <freejoint name="blue_cube_jnt"/>
    <inertial mass="0.09" pos="0 0 0" diaginertia="0.000027 0.000027 0.000027"/>
    <geom name="blue_cube_geom" type="box" size="0.021 0.021 0.021" material="blue_cube_mat" condim="4" friction="1.2 0.01 0.001" solref="0.01 1" solimp="0.95 0.99 0.001"/>
  </body>

  <body name="green_cyl" pos="0.43 0.22 0.022">
    <freejoint name="green_cyl_jnt"/>
    <inertial mass="0.085" pos="0 0 0" diaginertia="0.000025 0.000025 0.000025"/>
    <geom name="green_cyl_geom" type="cylinder" size="0.021 0.021" material="green_cyl_mat" condim="4" friction="1.25 0.01 0.001" solref="0.01 1" solimp="0.95 0.99 0.001"/>
  </body>
</extras>
"""


def build_lang_scene_xml(output_path: Path | None = None) -> Path:
    """Build Stage-2 multi-object MJCF scene."""
    out = output_path or GENERATED_LANG_SCENE_PATH
    tree = ET.parse(UR5E_XML_PATH)
    root = tree.getroot()
    root.attrib["model"] = "ur5e_lang_visuodrawer"

    compiler = root.find("compiler")
    if compiler is not None:
        compiler.attrib["meshdir"] = "ur5e/assets"

    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.attrib["timestep"] = "0.002"
    option.attrib["integrator"] = "implicitfast"
    option.attrib["noslip_iterations"] = "3"

    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="960")
    ET.SubElement(visual, "quality", shadowsize="4096", offsamples="4")
    ET.SubElement(visual, "headlight", ambient="0.24 0.25 0.27", diffuse="0.26 0.26 0.28", specular="0.10 0.10 0.12")
    ET.SubElement(visual, "rgba", haze="0.18 0.24 0.32 1")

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
    ET.SubElement(asset, "material", name="red_cube_mat", rgba="0.88 0.18 0.18 1", specular="0.25")
    ET.SubElement(asset, "material", name="blue_cube_mat", rgba="0.18 0.42 0.88 1", specular="0.25")
    ET.SubElement(asset, "material", name="green_cyl_mat", rgba="0.18 0.74 0.34 1", specular="0.25")

    worldbody = root.find("worldbody")
    assert worldbody is not None
    base_body = worldbody.find("./body[@name='base']")
    if base_body is not None:
        base_body.attrib["quat"] = "1 0 0 0"
    wrist3 = worldbody.find(".//body[@name='wrist_3_link']")
    assert wrist3 is not None
    wrist3.append(ET.fromstring(GRIPPER_XML))

    extras = ET.fromstring(LANG_SCENE_WORLD_EXTRAS_XML)
    for elem in list(extras):
        worldbody.append(elem)

    equality = ET.SubElement(root, "equality")
    ET.SubElement(equality, "joint", joint1="left_finger_joint", joint2="right_finger_joint", polycoef="0 1 0 0 0")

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

    keyframe = root.find("keyframe")
    if keyframe is not None:
        root.remove(keyframe)

    out.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree, space="  ")
    tree.write(out, encoding="utf-8", xml_declaration=False)
    return out

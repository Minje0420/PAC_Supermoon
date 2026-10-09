"""LeRobot RobotKinematics 의 FK 부분만 떼어낸 것 (placo 만 있으면 동작).

lerobot 패키지 전체를 설치하면 torch, huggingface_hub 등 무거운 의존성이 따라온다.
IK 솔버가 쓰는 건 forward_kinematics 하나뿐이라, 그 부분만 같은 동작으로 옮겼다.
원본: lerobot/model/kinematics.py (Apache-2.0, HuggingFace)
"""
import numpy as np
import placo


class RobotKinematics:
    def __init__(self, urdf_path, target_frame_name="gripper_frame_link", joint_names=None):
        self.robot = placo.RobotWrapper(str(urdf_path))
        self.target_frame_name = target_frame_name
        self.joint_names = list(self.robot.joint_names()) if joint_names is None else joint_names

    def forward_kinematics(self, joint_pos_deg):
        # 원본과 똑같이 '도(degree)' 입력을 받는다
        q = np.deg2rad(np.asarray(joint_pos_deg)[: len(self.joint_names)])
        for name, v in zip(self.joint_names, q):
            self.robot.set_joint(name, float(v))
        self.robot.update_kinematics()
        return self.robot.get_T_world_frame(self.target_frame_name)

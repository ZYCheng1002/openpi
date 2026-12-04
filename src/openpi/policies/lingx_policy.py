"""灵犀双臂机器人的输入、动作和位姿表示转换。

原始状态和动作均为 30 维，排列为：左臂关节角 7 维、左臂末端位姿 7 维、
右臂关节角 7 维、右臂末端位姿 7 维、左右夹爪开度各 1 维。原始四元数
使用 xyzw 顺序；转换后的 16 维末端位姿数据使用 wxyz 顺序。模型输入为
关节模式下的 16 维关节角和夹爪，或末端位姿模式下的 20 维 xyz、Rot6D 和夹爪。
"""

import dataclasses

import einops
import numpy as np
from scipy.spatial.transform import Rotation

from openpi import transforms
from openpi.models import model as _model

LINGX_ACTION_DIM = 16  # 双臂各 7 个关节角和 1 个夹爪开度，共 16 维。


def make_lingx_example() -> dict:
    """构造一条用于检查数据流程的模拟观测，末端姿态使用单位 xyzw 四元数。"""
    state = np.random.rand(30).astype(np.float32)
    state[10:14] = state[24:28] = [0, 0, 0, 1]
    return {
        "observation/state": state,
        "observation/image": np.random.randint(256, size=(480, 640, 3), dtype=np.uint8),
        "observation/left_wrist_image": np.random.randint(256, size=(480, 640, 3), dtype=np.uint8),
        "observation/right_wrist_image": np.random.randint(256, size=(480, 640, 3), dtype=np.uint8),
        "prompt": "pick up the object with both hands",
    }


def _parse_image(image) -> np.ndarray:
    """将图像转换为 uint8 类型的 HWC 格式；输入也可以是 CHW 格式。"""
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


def _normalize_quat(quat: np.ndarray) -> np.ndarray:
    """沿最后一维归一化四元数，避免非单位四元数影响旋转计算。"""
    return quat / np.maximum(np.linalg.norm(quat, axis=-1, keepdims=True), 1e-8)


def _quat_to_rot6d(quat: np.ndarray) -> np.ndarray:
    """将 wxyz 四元数转换为旋转矩阵前两列组成的 6 维表示。"""
    quat = _normalize_quat(np.asarray(quat, dtype=np.float32))
    w, x, y, z = np.moveaxis(quat, -1, 0)
    return np.stack([
        1 - 2 * (y * y + z * z),
        2 * (x * y + w * z),
        2 * (x * z - w * y),
        2 * (x * y - w * z),
        1 - 2 * (x * x + z * z),
        2 * (y * z + w * x),
    ], axis=-1).astype(np.float32)


@dataclasses.dataclass(frozen=True)
class LingXInputs(transforms.DataTransformFn):
    """将灵犀数据字段转换为 Pi0 所需格式，训练和推理共用。

    关节模式重排为左臂关节、左夹爪、右臂关节、右夹爪；末端位姿模式
    重排为每侧 xyz、wxyz 四元数和夹爪。四元数会在后续变换中转成 Rot6D。
    """

    model_type: _model.ModelType
    state_desc: str = "joint"  # 状态表示形式："joint"（关节角）或 "eef"（末端位姿）
    pose_type: str = "quat"  # 末端位姿格式；目前支持 "quat"（四元数）

    def __call__(self, data: dict) -> dict:
        left_wrist_image = _parse_image(data["observation/left_wrist_image"])
        stereo_right_image = _parse_image(data["observation/image"])
        right_wrist_image = _parse_image(data["observation/right_wrist_image"])

        state = self._convert_state_or_actions(data["observation/state"])

        # 将三路相机图像和机器人状态组装成模型输入，并标记图像均有效。
        inputs = {
            "state": state,
            "image": {
                "base_0_rgb": stereo_right_image,  # 顶部相机
                "left_wrist_0_rgb": left_wrist_image,  # 左腕相机
                "right_wrist_0_rgb": right_wrist_image,  # 右腕相机
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
            },
        }

        if "actions" in data:
            inputs["actions"] = self._convert_state_or_actions(data["actions"])

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs

    def _convert_state_or_actions(self, values) -> np.ndarray:
        # 数据集张量通常位于 CPU；推理输入也可能已经是 NumPy 数组。
        values = np.asarray(values, dtype=np.float32)
        if values.shape[-1] != 30:
            raise ValueError(f"原始灵犀状态或动作应为 30 维，实际形状为 {values.shape}")

        if self.state_desc == "joint":
            return np.concatenate([
                values[..., 0:7],
                values[..., 28:29],
                values[..., 14:21],
                values[..., 29:30],
            ], axis=-1)
        if self.state_desc == "eef":
            if self.pose_type != "quat":
                raise ValueError(f"不支持的末端位姿类型：{self.pose_type}")
            # 原始四元数为 xyzw；此处重排为单位 wxyz，供后续相对旋转和 Rot6D 转换使用。
            left_quat = _normalize_quat(values[..., [13, 10, 11, 12]])
            right_quat = _normalize_quat(values[..., [27, 24, 25, 26]])
            return np.concatenate([
                values[..., 7:10],
                left_quat,
                values[..., 28:29],
                values[..., 21:24],
                right_quat,
                values[..., 29:30],
            ], axis=-1)
        raise ValueError(f"不支持的状态表示形式：{self.state_desc}")


def _rot6d_to_quat(values: np.ndarray) -> np.ndarray:
    """将 Rot6D 还原为单位 wxyz 四元数。"""
    if values.size == 0:
        return np.empty((*values.shape[:-1], 4), dtype=np.float32)
    first, second = values[..., :3], values[..., 3:]
    first = first / np.maximum(np.linalg.norm(first, axis=-1, keepdims=True), 1e-8)
    second = second - np.sum(first * second, axis=-1, keepdims=True) * first
    second = second / np.maximum(np.linalg.norm(second, axis=-1, keepdims=True), 1e-8)
    matrix = np.stack([first, second, np.cross(first, second)], axis=-1)
    quat = Rotation.from_matrix(matrix.reshape(-1, 3, 3)).as_quat()
    return quat[:, [3, 0, 1, 2]].reshape((*values.shape[:-1], 4)).astype(np.float32)


def _rot6d_to_matrix(values: np.ndarray) -> np.ndarray:
    """将 Rot6D 解码为旋转矩阵，并用 Gram-Schmidt 正交化两列向量。"""
    first, second = values[..., :3], values[..., 3:]
    first = first / np.maximum(np.linalg.norm(first, axis=-1, keepdims=True), 1e-8)
    second = second - np.sum(first * second, axis=-1, keepdims=True) * first
    second = second / np.maximum(np.linalg.norm(second, axis=-1, keepdims=True), 1e-8)
    return np.stack([first, second, np.cross(first, second)], axis=-1)


def _matrix_to_rot6d(matrix: np.ndarray) -> np.ndarray:
    """取旋转矩阵前两列，编码为 6 维旋转表示。"""
    return np.concatenate([matrix[..., :, 0], matrix[..., :, 1]], axis=-1).astype(np.float32)


def _convert_eef_rot6d_actions(data: dict, *, absolute: bool) -> dict:
    """在绝对末端位姿与相对状态的动作之间转换。

    20 维布局为左臂 xyz(3)、Rot6D(6)、夹爪(1)，再接右臂同样的 10 维。
    相对位置使用 action_position - state_position；相对旋转使用
    R_action @ R_state.T。绝对化时执行对应逆运算，夹爪及末尾模型补齐维度保持不变。
    """
    result = dict(data)
    state = np.asarray(data["state"], dtype=np.float32)
    source = np.asarray(data["actions"], dtype=np.float32)
    if state.shape[-1] < 20 or source.shape[-1] < 20:
        raise ValueError("灵犀末端位姿 Rot6D 转换要求状态和动作至少为 20 维")

    actions = source.copy()
    for pos_start, rot_start in ((0, 3), (10, 13)):
        state_pos = state[..., pos_start : pos_start + 3]
        action_pos = source[..., pos_start : pos_start + 3]
        state_rot = _rot6d_to_matrix(state[..., rot_start : rot_start + 6])
        action_rot = _rot6d_to_matrix(source[..., rot_start : rot_start + 6])
        state_pos = np.expand_dims(state_pos, axis=-2)
        state_rot = np.expand_dims(state_rot, axis=-3)
        if absolute:
            actions[..., pos_start : pos_start + 3] = action_pos + state_pos
            actions[..., rot_start : rot_start + 6] = _matrix_to_rot6d(action_rot @ state_rot)
        else:
            actions[..., pos_start : pos_start + 3] = action_pos - state_pos
            actions[..., rot_start : rot_start + 6] = _matrix_to_rot6d(action_rot @ np.swapaxes(state_rot, -1, -2))

    result["actions"] = actions
    return result


@dataclasses.dataclass(frozen=True)
class LingXDeltaRot6DActions(transforms.DataTransformFn):
    """将绝对末端动作转换为相对于当前绝对状态的动作，状态本身保持绝对值。"""

    def __call__(self, data: dict) -> dict:
        if "actions" not in data:
            return data
        return _convert_eef_rot6d_actions(data, absolute=False)


@dataclasses.dataclass(frozen=True)
class LingXAbsoluteRot6DActions(transforms.DataTransformFn):
    """把模型输出的相对末端动作结合当前状态还原为绝对动作。"""

    def __call__(self, data: dict) -> dict:
        if "actions" not in data:
            return data
        return _convert_eef_rot6d_actions(data, absolute=True)


@dataclasses.dataclass(frozen=True)
class LingXQuatToRot6D(transforms.DataTransformFn):
    """将 16 维 xyz/wxyz 四元数/夹爪数据编码为 20 维 xyz/Rot6D/夹爪数据。"""

    def __call__(self, data: dict) -> dict:
        result = dict(data)
        for key in ("state", "actions"):
            if key not in data:
                continue
            values = np.asarray(data[key], dtype=np.float32)
            if values.shape[-1] != 16:
                raise ValueError(f"Expected 16 LingX quaternion dimensions, got {values.shape}")
            result[key] = np.concatenate([
                values[..., :3], _quat_to_rot6d(values[..., 3:7]), values[..., 7:11],
                _quat_to_rot6d(values[..., 11:15]), values[..., 15:16],
            ], axis=-1)
        return result


@dataclasses.dataclass(frozen=True)
class LingXRot6DToQuat(transforms.DataTransformFn):
    """将状态和动作中的 Rot6D 解码为四元数；相对动作应先还原为绝对姿态。"""

    def __call__(self, data: dict) -> dict:
        result = dict(data)
        for key in ("state", "actions"):
            if key not in data:
                continue
            values = np.asarray(data[key], dtype=np.float32)
            if values.shape[-1] < 20:
                raise ValueError(f"灵犀 Rot6D 数据至少应为 20 维，实际形状为 {values.shape}")
            result[key] = np.concatenate([
                values[..., :3], _rot6d_to_quat(values[..., 3:9]), values[..., 9:13],
                _rot6d_to_quat(values[..., 13:19]), values[..., 19:20],
            ], axis=-1)
        return result


@dataclasses.dataclass(frozen=True)
class LingXOutputs(transforms.DataTransformFn):
    """截取并返回 16 维机器人动作，供推理输出使用。

    关节模式下为双臂关节角和夹爪；末端位姿模式下为双臂 xyz、wxyz 四元数和夹爪。
    """

    action_dim: int = LINGX_ACTION_DIM

    def __call__(self, data: dict) -> dict:
        actions = np.asarray(data["actions"])
        return {"actions": actions[..., : self.action_dim]}

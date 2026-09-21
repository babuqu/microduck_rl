"""Microduck velocity (walking) environment.

The main locomotion task: velocity-command tracking + head-pose commands.
The reward/regularization recipe is locomotion-focused (lean tracking +
gait/feet terms, curriculum-ramped action-rate smoothing), with:

  - foot_slip kept at -0.1 (deliberately weak — stronger was too restrictive
    for this robot's pivot-heavy turning)
  - fixed, modest command ranges (ang ±1.0 makes turning learnable) instead of
    a widening curriculum that outpaced the robot's capability
  - turn-in-place: 15% of envs get lin=0 + |ang| ∈ [0.4, 1.0] (2026-07 audit:
    independent uniform sampling makes spin-on-the-spot ~2% of data → untrained)
  - head_pose_tracking as a primary objective, plus an EMA-based head_pose_bias
    penalty that prices only the escapable DC head droop (see below)
  - body_pose tracking infra kept intact but DISABLED (weight 0) so the obs
    slot stays alive for envs that use it

中文说明：
Microduck 速度（行走）环境——主 locomotion 任务：速度指令跟踪 + 头部位姿指令。
奖励/正则化配方以运动为中心（倾斜跟踪 + 步态/足端项，action_rate 平滑按
课程渐进加权），要点：

  - foot_slip 保持 -0.1（刻意偏弱——更强会限制这台机器人以枢轴为主的转向）
  - 固定、适中的指令范围（角速度 ±1.0 让转向可学），不用超出机器人能力的
    拓宽式课程
  - 原地旋转：15% 环境被指令 lin=0 + |ang| ∈ [0.4, 1.0]（2026-07 审计：
    独立均匀采样使原地旋转仅占约 2% 数据 → 训练不到）
  - head_pose_tracking 为主要目标，另加基于 EMA 的 head_pose_bias 惩罚，
    只对"可逃脱的"头部 DC 下垂计价（见下）
  - body_pose 跟踪基础设施保留但禁用（权重 0），保持 obs 槽位存活，
    供需要它的环境使用
"""

import math  # 数学函数（sqrt、log、radians 等，用于把方差转 std、角度转弧度等）
from copy import deepcopy  # 深拷贝；用于复制 cfg 中的可变引用对象，避免多个 env cfg 互相污染

NUM_STEPS_PER_ENV = 24  # 每个 env 每个 PPO iteration 采集的步数；所有 step-based 课程都按 iter × 24 计算
# 被指令原地旋转的环境比例（线速度=0，角速度绝对值 ∈ [0.4·最大值, 最大值]）。
# Fraction of envs commanded to spin on the spot (lin=0, |ang| ∈ [0.4·max, max]).
TURN_IN_PLACE_FRACTION = 0.15

# Symmetry 对称性（镜像损失，默认关闭）
ENABLE_SYMMETRY = False

# 领域随机化开关 / Domain randomization toggles
ENABLE_COM_RANDOMIZATION = True  # 随机化躯干（trunk_base）质心位置
ENABLE_HEAD_COM_RANDOMIZATION = True  # Randomize CoM of the head assembly bodies / 随机化头部组件各刚体的质心
ENABLE_KP_RANDOMIZATION = False # Was True / 电机 KP 增益随机化（曾为 True）
ENABLE_KD_RANDOMIZATION = False # Was True / 电机 KD 增益随机化（曾为 True）
ENABLE_MASS_INERTIA_RANDOMIZATION = True  # Can enable once walking is stable / 质量+惯量随机化（行走稳定后可开启）
ENABLE_JOINT_FRICTION_RANDOMIZATION = True  # Scales BAM's friction budget per-env via FrictionDRBamActuator.friction_scale / 通过 friction_scale 按环境缩放 BAM 的摩擦预算
ENABLE_JOINT_DAMPING_RANDOMIZATION = False  # 关节阻尼随机化
ENABLE_ARMATURE_RANDOMIZATION = True  # Reflected rotor inertia (microban-style). DOES affect BAM (armature is set, not zeroed). / 转子反射惯量（microban 风格）。对 BAM 生效（armature 是被设置而非清零）。
ENABLE_VELOCITY_PUSHES = True  # Velocity-based pushes for robustness training / 基于速度的推扰，用于鲁棒性训练
ENABLE_IMU_ORIENTATION_RANDOMIZATION = True  # Simulates mounting errors / 模拟 IMU 安装误差
ENABLE_ENCODER_BIAS = True  # Per-env joint encoder calibration offset (actor obs sees joint_pos + bias) / 每环境恒定的关节编码器标定偏移（actor 观测读 joint_pos + bias）
ENABLE_BASE_ORIENTATION_RANDOMIZATION = False  # Randomize initial tilt to force reactive behavior / 随机化初始倾斜，迫使策略学会响应

# 头部/躯干位姿指令跟踪（取代旧的颈部偏置扰动方案）。
# 头部位姿：neck/head 各关节相对 HOME 的 4 维增量；速度环境将其作为主要跟踪
# 目标。躯干位姿：[x, y, z, roll, pitch, yaw] 的 6 维增量；速度环境只采样小
# 范围 + 极小奖励权重，让输入神经元保持活性但不主导策略（standup 环境再调高）。
# Head/body pose command tracking (replaces the old neck-offset disturbance scheme).
# Head pose: 4D deltas-from-HOME on neck/head joints; vel env tracks these as a
# primary objective. Body pose: 6D delta in [x, y, z, roll, pitch, yaw]; vel env
# samples small ranges + tiny reward weight so input neurons stay alive but
# tracking isn't the priority (standup env raises the weight).
HEAD_POSE_CMD_RESAMPLE_S = (2.0, 5.0)  # 头部位姿指令每 2-5 秒重新采样一次（避免策略死盯单一目标）
BODY_POSE_CMD_RESAMPLE_S = (2.0, 5.0)  # 躯干位姿指令重采样间隔（同上）

# 观测配置 / Observation configuration
USE_PROJECTED_GRAVITY = True  # True 时用投影重力代替原始加速度计读数

# 领域随机化范围（按需调整）/ Domain randomization ranges (adjust as needed)
# 保守且已被验证稳定的范围——需要时可逐步加大
# Conservative ranges proven to be stable - can increase gradually if needed
COM_RANDOMIZATION_RANGE = 0.003  # 初始 ±3mm，经课程渐进至 ±8mm (±3mm initial, ramped to ±8mm via curriculum)
# 头部质心随机化：每个 episode 对头部组件的每个刚体重新采样
# （neck → neck_pitch → yaw_roll_motion → head-roll 刚体）。与上面躯干质心
# 随机化相同的非累积机制。head-roll 刚体在 walk 模型名为 bottom_head_shell、
# 在 2026-07 roller 模型名为 jaw_soft，故用交替正则。注意：bearing_roll 并非
# 头部刚体——在两个模型里它都是右髋 yaw 连杆（trunk_base 的子级）；它一直被
# 误列在此，仅为保持既有 DR 行为而保留。
# Head CoM randomization: applied per-episode to every body of the head assembly
# (neck → neck_pitch → yaw_roll_motion → head-roll body). Same non-accumulating
# mechanism as the trunk CoM randomization above. The head-roll body is named
# bottom_head_shell in the walk model and jaw_soft in the 2026-07 roller model,
# hence the alternation. NOTE: bearing_roll is NOT a head body — in both models
# it is the right-hip-yaw link (child of trunk_base); it has always been listed
# here by mistake and is kept only to preserve existing DR behavior.
HEAD_COM_RANDOMIZATION_RANGE = 0.003  # 初始 ±3mm，经课程渐进 (±3mm initial, ramped via curriculum)
HEAD_BODY_NAMES = (
    "neck",                       # 颈部基座刚体
    "neck_pitch",                 # 颈部俯仰刚体（pitch 关节）
    "yaw_roll_motion",            # 头部 yaw+roll 复合运动刚体
    "(bottom_head_shell|jaw_soft)",  # 头壳刚体（walk 模型叫 bottom_head_shell，roller 模型叫 jaw_soft，用正则交替匹配）
    "bearing_roll",               # 历史遗留：实际是右髋 yaw 连杆，非头部，保留以维持既有 DR 行为（见上注释）
)
MASS_INERTIA_RANDOMIZATION_RANGE = (0.95, 1.05)  # 质量与惯量一同缩放 ±5% (±5% applied to BOTH mass and inertia together)
KP_RANDOMIZATION_RANGE = (0.85, 1.15)  # ±15%
KD_RANDOMIZATION_RANGE = (0.9, 1.1)  # ±10%（可加大到 0.8-1.2）
JOINT_FRICTION_RANDOMIZATION_RANGE = (0.9, 1.1)  # 关节摩擦缩放范围
JOINT_DAMPING_RANDOMIZATION_RANGE = (0.9, 1.1)  # 关节阻尼缩放范围
ARMATURE_RANDOMIZATION_RANGE = (0.9, 1.1)  # 转子反射惯量 ±10%（microban：dr.joint_armature，同范围）
VELOCITY_PUSH_INTERVAL_S = (3.0, 6.0)  # 每 3-6 秒施加一次推扰
# 速度改变范围（m/s）。曾为 ±0.5——每 3-6 秒一次、比最大步速（0.4）还大的加性
# 冲击，会训练出长期"神经质"的摔倒恢复步态（2026-07 审计）。±0.3 在保留抗推扰
# 鲁棒性的同时，让更平静的步态成为最优。
# Velocity change range in m/s. Was ±0.5 — an ADDITIVE kick larger than max walk
# speed (0.4) every 3-6 s trains a permanently nervous fall-recovery gait
# (2026-07 audit). ±0.3 keeps push robustness while letting a calmer gait be optimal.
VELOCITY_PUSH_RANGE = (-0.3, 0.3)
# IMU 安装误差最高 6°（随机轴）。注意：零均值（随机轴）——训练的是对失准*幅度*
# 的容忍，不是俯仰偏置。真实主板系统性 ~5° 俯仰偏置在运行时源头修正
# （imu-pitch-offset），不在这里。
IMU_ORIENTATION_RANDOMIZATION_ANGLE = 6.0  # up-to-6° random-axis IMU mounting error. NOTE: zero-centered (random axis) — trains tolerance to misalignment *magnitude*, NOT a pitch bias. The real board's systematic ~5° pitch offset is corrected at the source in the runtime (imu-pitch-offset), not here.
ENCODER_BIAS_RANGE = (-0.015, 0.015)  # 每关节编码器偏移 ±0.86°（每环境恒定）
BASE_ORIENTATION_MAX_PITCH_DEG = 10.0  # episode 开始时前后倾斜 ±10°
BASE_ORIENTATION_MAX_ROLL_DEG = 5.0  # episode 开始时左右倾斜 ±5°

import mujoco as _mujoco  # MuJoCo 原生 Python 绑定；别名 _mujoco 仅用于类型注解（如 MjSpec）
import mjlab.terrains as terrain_gen  # mjlab 内置地形生成器库（BoxFlatTerrainCfg 等都在此命名空间下）
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg  # 地形生成器的配置类（size/rows/cols/sub_terrains 等字段）

from mjlab.envs import ManagerBasedRlEnvCfg  # mjlab 基于 manager 的 RL 环境配置基类——本文件返回的就是它的实例
from mjlab.envs.mdp import dr  # mjlab 自带的领域随机化 (domain randomization) 操作函数库
from mjlab.envs.mdp.actions import JointPositionActionCfg  # 关节位置动作的配置类（输出 = 关节目标角度）
from mjlab.managers import (  # mjlab 的各种"管理项"配置类（env 的 reward/event/obs/curriculum/termination 都用它包装）
    CurriculumTermCfg,  # 课程项：按 step 阶段调整 env 参数或奖励权重
    EventTermCfg,  # 事件项：在 reset/interval/startup 时机触发的函数（DR、推扰、重置等）
    ObservationTermCfg,  # 观测项：策略/价值网络看到的输入
    RewardTermCfg,  # 奖励项：环境每步计算的奖励
    TerminationTermCfg,  # 终止项：决定何时提前结束 episode（如摔倒、NaN）
)
from mjlab.managers.scene_entity_config import SceneEntityCfg  # 场景实体引用配置——按名字 + joint/body/geom 正则圈定作用范围
from mjlab.rl import (  # mjlab 的 RL 训练侧配置
    RslRlOnPolicyRunnerCfg,  # PPO on-policy runner 的顶层配置（含 actor/critic/algorithm/运行元数据）
    RslRlModelCfg,  # actor / critic 网络结构配置（hidden_dims/activation/normalization）
)
from mjlab.sensor import (  # mjlab 传感器相关配置类
    ContactMatch,  # 接触匹配规则（按 geom/body/subtree 名字 + 正则匹配接触对象）
    ContactSensorCfg,  # 接触传感器配置（primary/secondary 双方匹配，输出 found/force）
    ObjRef,  # 对象引用（type + name + entity，用于传感器指向某个 site/body）
    RingPatternCfg,  # 射线采样图案（环形 / 单环等），用于地形高度扫描
    TerrainHeightSensorCfg,  # 地形高度射线传感器配置（从某 frame 向下打射线测地形）
)
from mjlab.tasks.velocity import mdp  # mjlab velocity 任务的 MDP 函数库（base_lin_vel/push_by_setting_velocity 等）
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg  # 速度指令采样器配置（twist 指令）
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg  # mjlab 通用 velocity 模板工厂——本文件的起点
from mjlab.utils.noise import UniformNoiseCfg as Unoise  # 均匀噪声配置（观测加噪用），别名 Unoise 更短

from mjlab_microduck.robot.microduck_constants import MICRODUCK_WALK_ROBOT_CFG  # walk 版机器人模型 cfg（MJCF + actuator + 关节名等）
from mjlab_microduck.tasks import mdp as microduck_mdp  # 本仓自定义的 MDP 函数（reward/event/obs/curriculum 全在 tasks/mdp.py）
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg, SYMMETRY_CFG  # 对称镜像损失配置（默认 OFF）

# Microduck 专用粗糙地形：比默认 ROUGH_TERRAINS_CFG 温和得多。
# 机器人抬脚只有 ~1-2 cm，台阶上限设为 1.5 cm。
# Microduck-specific rough terrain: much gentler than the default ROUGH_TERRAINS_CFG.
# The robot can only lift its feet ~1-2 cm, so steps are capped at 1.5 cm.
MICRODUCK_ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),# 地块尺寸（m）
    border_width=20.0,# 边界宽度（m）
    num_rows=10,# 行数
    num_cols=20,# 列数
    sub_terrains={  # 子地形字典——每个 key 是地形名，value 是该地形的配置 + 比例（proportion 之和应 ≤ 1.0）
        "flat": terrain_gen.BoxFlatTerrainCfg(proportion=0.25),# 平面地形
        "pyramid_stairs": terrain_gen.BoxPyramidStairsTerrainCfg(
            proportion=0.25,# 台阶地形比例
            step_height_range=(0.0, 0.015),  # 台阶最高 1.5 cm（默认 10 cm）(max 1.5 cm (vs 10 cm default))
            step_width=0.15,# 台阶宽度（m）
            platform_width=2.0,# 平台宽度（m）
            border_width=1.0,# 边界宽度（m）
        ),
        # 注意：已移除 BoxInvertedPyramidStairsTerrainCfg——它把 env_origin_z 设为
        # 坑底（负值），导致重置时 root_z = 0.12 + env_origin_z ≈ −0.10 m，机器人
        # 出生在坑底之下并穿地。
        # NOTE: BoxInvertedPyramidStairsTerrainCfg removed — it sets env_origin_z to the pit
        # bottom (negative), causing resets at root_z = 0.12 + env_origin_z ≈ −0.10 m which
        # places the robot below the pit floor and makes it fall through the ground.
        # 起伏鹅卵石地面：每格随机高度偏移。
        # 8m 地块上 grid_width=0.12 → 66×66 = 4 356 盒/地块 → 总计 ~26 万 → OOM。
        # 0.45 m 给出 17×17 = 289 盒/地块 → 总计 ~1.7 万（border = 0.35 m ✓）。
        # 不能整除地形尺寸（8.0 m）：0.45 × 17 = 7.65 ✓
        # Uneven cobblestone-like ground: random per-cell height offsets.
        # grid_width=0.12 on an 8m patch = 66×66 = 4 356 boxes/patch → ~261 K total → OOM.
        # 0.45 m gives 17×17 = 289 boxes/patch → ~17 K total (border = 0.35 m ✓).
        # Must not divide evenly into terrain size (8.0 m): 0.45 × 17 = 7.65 ✓
        "random_grid": terrain_gen.BoxRandomGridTerrainCfg(
            proportion=0.30,# 随机网格地形比例
            grid_width=0.45,# 网格宽度（m）
            grid_height_range=(0.0, 0.010),  # 最高 1 cm (max 1 cm)
            platform_width=1.5,# 平台宽度（m）  
        ),
        # 缓坡（高度场金字塔，平台在顶部——机器人出生在平台上，随指令重采样在
        # 坡面上下/横向行走）。slope_range 是 rise/run：按难度 0.03→0.10 ≈
        # 1.7°→5.7°——小机器人配小坡。不用倒置版（见上面倒金字塔 env_origin 的
        # 同类穿地风险）。vertical_scale=0.001 把量化台阶控制在 1 mm，使缓坡平滑
        # 而非 5 mm 台阶的楼梯。
        # Gentle slopes (heightfield pyramid, platform on TOP — robot spawns on
        # the flat platform and walks down/up/across the slope as commands
        # resample). slope_range is rise/run: 0.03→0.10 ≈ 1.7°→5.7° by
        # difficulty — small robot, small slopes. NOT inverted (see the
        # inverted-pyramid env_origin note above — same pit-spawn risk class).
        # vertical_scale=0.001 keeps quantization steps at 1 mm so a gentle
        # slope is smooth instead of a staircase of 5 mm ledges.
        "pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.20,# 缓坡地形比例
            slope_range=(0.03, 0.10),# 缓坡范围（rise/run）
            platform_width=2.0,# 平台宽度（m）
            vertical_scale=0.001,# 垂直缩放因子（m）
        ),
    },
    add_lights=False,  # 不在地块上方加 MuJoCo 灯光（MJWarp 不需要灯光即可渲染）
)


def _soften_terrain_contacts(spec: _mujoco.MjSpec) -> None:
    """软化地形盒体 geom 接触，降低边缘接触导致的 NaN 不稳定。

    参数 (Args):
        spec: MuJoCo 的 MjSpec 对象——场景的完整规格描述（所有 body / geom /
            joint / actuator 都挂在其上）。mjlab 在编译模型前会把场景 spec 传
            给本函数，让我们在 spec 上原地修改 geom 的接触参数，再由 mjlab
            编译为最终可仿真的 MjModel。返回值无（原地修改）。

    盒体地形中相邻 geom 高度不同；脚落在高度突变的硬边上时接触法向会
    不稳定，可能在 MuJoCo 求解器中产生冲击性 NaN 力。

    将 solref 时间常数加倍（0.02 → 0.04 s）使接触弹簧软 2 倍——足以阻尼
    该不稳定，且不会明显改变宏观行走物理。应用于 "terrain" body 的全部
    geom（TerrainGenerator 生成的所有盒子都挂在该 body 下）。

    English: Soften terrain box geom contacts to reduce edge-contact NaN instability.
    Box terrains place adjacent geoms at different heights. The hard edges where
    heights change cause contact normal instability when feet land on them, which
    can produce impulsive NaN forces in the MuJoCo solver.
    Doubling the solref time constant (0.02 → 0.04 s) makes contact springs
    2× softer — enough to damp the instability without noticeably changing the
    macro-level walking physics. Applied to all geoms in the "terrain" body,
    which contains every box generated by TerrainGenerator.
    """
    body = spec.body("terrain")# 地形体
    count = 0# 地形 geom 数量
    for geom in body.geoms:  # 遍历 "terrain" body 下挂的所有盒子 geom（TerrainGenerator 生成的全部都在这里）
        geom.solref = [0.04, 1.0]   # 时间常数软 2 倍（默认 0.02）(2× softer time constant (default: 0.02))
        geom.solimp = [0.85, 0.95, 0.001, 0.5, 2.0]  # 阻抗略软 (slightly softer impedance)
        count += 1# 地形 geom 数量
    print(f"[rough terrain] spec_fn: softened {count} terrain geoms (solref=0.04)")# 打印软化后的 geom 数量


def make_microduck_velocity_env_cfg(
    play: bool = False,  # 是否在训练时播放环境
    rough: bool = False,  # 是否软化地形盒体 geom 接触
) -> ManagerBasedRlEnvCfg:
    """创建 Microduck 速度跟踪环境配置。

    本函数是 Microduck 行走任务的配置工厂：以 mjlab 的通用 velocity 模板
    (make_velocity_env_cfg) 为起点，按 Microduck 机器人（14 自由度双足、
    BAM 执行器、61D 观测契约）覆写机器人模型、传感器、奖励、领域随机化、
    指令、课程、地形与 PPO 训练参数，组装成可直接训练的 env cfg。

    参数 (Args):
        play: True = 用于 play 模式（加载已训练策略回放），会放宽一些可视化
            友好的参数——例如推扰间隔更短、地形 curriculum 关闭、地形地块
            更少（5×5）便于眼睛跟踪。False = 正常训练默认值。
        rough: True = 启用粗糙盒体地形（pyramid_stairs / random_grid /
            pyramid_slope 等），并加装 _soften_terrain_contacts 来软化相邻
            盒体边缘的硬接触、放大 nconmax 与求解器迭代次数以避免 NaN。
            False = 用平面地形（terrain_type="plane"）。

    返回 (Returns):
        ManagerBasedRlEnvCfg——完整的、可被 mjlab runner 直接训练的环境配置
        对象。注册到 tasks/__init__.py 后由 `uv run train <TASK_ID>` 使用。
    """

    std_standing = {  # 站立时（指令=0）pose 奖励的逐关节高斯 std——越小越紧
        # 下半身——更紧，站立（指令=0）时把机器人锁在 HOME 姿态
        # Lower body — tighter to keep the robot in home pose when standing
        r".*hip_yaw.*": 0.1,     # 大腿左右转）弧度 0.1→0.06→0.05 — 保持 5° 内扣站姿（脚底放平），阻止腿外撇 (hold the 5°-inward stance (sole sits flat), stop leg splay)
        r".*hip_roll.*": 0.05,  # 大腿左右倾斜）弧度 0.1→0.06→0.05 — 保持 5° 内扣站姿（脚底放平），阻止腿外撇 (hold the 5°-inward stance (sole sits flat), stop leg splay)
        r".*hip_pitch.*": 0.15, # 大腿前后抬）弧度 0.1→0.06→0.05 — 保持 5° 内扣站姿（脚底放平），阻止腿外撇 (hold the 5°-inward stance (sole sits flat), stop leg splay)
        r".*knee.*": 0.15,    # 膝盖弯）弧度 0.1→0.06→0.05 — 保持 5° 内扣站姿（脚底放平），阻止腿外撇 (hold the 5°-inward stance (sole sits flat), stop leg splay)
        r".*ankle.*": 0.1,     # 脚踝）弧度 0.1→0.06→0.05 — 保持 5° 内扣站姿（脚底放平），阻止腿外撇 (hold the 5°-inward stance (sole sits flat), stop leg splay)
    }

    std_walking = {  # 行走时（指令≠0）pose 奖励的逐关节高斯 std——比站立略松，允许迈步
        # 下半身 (Lower body)
        r".*hip_yaw.*": 0.3,     # 0.1→0.06→0.05 — 保持 5° 内扣站姿，阻止腿摆到竖直 (hold the 5°-inward stance, stop the leg splay to vertical)
        r".*hip_roll.*": 0.05,  # 0.1→0.06→0.05 — 保持 5° 内扣站姿，阻止腿摆到竖直 (hold the 5°-inward stance, stop the leg splay to vertical)
        r".*hip_pitch.*": 0.4, # 0.1→0.06→0.05 — 保持 5° 内扣站姿，阻止腿摆到竖直 (hold the 5°-inward stance, stop the leg splay to vertical)
        r".*knee.*": 0.4,     # 0.1→0.06→0.05 — 保持 5° 内扣站姿，阻止腿摆到竖直 (hold the 5°-inward stance, stop the leg splay to vertical)
        r".*ankle.*": 0.25, # was 0.15 / 曾为 0.15
    }

    site_names = ["left_foot", "right_foot"]  # 双脚 site 名（用于射线传感器挂载点、reward 选脚等）

    # 足端接触传感器——顺序为左、右 (Contact sensor for feet - LEFT, RIGHT order)
    feet_ground_cfg = ContactSensorCfg(
        name="feet_ground_contact",  # 传感器名（reward / obs / nan_state 都用它引用）
        primary=ContactMatch(  # 接触的"主体"一方——这里按 geom 名匹配双脚
            mode="geom",  # 按 geom 名字匹配（vs body / subtree）
            pattern=r"^(left_foot_collision|right_foot_collision)$",  # 左脚在前，右脚在后 (LEFT foot first, RIGHT foot second)
            entity="robot",  # 这两个 geom 挂在 "robot" 实体上
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),  # 接触的"对方"——terrain body（即地面/地形盒体）
        fields=("found", "force"),  # 输出字段：found=是否接触(True/False)、force=法向接触力(N)
        reduce="netforce",  # 多个接触点合并为净力（向量求和）
        num_slots=1,  # 历史槽数（1=只看当前步；>1 可看最近 N 步）
        track_air_time=True,  # 记录每只脚从离地到再次触地的空中时间（air_time 奖励必备）
    )

    self_collision_cfg = ContactSensorCfg(
        name="self_collision",  # 自碰撞传感器名
        primary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),  # 主体：trunk_base 子树（机器人自身）
        secondary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),  # 对方：也是 trunk_base 子树——即"自身对自身"的接触
        fields=("found",),  # 只输出是否发生自碰撞（不需要力大小）
        reduce="none",  # 不合并——任一接触点 found=True 即为发生
        num_slots=1,  # 单步历史
    )

    # mjlab 1.3.0：foot_height 观测与 foot_clearance/foot_swing_height 奖励
    # 现在由每只脚的地形高度射线传感器驱动（此前基于 site_pos）。
    # 对应 microban 的 foot_height_scan。
    # mjlab 1.3.0: foot_height obs + foot_clearance/foot_swing_height rewards are
    # now driven by a per-foot terrain-height ray sensor (was site_pos based).
    # Mirrors microban's foot_height_scan.
    foot_height_scan_cfg = TerrainHeightSensorCfg(
        name="foot_height_scan",  # 传感器名——foot_height obs、foot_clearance/foot_swing_height reward 都用它
        frame=tuple(ObjRef(type="site", name=s, entity="robot") for s in site_names),  # 射线发射点：绑在 left_foot / right_foot 两个 site 上，每只脚一组射线
        pattern=RingPatternCfg.single_ring(radius=0.04, num_samples=2),  # 单环图案：半径 4 cm，2 条射线（够测脚下方地形高度，开销小）
        ray_alignment="yaw",  # 射线方向随机器人 yaw 对齐世界（不走 yaw 就走 body frame——这里跟 yaw）
        max_distance=1.0,  # 射线最大长度 1 m（脚到地面最多几厘米，1 m 足够穿透到地形）
        exclude_parent_body=True,  # 不让射线碰到发射点所在的父刚体（避免脚自己挡住射线）
        include_geom_groups=(0,),  # 只测 geom group 0（地形盒体都在 group 0，避开机器人的碰撞 geom）
        debug_vis=False,  # 不在 viewer 里画射线（训练时关闭省算力；debug 时改 True）
    )

    foot_frictions_geom_names = (  # 双脚脚底 geom 名——用于 foot_friction 事件随机化摩擦系数
        "left_foot_collision",
        "right_foot_collision",
    )

    # 基础配置 (Base configuration)
    # make_velocity_env_cfg() 是 mjlab 自带的通用速度跟踪 env 模板：它已经
    # 装好了基座观测（projected_gravity / base_ang_vel / joint_pos / joint_vel）、
    # 速度指令 twist、一组 locomotion 默认奖励项（track_linear_velocity、
    # air_time、foot_slip、upright、pose…）以及 actor/critic 两组观测布局。
    # 下面所有的 cfg.rewards[...]= / cfg.events[...]= / cfg.observations[...]=
    # 都是在这份模板之上做 Microduck 专属的覆盖、删除或新增。
    cfg = make_velocity_env_cfg()

    # 机器人设置 (Robot setup)
    # 把上面定义好的机器人模型（walk 版本：只含脚部碰撞体）放进场景，命名为 "robot"。
    # 后面所有 reward / sensor / action 都通过这个名字 "robot" 引用它。
    cfg.scene.entities = {"robot": MICRODUCK_WALK_ROBOT_CFG}
    # 挂载本环境需要的三个传感器（在上面已逐一定义好）：
    #   - feet_ground_cfg        : 检测双脚是否踩到地面（用于支撑判定、early-termination 等）
    #   - self_collision_cfg     : 检测机器人身体各部分是否自碰撞（用于惩罚 / 终止）
    #   - foot_height_scan_cfg    : 双脚下方地面的高度扫描（感知地形高低，rough 地形必备）
    cfg.scene.sensors = (feet_ground_cfg, self_collision_cfg, foot_height_scan_cfg)
    # 在 viewer（可视化窗口）里把相机挂在 "trunk_base"（躯干）这个刚体上，
    # 这样视角会跟着机器人一起走，方便观察行走步态，而不是固定在世界原点。
    cfg.viewer.body_name = "trunk_base"

    # 动作配置 (Action configuration)
    joint_pos_action = cfg.actions["joint_pos"]  # 取出模板里名为 "joint_pos" 的关节位置动作项
    assert isinstance(joint_pos_action, JointPositionActionCfg)  # 类型断言：必须是关节位置动作（保险，防模板改动后悄悄换成别的类型）
    joint_pos_action.scale = 1.0  # 动作缩放=1.0——网络输出直接当目标角度增量，不额外放大

    # === 奖励 (REWARDS) ===
    # 姿态奖励配置 (Pose reward configuration)
    cfg.rewards["pose"].params["std_standing"] = std_standing  # 指令=0 时收紧 (tight when command=0)
    cfg.rewards["pose"].params["std_walking"] = std_walking  # 行走时用稍松的 std
    cfg.rewards["pose"].params["std_running"] = std_walking  # 跑步 std——这里复用 walking（microduck 不区分跑/走）
    # 姿态奖励只作用于腿部关节。头/颈由指令驱动（head_pose_tracking）——若也放进
    # 本奖励，它会把这些关节拉向 HOME，而 head_pose_tracking 拉向指令；当大指令
    # 下 head_pose_tracking 的梯度消失后，pose 奖励占优，策略收敛到"无视指令"。
    # Pose reward operates on LEG joints only. Head/neck are command-driven
    # (head_pose_tracking) — if they were in this reward too, it would pull
    # them to HOME while head_pose_tracking pulls them to the command, and the
    # policy converges to "ignore the command" because pose reward dominates
    # once head_pose_tracking's gradient dies at large commands.
    cfg.rewards["pose"].params["asset_cfg"] = SceneEntityCfg(
        "robot", joint_names=(r"^(?!passive_|.*neck.*|.*head.*).*",)  # 排除 passive_*（下颌连杆）与 neck/head（头颈由指令驱动）——只奖励腿部关节
    )
    cfg.rewards["pose"].params["walking_threshold"] = 0.01  # 速度指令范数 > 0.01 才算"在走"——切到 std_walking，否则用 std_standing
    cfg.rewards["pose"].weight = 1.0  # pose 奖励权重

    # 按刚体定制的奖励配置 (Body-specific reward configurations)
    cfg.rewards["upright"].params["asset_cfg"].body_names = ("trunk_base",)  # upright 奖励只看躯干 trunk_base 的姿态（不是全身）
    # upright：刻意加强（2.0 / std²=0.05，曾为 1.0 / std²=0.1）。
    # 2026-07 俯仰-速度评估：策略以 +2-4° 恒定前倾行走（p90 约 6-8°），速度下
    # 推扰致摔约 2/3 是向前摔。权重 1.0 / std²=0.1 时 4° 前倾仅 ~0.05/步——几乎
    # 免费；2.0 / std²=0.05 时 ~0.19/步：足以在稳态步态中保持躯干水平，同时
    # 瞬态前倾（推扰恢复、加速）仍可承受。
    # upright: deliberately strong (2.0 / std²=0.05, was 1.0 / std²=0.1).
    # 2026-07 pitch-vs-speed eval: the policy walks with a +2-4° steady forward
    # lean (p90 ~6-8°) and ~2/3 of push-induced falls at speed are FORWARD. At
    # weight 1.0 / std²=0.1 a 4° lean cost ~0.05/step — effectively free. At
    # 2.0 / std²=0.05 it costs ~0.19/step: enough gradient to hold the trunk
    # level in steady gait while transient lean (push recovery, accel) stays
    # affordable.
    cfg.rewards["upright"].weight = 2.0  # upright 权重 2.0（见上面长注释：补偿前倾廉价）
    cfg.rewards["upright"].params["std"] = math.sqrt(0.05)  # 高斯 std=√0.05≈0.224 rad——方差 0.05，对应 ~13° 内"算直立"

    # 足端相关配置。mjlab 1.3.0 中 foot_swing_height 完全由传感器驱动
    # （无 asset_cfg）；只有 foot_clearance/foot_slip 仍带 asset_cfg，用
    # site_names 选脚。
    # Foot-specific configurations. In mjlab 1.3.0 foot_swing_height is fully
    # sensor-driven (no asset_cfg); only foot_clearance/foot_slip still carry an
    # asset_cfg whose site_names select the feet.
    for reward_name in ["foot_clearance", "foot_slip"]:  # 两个足端 reward 共用同样的脚 site 选择
        cfg.rewards[reward_name].params["asset_cfg"].site_names = site_names  # 把 site_names 设成 left_foot/right_foot——只对这两只脚计算

    # 刚体相关配置 (Body-specific configurations)
    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk_base",)  # body_ang_vel 只惩罚躯干角速度（不要让上身乱晃）

    # foot_slip 刻意偏弱（-0.1 而非 -1.0）：-1.0 对该机器人以枢轴为主的转向
    # 限制过强。
    # foot_slip deliberately weak (-0.1, not -1.0): -1.0 was too restrictive
    # for this robot's pivot-heavy turning.
    cfg.rewards["foot_slip"].weight = -0.1  # foot_slip 惩罚权重（负值=惩罚）
    cfg.rewards["foot_slip"].params["command_threshold"] = 0.01  # 速度指令 > 0.01 时才计 foot_slip（站立时不计）

    cfg.rewards.pop("soft_landing", None)  # 删除模板自带的 soft_landing 奖励——microduck 落地力度由其他项管控

    # 自碰惩罚：阻止腿撞进躯干电池架（leg、leg_2、battery_holder 上
    # self_collision_only 类的 geom）。有了合理的关节限位策略其实碰不到身体，
    # 但这里的正信号能让它保持足够距离。
    # Self-collision penalty: discourages legs from crashing into the trunk
    # battery holder (the self_collision_only-classed geoms on leg, leg_2,
    # battery_holder). With proper joint-range limits the policy can't actually
    # reach the body, but a positive signal here keeps it well clear.
    cfg.rewards["self_collisions"] = RewardTermCfg(
        func=mdp.self_collision_cost,  # mjlab 自带的 self_collision 惩罚函数
        weight=-1.0,  # 权重 -1.0（惩罚：发生自碰就扣分）
        params={"sensor_name": self_collision_cfg.name},  # 读上面 self_collision 传感器的 found 输出
    )


    # air_time 窗口 [0.125, 0.300] s。注意：零指令下站立不动由 standing_envs
    # 课程教学（约 2000 迭代时 →25% 站立环境），不靠显式的静止/禁止迈步项。
    # air_time window [0.125, 0.300] s. NOTE: standing still at zero command is
    # taught by the standing_envs curriculum (→25% standing envs by ~iter 2000),
    # not by an explicit stillness/no-stepping term.
    cfg.rewards["air_time"].weight = 3.0  # air_time 奖励权重——主要步态项，鼓励双脚交替触地
    cfg.rewards["air_time"].params["command_threshold"] = 0.01  # 速度指令 > 0.01 才计 air_time（站立时不计）
    cfg.rewards["air_time"].params["threshold_min"] = 0.125  # 单脚空中时间 < 0.125 s 无奖励（防小碎步）
    cfg.rewards["air_time"].params["threshold_max"] = 0.300  # 单脚空中时间 > 0.300 s 无额外奖励（防跳跃式大跨步）

    cfg.rewards["body_ang_vel"].weight = -0.05  # 躯干角速度惩罚——防上身乱晃
    cfg.rewards["angular_momentum"].weight = -0.02  # 角动量惩罚——整体旋转抑制

    # 速度跟踪奖励 (Velocity tracking rewards)
    cfg.rewards["track_linear_velocity"].weight = 2.0  # 线速度跟踪权重——与 air_time 同级，核心任务项
    cfg.rewards["track_linear_velocity"].params["std"] = math.sqrt(0.1)  # 高斯 std=√0.1≈0.316——跟踪误差在该量级内有梯度
    cfg.rewards["track_angular_velocity"].weight = 2.0  # 角速度（转向）跟踪权重——同样为核心项
    cfg.rewards["track_angular_velocity"].params["std"] = math.sqrt(0.5)  # 转向 std 更松（√0.5≈0.707）——转向本身误差更大

    # 动作平滑：阶段 0 的值；下方 action_rate_weight 课程到 1500 迭代将其
    # 从 -0.1 渐增至 -1.0。
    # Action smoothness: stage-0 value; the action_rate_weight curriculum below
    # ramps it -0.1 → -1.0 by iter 1500.
    cfg.rewards["action_rate_l2"].weight = -0.1  # 初始动作变化率惩罚 -0.1（轻柔；课程会逐步收紧）

    cfg.rewards["foot_clearance"].params["command_threshold"] = 0.01  # 速度指令 > 0.01 才计 foot_clearance
    cfg.rewards["foot_clearance"].params["target_height"] = 0.02  # 从 0.01 上调，惩罚拖脚 (Increased from 0.01 to penalize dragging)

    cfg.rewards["foot_swing_height"].params["command_threshold"] = 0.01  # 速度指令 > 0.01 才计 foot_swing_height
    cfg.rewards["foot_swing_height"].params["target_height"] = 0.02  # 从 0.01 上调，强制抬脚 (Increased from 0.01 to force foot lifting)

    # 注意：没有单独针对颈部的 action-rate 项——共享的 action_rate_l2 对所有
    # 动作维度求和（含颈部），而下面的 head_pose_tracking 已给 4 个颈/头自由度
    # 一个位置目标，颈部已被充分塑形。
    # NOTE: no neck-only action-rate term — the shared action_rate_l2 sums over
    # ALL action dims (neck included), and head_pose_tracking below gives the
    # 4 neck/head DOFs a position objective, so the neck is fully shaped.

    # 事件 (Events)
    # BAM（mjlab_frictionloss 分支）每步都会写每环境的 dof_frictionloss/
    # dof_damping；这个 no-op 事件把这些字段注册进来以便按世界展开。
    # BAM (mjlab_frictionloss branch) writes per-env dof_frictionloss/dof_damping
    # every step; this no-op event registers those fields for per-world expansion.
    cfg.events["expand_bam_friction_fields"] = EventTermCfg(
        func=microduck_mdp.expand_bam_friction_fields,  # no-op 函数：只把 dof_frictionloss/dof_damping 注册为可按环境展开
        mode="startup",  # 启动期一次性注册（每环境此后保持各自的摩擦/阻尼值）
    )

    cfg.events["reset_action_history"] = EventTermCfg(
        func=microduck_mdp.reset_action_history,  # reset 时清空动作历史缓冲（防止跨 episode 串味）
        mode="reset",  # 每次 episode 重置时触发
    )

    cfg.events["foot_friction"].params[
        "asset_cfg"
    ].geom_names = foot_frictions_geom_names  # 把 foot_friction 随机化的 geom 限定为双脚脚底
    cfg.events["foot_friction"].params["ranges"] = (0.7, 1.3)  # 脚垫更抓地——从 (0.3, 1.2) 收窄 (Grippier footpad — narrowed from (0.3, 1.2))
    # 终止已数值失稳（物理 NaN）的环境。极端接触冲击可让 MuJoCo 产生 NaN 关节
    # 位置；立即终止并重置到有效状态，避免 NaN 传入观测缓冲、污染网络权重。
    # Terminate environments that have gone numerically unstable (NaN physics).
    # MuJoCo can produce NaN joint positions on extreme contact impulses.
    # Terminating immediately resets to a valid state before NaN propagates
    # into the observation buffer and corrupts network weights.
    cfg.terminations["nan_state"] = TerminationTermCfg(
        func=microduck_mdp.robot_state_is_nan,  # 检查机器人状态是否含 NaN
        time_out=False,  # 不是超时型终止；是即时异常终止
        params={"sensor_names": (feet_ground_cfg.name,)},  # 顺带检查接触传感器输出是否 NaN
    )

    cfg.events["reset_base"].params["pose_range"]["z"] = (0.12, 0.13)  # 重置时机器人根高度 z 在 0.12-0.13 m 间随机（脚刚落地的高度）

    # 基于速度的推扰，用于鲁棒性训练 (Velocity-based pushes for robustness training)
    if ENABLE_VELOCITY_PUSHES:
        # play 模式用更短间隔，便于观察 (In play mode, use shorter interval for better visibility)
        interval = (0.5, 1.0) if play else VELOCITY_PUSH_INTERVAL_S  # play=0.5-1s 频繁推扰便于观察；训练用 3-6s

        cfg.events["push_robot"] = EventTermCfg(
            func=mdp.push_by_setting_velocity,  # 通过直接设 base velocity 施加推扰（而非施加力）
            mode="interval",  # 按时间间隔触发
            interval_range_s=interval,  # 推扰间隔范围（见上）
            params={
                "velocity_range": {  # 推扰速度范围
                    "x": VELOCITY_PUSH_RANGE,  # x 方向 ±0.3 m/s
                    "y": VELOCITY_PUSH_RANGE,  # y 方向 ±0.3 m/s（不推 z）
                },
                "asset_cfg": SceneEntityCfg("robot"),  # 推 robot 的 base
            },
        )

    # 领域随机化——每次 reset 时按 episode 重新采样。mjlab 1.3.0 中带
    # operation="add"/"scale" 的原生 dr.* 操作每次 reset 都从编译期默认字段
    # 读取（Operation.uses_defaults=True），因此天然非累积——上游这一行为
    # 取代了 microduck 旧的"先还原再加"自定义函数（当年为绕开累积坑而写）。
    # Domain randomization — re-sampled per episode at reset. In mjlab 1.3.0 the
    # stock dr.* ops with operation="add"/"scale" read from the compile-time
    # default field each reset (Operation.uses_defaults=True), so they are
    # NON-accumulating natively — this upstream behavior replaces microduck's old
    # custom restore-then-add functions that worked around the accumulation footgun.
    if ENABLE_COM_RANDOMIZATION:
        cfg.events["randomize_com"] = EventTermCfg(
            func=dr.body_ipos,  # mjlab 原生：改 body 的质心位置 (ipos)
            mode="reset",  # 每次 episode 重置时重新采样
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),  # 只随机化躯干质心
                "operation": "add",  # 加性操作（默认值上叠加偏移；非累积）
                "ranges": (-COM_RANDOMIZATION_RANGE, COM_RANDOMIZATION_RANGE),  # 偏移范围 ±COM_RANDOMIZATION_RANGE
            },
        )

    if ENABLE_HEAD_COM_RANDOMIZATION:
        # 随机化头部组件各刚体的质心（每个 reset 每刚体重新采样偏移）。
        # Randomize the CoM of the head assembly bodies (per-body fresh offset each reset).
        cfg.events["randomize_head_com"] = EventTermCfg(
            func=dr.body_ipos,  # 同上：改各 head body 的 ipos
            mode="reset",  # 每 reset 重新采样
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=HEAD_BODY_NAMES),  # 作用于 HEAD_BODY_NAMES 列出的头部刚体
                "operation": "add",  # 加性
                "ranges": (-HEAD_COM_RANDOMIZATION_RANGE, HEAD_COM_RANDOMIZATION_RANGE),  # ±HEAD_COM_RANDOMIZATION_RANGE
            },
        )

    if ENABLE_KP_RANDOMIZATION or ENABLE_KD_RANDOMIZATION:
        # 随机化电机 PD 增益 (Randomize motor PD gains)
        # 使用能处理 DelayedActuator 的自定义函数 (Uses custom function that handles DelayedActuator)
        kp_range = KP_RANDOMIZATION_RANGE if ENABLE_KP_RANDOMIZATION else (1.0, 1.0)  # 关闭时用 (1.0, 1.0) 即不缩放
        kd_range = KD_RANDOMIZATION_RANGE if ENABLE_KD_RANDOMIZATION else (1.0, 1.0)  # 同上
        cfg.events["randomize_motor_gains"] = EventTermCfg(
            func=microduck_mdp.randomize_delayed_actuator_gains,  # 自定义函数：按比例缩放 actuator 的 kp/kd
            mode="reset",  # 每 reset 重新采样
            params={
                "asset_cfg": SceneEntityCfg("robot"),  # 所有 actuator
                "operation": "scale",  # 比例缩放
                "kp_range": kp_range,  # kp 缩放范围
                "kd_range": kd_range,  # kd 缩放范围
            },
        )

    if ENABLE_MASS_INERTIA_RANDOMIZATION:
        # 物理一致的质量+惯量随机化，经由 mjlab 的 pseudo_inertia：alpha 以
        # e^(2*alpha) 同时缩放质量与惯量，质心不变（因此与 randomize_com 不
        # 冲突）。alpha_range 由 ±5% 质量缩放范围导出：e^(2*alpha) ∈ [0.95, 1.05]。
        # 取代旧的自定义 randomize_mass_and_inertia——它在 mjlab 1.3.0 下是静默
        # no-op（直接写每环境 body_mass/body_inertia 不会被展开，坍缩成单一共享
        # 值）。startup 模式 = 整个 run 内每环境固定（质量 DR 的标准做法；无累积）。
        # Physics-consistent mass + inertia randomization via mjlab's pseudo_inertia:
        # alpha scales BOTH mass and inertia by e^(2*alpha) with the CoM unchanged
        # (so it does NOT conflict with randomize_com). alpha_range is derived from
        # the ±5% mass scale range: e^(2*alpha) ∈ [0.95, 1.05].
        # Replaces the old custom randomize_mass_and_inertia, which was a silent
        # no-op under mjlab 1.3.0 (direct per-env body_mass/body_inertia writes are
        # not expanded and collapse to a single shared value). Startup mode = fixed
        # per env for the whole run (standard for mass DR; no accumulation).
        _mi_lo, _mi_hi = MASS_INERTIA_RANDOMIZATION_RANGE  # unpack ±5% 范围
        cfg.events["randomize_mass_inertia"] = EventTermCfg(
            func=dr.pseudo_inertia,  # mjlab 原生：通过 alpha 同时缩放 mass + inertia（物理一致）
            mode="startup",  # 启动期一次性（整个 run 每环境固定，避免每 reset 重采样的方差干扰）
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),  # 只随机化躯干的质量/惯量
                "alpha_range": (math.log(_mi_lo) / 2.0, math.log(_mi_hi) / 2.0),  # alpha = ln(scale)/2 → e^(2α)=scale ∈ [0.95, 1.05]
            },
        )

    if ENABLE_JOINT_FRICTION_RANDOMIZATION:
        # BAM 下的关节摩擦 DR：经 FrictionDRBamActuator 的 friction_scale 钩子
        # 按环境缩放 BAM 的速度无关摩擦预算（库仑 + Stribeck + 负载项）。
        # BAM 会把 MuJoCo 的 dof_frictionloss 清零，故原生 dr.dof_frictionloss
        # 是 no-op——这才是 BAM 原生路径。
        # Joint-friction DR under BAM: scales BAM's velocity-independent friction
        # budget (Coulomb + Stribeck + load) per-env via the FrictionDRBamActuator
        # friction_scale hook. MuJoCo's dof_frictionloss is zeroed under BAM, so the
        # stock dr.dof_frictionloss is a no-op — this is the BAM-native path.
        cfg.events["randomize_joint_friction"] = EventTermCfg(
            func=microduck_mdp.randomize_bam_friction,  # 自定义：写 actuator.friction_scale（BAM 原生路径）
            mode="reset",  # 每 reset 重新采样
            params={
                "asset_cfg": SceneEntityCfg("robot"),  # 所有 BAM actuator
                "scale_range": JOINT_FRICTION_RANDOMIZATION_RANGE,  # 摩擦缩放范围 (0.9, 1.1)
            },
        )

    if ENABLE_JOINT_DAMPING_RANDOMIZATION:
        # 随机化关节阻尼（润滑、温度效应）。自定义非累积缩放器。注意：BAM 下是
        # no-op（dof_damping 在 edit_spec 中被清零）；只影响 XML 位置执行器。
        # Randomize joint damping (lubrication, temperature effects).
        # Custom non-accumulating scaler. NOTE: no-op under BAM (dof_damping
        # zeroed in edit_spec); only affects the XML position actuator.
        cfg.events["randomize_joint_damping"] = EventTermCfg(
            func=microduck_mdp.randomize_dof_field_scaled,  # 自定义非累积缩放器（restore-then-scale）
            mode="reset",  # 每 reset 重新采样
            domain_randomization=True,  # 标记为 DR 事件——非累积
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*",)),  # 所有关节
                "field": "dof_damping",  # domain_randomization=True 必需 (required by domain_randomization=True)
                "scale_range": JOINT_DAMPING_RANDOMIZATION_RANGE,  # 阻尼缩放范围 (0.9, 1.1)
            },
        )

    if ENABLE_ARMATURE_RANDOMIZATION:
        # 随机化转子反射惯量（armature），与 microban 完全一致
        # （dr.joint_armature，scale，±10%）。非累积（uses_defaults）。确实影响
        # BAM 执行器——BAM 设置 dof_armature（~0.0018），并未清零。
        # Randomize reflected rotor inertia (armature), microban-exact
        # (dr.joint_armature, scale, ±10%). Non-accumulating (uses_defaults). DOES
        # affect the BAM actuator — BAM sets dof_armature (~0.0018), it isn't zeroed.
        cfg.events["randomize_armature"] = EventTermCfg(
            func=dr.joint_armature,  # mjlab 原生：缩放 dof_armature
            mode="reset",  # 每 reset 重新采样
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*",)),  # 所有关节
                "operation": "scale",  # 比例缩放
                "ranges": ARMATURE_RANDOMIZATION_RANGE,  # ±10% (0.9, 1.1)
            },
        )

    # IMU 朝向随机化（安装误差）在下方以观测层面施加（对 projected_gravity +
    # base_ang_vel 施加每环境恒定旋转）。旧的基于事件的 randomize_imu_orientation
    # 写 site_quat，在 mjlab 1.3.0 下既不按环境展开也不被这些观测读取——no-op。
    # IMU orientation randomization (mounting error) is applied at the OBSERVATION
    # level below (per-env constant rotation of projected_gravity + base_ang_vel).
    # The old event-based randomize_imu_orientation wrote site_quat, which under
    # mjlab 1.3.0 is neither per-env expanded nor read by these obs — a no-op.

    # 躯干初始朝向随机化（迫使策略学会响应）
    # (Base orientation randomization (forces reactive behavior))
    if ENABLE_BASE_ORIENTATION_RANDOMIZATION:
        cfg.events["randomize_base_orientation"] = EventTermCfg(
            func=microduck_mdp.randomize_base_orientation,  # 自定义：reset 时给机器人一个随机初始倾斜
            mode="reset",  # 每 reset 重新采样
            params={
                "asset_cfg": SceneEntityCfg("robot"),  # 作用于 robot 的 base
                "max_pitch_deg": BASE_ORIENTATION_MAX_PITCH_DEG,  # 前后最大倾斜 ±10°
                "max_roll_deg": BASE_ORIENTATION_MAX_ROLL_DEG,  # 左右最大倾斜 ±5°
            },
        )

    # 观测 (Observations)
    #del Python 的字典删除语句，把这个 key 从 terms 里彻底移除  名
    # 为 actor 的观测组 —— 这是策略（Actor）网络实际能看到的观测（
    # 通常带噪声、模拟真实传感器）
    #其中名为 base_lin_vel 的观测项，即 base linear velocity，
    #机器人基座（躯干）在世界坐标系下的线速度​ 删除线速度观测项
    del cfg.observations["actor"].terms["base_lin_vel"]
    # mjlab 1.3.0 默认给 actor/critic 两组都加 height_scan 项（地形射线扫描）。
    # microduck 没有装这种机身地形传感器，两组都删掉（对齐 microban）。
    # mjlab 1.3.0 adds a height_scan term (terrain ray scan) to both groups by
    # default. The microduck has no such body-mounted terrain sensor for the
    # policy, so drop it from both (mirrors microban).
    del cfg.observations["actor"].terms["height_scan"]  # 删除 actor 的 height_scan（microduck 不用机身地形扫描） 不用地形扫描
    del cfg.observations["critic"].terms["height_scan"]  # 同样删除 critic 的 height_scan 不用地形扫描

    # 仅把 base_lin_vel 加给 critic（特权信息）
    # (Add base_lin_vel to critic only (privileged information))
    cfg.observations["critic"].terms["base_lin_vel"] = ObservationTermCfg(
        func=mdp.base_lin_vel,#机器人基座（躯干）在世界坐标系下的线速度​
        scale=1.0,  # 不缩放——critic 用真值（特权信息，无需归一化辅助）
    )

    # 按开关确定重力/加速度计项名
    # (Determine gravity/accelerometer term name based on flag)
    gravity_term_name = "projected_gravity" if USE_PROJECTED_GRAVITY else "raw_accelerometer"  # True=投影重力（更稳定），False=原始加速度计

    # 开关为 False 时用 raw_accelerometer 替换 projected_gravity
    # (Replace projected_gravity with raw_accelerometer if flag is False)
    if not USE_PROJECTED_GRAVITY:
        # 删除 projected_gravity 并添加 raw_accelerometer
        # (Remove projected_gravity and add raw_accelerometer)
        del cfg.observations["actor"].terms["projected_gravity"]
        cfg.observations["actor"].terms["raw_accelerometer"] = ObservationTermCfg(
            func=microduck_mdp.raw_accelerometer,  # 自定义原始加速度计读数
            scale=1.0,
        )
    # 对 actor 组中的 projected_gravity 观测项做深拷贝，避免与其他组/配置共享引用
    cfg.observations["actor"].terms[gravity_term_name] = deepcopy(
        cfg.observations["actor"].terms[gravity_term_name]
    )  # deepcopy 隔离——下面要改 delay/noise/func，不能影响其他 env cfg
    cfg.observations["actor"].terms["base_ang_vel"] = deepcopy(
        cfg.observations["actor"].terms["base_ang_vel"]
    )  # 同上：隔离后单独配置 actor 的 base_ang_vel 延迟/噪声

    cfg.observations["actor"].terms["base_ang_vel"].delay_min_lag = 0  # 最小延迟 0 步
    cfg.observations["actor"].terms["base_ang_vel"].delay_max_lag = 1  # 曾为 3（最差 60 ms）；真实 dxl IMU 链路很快——±20 ms 包络（2026-07 审计）(was 3 (=60 ms worst case); real dxl IMU path is fast — ±20 ms envelope (2026-07 audit))
    cfg.observations["actor"].terms["base_ang_vel"].delay_update_period = 64  # 延迟缓冲每 64 步重采样新值

    cfg.observations["actor"].terms[gravity_term_name].delay_min_lag = 0  # gravity 项最小延迟 0
    cfg.observations["actor"].terms[gravity_term_name].delay_max_lag = 1  # 曾为 3（最差 60 ms）；真实 dxl IMU 链路很快——±20 ms 包络（2026-07 审计）(was 3 (=60 ms worst case); real dxl IMU path is fast — ±20 ms envelope (2026-07 audit))
    cfg.observations["actor"].terms[gravity_term_name].delay_update_period = 64  # 同上

    # critic 里由传感器派生的观测项是 nan_state 保护不到的唯一路径（它只检查
    # 关节+根状态；这些项读射线/接触传感器数据，状态本身干净时 MuJoCo 也可能
    # 返回非有限值）。这里一个 NaN 就会经 rsl_rl 的 check_nan 杀死整个 run——
    # 即 2026-08-21 Velocity2-Rough-Backlash 的崩溃。只处理 critic，净化对
    # 策略零成本。
    # The critic's sensor-derived terms are the one obs path `nan_state` cannot
    # protect (it checks joint + root state; these read raycast/contact sensor
    # data, which MuJoCo can return non-finite for while the state is still
    # clean). A single NaN here kills the whole run via rsl_rl's check_nan —
    # that is the 2026-08-21 Velocity2-Rough-Backlash crash. Critic-only, so
    # sanitizing costs the policy nothing.
    for _term, _safe in (
        ("foot_contact_forces", microduck_mdp.foot_contact_forces_safe),  # 双脚接触力——替换为 NaN-safe 版本
        ("foot_height", microduck_mdp.foot_height_safe),  # 脚下方地形高度——替换为 NaN-safe 版本
        ("foot_air_time", microduck_mdp.foot_air_time_safe),  # 脚空中时间——替换为 NaN-safe 版本
    ):
        if _term in cfg.observations["critic"].terms:  # 只在 critic 含该 term 时替换（actor 通常没有这些）
            cfg.observations["critic"].terms[_term].func = _safe  # 把 func 换成 _safe 版本——输出 NaN 时替换为 0

    # 观测噪声配置（按需修改）(Observation noise configuration (edit these values as needed))
    cfg.observations["actor"].terms["base_ang_vel"].noise = Unoise(n_min=-0.03, n_max=0.03) # was 0.2 / 曾为 0.2  # 角速度陀螺仪噪声 ±0.03 rad/s
    cfg.observations["actor"].terms[gravity_term_name].noise = Unoise(n_min=-0.01, n_max=0.01)  # was 0.15 / 曾为 0.15  # 重力/加速度噪声 ±0.01
    cfg.observations["actor"].terms["joint_pos"].noise = Unoise(n_min=-0.001, n_max=0.001)  # was 0.05 / 曾为 0.05  # 关节编码器位置噪声 ±0.001 rad
    cfg.observations["actor"].terms["joint_vel"].noise = Unoise(n_min=-0.25, n_max=0.25)  # was 2.0 / 曾为 2.0  # 关节速度噪声 ±0.25 rad/s

    # IMU 安装失准 DR（对 IMU 派生观测施加每环境恒定旋转）。只施加给 ACTOR
    # （策略看到的是略微旋转的 IMU 系，就像真实安装误差）；critic 保留真值。
    # IMU mounting-misalignment DR (per-env constant rotation of the IMU-derived
    # observations). Applied to the ACTOR only (the policy sees a slightly rotated
    # IMU frame, like a real mounting error); the critic keeps the true values.
    if ENABLE_IMU_ORIENTATION_RANDOMIZATION:
        av = cfg.observations["actor"].terms["base_ang_vel"]  # actor 的角速度项
        av.func = microduck_mdp.base_ang_vel_imu_misaligned  # 换成"加 IMU 失准旋转"的版本
        av.params = {"max_angle_deg": IMU_ORIENTATION_RANDOMIZATION_ANGLE}  # 失准最大角度
        if USE_PROJECTED_GRAVITY:
            g = cfg.observations["actor"].terms[gravity_term_name]  # actor 的重力项
            g.func = microduck_mdp.projected_gravity_imu_misaligned  # 同样换失准版
            g.params = {"max_angle_deg": IMU_ORIENTATION_RANDOMIZATION_ANGLE}

    # joint_vel 加 1 个控制步滞后：Dynamixel 固件用上一位置采样窗口的滑动平均
    # 计算 present_velocity，所以策略实际读到的值约旧 1 个控制周期。与实物
    # 一致，并阻止策略依赖瞬时 qdot 反馈。
    # 1-ctrl-step lag on joint_vel: the Dynamixel firmware computes
    # present_velocity via a moving-average over the previous position-sample
    # window, so the value the policy actually reads is ~1 control period old.
    # Matches reality and stops the policy relying on instantaneous qdot feedback.
    cfg.observations["actor"].terms["joint_vel"] = deepcopy(
        cfg.observations["actor"].terms["joint_vel"]
    )  # deepcopy 隔离——下面要改 delay，不污染其他 env
    cfg.observations["actor"].terms["joint_vel"].delay_min_lag = 1  # joint_vel 最小延迟 1 步
    cfg.observations["actor"].terms["joint_vel"].delay_max_lag = 1  # joint_vel 最大延迟 1 步（恒定 1 步滞后）
    cfg.observations["actor"].terms["joint_vel"].delay_update_period = 0  # 0=不重采样（固定延迟，非随机）

    # 从 joint_pos/vel 观测中排除 passive_* 关节（下颌连杆），使观测维与动作维
    # （14）一致而非原始铰链数（16）。先 deepcopy 各 joint_pos/joint_vel 项——
    # actor 与 critic 共享基础模板的同一项对象/params 字典，改一个会泄漏到
    # 另一个（例如下面的编码器偏置 biased 标志）。
    # Exclude passive_* joints (jaw linkage) from joint_pos/vel obs so the
    # observation dim matches the action dim (14) instead of the raw articulation (16).
    # Deepcopy each joint_pos/joint_vel term first — actor and critic share the
    # same term objects/params dicts from the base template, so mutating one would
    # leak into the other (e.g. the encoder-bias `biased` flag below).
    passive_excluded = SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*",))  # 选所有非 passive_ 的关节（即排除下颌连杆）
    for grp in ("actor", "critic"):  # 对 actor 与 critic 两组都做
        for term in ("joint_pos", "joint_vel"):  # 对 joint_pos 与 joint_vel 两项都做
            cfg.observations[grp].terms[term] = deepcopy(cfg.observations[grp].terms[term])  # deepcopy 隔离
            cfg.observations[grp].terms[term].params["asset_cfg"] = deepcopy(passive_excluded)  # 把 asset_cfg 设为排除 passive_

    # 编码器偏置 DR：基础模板采样每环境恒定的关节编码器偏移（startup 事件
    # "encoder_bias"），但 joint_pos_rel 在 biased=True 之前会忽略它。只把带偏
    # 的关节位置喂给 ACTOR（真实编码器读数）；critic 保留真实关节位置（特权）。
    # Encoder-bias DR: the base template samples a per-env constant joint-encoder
    # offset (startup event "encoder_bias"), but joint_pos_rel ignores it unless
    # biased=True. Feed the biased joint pos to the ACTOR only (what the real
    # encoders report); the critic keeps the true joint pos (privileged).
    if ENABLE_ENCODER_BIAS:
        cfg.events["encoder_bias"].params["bias_range"] = ENCODER_BIAS_RANGE  # 编码器偏移范围 ±0.015 rad
        cfg.observations["actor"].terms["joint_pos"].params["biased"] = True  # actor 看到带偏移的关节位置（仿真真实编码器）
        cfg.observations["critic"].terms["joint_pos"].params["biased"] = False  # critic 看到无偏移的真值（特权信息）
    else:
        cfg.events.pop("encoder_bias", None)  # 关闭时直接删除该事件

    # 指令——deepcopy 以免共享状态被其他 env cfg 污染
    # （make_velocity_env_cfg() 返回的对象带共享可变引用；standup/ground_pick
    # 会原地改 commands["twist"]，把范围清零）
    # Commands — deepcopy to avoid shared-state corruption from other env cfgs
    # (make_velocity_env_cfg() returns objects with shared mutable references;
    # standup/ground_pick envs mutate commands["twist"] in place, zeroing ranges)
    command: UniformVelocityCommandCfg = deepcopy(cfg.commands["twist"])  # deepcopy 指令 cfg——同上隔离理由
    cfg.commands["twist"] = command  # 用隔离后的副本替换原共享引用
    command.rel_standing_envs = 0.02  # 起步即小而非零，由课程渐进上调 (small but non-zero from the start, ramped up by curriculum)
    command.rel_heading_envs = 0.0  # 朝向指令环境比例 0（microduck 不用 heading-err 指令）
    # 适中且固定的指令范围（不用拓宽式课程）：曾经渐进到线速度 ±0.4 / 角速度
    # ±2.0 超出了机器人能力，1000 迭代后奖励/回合长度双双下滑。角速度 ±1.0
    # 是关键变化——它让转向变得可学。
    # Modest, FIXED command ranges (no widening curriculum): a ramp to
    # lin ±0.4 / ang ±2.0 outpaced the robot's capability and tracked a
    # post-iter-1000 reward/episode-length decline. ang ±1.0 is the big
    # change — it makes turning learnable.
    command.ranges.lin_vel_x = (-0.4, 0.4)  # 前后线速度指令 ±0.4 m/s
    command.ranges.lin_vel_y = (-0.3, 0.3)  # 左右线速度指令 ±0.3 m/s（侧向略小）
    command.ranges.ang_vel_z = (-1.0, 1.0)  # 原地转向 ±1.0 rad/s（关键：让转向可学）
    command.viz.z_offset = 0.5  # 可视化箭头在 z 方向抬高 0.5 m（不挡机器人）
    cfg.commands["twist"] = microduck_mdp.VelocityCommandCommandOnlyCfg(**vars(command))  # 替换为 command-only 子类（不输出 twist 的 velocity 跟踪 obs，避免泄漏指令本身给策略）
    # 显式原地旋转桶（见上方 TURN_IN_PLACE_FRACTION）。
    # (Explicit turn-in-place bucket (see TURN_IN_PLACE_FRACTION above).)
    cfg.commands["twist"].rel_turn_in_place_envs = TURN_IN_PLACE_FRACTION  # 15% 环境被设为原地旋转指令

    # 头部位姿指令（相对 HOME 的 4 维增量，关节顺序：neck_pitch, head_pitch,
    # head_yaw, head_roll）。作为主要奖励跟踪——见下方新增的
    # "head_pose_tracking"。初始范围小而非零，让输入神经元从第 0 步起保持
    # 活性；课程再逐步拓宽。每关节的最终上限对应该关节从 HOME 出发的机械
    # 可达增量（XML 限位减去 HOME 偏置，留 ~10% 安全裕量）：
    #   neck_pitch / head_pitch：±1.10 rad（限位 ±π/2，HOME=±20°）
    #   head_yaw               ：±1.40 rad（限位 ±π/2，HOME=0）
    #   head_roll              ：±0.31 rad（限位 ±20°）
    # Head pose command (4D deltas from HOME, in joint order:
    #   neck_pitch, head_pitch, head_yaw, head_roll). Tracked as a primary
    # reward — see "head_pose_tracking" added below. Initial ranges are small
    # non-zero so input neurons stay alive from step 0; curriculum widens them.
    # Per-joint final caps reflect each joint's mechanically reachable delta
    # from HOME (XML limits minus HOME offset, with ~10% safety margin):
    #   neck_pitch / head_pitch: ±1.10 rad (limit ±π/2 with HOME=±20°)
    #   head_yaw                : ±1.40 rad (limit ±π/2 with HOME=0)
    #   head_roll               : ±0.31 rad (limit ±20°)
    # Initial ranges are small non-zero so input neurons stay alive from step 0.
    cfg.commands["head_pose"] = microduck_mdp.UniformPoseCommandCfg(
        resampling_time_range=HEAD_POSE_CMD_RESAMPLE_S,  # 每 2-5s 重采样一次头部位姿目标
        ranges=(
            (-0.05, 0.05),    # neck_pitch 初始范围（课程会扩到 ±1.10）
            (-0.05, 0.05),    # head_pitch 初始范围（课程会扩到 ±1.10）
            (-0.07, 0.07),    # head_yaw 初始范围（课程会扩到 ±1.40）
            (-0.015, 0.015),  # head_roll（更紧——机械行程小得多）(tighter — much smaller mechanical range)
        ),
    )
    # 躯干位姿指令（相对标称站姿的 6 维增量：[x, y, z, roll, pitch, yaw]）。
    # 速度环境保留这个槽位以保证运行时观测形状一致；以极小权重跟踪，让输入
    # 神经元保持活性但不主导策略。standup 环境会调高权重并拓宽范围。
    # Body pose command (6D delta from nominal standing: [x, y, z, roll, pitch, yaw]).
    # Vel env carries this slot for runtime obs-shape parity; tracked at a tiny
    # weight to keep the input neurons alive but not steer the policy. The
    # standup env raises the weight + widens the ranges.
    cfg.commands["body_pose"] = microduck_mdp.UniformPoseCommandCfg(
        resampling_time_range=BODY_POSE_CMD_RESAMPLE_S,  # 每 2-5s 重采样一次
        ranges=(
            (-0.005, 0.005),  # x (m) 躯干前后位移 ±5 mm
            (-0.005, 0.005),  # y (m) 躯干左右位移 ±5 mm
            (-0.005, 0.005),  # z (m) 躯干高度 ±5 mm
            (-0.05, 0.05),    # roll (rad) 躯干侧倾 ±0.05 rad (~3°)
            (-0.05, 0.05),    # pitch (rad) 躯干俯仰 ±0.05 rad
            (-0.05, 0.05),    # yaw (rad) 躯干偏航 ±0.05 rad
        ),
    )

    # 把 head + body 指令观测项追加到策略和 critic 两组。顺序对运行时观测
    # 布局至关重要：[twist(3), head_pose(4), body_pose(6)]。
    # Append head + body command obs terms to both policy and critic groups.
    # Order matters for the runtime obs layout: [twist(3), head_pose(4), body_pose(6)].
    for group in ("actor", "critic"):  # 两组都加，让策略和 critic 都看到指令
        cfg.observations[group].terms["head_command"] = ObservationTermCfg(
            func=mdp.generated_commands,  # 输出当前 head_pose 指令值
            params={"command_name": "head_pose"},  # 指向 commands["head_pose"]
        )
        cfg.observations[group].terms["body_command"] = ObservationTermCfg(
            func=mdp.generated_commands,  # 输出当前 body_pose 指令值
            params={"command_name": "body_pose"},  # 指向 commands["body_pose"]
        )

    # === 位姿跟踪奖励 (Pose tracking rewards) ===
    # head_pose：速度环境中的主要目标——这次重写的核心。
    # std=0.5 的逐关节高斯（见 mdp.py 的 head_pose_tracking）：在满量程 ±1.0 rad
    # 指令下，完全不跟踪的策略每关节仍能拿到 exp(-(1/0.5)²)=exp(-4)≈0.018 的
    # 奖励——小而非零的梯度——课程拓宽不会杀死信号。最终奖励是 4 个关节的
    # 均值，部分跟踪得部分奖励（非全有全无）。
    # head_pose: primary objective in vel env — the whole point of the rewrite.
    # std=0.5 with per-joint Gaussian (see head_pose_tracking in mdp.py): at the
    # full ±1.0 rad command, a non-tracking policy still sees per-joint reward
    # exp(-(1/0.5)²)=exp(-4)≈0.018 — a small but non-zero gradient — so the
    # curriculum widening doesn't kill the signal. Final reward is the mean
    # over 4 joints, so partial tracking is partial reward (no all-or-nothing).
    cfg.rewards["head_pose_tracking"] = RewardTermCfg(
        func=microduck_mdp.head_pose_tracking,  # 4 个颈/头关节相对指令的高斯跟踪
        weight=2.0,  # 权重 2.0——主要任务项（与速度跟踪同级）
        params={"command_name": "head_pose", "std": 0.5},  # std=0.5 rad（见上长注释：宽 std 保住梯度）
    )
    # body_pose：基础设施保留但禁用（权重 0）——obs 槽位和指令保持活性，
    # 供调高权重的环境（standup）使用。
    # body_pose: infra kept intact but DISABLED (weight 0) — the obs slot and
    # command stay alive for envs that raise the weight (standup).
    cfg.rewards["body_pose_tracking"] = RewardTermCfg(
        func=microduck_mdp.body_pose_tracking_6d,  # 6D 躯干位姿跟踪（xy/z/angle 分开 std）
        weight=0.0,  # 权重 0 = 禁用（保留 obs 槽位让神经元活性，但不主导策略）
        params={
            "command_name": "body_pose",  # 指向 commands["body_pose"]
            "nominal_height": 0.095,  # 标称站姿躯干高度 0.095 m（z 跟踪基准）
            "xy_std": 0.05,  # xy 位移高斯 std
            "z_std": 0.02,  # z 高度高斯 std（更紧——高度误差更敏感）
            "angle_std": math.radians(15),  # 角度 std 15°（roll/pitch/yaw 共用）
        },
    )

    # 头部下垂修复（2026-08-20）。行走时头以约 15° 前倾下垂（实测：run
    # ww1g2198 head_pose_tracking 1.544/2.0 → 关节平均误差 14.6°）。
    # 不要靠收紧 head_pose_tracking 的 std 来修：run 5yay13u4 试过 fine_std=0.1，
    # 策略在 300 迭代前就完全不走了（air_time 1.01 → 0.02，峰值抬脚 15 mm →
    # 2 mm，熵从 10.9 崩到 1.9）。瞬时紧容差对行走的税高达 0.77/步——占整个
    # air_time 奖励的 76%——而且不可逃脱：280 g 的头（占整机质量 38%）在迈步
    # 时必须振荡。站着不动得分更高，于是它就站着不动。
    # DC 偏置与振荡不同，是可逃脱的（把颈部指令向上偏置以抵消重力下垂），
    # 所以只对它计价：对误差的 1 s EMA 取 L1。最优解下行走策略零成本。
    # Head droop fix (2026-08-20). The head walks pitched ~15° down (measured:
    # run ww1g2198 head_pose_tracking 1.544/2.0 → 14.6° mean joint error).
    # DO NOT fix this by tightening head_pose_tracking's std: run 5yay13u4 tried
    # fine_std=0.1 and the policy stopped walking entirely by iter 300 (air_time
    # 1.01 → 0.02, peak foot height 15 mm → 2 mm, entropy collapsed 10.9 → 1.9).
    # An instantaneous tight tolerance taxes walking 0.77/step — 76% of the whole
    # air_time reward — and is UNESCAPABLE, since a 280 g head (38% of robot
    # mass) must oscillate while stepping. Standing still scored higher, so it
    # stood still.
    # The DC bias, unlike the oscillation, IS escapable (bias the neck command up
    # to cancel gravity sag), so price only that: L1 on a 1 s EMA of the error.
    # At the optimum this costs a walking policy nothing.
    cfg.rewards["head_pose_bias"] = RewardTermCfg(
        func=microduck_mdp.head_pose_bias_penalty,  # 对误差的 1s EMA 取 L1——只罚 DC 下垂不罚振荡
        weight=0.0,  # 由下方 head_pose_bias_weight 课程渐进 (ramped by the head_pose_bias_weight curriculum below)
        params={"command_name": "head_pose", "tau_s": 1.0},  # tau_s=1.0s EMA 时间常数
    )

    # 地形 (Terrain)
    if not rough:
        cfg.scene.terrain.terrain_type = "plane"  # 平面地形（默认训练用）
        cfg.scene.terrain.terrain_generator = None  # 不用 generator
    else:
        cfg.scene.terrain.terrain_type = "generator"  # 用 TerrainGenerator 生成粗糙地形
        cfg.scene.terrain.terrain_generator = MICRODUCK_ROUGH_TERRAINS_CFG  # 上方定义的 Microduck 专用粗糙地形

        # 软化地形盒体接触：高度不同的相邻盒体形成硬边，会破坏接触求解器
        # 稳定性并产生 NaN 力。
        # Soften terrain box contacts: adjacent boxes at different heights create
        # hard edges that destabilise the contact solver and produce NaN forces.
        cfg.scene.spec_fn = _soften_terrain_contacts  # 挂载软化函数（见上）——编译模型前对 spec 修改

        # 速度环境默认 nconmax=35 对粗糙地形太紧：机器人摔倒时多个身体连杆
        # 同时撞上多个盒子，接触数溢出 → 部分被静默丢弃 → 突然失压 → NaN。
        # The velocity env default nconmax=35 is tight for rough terrain: when the
        # robot falls and multiple body links hit multiple boxes simultaneously,
        # contacts overflow → some are silently dropped → sudden decompression → NaN.
        cfg.sim.nconmax = 200   # was 35 / 曾为 35  # 最大接触约束数 200（防摔倒时接触溢出）

        # 速度环境只用了 10 次求解器迭代（默认 100），对粗糙盒体地形上的边缘
        # 接触太少。迭代数增至 3 倍可显著减少接触求解失败，GPU 上算力代价
        # 适中（MJWarp 按环境并行）。
        # The velocity env uses only 10 solver iterations (vs the default 100),
        # which is too few to resolve edge contacts on rough box terrain.
        # Tripling iterations significantly reduces contact resolution failures
        # with a modest compute cost on GPU (MJWarp parallelises across envs).
        cfg.sim.mujoco.iterations = 30    # was 10 / 曾为 10  # 主求解器迭代 30 次
        cfg.sim.mujoco.ls_iterations = 50  # was 20 / 曾为 20  # 线搜索迭代 50 次

        if play:
            cfg.scene.terrain.terrain_generator.curriculum = False  # play 模式关掉地形难度课程（看固定地形）
            cfg.scene.terrain.terrain_generator.num_cols = 5  # 地块缩小到 5×5 便于眼睛跟踪
            cfg.scene.terrain.terrain_generator.num_rows = 5

    # action_rate 权重渐进：步态 bootstrap 期间平滑温和，之后到 1500 迭代
    # 收紧到 -1.0。
    # action_rate weight ramp: gentle smoothing while the gait bootstraps, then
    # tighten to -1.0 by iter 1500.
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,  # 课程函数：按 step 阶段切奖励权重
        params={
            "reward_name": "action_rate_l2",  # 要调的奖励项
            "weight_stages": [  # 6 阶段：步态 bootstrap 期间温和 -0.1，到 1500 iter 收紧到 -1.0
                {"step": 0, "weight": -0.1},
                {"step": 500 * NUM_STEPS_PER_ENV, "weight": -0.2},
                {"step": 750 * NUM_STEPS_PER_ENV, "weight": -0.4},
                {"step": 1000 * NUM_STEPS_PER_ENV, "weight": -0.6},
                {"step": 1250 * NUM_STEPS_PER_ENV, "weight": -0.8},
                {"step": 1500 * NUM_STEPS_PER_ENV, "weight": -1.0},
            ],
        },
    )

    # 步态建立后逐步提高站立环境比例
    # (Gradually increase standing env fraction after walking is established)
    cfg.curriculum["standing_envs"] = CurriculumTermCfg(
        func=microduck_mdp.standing_envs_curriculum,  # 课程函数：调整 twist 指令的 rel_standing_envs
        params={
            "command_name": "twist",  # 指向 commands["twist"]
            "standing_stages": [  # 6 阶段：2% → 5% → 10% → 15% → 20% → 25%
                {"step": 0,           "rel_standing_envs": 0.02},
                {"step": 500 * 24,    "rel_standing_envs": 0.05},
                {"step": 750 * 24,    "rel_standing_envs": 0.1},
                {"step": 1000 * 24,   "rel_standing_envs": 0.15},
                {"step": 1500 * 24,   "rel_standing_envs": 0.2},
                {"step": 2000 * 24,   "rel_standing_envs": 0.25},
            ],
        },
    )

    # 注意：没有速度指令范围课程——范围固定（见上方指令部分）。
    # NOTE: no velocity-command-range curriculum — ranges are fixed (see the
    # command section above).

    # 头部位姿指令范围课程——逐关节、按各关节从 HOME 出发的可达增量设定
    # （相对 XML 限位留 ~10% 裕量）。与之前相同的 5 阶段形状（每关节最终上限
    # 的 5% → 15% → 35% → 65% → 100%）。neck/head pitch 最终 ±1.10 rad，
    # head_yaw ±1.40，head_roll ±0.31。
    # Head pose command range curriculum — per-joint, scaled to each joint's
    # reachable delta from HOME (with ~10% margin from XML limits). Same 5-stage
    # shape as before (5% → 15% → 35% → 65% → 100% of each joint's final cap).
    # neck/head pitch final ±1.10 rad, head_yaw ±1.40, head_roll ±0.31.
    cfg.curriculum["head_pose_range"] = CurriculumTermCfg(
        func=microduck_mdp.pose_command_range_curriculum,  # 课程函数：逐关节拓宽 pose 指令范围
        params={
            "command_name": "head_pose",  # 指向 commands["head_pose"]
            "range_stages": [  # 5 阶段：最终上限的 5% → 15% → 35% → 65% → 100%
                # step,                ranges = ((neck_pitch), (head_pitch), (head_yaw),  (head_roll))
                {"step": 0,         "ranges": ((-0.05, 0.05),  (-0.05, 0.05),  (-0.07, 0.07),  (-0.015, 0.015))},
                {"step": 500 * 24,  "ranges": ((-0.17, 0.17),  (-0.17, 0.17),  (-0.21, 0.21),  (-0.047, 0.047))},
                {"step": 1000 * 24, "ranges": ((-0.39, 0.39),  (-0.39, 0.39),  (-0.49, 0.49),  (-0.11, 0.11))},
                {"step": 1500 * 24, "ranges": ((-0.72, 0.72),  (-0.72, 0.72),  (-0.91, 0.91),  (-0.20, 0.20))},
                {"step": 2000 * 24, "ranges": ((-1.10, 1.10),  (-1.10, 1.10),  (-1.40, 1.40),  (-0.31, 0.31))},
            ],
        },
    )

    # 躯干位姿指令范围课程：速度环境保持小范围。standup 环境会用宽范围 +
    # 高奖励权重覆盖此课程。
    # Body pose command range curriculum: stay small in vel env. Standup env
    # overrides this curriculum with wide ranges + heavy reward weight.
    cfg.curriculum["body_pose_range"] = CurriculumTermCfg(
        func=microduck_mdp.pose_command_range_curriculum,  # 同 head 的课程函数
        params={
            "command_name": "body_pose",  # 指向 commands["body_pose"]
            "range_stages": [  # 速度环境只用一个阶段（保持小范围）
                {"step": 0, "ranges": (
                    (-0.005, 0.005),  # x (m)
                    (-0.005, 0.005),  # y (m)
                    (-0.005, 0.005),  # z (m)
                    (-0.05, 0.05),    # roll
                    (-0.05, 0.05),    # pitch
                    (-0.05, 0.05),    # yaw
                )},
            ],
        },
    )

    # 质心随机化范围课程——从小开始渐进
    # (CoM randomization range curriculum - start small, ramp up)
    if ENABLE_COM_RANDOMIZATION:
        cfg.curriculum["com_range"] = CurriculumTermCfg(
            func=microduck_mdp.com_range_curriculum,  # 课程函数：调整 com 随机化事件的范围
            params={
                "event_name": "randomize_com",  # 指向 events["randomize_com"]
                "range_stages": [  # 4 阶段：±3mm → ±5mm → ±10mm → ±15mm
                    # 上限 ±15 mm（2026-07 审计）：此前渐进到 ±30 mm 超出了脚的
                    # 支撑多边形（脚跟只在踝后 20 mm）——随机化的质心可能完全落
                    # 在支撑区之外，逼出宽/快的过度反应步态，并使向后平衡无法
                    # 训练。退化时间线与范围递增吻合：0.015 → 0.02 → 0.03，
                    # 策略随之越来越差。
                    # Capped at ±15 mm (2026-07 audit): the previous ramp to ±30 mm
                    # exceeded the foot support polygon (heel is only 20 mm behind
                    # the ankle) — the randomized CoM could sit entirely outside
                    # support, forcing a wide/fast hyper-reactive gait and making
                    # BACKWARD balance untrainable. Regression timeline matched the
                    # ramp increases: 0.015 → 0.02 → 0.03 as policies got worse.
                    {"step": 0,          "range": 0.003},
                    {"step": 500 * 24,  "range": 0.005},
                    {"step": 1000 * 24,  "range": 0.01},
                    {"step": 1500 * 24,  "range": 0.015},
                ],
            },
        )

    # 头部质心随机化范围课程——从小开始渐进
    # (Head CoM randomization range curriculum - start small, ramp up)
    if ENABLE_HEAD_COM_RANDOMIZATION:
        cfg.curriculum["head_com_range"] = CurriculumTermCfg(
            func=microduck_mdp.com_range_curriculum,  # 同上：调整 head_com 随机化事件的范围
            params={
                "event_name": "randomize_head_com",  # 指向 events["randomize_head_com"]
                "range_stages": [  # 3 阶段：±3mm → ±5mm → ±10mm
                    # 上限 ±10 mm（2026-07 审计——与躯干质心同样的过度保守担忧；
                    # 头是一个大杠杆臂）。
                    # Capped at ±10 mm (2026-07 audit — same over-conservatism
                    # concern as trunk CoM; head is a large lever arm).
                    {"step": 0,          "range": 0.003},
                    {"step": 500 * 24,  "range": 0.005},
                    {"step": 1000 * 24,  "range": 0.01},
                ],
            },
        )

    # 关闭默认课程 (Disable default curriculum)
    if not rough:
        del cfg.curriculum["terrain_levels"]  # 平面地形用不到地形难度课程
    del cfg.curriculum["command_vel"]  # 不用模板自带的指令范围课程（范围已固定见上方）

    # head_pose_bias 渐进：600 迭代前关闭，之后到 1500 迭代从 1.0 → 3.0。
    # 早期保持在 0，因为步态尚未存在时姿态精度项只是干扰。权重 3.0 时 15°
    # 残余偏置每步代价 0.79，2° 偏置每步 0.10。
    # head_pose_bias ramp: OFF until iter 600, then 1.0 → 3.0 by iter 1500.
    # Held at 0 early because a posture-precision term is a distraction before
    # a gait exists. At weight 3.0 a 15° residual bias costs 0.79/step and a
    # 2° bias costs 0.10/step.
    cfg.curriculum["head_pose_bias_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,  # 同 action_rate：按 step 切 reward 权重
        params={
            "reward_name": "head_pose_bias",  # 要调的奖励项
            "weight_stages": [  # 4 阶段：0 → 1.0 → 2.0 → 3.0（步态建立后才开始）
                {"step": 0, "weight": 0.0},
                {"step": 600 * NUM_STEPS_PER_ENV, "weight": 1.0},
                {"step": 1000 * NUM_STEPS_PER_ENV, "weight": 2.0},
                {"step": 1500 * NUM_STEPS_PER_ENV, "weight": 3.0},
            ],
        },
    )

    return cfg  # 返回完整组装好的 env cfg——交由 tasks/__init__.py 注册后被 `uv run train <TASK_ID>` 使用


MicroduckRlCfg = RslRlOnPolicyRunnerCfg(
    # === Actor（策略网络）=== 输入观测 → 输出关节动作
    actor=RslRlModelCfg(
        hidden_dims=(512, 256, 128),  # 三层 MLP，逐层收缩 512→256→128（特征逐步压缩到动作维度）
        activation="elu",  # ELU 激活，比 ReLU 平滑、负区有梯度，利于连续控制
        obs_normalization=True,  # 对输入观测做 running mean/std 归一化——导出 ONNX 时会烘焙进去（sim2real 必需）
        distribution_cfg={
            "class_name": "GaussianDistribution",  # 策略输出高斯分布：均值 + 可学 std
            "init_std": 1.0,  # 初始动作 std=1.0（rad），训练初期鼓励大范围探索
            "std_type": "scalar",  # 全维共享一个 std（而非每维独立），更稳、防过拟合
        },
    ),
    # === Critic（价值网络）=== 输入观测（含特权信息）→ 输出状态价值 V(s)
    # 用于 PPO 的 advantage 估计；不导出、不上机器人。
    critic=RslRlModelCfg(
        hidden_dims=(512, 256, 128),  # 与 actor 同结构，常见做法（也可更宽）
        activation="elu",
        obs_normalization=True,
    ),
    # === PPO 算法超参 ===
    algorithm=PpoWithSymmetryCfg(
        value_loss_coef=1.0,  # 价值损失权重（相对策略损失），1.0 为常规值
        use_clipped_value_loss=True,  # 用 clipped 形式稳定 value 更新（PPO 标配）
        clip_param=0.2,  # PPO 信任域裁剪半径 π_new/π_old ∈ [1-ε, 1+ε]，0.2 是最经典值
        entropy_coef=0.01,  # 熵奖励系数，鼓励探索、防止策略过早塌缩
        num_learning_epochs=5,  # 每批数据重复训练 5 个 epoch（PPO 的 inner loop）
        num_mini_batches=4,  # 每个 epoch 把数据切成 4 个 mini-batch，增加 SGD 步数
        learning_rate=1.0e-3,  # 初始学习率（Adam）
        schedule="adaptive",  # 根据 KL 自适应调整学习率（descent 时减小、过大时增大）
        gamma=0.99,  # 折扣因子 γ——未来奖励的折现，0.99 ≈ 关注约 100 步以内
        lam=0.95,  # GAE λ——bias/variance 权衡，0.95 偏向低方差
        desired_kl=0.01,  # 目标 KL——adaptive schedule 据此调 lr，保持 π_new≈π_old
        max_grad_norm=1.0,  # 梯度裁剪——防爆炸，限制梯度范数 ≤ 1
        symmetry_cfg=SYMMETRY_CFG if ENABLE_SYMMETRY else None,  # 镜像对称正则（默认关，见顶部 ENABLE_SYMMETRY）
    ),
    # === 训练运行元数据 ===
    wandb_project="mjlab_microduck",  # wandb 项目名（实验聚合到此项目下）
    experiment_name="velocity",  # 目录名 (Directory name)，logs/<experiment_name>/ 存 checkpoint
    run_name="velocity",  # 追加在 wandb 时间戳后：<datetime>_velocity (Appended to datetime in wandb)
    save_interval=250,  # 每 250 个 iteration 存一个 checkpoint（model_XXXX.pt）
    num_steps_per_env=24,  # 每个环境每个 iter 采集 24 步——所有 step-based 课程都按 24×iter 计算
    max_iterations=50_000,  # 训练上限；简单行走任务一般 1000-4000 iters 收敛，curriculum-heavy 可到 6000
)

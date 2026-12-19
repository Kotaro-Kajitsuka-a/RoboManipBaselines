from gymnasium.envs.registration import register

# Mujoco
## UR5e
register(
    id="robo_manip_baselines/MujocoUR5eCableEnv-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoUR5eCableEnv",
)
register(
    id="robo_manip_baselines/MujocoUR5eRingEnv-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoUR5eRingEnv",
)
register(
    id="robo_manip_baselines/MujocoUR5eParticleEnv-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoUR5eParticleEnv",
)
register(
    id="robo_manip_baselines/MujocoUR5eClothEnv-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoUR5eClothEnv",
)
register(
    id="robo_manip_baselines/MujocoUR5eInsertEnv-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoUR5eInsertEnv",
)
register(
    id="robo_manip_baselines/MujocoUR5eDoorEnv-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoUR5eDoorEnv",
)
register(
    id="robo_manip_baselines/MujocoUR5eCabinetEnv-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoUR5eCabinetEnv",
)
register(
    id="robo_manip_baselines/MujocoUR5eToolboxEnv-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoUR5eToolboxEnv",
)
register(
    id="robo_manip_baselines/MujocoUR5ePickEnv-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoUR5ePickEnv",
)
register(
    id="robo_manip_baselines/MujocoUR5eLiftingi_I0Env-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoUR5eLiftingi_I0Env",
)
register(
    id="robo_manip_baselines/MujocoUR5eLiftingi_I1Env-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoUR5eLiftingi_I1Env",
)
register(
    id="robo_manip_baselines/MujocoUR5eLiftingi_I2Env-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoUR5eLiftingi_I2Env",
)
register(
    id="robo_manip_baselines/MujocoUR5eLiftingi_I3Env-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoUR5eLiftingi_I3Env",
)
register(
    id="robo_manip_baselines/MujocoUR5eLiftingi_I4Env-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoUR5eLiftingi_I4Env",
)
register(
    id="robo_manip_baselines/MujocoUR5eLiftingi_I5Env-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoUR5eLiftingi_I5Env",
)
register(
    id="robo_manip_baselines/MujocoUR5eLiftingi_I6Env-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoUR5eLiftingi_I6Env",
)
register(
    id="robo_manip_baselines/MujocoUR5eLiftingi_I7Env-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoUR5eLiftingi_I7Env",
)

for object_idx in range(11):
    register(
        id=f"robo_manip_baselines/MujocoUR5eLiftingi_I{object_idx}_longEnv-v0",
        entry_point="robo_manip_baselines.envs.mujoco.ur5e.MujocoUR5eLiftingiLongEnv:MujocoUR5eLiftingiLongEnv",
        kwargs={"object_idx": object_idx},
    )

## UR5e-Dual
register(
    id="robo_manip_baselines/MujocoUR5eDualCableEnv-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoUR5eDualCableEnv",
)

## xArm7
register(
    id="robo_manip_baselines/MujocoXarm7CableEnv-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoXarm7CableEnv",
)

register(
    id="robo_manip_baselines/MujocoXarm7RingEnv-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoXarm7RingEnv",
)

register(
    id="robo_manip_baselines/MujocoXarm7PushtEnv-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoXarm7PushtEnv",
)
register(
    id="robo_manip_baselines/MujocoXarm7Pusht1Env-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoXarm7Pusht1Env",
)
register(
    id="robo_manip_baselines/MujocoXarm7Pusht2Env-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoXarm7Pusht2Env",
)
register(
    id="robo_manip_baselines/MujocoXarm7Pusht3Env-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoXarm7Pusht3Env",
)
register(
    id="robo_manip_baselines/MujocoXarm7Pusht_T0Env-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoXarm7Pusht_T0Env",
)
register(
    id="robo_manip_baselines/MujocoXarm7Pusht_T1Env-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoXarm7Pusht_T1Env",
)
register(
    id="robo_manip_baselines/MujocoXarm7Pusht_T2Env-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoXarm7Pusht_T2Env",
)
register(
    id="robo_manip_baselines/MujocoXarm7Pusht_T3Env-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoXarm7Pusht_T3Env",
)
register(
    id="robo_manip_baselines/MujocoXarm7Pusht_T4Env-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoXarm7Pusht_T4Env",
)
register(
    id="robo_manip_baselines/MujocoXarm7AdmittancePushtEnv-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoXarm7AdmittancePushtEnv",
)
register(
    id="robo_manip_baselines/MujocoXarm7AdmittancePusht1Env-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoXarm7AdmittancePusht1Env",
)
register(
    id="robo_manip_baselines/MujocoXarm7AdmittancePusht2Env-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoXarm7AdmittancePusht2Env",
)
register(
    id="robo_manip_baselines/MujocoXarm7AdmittancePusht3Env-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoXarm7AdmittancePusht3Env",
)
register(
    id="robo_manip_baselines/MujocoXarm7AdmittancePusht_T0Env-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoXarm7AdmittancePusht_T0Env",
)
register(
    id="robo_manip_baselines/MujocoXarm7AdmittancePusht_T1Env-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoXarm7AdmittancePusht_T1Env",
)
register(
    id="robo_manip_baselines/MujocoXarm7AdmittancePusht_T2Env-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoXarm7AdmittancePusht_T2Env",
)
register(
    id="robo_manip_baselines/MujocoXarm7AdmittancePusht_T3Env-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoXarm7AdmittancePusht_T3Env",
)
register(
    id="robo_manip_baselines/MujocoXarm7AdmittancePusht_T4Env-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoXarm7AdmittancePusht_T4Env",
)
## xArm7-Dual
register(
    id="robo_manip_baselines/MujocoXarm7DualBoxEnv-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoXarm7DualBoxEnv",
)
register(
    id="robo_manip_baselines/MujocoXarm7DualAdmittanceBoxEnv-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoXarm7DualAdmittanceBoxEnv",
)

## Franka Emika Panda
register(
    id="robo_manip_baselines/MujocoPandaCableEnv-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoPandaCableEnv",
)

## Kinova Gen3
register(
    id="robo_manip_baselines/MujocoKinovaGen3CableEnv-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoKinovaGen3CableEnv",
)

## CRX-5iA
register(
    id="robo_manip_baselines/MujocoCrx5iaCableEnv-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoCrx5iaCableEnv",
)

## ViperX 300S
register(
    id="robo_manip_baselines/MujocoVx300sPickEnv-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoVx300sPickEnv",
)

## ALOHA
register(
    id="robo_manip_baselines/MujocoAlohaCableEnv-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoAlohaCableEnv",
)
register(
    id="robo_manip_baselines/MujocoAlohaHandoverEnv-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoAlohaHandoverEnv",
)

## HSR
register(
    id="robo_manip_baselines/MujocoHsrTidyupEnv-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoHsrTidyupEnv",
)

## G1
register(
    id="robo_manip_baselines/MujocoG1BottlesEnv-v0",
    entry_point="robo_manip_baselines.envs.mujoco:MujocoG1BottlesEnv",
)

# Isaac
register(
    id="robo_manip_baselines/IsaacUR5eChainEnv-v0",
    entry_point="robo_manip_baselines.envs.isaac:IsaacUR5eChainEnv",
)
register(
    id="robo_manip_baselines/IsaacUR5eCabinetEnv-v0",
    entry_point="robo_manip_baselines.envs.isaac:IsaacUR5eCabinetEnv",
)

# Tacto
register(
    id="robo_manip_baselines/TactoSawyerGraspEnv-v0",
    entry_point="robo_manip_baselines.envs.tacto:TactoSawyerGraspEnv",
)
register(
    id="robo_manip_baselines/TactoSawyerInsertEnv-v0",
    entry_point="robo_manip_baselines.envs.tacto:TactoSawyerInsertEnv",
)
register(
    id="robo_manip_baselines/TactoSawyerSpoonEnv-v0",
    entry_point="robo_manip_baselines.envs.tacto:TactoSawyerSpoonEnv",
)

# Real
## UR5e
register(
    id="robo_manip_baselines/RealUR5eDemoEnv-v0",
    entry_point="robo_manip_baselines.envs.real.ur5e:RealUR5eDemoEnv",
)

## UR5e-Dual
register(
    id="robo_manip_baselines/RealUR5eDualDemoEnv-v0",
    entry_point="robo_manip_baselines.envs.real.ur5e_dual:RealUR5eDualDemoEnv",
)

## xArm7
register(
    id="robo_manip_baselines/RealXarm7DemoEnv-v0",
    entry_point="robo_manip_baselines.envs.real.xarm7:RealXarm7DemoEnv",
)
register(
    id="robo_manip_baselines/RealXarm7FixedGripperDemoEnv-v0",
    entry_point="robo_manip_baselines.envs.real.xarm7:RealXarm7FixedGripperDemoEnv",
)
register(
    id="robo_manip_baselines/RealXarm7PlanarConstraintDemoEnv-v0",
    entry_point="robo_manip_baselines.envs.real.xarm7:RealXarm7PlanarConstraintDemoEnv",
)

## xArm7-Dual
register(
    id="robo_manip_baselines/RealXarm7DualDemoEnv-v0",
    entry_point="robo_manip_baselines.envs.real.xarm7_dual:RealXarm7DualDemoEnv",
)

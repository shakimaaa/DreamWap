import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict
from multiprocessing import Process, Value

class Logger:
    def __init__(self, dt):
        self.state_log = defaultdict(list)
        self.rew_log = defaultdict(list)
        self.dt = dt
        self.num_episodes = 0
        self.plot_process = None

    def log_state(self, key, value):
        self.state_log[key].append(value)

    def log_states(self, dict):
        for key, value in dict.items():
            self.log_state(key, value)

    def log_rewards(self, dict, num_episodes):
        for key, value in dict.items():
            if 'rew' in key:
                self.rew_log[key].append(value.item() * num_episodes)
        self.num_episodes += num_episodes

    def reset(self):
        self.state_log.clear()
        self.rew_log.clear()

    def plot_states(self):
        self.plot_process = Process(target=self._plot)
        self.plot_process.start()

    def _plot(self):
        # nb_rows = 4
        # nb_cols = 3
        for key, value in self.state_log.items():
            time = np.linspace(0, len(value)*self.dt, len(value))
            break
        log= self.state_log

        # _, axs1 = plt.subplots(3, 3) 
        # # plot joint targets and measured positions
        # a = axs1[1, 0]
        # if log["dof_pos"]: a.plot(time, log["dof_pos"], label='measured')
        # if log["dof_pos_target"]: a.plot(time, log["dof_pos_target"], label='target')
        # a.set(xlabel='time [s]', ylabel='Position [rad]', title='DOF Position')
        # a.legend()
        # # plot joint velocity
        # a = axs1[1, 1]
        # if log["dof_vel"]: a.plot(time, log["dof_vel"], label='measured')
        # if log["dof_vel_target"]: a.plot(time, log["dof_vel_target"], label='target')
        # a.set(xlabel='time [s]', ylabel='Velocity [rad/s]', title='Joint Velocity')
        # a.legend()
        # # plot base vel x
        # a = axs1[0, 0]
        # if log["base_vel_x"]: a.plot(time, log["base_vel_x"], label='measured')
        # if log["command_x"]: a.plot(time, log["command_x"], label='commanded')
        # a.set(xlabel='time [s]', ylabel='base lin vel [m/s]', title='Base velocity x')
        # a.legend()
        # # plot base vel y
        # a = axs1[0, 1]
        # if log["base_vel_y"]: a.plot(time, log["base_vel_y"], label='measured')
        # if log["command_y"]: a.plot(time, log["command_y"], label='commanded')
        # a.set(xlabel='time [s]', ylabel='base lin vel [m/s]', title='Base velocity y')
        # a.legend()
        # # plot base vel yaw
        # a = axs1[0, 2]
        # if log["base_vel_yaw"]: a.plot(time, log["base_vel_yaw"], label='measured')
        # if log["command_yaw"]: a.plot(time, log["command_yaw"], label='commanded')
        # a.set(xlabel='time [s]', ylabel='base ang vel [rad/s]', title='Base velocity yaw')
        # a.legend()
        # # plot base vel z
        # a = axs1[1, 2]
        # if log["base_vel_z"]: a.plot(time, log["base_vel_z"], label='measured')
        # a.set(xlabel='time [s]', ylabel='base lin vel [m/s]', title='Base velocity z')
        # a.legend()
        # # plot contact forces
        # a = axs1[2, 0]
        # if log["contact_forces_z"]:
        #     forces = np.array(log["contact_forces_z"])
        #     for i in range(forces.shape[1]):
        #         a.plot(time, forces[:, i], label=f'force {i}')
        # a.set(xlabel='time [s]', ylabel='Forces z [N]', title='Vertical Contact forces')
        # a.legend()
        # # plot torque/vel curves
        # a = axs1[2, 1]
        # if log["dof_vel"]!=[] and log["dof_torque"]!=[]: a.plot(log["dof_vel"], log["dof_torque"], 'x', label='measured')
        # a.set(xlabel='Joint vel [rad/s]', ylabel='Joint Torque [Nm]', title='Torque/velocity curves')
        # a.legend()
        # # plot torques
        # a = axs1[2, 2]
        # if log["dof_torque"]!=[]: a.plot(time, log["dof_torque"], label='measured')
        # a.set(xlabel='time [s]', ylabel='Joint Torque [Nm]', title='Torque')
        # a.legend()

        _, axs2 = plt.subplots(4, 3)
        # plot action hip
        a = axs2[0, 0]
        if log["action_hip_FR"]: a.plot(time, log["action_hip_FR"], label='target')
        a.set(xlabel='time [s]', ylabel='Position [rad]', title='action hip FR')
        a.legend()
        # plot action thigh
        a = axs2[0, 1]
        if log["action_thigh_FR"]: a.plot(time, log["action_thigh_FR"], label='target')
        a.set(xlabel='time [s]', ylabel='Position [rad]', title='action thigh FR')
        a.legend()
        # plot action calf
        a = axs2[0, 2]
        if log["action_calf_FR"]: a.plot(time, log["action_calf_FR"], label='target')
        a.set(xlabel='time [s]', ylabel='Position [rad]', title='action calf FR')
        a.legend()

        # plot action hip
        a = axs2[1, 0]
        if log["action_hip_FL"]: a.plot(time, log["action_hip_FL"], label='target')
        a.set(xlabel='time [s]', ylabel='Position [rad]', title='action hip FL')
        a.legend()
        # plot action thigh
        a = axs2[1, 1]
        if log["action_thigh_FL"]: a.plot(time, log["action_thigh_FL"], label='target')
        a.set(xlabel='time [s]', ylabel='Position [rad]', title='action thigh FL')
        a.legend()
        # plot action calf
        a = axs2[1, 2]
        if log["action_calf_FL"]: a.plot(time, log["action_calf_FL"], label='target')
        a.set(xlabel='time [s]', ylabel='Position [rad]', title='action calf FL')
        a.legend()
        # plot action hip
        a = axs2[2, 0]
        if log["action_hip_RR"]: a.plot(time, log["action_hip_RR"], label='target')
        a.set(xlabel='time [s]', ylabel='Position [rad]', title='action hip RR')
        a.legend()
        # plot action thigh
        a = axs2[2, 1]
        if log["action_thigh_RR"]: a.plot(time, log["action_thigh_RR"], label='target')
        a.set(xlabel='time [s]', ylabel='Position [rad]', title='action thigh RR')
        a.legend()
        # plot action calf
        a = axs2[2, 2]
        if log["action_calf_RR"]: a.plot(time, log["action_calf_RR"], label='target')
        a.set(xlabel='time [s]', ylabel='Position [rad]', title='action calf RR')
        a.legend()
        # plot action hip
        a = axs2[3, 0]
        if log["action_hip_RL"]: a.plot(time, log["action_hip_RL"], label='target')
        a.set(xlabel='time [s]', ylabel='Position [rad]', title='action hip RL')
        a.legend()
        # plot action thigh
        a = axs2[3, 1]
        if log["action_thigh_RL"]: a.plot(time, log["action_thigh_RL"], label='target')
        a.set(xlabel='time [s]', ylabel='Position [rad]', title='action thigh RL')
        a.legend()
        # plot action calf
        a = axs2[3, 2]
        if log["action_calf_RL"]: a.plot(time, log["action_calf_RL"], label='target')
        a.set(xlabel='time [s]', ylabel='Position [rad]', title='action calf RL')
        a.legend()

        _, axs3 = plt.subplots(4, 3)
        # plot torque hip
        a = axs3[0, 0]
        if log["dof_torque_hip_FR"]: a.plot(time, log["dof_torque_hip_FR"], label='target')
        a.set(xlabel='time [s]', ylabel='Position [rad]', title='torque hip FR')
        a.legend()
        # plot torque thigh
        a = axs3[0, 1]
        if log["dof_torque_thigh_FR"]: a.plot(time, log["dof_torque_thigh_FR"], label='target')
        a.set(xlabel='time [s]', ylabel='Position [rad]', title='torque thigh FR')
        a.legend()
        # plot torque calf
        a = axs3[0, 2]
        if log["dof_torque_calf_FR"]: a.plot(time, log["dof_torque_calf_FR"], label='target')
        a.set(xlabel='time [s]', ylabel='Position [rad]', title='torque calf FR')
        a.legend()
        a = axs3[1, 0]
        if log["dof_torque_hip_FL"]: a.plot(time, log["dof_torque_hip_FL"], label='target')
        a.set(xlabel='time [s]', ylabel='Position [rad]', title='torque hip FL')
        a.legend()
        # plot torque thigh
        a = axs3[1, 1]
        if log["dof_torque_thigh_FL"]: a.plot(time, log["dof_torque_thigh_FL"], label='target')
        a.set(xlabel='time [s]', ylabel='Position [rad]', title='torque thigh FL')
        a.legend()
        # plot torque calf
        a = axs3[1, 2]
        if log["dof_torque_calf_FL"]: a.plot(time, log["dof_torque_calf_FL"], label='target')
        a.set(xlabel='time [s]', ylabel='Position [rad]', title='torque calf FL')
        a.legend()
        a = axs3[2, 0]
        if log["dof_torque_hip_RR"]: a.plot(time, log["dof_torque_hip_RR"], label='target')
        a.set(xlabel='time [s]', ylabel='Position [rad]', title='torque hip RR')
        a.legend()
        # plot torque thigh
        a = axs3[2, 1]
        if log["dof_torque_thigh_RR"]: a.plot(time, log["dof_torque_thigh_RR"], label='target')
        a.set(xlabel='time [s]', ylabel='Position [rad]', title='torque thigh RR')
        a.legend()
        # plot torque calf
        a = axs3[2, 2]
        if log["dof_torque_calf_RR"]: a.plot(time, log["dof_torque_calf_RR"], label='target')
        a.set(xlabel='time [s]', ylabel='Position [rad]', title='torque calf RR')
        a.legend()
        a = axs3[3, 0]
        if log["dof_torque_hip_RL"]: a.plot(time, log["dof_torque_hip_RL"], label='target')
        a.set(xlabel='time [s]', ylabel='Position [rad]', title='torque hip RL')
        a.legend()
        # plot torque thigh
        a = axs3[3, 1]
        if log["dof_torque_thigh_RL"]: a.plot(time, log["dof_torque_thigh_RL"], label='target')
        a.set(xlabel='time [s]', ylabel='Position [rad]', title='torque thigh RL')
        a.legend()
        # plot torque calf
        a = axs3[3, 2]
        if log["dof_torque_calf_RL"]: a.plot(time, log["dof_torque_calf_RL"], label='target')
        a.set(xlabel='time [s]', ylabel='Position [rad]', title='torque calf RL')
        a.legend()
        
        # _, axs4 = plt.subplots(2, 2)
        # # plot FR feet height
        # a = axs4[0,0]
        # if log["feet_height_FR"]: a.plot(time, log["feet_height_FR"], label='target')
        # a.set(xlabel='time [s]', ylabel='Position [rad]', title='FR feet height')
        # a.legend()
        # # plot FL feet height
        # a = axs4[0,1]
        # if log["feet_height_FL"]: a.plot(time, log["feet_height_FL"], label='target')
        # a.set(xlabel='time [s]', ylabel='Position [rad]', title='FL feet height')
        # a.legend()
        # # plot RR feet height
        # a = axs4[1,0]
        # if log["feet_height_RR"]: a.plot(time, log["feet_height_RR"], label='target')
        # a.set(xlabel='time [s]', ylabel='Position [rad]', title='RR feet height')
        # a.legend()
        # # plot RL feet height
        # a = axs4[1,1]
        # if log["feet_height_RL"]: a.plot(time, log["feet_height_RL"], label='target')
        # a.set(xlabel='time [s]', ylabel='Position [rad]', title='RL feet height')
        # a.legend()
        plt.show()

    def print_rewards(self):
        print("Average rewards per second:")
        for key, values in self.rew_log.items():
            mean = np.sum(np.array(values)) / self.num_episodes
            print(f" - {key}: {mean}")
        print(f"Total number of episodes: {self.num_episodes}")

    def _plot_dynamic_initial(self):
        # for key, value in self.state_log.items():
        #     time1 = np.linspace(0, len(value)*self.dt, len(value))
        #     break
        # print(f"Time array: {time1}")
        first_key, first_value = next(iter(self.state_log.items()))  
        # 计算时间数组
        time1 = np.linspace(0, len(first_value) * self.dt, len(first_value))
        self.y = [[0] * len(time1) for _ in range(12)]  # 初始化 12 个子图的 y 数据为 0
        # 创建画布和多个子图
        fig1, axs1 = plt.subplots(4, 3)
        self.lines = [ax.plot(time1, self.y[i])[0] for i, ax in enumerate(axs1.flatten())]
    
        axs1[0, 0].set_title("action_hip_FL")
        axs1[0, 1].set_title("action_thigh_FL")
        axs1[0, 2].set_title("action_calf_FL")
        axs1[1, 0].set_title("action_hip_FR")
        axs1[1, 1].set_title("action_thigh_FR")
        axs1[1, 2].set_title("action_calf_FR")
        axs1[2, 0].set_title("action_hip_RL")
        axs1[2, 1].set_title("action_thigh_RL")
        axs1[2, 2].set_title("action_calf_RL")
        axs1[3, 0].set_title("action_hip_RR")
        axs1[3, 1].set_title("action_thigh_RR")
        axs1[3, 2].set_title("action_calf_RR")

        plt.ion()  # 开启交互模式
        plt.show()
        return 
    
    def update_y_values(self, frame):
        self.y[0].append(self.state_log["action_hip_FL"][frame])
        self.y[1].append(self.state_log["action_thigh_FL"][frame])
        self.y[2].append(self.state_log["action_calf_FL"][frame])
        self.y[3].append(self.state_log["action_hip_FR"][frame])
        self.y[4].append(self.state_log["action_thigh_FR"][frame])
        self.y[5].append(self.state_log["action_calf_FR"][frame])
        self.y[6].append(self.state_log["action_hip_RL"][frame])
        self.y[7].append(self.state_log["action_thigh_RL"][frame])
        self.y[8].append(self.state_log["action_calf_RL"][frame])
        self.y[9].append(self.state_log["action_hip_RR"][frame])
        self.y[10].append(self.state_log["action_thigh_RR"][frame])
        self.y[11].append(self.state_log["action_calf_RR"][frame])

    def update_chart(self,frame):
        self.update_y_values(frame)  # 更新 y 值
        for i in range(12):
            self.lines[i].set_ydata(self.y[i])  # 更新 y 数据
            self.lines[i].set_xdata(np.linspace(0, len(self.y[i]) * self.dt, len(self.y[i])))
            self.lines[i].axes.set_xlim(0, len(self.y[i]) * self.dt)
            self.lines[i].axes.set_ylim(min(self.y[i]), max(self.y[i]))
            
        plt.draw()  # 重新绘制图表
        plt.pause(0.00000001)  # 暂停 0.1 秒以创建动画效果

    
    def __del__(self):
        if self.plot_process is not None:
            self.plot_process.kill()
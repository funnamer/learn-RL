from random import randint
# 环境不稳定
# 行动不干扰环境
import torch

import matplotlib.pyplot as plt

class Bandit:
    def __init__(self,machine_num):
        self.rates=torch.rand(machine_num)

    def play(self,machine_id):
        rate=self.rates[machine_id]
        rand_num=torch.rand(1)

        self.rates=self.rates+0.1*torch.randn(10)

        if rate>rand_num:
            return 1
        else:
            return 0

class Agent:
    def __init__(self,action_size,epsilon):
        self.ns=torch.zeros(action_size)
        self.Qs=torch.zeros(action_size)
        self.epsilon=epsilon
        self.alpha=0.9

    def update(self,action,reward):
        self.ns[action]+=1
        self.Qs[action]=self.Qs[action]+self.alpha*(reward-self.Qs[action])
        # self.Qs[action]=self.Qs[action]+(reward-self.Qs[action])/(self.ns[action])

    def get_action(self):
        rand_num=torch.rand(1)
        if rand_num<self.epsilon:
            rand_id=torch.randint(0,len(self.ns),(1,))
            return rand_id
        else:
            return torch.argmax(self.Qs).item()

run_times = 200
steps = 1000
curr_run_rate = []



for j in range(run_times):
    agent = Agent(10, 0.1)
    bandit = Bandit(10)
    total_reward = 0
    total_rewards = []
    win_rates = []

    for i in range(steps):
        action=agent.get_action()
        reward=bandit.play(action)
        total_reward=total_reward+reward
        total_rewards.append(total_reward)
        win_rates.append(total_reward/(i+1))
        agent.update(action,reward)

    curr_run_rate.append(win_rates)

curr_run_rate=torch.tensor(curr_run_rate)
avg_run_rate=curr_run_rate.mean(dim=0)

plt.plot(avg_run_rate)
plt.xlabel("Steps")
plt.ylabel("Average Win Rate")
plt.title("Epsilon-Greedy Bandit Performance")
plt.show()